#!/usr/bin/env python
# coding=utf-8
"""
融合 FG-CLIP 视觉编码器与 ImageBind 音频编码器进行双模态分类训练。

核心能力：
  1. 将 image/audio 按类别 + 样本 key 配对成数据对
  2. 训练 v+a 融合分类，同时显式训练单视觉 / 单音频分类分支
  3. validating 时输出三组指标：v+a、single-v、single-a

默认配对假设：
  - image_root 与 audio_root 下均为按类别组织的子目录
  - 同类别下，图像文件名 stem 与音频文件名 stem 通过 seg_sep 去段后可对齐
    例如：
      image: cls001.jpg
      audio: cls001_seg0.wav, cls001_seg1.wav
    会被视为同一 pair_id=cls001
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import cv2
from PIL import Image
from timm.utils.log import setup_default_logging
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%m/%d/%Y %H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEO_EXT = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
AUDIO_EXT = ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac')


class FailureRecorder:
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.seen = set()
        self.counts = defaultdict(int)

    def record(self, path: str, reason: str):
        key = (path, reason)
        self.counts[reason] += 1
        if key in self.seen:
            return
        self.seen.add(key)
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, 'a', encoding='utf-8') as f:
            f.write(f'{reason}\t{path}\n')

    def summary(self) -> str:
        if not self.counts:
            return 'no_failed_files'
        return ', '.join(f'{k}={v}' for k, v in sorted(self.counts.items()))


@dataclass
class FlowMaskStats:
    count: int = 0
    sum_area_ratio: float = 0.0
    sum_gate: float = 0.0
    sum_effective_alpha: float = 0.0
    min_area_ratio: float = 1.0
    max_area_ratio: float = 0.0
    disabled_count: int = 0
    partial_count: int = 0
    full_count: int = 0

    def update(self, area_ratio: float, gate: float, effective_alpha: float):
        area_ratio = float(area_ratio)
        gate = float(gate)
        effective_alpha = float(effective_alpha)
        self.count += 1
        self.sum_area_ratio += area_ratio
        self.sum_gate += gate
        self.sum_effective_alpha += effective_alpha
        self.min_area_ratio = min(self.min_area_ratio, area_ratio)
        self.max_area_ratio = max(self.max_area_ratio, area_ratio)
        if gate <= 1e-6:
            self.disabled_count += 1
        elif gate >= 1.0 - 1e-6:
            self.full_count += 1
        else:
            self.partial_count += 1

    def summary(self) -> str:
        if self.count <= 0:
            return 'flow_mask_stats=empty'
        mean_area = self.sum_area_ratio / self.count
        mean_gate = self.sum_gate / self.count
        mean_alpha = self.sum_effective_alpha / self.count
        disabled_frac = self.disabled_count / self.count
        partial_frac = self.partial_count / self.count
        full_frac = self.full_count / self.count
        return (
            'flow_mask_stats='
            f'count:{self.count} '
            f'area[min/mean/max]={self.min_area_ratio:.3f}/{mean_area:.3f}/{self.max_area_ratio:.3f} '
            f'gate_mean:{mean_gate:.3f} '
            f'alpha_mean:{mean_alpha:.3f} '
            f'disabled_frac:{disabled_frac:.3f} '
            f'partial_frac:{partial_frac:.3f} '
            f'full_frac:{full_frac:.3f}'
        )


def _get_flow_mask_stats(args) -> FlowMaskStats:
    stats = getattr(args, '_flow_mask_stats', None)
    if stats is None:
        stats = FlowMaskStats()
        setattr(args, '_flow_mask_stats', stats)
    return stats


def summarize_flow_mask_stats(args) -> str:
    stats = getattr(args, '_flow_mask_stats', None)
    if stats is None:
        return 'flow_mask_stats=uninitialized'
    return stats.summary()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def simple_accuracy(preds, labels):
    return float((preds == labels).mean()) if len(labels) > 0 else 0.0


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def safe_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.softmax(logits.float(), dim=dim)


def gather_true_class_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = safe_softmax(logits, dim=-1)
    return probs.gather(1, labels.view(-1, 1)).squeeze(1)


def logits_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = safe_softmax(logits, dim=-1)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)


def logits_margin(logits: torch.Tensor) -> torch.Tensor:
    probs = safe_softmax(logits, dim=-1)
    top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values
    if top2.shape[-1] == 1:
        return top2[..., 0]
    return top2[..., 0] - top2[..., 1]


def compute_uncertainty(logits: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == 'entropy':
        return logits_entropy(logits)
    if metric == 'margin':
        return 1.0 - logits_margin(logits)
    raise ValueError(f'未知 uncertainty metric: {metric}')


def _ensure_alpha_tensor(alpha: Union[float, torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
    if isinstance(alpha, torch.Tensor):
        return alpha.to(device=ref.device, dtype=ref.dtype).clamp_min(1e-6)
    return ref.new_tensor(float(max(alpha, 1e-6)))


def compute_dynamic_fusion_logits(
    logits_v: torch.Tensor,
    logits_a: torch.Tensor,
    learned_alpha: Union[float, torch.Tensor],
    metric: str,
    temperature: float,
) -> torch.Tensor:
    unc_v = compute_uncertainty(logits_v, metric)
    unc_a = compute_uncertainty(logits_a, metric)

    alpha = _ensure_alpha_tensor(learned_alpha, logits_a)
    rel_v = torch.exp(-unc_v / max(temperature, 1e-6))
    rel_a = torch.exp(-unc_a / max(temperature, 1e-6)) * alpha
    denom = (rel_v + rel_a).clamp_min(1e-8)
    w_v = rel_v / denom
    w_a = rel_a / denom
    return w_v.unsqueeze(-1) * logits_v + w_a.unsqueeze(-1) * logits_a


def compute_fused_logits_by_strategy(
    logits_v: torch.Tensor,
    logits_a: torch.Tensor,
    learned_alpha: Union[float, torch.Tensor],
    fusion_strategy: str,
    uncertainty_metric: str,
    uncertainty_temperature: float,
) -> torch.Tensor:
    if fusion_strategy == 'uncertainty_weighted':
        return compute_dynamic_fusion_logits(
            logits_v,
            logits_a,
            learned_alpha=learned_alpha,
            metric=uncertainty_metric,
            temperature=uncertainty_temperature,
        )
    if fusion_strategy == 'score_mean':
        return 0.5 * (logits_v + logits_a)
    if fusion_strategy == 'confidence_select':
        unc_v = compute_uncertainty(logits_v, uncertainty_metric)
        unc_a = compute_uncertainty(logits_a, uncertainty_metric)
        use_v = (unc_v <= unc_a).unsqueeze(-1)
        return torch.where(use_v, logits_v, logits_a)
    alpha = _ensure_alpha_tensor(learned_alpha, logits_a)
    return logits_v + alpha * logits_a


def prototype_logits(features: torch.Tensor, prototypes: torch.Tensor, temperature: float) -> torch.Tensor:
    norm_feats = torch.nn.functional.normalize(features, dim=-1)
    norm_protos = torch.nn.functional.normalize(prototypes, dim=-1)
    return torch.matmul(norm_feats, norm_protos.t()) / max(temperature, 1e-6)


def update_prototypes_ema(
    prototypes: torch.Tensor,
    features: torch.Tensor,
    labels: torch.Tensor,
    momentum: float,
):
    with torch.no_grad():
        unique_labels = labels.unique()
        for cls_idx in unique_labels.tolist():
            mask = labels == cls_idx
            if not torch.any(mask):
                continue
            cls_feat = features[mask].mean(dim=0)
            cls_feat = torch.nn.functional.normalize(cls_feat, dim=0)
            prototypes[cls_idx].mul_(momentum).add_(cls_feat * (1.0 - momentum))
            prototypes[cls_idx].copy_(torch.nn.functional.normalize(prototypes[cls_idx], dim=0))


def get_progressive_weight(global_step: int, start_step: int, end_step: int, max_weight: float) -> float:
    if max_weight <= 0.0:
        return 0.0
    if global_step < start_step:
        return 0.0
    if end_step <= start_step:
        return max_weight
    if global_step >= end_step:
        return max_weight
    progress = float(global_step - start_step) / float(max(1, end_step - start_step))
    return max_weight * progress


def get_modality_param_groups(model) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    vision_params: List[torch.nn.Parameter] = []
    audio_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(('video_model', 'vision_proj', 'pre_head_v', 'classifier_v')):
            vision_params.append(p)
        elif name.startswith(('imagebind_model', 'audio_proj', 'pre_head_a', 'classifier_a', 'audio_logit_scale')):
            audio_params.append(p)
    return vision_params, audio_params


def log_validation_header(eval_batch_size: int, num_steps: int):
    logger.info('***** Running Validation *****')
    logger.info('  Num steps = %d', num_steps)
    logger.info('  Batch size = %d', eval_batch_size)


def log_training_header(args):
    logger.info('***** Running training *****')
    logger.info('  Total optimization steps = %d', args.num_steps)
    logger.info('  Instantaneous batch size = %d', args.batch_size)
    logger.info('  Eval batch size = %d', args.eval_batch_size)
    logger.info('  Train log every = %d', args.train_log_every)
    logger.info('  Loader debug every = %d', args.loader_debug_every)


def compute_ogm_scales(
    logits_v: torch.Tensor,
    logits_a: torch.Tensor,
    labels: torch.Tensor,
    strength: float,
    min_scale: float,
) -> Tuple[float, float, Dict[str, Union[float, str]]]:
    score_v = float(gather_true_class_probs(logits_v.detach(), labels).mean().item())
    score_a = float(gather_true_class_probs(logits_a.detach(), labels).mean().item())

    scale_v = 1.0
    scale_a = 1.0
    dominant = 'balanced'
    ratio = 1.0
    if score_v > score_a + 1e-8:
        dominant = 'vision'
        ratio = score_v / max(score_a, 1e-8)
        scale_v = max(min_scale, 1.0 - np.tanh(strength * (ratio - 1.0)))
    elif score_a > score_v + 1e-8:
        dominant = 'audio'
        ratio = score_a / max(score_v, 1e-8)
        scale_a = max(min_scale, 1.0 - np.tanh(strength * (ratio - 1.0)))

    return scale_v, scale_a, {
        'score_v': score_v,
        'score_a': score_a,
        'ratio': ratio,
        'dominant': dominant,
    }


def compute_ogm_v2_scales(
    logits_v: torch.Tensor,
    logits_a: torch.Tensor,
    labels: torch.Tensor,
    strength: float,
    min_scale: float,
    ratio_threshold: float = 1.0,
) -> Tuple[float, float, Dict[str, Union[float, str]]]:
    score_v = float(gather_true_class_probs(logits_v.detach(), labels).sum().item())
    score_a = float(gather_true_class_probs(logits_a.detach(), labels).sum().item())

    ratio_v = score_v / max(score_a, 1e-8)
    ratio_a = score_a / max(score_v, 1e-8)

    scale_v = 1.0
    scale_a = 1.0
    dominant = 'balanced'
    applied_ratio = 1.0
    if ratio_v > ratio_threshold + 1e-8:
        dominant = 'vision'
        applied_ratio = ratio_v
        scale_v = max(min_scale, 1.0 - np.tanh(strength * ratio_v))
    elif ratio_a > ratio_threshold + 1e-8:
        dominant = 'audio'
        applied_ratio = ratio_a
        scale_a = max(min_scale, 1.0 - np.tanh(strength * ratio_a))

    return scale_v, scale_a, {
        'score_v': score_v,
        'score_a': score_a,
        'ratio': applied_ratio,
        'ratio_v': ratio_v,
        'ratio_a': ratio_a,
        'dominant': dominant,
        'mode': 'ogm_v2',
    }


def scale_gradients(params: Sequence[torch.nn.Parameter], scale: float):
    if abs(scale - 1.0) < 1e-8:
        return
    for p in params:
        if p.grad is not None:
            p.grad.mul_(scale)


def add_gaussian_noise_to_gradients(
    params: Sequence[torch.nn.Parameter],
    scale: float,
    base_std: float,
):
    if base_std <= 0.0:
        return
    noise_factor = float(np.sqrt(max(scale * scale + 1.0, 1e-8)))
    std = base_std * noise_factor
    for p in params:
        if p.grad is None:
            continue
        noise = torch.randn_like(p.grad) * std
        p.grad.add_(noise)


def _md5_score(cls_name: str, rec_id: str) -> float:
    key = f"{cls_name}/{rec_id}".encode('utf-8')
    return int(hashlib.md5(key).hexdigest(), 16) / (2 ** 128)


def _list_class_dirs(root: str) -> List[str]:
    skip_dirs = {'train', 'test', 'val', '__pycache__'}
    return sorted([
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
        and not d.startswith('.')
        and d not in skip_dirs
    ])


def _group_key_from_stem(stem: str, seg_sep: str) -> str:
    return stem.rsplit(seg_sep, 1)[0] if (seg_sep and seg_sep in stem) else stem


def _collect_grouped_files(root: str, exts: Sequence[str], seg_sep: str) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for fname in sorted(os.listdir(root)):
        if not fname.lower().endswith(tuple(exts)):
            continue
        stem = os.path.splitext(fname)[0]
        groups[_group_key_from_stem(stem, seg_sep)].append(os.path.join(root, fname))
    return groups


def _is_video_path(path: str) -> bool:
    return path.lower().endswith(VIDEO_EXT)


@dataclass
class PairRecord:
    image_paths: Tuple[str, ...]
    audio_path: str
    label: int
    pair_id: str
    cls_name: str


def load_paired_records_from_manifest(
    manifest_path: str,
    classes: Sequence[str],
    match_mode: str = 'class_only',
    pair_mode: str = 'first_image_all_audio',
    frame_indices: Optional[Sequence[int]] = None,
    num_sampled_frames: int = 3,
    max_train_videos_per_audio: int = 0,
) -> Tuple[List[PairRecord], List[PairRecord]]:
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f'manifest 不存在: {manifest_path}')

    class_to_idx = {name: i for i, name in enumerate(classes)}
    grouped: Dict[Tuple[str, str, str], Dict[str, List[str]]] = defaultdict(lambda: {'image': [], 'audio': []})

    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row.get('split', '')
            modality = row.get('modality', '')
            cls_name = row.get('class_name', '')
            group_id = row.get('group_id', '')
            path = row.get('path', '')
            if split not in {'train', 'val'}:
                continue
            if modality not in {'image', 'audio'}:
                continue
            if cls_name not in class_to_idx or not group_id or not path:
                continue
            grouped[(split, cls_name, group_id)][modality].append(path)

    train_records: List[PairRecord] = []
    val_records: List[PairRecord] = []

    by_split_class: Dict[Tuple[str, str], Dict[str, Dict[str, List[str]]]] = defaultdict(dict)
    for (split, cls_name, group_id), payload in grouped.items():
        by_split_class[(split, cls_name)][group_id] = {
            'image': sorted(payload['image']),
            'audio': sorted(payload['audio']),
        }

    for (split, cls_name), class_groups in by_split_class.items():
        label = class_to_idx[cls_name]
        bucket = train_records if split == 'train' else val_records

        if match_mode == 'class_only':
            image_items = sorted(
                [(gid, payload['image']) for gid, payload in class_groups.items() if payload['image']]
            )
            audio_items = sorted(
                [(gid, payload['audio']) for gid, payload in class_groups.items() if payload['audio']]
            )
            if not image_items or not audio_items:
                continue

            for aud_key, aud_files in audio_items:
                selected_image_items = list(image_items)
                if split == 'train' and max_train_videos_per_audio > 0 and len(selected_image_items) > max_train_videos_per_audio:
                    selected_image_items = sorted(
                        selected_image_items,
                        key=lambda item: _md5_score(cls_name, f'audio={aud_key}|image={item[0]}')
                    )[:max_train_videos_per_audio]

                for img_key, img_files in selected_image_items:
                    img_list = sorted(img_files)
                    if not img_list:
                        continue
                    visual_is_video = len(img_list) == 1 and _is_video_path(img_list[0])
                    if pair_mode == 'all_pairs':
                        if visual_is_video:
                            selected_frames = tuple(img_list)
                        else:
                            selected_frames = tuple(_select_frame_paths(img_list, frame_indices, num_sampled_frames))
                    else:
                        if visual_is_video:
                            selected_frames = tuple(img_list)
                        else:
                            selected_frames = tuple(img_list[:1])
                    if not selected_frames:
                        continue
                    for ap in sorted(aud_files):
                        bucket.append(PairRecord(selected_frames, ap, label, f'{cls_name}/{img_key}|{aud_key}', cls_name))
            continue

        for group_id, payload in class_groups.items():
            image_paths = tuple(sorted(payload['image']))
            audio_paths = sorted(payload['audio'])
            if not image_paths or not audio_paths:
                continue
            for ap in audio_paths:
                bucket.append(PairRecord(image_paths, ap, label, f'{cls_name}/{group_id}', cls_name))

    return train_records, val_records


def _parse_frame_indices(frame_indices: str) -> Optional[List[int]]:
    if not frame_indices.strip():
        return None
    return [max(0, int(x.strip())) for x in frame_indices.split(',') if x.strip()]


def _select_frame_paths(frame_paths: Sequence[str], frame_indices: Optional[Sequence[int]], num_sampled_frames: int) -> List[str]:
    if not frame_paths:
        return []
    if frame_indices:
        return [frame_paths[min(i, len(frame_paths) - 1)] for i in frame_indices]
    if num_sampled_frames <= 1:
        return [frame_paths[0]]
    if len(frame_paths) <= num_sampled_frames:
        return [frame_paths[min(i, len(frame_paths) - 1)] for i in range(num_sampled_frames)]
    positions = np.linspace(0, len(frame_paths) - 1, num=num_sampled_frames)
    return [frame_paths[int(round(p))] for p in positions]


class SimpleVisionTransform:
    def __init__(self, size: int):
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return (tensor - self.mean) / self.std


def build_paired_records(
    image_root: str,
    audio_root: str,
    seg_sep: str,
    train_ratio: float,
    pair_mode: str,
    match_mode: str,
    frame_indices: Optional[Sequence[int]],
    num_sampled_frames: int,
    max_train_videos_per_audio: int,
) -> Tuple[List[PairRecord], List[PairRecord], List[str]]:
    image_classes = set(_list_class_dirs(image_root))
    audio_classes = set(_list_class_dirs(audio_root))
    classes = sorted(image_classes & audio_classes)
    if not classes:
        raise ValueError('image_root 与 audio_root 没有共同类别目录，无法构建数据对。')

    train_records: List[PairRecord] = []
    val_records: List[PairRecord] = []

    for cls_idx, cls_name in enumerate(classes):
        image_cls_dir = os.path.join(image_root, cls_name)
        audio_cls_dir = os.path.join(audio_root, cls_name)
        image_groups = _collect_grouped_files(image_cls_dir, IMAGE_EXT + VIDEO_EXT, seg_sep)
        audio_groups = _collect_grouped_files(audio_cls_dir, AUDIO_EXT, seg_sep)

        shared_keys = sorted(set(image_groups.keys()) & set(audio_groups.keys()))

        if match_mode == 'class_only':
            image_items = sorted(image_groups.items())
            audio_items = sorted(audio_groups.items())
            if not image_items or not audio_items:
                logger.warning('类别 %s 缺少 image 或 audio，跳过。', cls_name)
                continue

            def _split_items(items: Sequence[Tuple[str, List[str]]], modality_name: str) -> Tuple[List[Tuple[str, List[str]]], List[Tuple[str, List[str]]]]:
                if len(items) == 1:
                    return list(items), []
                total = len(items)
                target_val = max(1, round(total * (1.0 - train_ratio)))
                ordered_idx = sorted(
                    range(total),
                    key=lambda i: (-len(items[i][1]), _md5_score(cls_name, f'{modality_name}:{items[i][0]}')),
                )
                val_idx = set(ordered_idx[:target_val])
                train_split = [item for i, item in enumerate(items) if i not in val_idx]
                val_split = [item for i, item in enumerate(items) if i in val_idx]
                if not train_split:
                    train_split = val_split[:1]
                    val_split = val_split[1:]
                return train_split, val_split

            train_image_items, val_image_items = _split_items(image_items, 'image')
            train_audio_items, val_audio_items = _split_items(audio_items, 'audio')

            def _build_class_only_records(
                cur_image_items: Sequence[Tuple[str, List[str]]],
                cur_audio_items: Sequence[Tuple[str, List[str]]],
                limit_videos_per_audio: int,
            ) -> List[PairRecord]:
                records: List[PairRecord] = []
                for aud_key, aud_files in cur_audio_items:
                    aud_list = sorted(aud_files)
                    selected_image_items = list(cur_image_items)
                    if limit_videos_per_audio > 0 and len(selected_image_items) > limit_videos_per_audio:
                        selected_image_items = sorted(
                            selected_image_items,
                            key=lambda item: _md5_score(cls_name, f'audio={aud_key}|image={item[0]}')
                        )[:limit_videos_per_audio]
                    for img_key, img_files in selected_image_items:
                        img_list = sorted(img_files)
                        visual_is_video = len(img_list) == 1 and _is_video_path(img_list[0])
                        if pair_mode == 'all_pairs':
                            if visual_is_video:
                                selected_frames = tuple(img_list)
                            else:
                                selected_frames = tuple(_select_frame_paths(img_list, frame_indices, num_sampled_frames))
                        else:
                            if visual_is_video:
                                selected_frames = tuple(img_list)
                            else:
                                selected_frames = tuple(img_list[:1])
                        if not selected_frames:
                            continue
                        for ap in aud_list:
                            records.append(PairRecord(selected_frames, ap, cls_idx, f'{cls_name}/{img_key}|{aud_key}', cls_name))
                return records

            cls_train = _build_class_only_records(train_image_items, train_audio_items, max_train_videos_per_audio)
            cls_val = _build_class_only_records(val_image_items, val_audio_items, 0)
            total_pairs = len(cls_train) + len(cls_val)
            if total_pairs == 0:
                logger.warning('类别 %s 在 class_only 模式下未构建出样本，跳过。', cls_name)
                continue

            train_records.extend(cls_train)
            val_records.extend(cls_val)
            logger.info('class=%s | match_mode=class_only | image_train=%d image_val=%d | audio_train=%d audio_val=%d | max_train_videos_per_audio=%d | total_pairs=%d | train_pairs=%d | val_pairs=%d',
                        cls_name, len(train_image_items), len(val_image_items), len(train_audio_items), len(val_audio_items),
                        max_train_videos_per_audio, total_pairs, len(cls_train), len(cls_val))
            continue

        if not shared_keys:
            logger.warning('类别 %s 没有可配对 key，跳过。', cls_name)
            continue

        train_keys, val_keys = [], []
        if len(shared_keys) == 1:
            train_keys = shared_keys
        else:
            total = len(shared_keys)
            target_val = max(1, round(total * (1.0 - train_ratio)))
            sorted_keys = sorted(shared_keys, key=lambda k: _md5_score(cls_name, k))
            val_keys = sorted_keys[:target_val]
            train_keys = sorted_keys[target_val:]
            if not train_keys:
                train_keys = val_keys[:1]
                val_keys = val_keys[1:]

        def _expand(keys: Sequence[str], bucket: List[PairRecord]):
            for key in keys:
                img_list = sorted(image_groups[key])
                aud_list = sorted(audio_groups[key])
                visual_is_video = len(img_list) == 1 and _is_video_path(img_list[0])
                if pair_mode == 'all_pairs':
                    if visual_is_video:
                        selected_frames = tuple(img_list)
                    else:
                        selected_frames = tuple(_select_frame_paths(img_list, frame_indices, num_sampled_frames))
                    if not selected_frames:
                        continue
                    for ap in aud_list:
                        bucket.append(PairRecord(selected_frames, ap, cls_idx, f'{cls_name}/{key}', cls_name))
                else:
                    if visual_is_video:
                        first_frame = tuple(img_list)
                    else:
                        first_frame = tuple(img_list[:1])
                    if not first_frame:
                        continue
                    for ap in aud_list:
                        bucket.append(PairRecord(first_frame, ap, cls_idx, f'{cls_name}/{key}', cls_name))

        _expand(train_keys, train_records)
        _expand(val_keys, val_records)

        logger.info(
            'class=%s | shared_keys=%d | train_keys=%d | val_keys=%d | train_pairs=%d | val_pairs=%d',
            cls_name, len(shared_keys), len(train_keys), len(val_keys),
            sum(1 for r in train_records if r.cls_name == cls_name),
            sum(1 for r in val_records if r.cls_name == cls_name),
        )

    if not train_records:
        raise ValueError('未构建出任何训练数据对，请检查 image/audio 文件命名是否可按 seg_sep 对齐。')
    return train_records, val_records, classes


class PairedImageAudioDataset(Dataset):
    def __init__(self, records: List[PairRecord]):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        return list(rec.image_paths), rec.audio_path, int(rec.label), rec.pair_id


def paired_collate_fn(batch):
    image_paths, audio_paths, labels, pair_ids = zip(*batch)
    return list(image_paths), list(audio_paths), torch.tensor(labels, dtype=torch.long), list(pair_ids)


class FusionClassifier(nn.Module):
    def __init__(self, video_model, imagebind_model, ModalityType, num_classes: int, fusion_dim: int, dropout: float, video_encoder_type: str):
        super().__init__()
        self.video_model = video_model
        self.imagebind_model = imagebind_model
        self.ModalityType = ModalityType
        self.video_encoder_type = video_encoder_type

        if video_encoder_type == 'fgclip':
            vision_dim = int(getattr(video_model.config, 'projection_dim', 512))
        else:
            vision_dim = 768
        audio_dim = 1024

        self.vision_proj = nn.Linear(vision_dim, fusion_dim)
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)
        self.pre_head_v = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
        )
        self.pre_head_a = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
        )
        self.classifier_v = nn.Linear(fusion_dim, num_classes)
        self.classifier_a = nn.Linear(fusion_dim, num_classes)
        self.classifier_va_concat = nn.Sequential(
            nn.LayerNorm(fusion_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, num_classes),
        )
        self.audio_logit_scale = nn.Parameter(torch.tensor(0.0))
        self.register_buffer('audio_prototypes', torch.zeros(num_classes, fusion_dim))
        self.register_buffer('vision_prototypes', torch.zeros(num_classes, fusion_dim))

    def encode_vision(self, image_tensor: torch.Tensor) -> torch.Tensor:
        if image_tensor.ndim == 5:
            bsz, num_frames = image_tensor.shape[:2]
            image_tensor = image_tensor.reshape(bsz * num_frames, *image_tensor.shape[2:])
            feats = self._encode_single_vision_batch(image_tensor)
            feats = feats.reshape(bsz, num_frames, -1).mean(dim=1)
            return self.vision_proj(feats)
        feats = self._encode_single_vision_batch(image_tensor)
        return self.vision_proj(feats)

    def _encode_single_vision_batch(self, image_tensor: torch.Tensor) -> torch.Tensor:
        if self.video_encoder_type == 'fgclip':
            return self.video_model.get_image_features(pixel_values=image_tensor)
        _, cls_feature, _ = self.video_model(image_tensor, return_kl=True)
        return cls_feature

    def encode_audio(self, audio_tensor: torch.Tensor) -> torch.Tensor:
        outputs = self.imagebind_model({self.ModalityType.AUDIO: audio_tensor})
        feats = outputs[self.ModalityType.AUDIO]
        return self.audio_proj(feats)

    def classify_vision(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier_v(self.pre_head_v(feat))

    def classify_audio(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier_a(self.pre_head_a(feat))

    def classify_concat(self, feat_v: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        return self.classifier_va_concat(torch.cat([feat_v, feat_a], dim=-1))

    def fuse_logits(self, logits_v: torch.Tensor, logits_a: torch.Tensor, alpha_override: Optional[float] = None) -> torch.Tensor:
        alpha = torch.exp(self.audio_logit_scale)
        if alpha_override is not None:
            alpha = logits_v.new_tensor(alpha_override)
        return logits_v + alpha * logits_a

    def forward(self, image_tensor: torch.Tensor, audio_tensor: torch.Tensor):
        v_feat = self.encode_vision(image_tensor)
        a_feat = self.encode_audio(audio_tensor)
        logits_v = self.classify_vision(v_feat)
        logits_a = self.classify_audio(a_feat)
        return {
            'feat_v': v_feat,
            'feat_a': a_feat,
            'logits_v': logits_v,
            'logits_a': logits_a,
            'logits_va_concat': self.classify_concat(v_feat, a_feat),
            'logits_va': self.fuse_logits(logits_v, logits_a),
        }


def configure_trainable_params(model, audio_mode: str, audio_unfreeze_last_n_blocks: int, vision_mode: str, vision_unfreeze_last_n_layers: int):
    for p in model.parameters():
        p.requires_grad = False

    for module in [
        model.vision_proj,
        model.audio_proj,
        model.pre_head_v,
        model.pre_head_a,
        model.classifier_v,
        model.classifier_a,
        model.classifier_va_concat,
    ]:
        for p in module.parameters():
            p.requires_grad = True
    model.audio_logit_scale.requires_grad = True

    if audio_mode != 'freeze':
        audio_pre = model.imagebind_model.modality_preprocessors[model.ModalityType.AUDIO]
        audio_trunk = model.imagebind_model.modality_trunks[model.ModalityType.AUDIO]
        audio_head = model.imagebind_model.modality_heads[model.ModalityType.AUDIO]
        audio_post = model.imagebind_model.modality_postprocessors[model.ModalityType.AUDIO]

        if audio_mode == 'partial':
            for p in audio_head.parameters():
                p.requires_grad = True
            for p in audio_post.parameters():
                p.requires_grad = True
            blocks = audio_trunk.blocks
            start_idx = max(0, len(blocks) - audio_unfreeze_last_n_blocks)
            for blk_idx in range(start_idx, len(blocks)):
                for p in blocks[blk_idx].parameters():
                    p.requires_grad = True
            logger.info('audio partial finetune: unfreeze last %d blocks + head/post', len(blocks) - start_idx)
        elif audio_mode == 'full':
            for module in [audio_pre, audio_trunk, audio_head, audio_post]:
                for p in module.parameters():
                    p.requires_grad = True
            logger.info('audio full finetune enabled')
        else:
            raise ValueError(f'未知 audio_mode: {audio_mode}')

    if vision_mode != 'freeze':
        if model.video_encoder_type != 'fgclip':
            vit_model = model.video_model
            if vision_mode == 'partial':
                for p in vit_model.transformer.encoder.encoder_norm.parameters():
                    p.requires_grad = True
                for p in vit_model.head.parameters():
                    p.requires_grad = True
                layers = vit_model.transformer.encoder.layer
                start_idx = max(0, len(layers) - vision_unfreeze_last_n_layers)
                for idx in range(start_idx, len(layers)):
                    for p in layers[idx].parameters():
                        p.requires_grad = True
                logger.info('vision partial finetune for vit: unfreeze last %d encoder layers + encoder_norm + head', len(layers) - start_idx)
            elif vision_mode == 'full':
                for p in vit_model.parameters():
                    p.requires_grad = True
                logger.info('vision full finetune for vit enabled')
            else:
                raise ValueError(f'未知 vision_mode: {vision_mode}')
            return
        if vision_mode == 'partial':
            for p in model.video_model.visual_projection.parameters():
                p.requires_grad = True
            for p in model.video_model.vision_model.post_layernorm.parameters():
                p.requires_grad = True
            layers = model.video_model.vision_model.encoder.layers
            start_idx = max(0, len(layers) - vision_unfreeze_last_n_layers)
            for idx in range(start_idx, len(layers)):
                for p in layers[idx].parameters():
                    p.requires_grad = True
            logger.info('vision partial finetune: unfreeze last %d encoder layers + visual projection', len(layers) - start_idx)
        elif vision_mode == 'full':
            for p in model.video_model.vision_model.parameters():
                p.requires_grad = True
            for p in model.video_model.visual_projection.parameters():
                p.requires_grad = True
            logger.info('vision full finetune enabled')
        else:
            raise ValueError(f'未知 vision_mode: {vision_mode}')


def build_optimizer(model, lr_head: float, lr_audio: float, lr_vision: float, weight_decay: float):
    head_params, audio_params, vision_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(('vision_proj', 'audio_proj', 'pre_head_v', 'pre_head_a', 'classifier_v', 'classifier_a', 'classifier_va_concat', 'audio_logit_scale')):
            head_params.append(p)
        elif name.startswith('imagebind_model'):
            audio_params.append(p)
        elif name.startswith(('fgclip_model', 'video_model')):
            vision_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if audio_params:
        param_groups.append({'params': audio_params, 'lr': lr_audio})
    if vision_params:
        param_groups.append({'params': vision_params, 'lr': lr_vision})
    if head_params:
        param_groups.append({'params': head_params, 'lr': lr_head})
    logger.info('optimizer groups | head=%d audio=%d vision=%d', len(head_params), len(audio_params), len(vision_params))
    if getattr(model, '_optimizer_type', 'AdamW') == 'SGD':
        momentum = float(getattr(model, '_optimizer_momentum', 0.9))
        return torch.optim.SGD(param_groups, weight_decay=weight_decay, momentum=momentum)
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def get_video_sampling_frame_count(args) -> int:
    frame_indices = _parse_frame_indices(getattr(args, 'frame_indices', ''))
    if frame_indices:
        return max(1, len(frame_indices))
    return max(1, int(getattr(args, 'num_sampled_frames', 1)))


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def probe_audio_duration_sec(audio_path: str) -> float:
    try:
        meta = torchaudio.info(audio_path)
        if meta.sample_rate > 0 and meta.num_frames > 0:
            return float(meta.num_frames) / float(meta.sample_rate)
    except Exception:
        pass
    try:
        waveform, sr = torchaudio.load(audio_path)
        if sr > 0 and waveform.numel() > 0:
            return float(waveform.shape[-1]) / float(sr)
    except Exception:
        pass
    return -1.0


def classify_audio_duration_issue(audio_path: str, min_duration_sec: float) -> Optional[str]:
    dur = probe_audio_duration_sec(audio_path)
    if dur <= 0:
        return 'audio_probe_failed'
    if dur < min_duration_sec:
        return 'audio_too_short'
    return None


def preprocess_visual_image(img: Image.Image, image_processor, args):
    if args.video_encoder_type == 'fgclip':
        return image_processor.preprocess(img, return_tensors='pt')['pixel_values'][0]
    return image_processor(img)


def _normalize_flow_mask(mask_2d: torch.Tensor, gamma: float) -> torch.Tensor:
    mask_2d = mask_2d.float()
    flat = mask_2d.flatten()
    lo = torch.quantile(flat, 0.10)
    hi = torch.quantile(flat, 0.90)
    if (hi - lo).abs() < 1e-6:
        lo = torch.min(flat)
        hi = torch.max(flat)
    out = ((mask_2d - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    if gamma != 1.0:
        out = out.pow(max(1e-3, float(gamma)))
    return out


def _compute_area_gate(mask_2d: torch.Tensor, area_thresh: float, area_ratio_low: float, area_ratio_high: float) -> Tuple[float, float]:
    area_ratio = (mask_2d > float(area_thresh)).float().mean().item()
    low = float(area_ratio_low)
    high = float(area_ratio_high)
    if high <= low:
        gate = 1.0 if area_ratio <= high else 0.0
        return gate, area_ratio
    if area_ratio <= low:
        gate = 1.0
    elif area_ratio >= high:
        gate = 0.0
    else:
        gate = 1.0 - (area_ratio - low) / (high - low)
    return gate, area_ratio


def _apply_spatial_mask_to_pil(img: Image.Image, mask_2d: torch.Tensor, alpha: float) -> Image.Image:
    np_img = np.asarray(img).astype(np.float32) / 255.0
    h, w = np_img.shape[:2]
    mask = mask_2d.unsqueeze(0).unsqueeze(0)
    mask = F.interpolate(mask, size=(h, w), mode='bilinear', align_corners=False)
    mask = mask.squeeze(0).squeeze(0).clamp(0.0, 1.0).cpu().numpy()
    factor = float(alpha) + (1.0 - float(alpha)) * mask
    np_img = np.clip(np_img * factor[..., None], 0.0, 1.0)
    return Image.fromarray((np_img * 255.0).astype(np.uint8))


def _load_flow_meta_indices(video_path: str, flow_meta_root: str) -> Optional[List[int]]:
    cls_name = os.path.basename(os.path.dirname(video_path))
    base = os.path.splitext(os.path.basename(video_path))[0] + '.json'
    meta_path = os.path.join(flow_meta_root, cls_name, base)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        idxs = meta.get('sampled_frame_indices')
        if idxs is None:
            return None
        parsed = [max(0, int(i)) for i in idxs]
        return parsed if parsed else None
    except Exception:
        return None


def _load_flow_meta_payload(video_path: str, flow_meta_root: str) -> Optional[Dict[str, List[int]]]:
    cls_name = os.path.basename(os.path.dirname(video_path))
    base = os.path.splitext(os.path.basename(video_path))[0] + '.json'
    meta_path = os.path.join(flow_meta_root, cls_name, base)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
    except Exception:
        return None

    def _parse_indices(key: str) -> Optional[List[int]]:
        idxs = meta.get(key)
        if idxs is None:
            return None
        parsed = [max(0, int(i)) for i in idxs]
        return parsed if parsed else None

    sampled_flow_indices = _parse_indices('sampled_flow_indices')
    sampled_frame_indices = _parse_indices('sampled_frame_indices')
    if sampled_flow_indices is None and sampled_frame_indices is None:
        return None
    return {
        'sampled_flow_indices': sampled_flow_indices or [],
        'sampled_frame_indices': sampled_frame_indices or [],
    }


def _load_flow_guide_aligned(
    video_path: str,
    sampled_indices: Sequence[int],
    args,
    failure_recorder: FailureRecorder,
) -> Optional[torch.Tensor]:
    cls_name = os.path.basename(os.path.dirname(video_path))
    base = os.path.splitext(os.path.basename(video_path))[0] + '.npy'
    guide_path = os.path.join(args.flow_guide_root, cls_name, base)
    if not os.path.isfile(guide_path):
        failure_recorder.record(guide_path, 'flow_guide_not_found')
        return None
    try:
        guide = np.load(guide_path)
    except Exception:
        failure_recorder.record(guide_path, 'flow_guide_load_failed')
        return None

    if guide.ndim != 4 or guide.shape[1] != 2:
        failure_recorder.record(guide_path, f'flow_guide_shape_invalid:{tuple(guide.shape)}')
        return None
    n_flow = int(guide.shape[0])
    if n_flow <= 0:
        failure_recorder.record(guide_path, 'flow_guide_empty')
        return None

    # If guide file is already sampled to training frame count (e.g. flow_npy_sampled),
    # align by position directly to avoid clamping full-frame indices to a single guide.
    if n_flow <= len(sampled_indices):
        return torch.from_numpy(guide.astype(np.float32, copy=False))

    if getattr(args, 'strict_guide_alignment', False) and args.flow_meta_root:
        strict_indices = None
        meta_payload = _load_flow_meta_payload(video_path, args.flow_meta_root)
        if meta_payload:
            strict_indices = meta_payload.get('sampled_flow_indices') or meta_payload.get('sampled_frame_indices')
        if not strict_indices:
            strict_indices = _load_flow_meta_indices(video_path, args.flow_meta_root)
        if strict_indices:
            clamped_strict = [min(max(int(i), 0), n_flow - 1) for i in strict_indices]
            if len(strict_indices) >= len(sampled_indices):
                picked = clamped_strict[:len(sampled_indices)]
                aligned = guide[np.array(picked, dtype=np.int64)]
            else:
                pad_idx = clamped_strict[-1]
                fixed = clamped_strict + [pad_idx] * (len(sampled_indices) - len(clamped_strict))
                aligned = guide[np.array(fixed, dtype=np.int64)]
            return torch.from_numpy(aligned.astype(np.float32, copy=False))

    aligned_idx = [min(max(int(i), 0), n_flow - 1) for i in sampled_indices]
    aligned = guide[np.array(aligned_idx, dtype=np.int64)]
    return torch.from_numpy(aligned.astype(np.float32, copy=False))


def _build_flow_masks(guides: torch.Tensor, args) -> torch.Tensor:
    mags = torch.linalg.vector_norm(guides.float(), dim=1)
    if str(args.flow_mask_mode).lower() == 'video':
        base = _normalize_flow_mask(mags.mean(dim=0), args.flow_mask_gamma)
        return base.unsqueeze(0).repeat(mags.shape[0], 1, 1)
    return torch.stack(
        [_normalize_flow_mask(mags[t], args.flow_mask_gamma) for t in range(mags.shape[0])],
        dim=0,
    )


def _mask_frames_with_flow_guides(
    frames: Sequence[Image.Image],
    guides: torch.Tensor,
    args,
) -> List[Image.Image]:
    masks = _build_flow_masks(guides, args)
    out: List[Image.Image] = []
    flow_mask_stats = _get_flow_mask_stats(args)
    for t, img in enumerate(frames):
        effective_alpha = float(args.flow_mask_alpha)
        gate = 1.0
        area_ratio = float('nan')
        if args.flow_mask_auto_gate:
            gate, area_ratio = _compute_area_gate(
                masks[t],
                area_thresh=args.flow_mask_area_thresh,
                area_ratio_low=args.flow_mask_area_ratio_low,
                area_ratio_high=args.flow_mask_area_ratio_high,
            )
            effective_alpha = 1.0 - gate * (1.0 - float(args.flow_mask_alpha))
            flow_mask_stats.update(area_ratio=area_ratio, gate=gate, effective_alpha=effective_alpha)
        out.append(_apply_spatial_mask_to_pil(img, masks[t], effective_alpha))
    return out


def _load_video_frames_with_cv2(
    video_path: str,
    num_frames: int,
    image_processor,
    args,
    failure_recorder: FailureRecorder,
) -> Optional[torch.Tensor]:
    cap = None
    try:
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            failure_recorder.record(video_path, 'video_open_failed')
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            failure_recorder.record(video_path, 'video_no_frames')
            return None

        if num_frames <= 1:
            target_indices = [0]
        else:
            target_indices = np.linspace(0, max(0, total_frames - 1), num=num_frames, dtype=int).tolist()

        raw_frames: List[Image.Image] = []
        last_valid = None
        sampled_indices: List[int] = []
        for idx in target_indices:
            frame_idx = min(idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                if last_valid is None:
                    failure_recorder.record(video_path, 'video_read_failed')
                    return None
                frame_rgb = last_valid
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last_valid = frame_rgb
            sampled_indices.append(int(frame_idx))
            raw_frames.append(Image.fromarray(frame_rgb).convert('RGB'))

        if not raw_frames:
            failure_recorder.record(video_path, 'video_no_frames')
            return None

        frames_for_encode = raw_frames
        if args.use_flow_spatial_mask:
            guides = _load_flow_guide_aligned(video_path, sampled_indices, args, failure_recorder)
            if guides is None:
                return None
            if guides.shape[0] < len(raw_frames):
                pad = guides[-1:].repeat(len(raw_frames) - guides.shape[0], 1, 1, 1)
                guides = torch.cat([guides, pad], dim=0)
            guides = guides[:len(raw_frames)]
            try:
                frames_for_encode = _mask_frames_with_flow_guides(raw_frames, guides, args)
            except Exception:
                failure_recorder.record(video_path, 'flow_mask_apply_failed')
                return None

        cur_frames = [preprocess_visual_image(img, image_processor, args) for img in frames_for_encode]
        return torch.stack(cur_frames, dim=0)
    except Exception:
        failure_recorder.record(video_path, 'video_read_failed')
        return None
    finally:
        if cap is not None:
            cap.release()


def load_image_batch(batch_image_paths: Sequence[Sequence[str]], image_processor, device: torch.device, args, failure_recorder: FailureRecorder) -> Optional[torch.Tensor]:
    sample_tensors = []
    video_num_frames = get_video_sampling_frame_count(args)
    for frame_paths in batch_image_paths:
        if len(frame_paths) == 1 and _is_video_path(frame_paths[0]):
            video_path = frame_paths[0]
            video_tensor = _load_video_frames_with_cv2(
                video_path=video_path,
                num_frames=video_num_frames,
                image_processor=image_processor,
                args=args,
                failure_recorder=failure_recorder,
            )
            if video_tensor is None:
                return None
            sample_tensors.append(video_tensor)
            continue

        cur_frames = []
        for p in frame_paths:
            try:
                img = Image.open(p).convert('RGB')
                tensor = preprocess_visual_image(img, image_processor, args)
                cur_frames.append(tensor)
            except Exception:
                failure_recorder.record(p, 'image_read_failed')
                return None
        if not cur_frames:
            return None
        sample_tensors.append(torch.stack(cur_frames, dim=0))
    return torch.stack(sample_tensors, dim=0).to(device)


def load_audio_batch(batch_audio_paths, batch_labels, ib_data, device, args, failure_recorder: FailureRecorder):
    valid_audio_paths, valid_labels, skipped = [], [], []
    valid_indices = []
    for idx, (p, y) in enumerate(zip(batch_audio_paths, batch_labels.tolist())):
        issue = classify_audio_duration_issue(p, args.min_duration_sec)
        if issue is not None:
            failure_recorder.record(p, issue)
            skipped.append(p)
            continue
        valid_indices.append(idx)
        valid_audio_paths.append(p)
        valid_labels.append(y)

    if not valid_audio_paths:
        return None, None, [], [], skipped

    labels = torch.tensor(valid_labels, dtype=batch_labels.dtype)
    try:
        audio_tensor = ib_data.load_and_transform_audio_data(
            valid_audio_paths,
            device=device,
            num_mel_bins=args.num_mel_bins,
            target_length=args.target_length,
            sample_rate=args.sample_rate,
            clip_duration=args.clip_duration,
            clips_per_video=args.clips_per_video,
            mean=args.norm_mean,
            std=args.norm_std,
        )
    except Exception:
        for p in valid_audio_paths:
            failure_recorder.record(p, 'audio_batch_decode_failed')
        return None, None, [], [], valid_audio_paths

    return audio_tensor, labels, valid_audio_paths, valid_indices, skipped


def _filter_by_indices(values: Sequence, indices: Sequence[int]) -> List:
    return [values[i] for i in indices]


def summarize_metrics(name: str, logits: np.ndarray, labels: np.ndarray, pair_ids: Sequence[str]):
    seg_preds = np.argmax(logits, axis=1)
    seg_acc = simple_accuracy(seg_preds, labels)

    pair_logits = defaultdict(list)
    pair_label = {}
    for i, pid in enumerate(pair_ids):
        pair_logits[pid].append(logits[i])
        pair_label[pid] = int(labels[i])

    pair_preds = [int(np.argmax(np.mean(v, axis=0))) for v in pair_logits.values()]
    pair_labels = list(pair_label.values())
    pair_acc = simple_accuracy(np.array(pair_preds), np.array(pair_labels)) if pair_preds else seg_acc

    logger.info('%s Accuracy (segment): %.5f', name, seg_acc)
    logger.info('%s Accuracy (pair):    %.5f  ← %d pairs', name, pair_acc, len(pair_logits))
    return {'seg_acc': seg_acc, 'pair_acc': pair_acc}


def summarize_alpha_sweep(logits_v: np.ndarray, logits_a: np.ndarray, labels: np.ndarray, pair_ids: Sequence[str], alpha_list: Sequence[float]):
    best_alpha, best_metric = None, -1.0
    for alpha in alpha_list:
        logits = logits_v + alpha * logits_a
        metrics = summarize_metrics(f'Valid v+{alpha:.3f}a', logits, labels, pair_ids)
        if metrics['pair_acc'] > best_metric:
            best_metric = metrics['pair_acc']
            best_alpha = alpha
    if best_alpha is None:
        logger.info('Best sweep alpha on current validation: none | best_pair_acc=%.5f', best_metric)
        return 0.0, best_metric
    logger.info('Best sweep alpha on current validation: %.5f | best_pair_acc=%.5f', best_alpha, best_metric)
    return best_alpha, best_metric


def compute_checkpoint_score(fused_pair_acc: float, audio_pair_acc: float, args) -> Tuple[float, str]:
    metric = getattr(args, 'best_ckpt_metric', 'selection_score')
    fused_pair_acc = float(fused_pair_acc)
    audio_pair_acc = float(audio_pair_acc)
    if metric == 'fused_pair_acc':
        return fused_pair_acc, metric
    if metric == 'fused_then_audio':
        # Pair accuracy is quantized by validation pair count, so this epsilon only
        # acts as a tie-breaker and will not override a real fused-accuracy gap.
        return fused_pair_acc + 1e-6 * audio_pair_acc, metric
    score = fused_pair_acc + float(getattr(args, 'best_ckpt_audio_weight', 0.0)) * audio_pair_acc
    return score, metric


def evaluate(args, model, loader, image_processor, ib_data, global_step, failure_recorder: FailureRecorder):
    model.eval()
    ce_fct = nn.CrossEntropyLoss()
    loss_meter = AverageMeter()

    all_labels = []
    all_pair_ids = []
    all_logits_va, all_logits_v, all_logits_a = [], [], []

    log_validation_header(args.eval_batch_size, len(loader))
    with torch.no_grad():
        for batch_image_paths, batch_audio_paths, batch_labels, batch_pair_ids in tqdm(loader, desc='Validating', dynamic_ncols=True):
            audio_tensor, valid_labels, _, valid_indices, _ = load_audio_batch(
                list(batch_audio_paths), batch_labels, ib_data, args.device, args, failure_recorder
            )
            if audio_tensor is None:
                continue
            assert valid_labels is not None
            valid_image_paths = _filter_by_indices(list(batch_image_paths), valid_indices)
            valid_pair_ids = _filter_by_indices(list(batch_pair_ids), valid_indices)
            image_tensor = load_image_batch(valid_image_paths, image_processor, args.device, args, failure_recorder)
            if image_tensor is None:
                continue
            assert image_tensor is not None

            outputs = model(image_tensor, audio_tensor)
            y = valid_labels.to(args.device)
            learned_alpha = float(torch.exp(model.audio_logit_scale.detach()).cpu().item())
            fusion_fn = getattr(model, 'compute_fusion_logits_by_strategy', None)
            if callable(fusion_fn):
                logits_va_eval = fusion_fn(
                    outputs,
                    learned_alpha=learned_alpha,
                    fusion_strategy=args.fusion_strategy,
                    uncertainty_metric=args.uncertainty_metric,
                    uncertainty_temperature=args.uncertainty_temperature,
                )
            elif args.fusion_strategy == 'concat_fc':
                logits_va_eval = outputs['logits_va_concat']
            else:
                logits_va_eval = compute_fused_logits_by_strategy(
                    outputs['logits_v'],
                    outputs['logits_a'],
                    learned_alpha=learned_alpha,
                    fusion_strategy=args.fusion_strategy,
                    uncertainty_metric=args.uncertainty_metric,
                    uncertainty_temperature=args.uncertainty_temperature,
                )

            loss = (ce_fct(logits_va_eval, y) + ce_fct(outputs['logits_v'], y) + ce_fct(outputs['logits_a'], y)) / 3.0
            loss_meter.update(loss.item(), n=y.size(0))

            all_labels.append(valid_labels.cpu().numpy())
            all_pair_ids.extend(valid_pair_ids)
            all_logits_va.append(logits_va_eval.detach().cpu().numpy())
            all_logits_v.append(outputs['logits_v'].detach().cpu().numpy())
            all_logits_a.append(outputs['logits_a'].detach().cpu().numpy())

    if not all_labels:
        logger.warning('验证集没有得到有效 batch。')
        return {'fused_pair_acc': 0.0, 'vision_pair_acc': 0.0, 'audio_pair_acc': 0.0, 'selection_score': 0.0}

    labels = np.concatenate(all_labels, axis=0)
    logits_va = np.concatenate(all_logits_va, axis=0)
    logits_v = np.concatenate(all_logits_v, axis=0)
    logits_a = np.concatenate(all_logits_a, axis=0)

    logger.info('\nValidation Results')
    logger.info('Global Steps: %d', global_step)
    logger.info('Valid Loss: %.5f', loss_meter.avg)
    metrics_va = summarize_metrics('Valid v+a', logits_va, labels, all_pair_ids)
    metrics_v = summarize_metrics('Valid v', logits_v, labels, all_pair_ids)
    metrics_a = summarize_metrics('Valid a', logits_a, labels, all_pair_ids)
    learned_alpha = float(torch.exp(model.audio_logit_scale.detach()).cpu().item())
    logger.info('Current learned audio alpha: %.5f', learned_alpha)
    logger.info('Fusion strategy during eval: %s', args.fusion_strategy)

    if args.eval_alpha_sweep and args.fusion_strategy == 'fixed_alpha':
        alpha_candidates = [float(x) for x in args.eval_alpha_candidates.split(',') if x.strip()]
        summarize_alpha_sweep(logits_v, logits_a, labels, all_pair_ids, alpha_candidates)

    selection_score = metrics_va['pair_acc'] + args.best_ckpt_audio_weight * metrics_a['pair_acc']
    checkpoint_score, checkpoint_metric = compute_checkpoint_score(
        fused_pair_acc=metrics_va['pair_acc'],
        audio_pair_acc=metrics_a['pair_acc'],
        args=args,
    )
    logger.info(
        'Validation Summary | v+a(pair)=%.5f | v(pair)=%.5f | a(pair)=%.5f | selection_score=%.5f | checkpoint_score=%.5f | best_ckpt_metric=%s',
        metrics_va['pair_acc'], metrics_v['pair_acc'], metrics_a['pair_acc'], selection_score, checkpoint_score, checkpoint_metric,
    )
    if args.use_flow_spatial_mask and args.flow_mask_auto_gate:
        logger.info('Flow mask gate summary so far: %s', summarize_flow_mask_stats(args))
    logger.info('Failed file summary so far: %s | record_file=%s', failure_recorder.summary(), failure_recorder.output_path)
    return {
        'fused_pair_acc': metrics_va['pair_acc'],
        'vision_pair_acc': metrics_v['pair_acc'],
        'audio_pair_acc': metrics_a['pair_acc'],
        'selection_score': selection_score,
        'checkpoint_score': checkpoint_score,
    }


def save_checkpoint(args, model, optimizer, scheduler, best_acc, best_step, best_audio_acc: float = 0.0, best_fused_acc: float = 0.0):
    if getattr(args, 'no_save_checkpoint', False):
        logger.info('Skip checkpoint save because --no_save_checkpoint is enabled.')
        return
    path = os.path.join(args.output_dir, f'{args.name}_checkpoint.pth')
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'best_acc': best_acc,
        'best_step': best_step,
        'best_audio_acc': best_audio_acc,
        'best_fused_acc': best_fused_acc,
        'args': vars(args),
    }, path)
    logger.info('Saved checkpoint to: %s', path)


def load_vit_backbone_weights(video_model, weight_path: str):
    if weight_path.endswith('.pth'):
        checkpoint = torch.load(weight_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            checkpoint = checkpoint['model']
        state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        missing, unexpected = video_model.load_state_dict(state_dict, strict=False)
        logger.info('[ViT checkpoint load] path=%s | missing=%d unexpected=%d', weight_path, len(missing), len(unexpected))
        if missing:
            logger.info('[ViT checkpoint load] sample missing keys: %s', missing[:10])
        if unexpected:
            logger.info('[ViT checkpoint load] sample unexpected keys: %s', unexpected[:10])
    else:
        video_model.load_from(np.load(weight_path))
        logger.info('[ViT pretrained load] npz=%s', weight_path)


def maybe_load_audio_init_checkpoint(model, init_checkpoint: str):
    if not init_checkpoint:
        return
    if not os.path.isfile(init_checkpoint):
        raise FileNotFoundError(f'音频初始化 checkpoint 不存在: {init_checkpoint}')

    state = torch.load(init_checkpoint, map_location='cpu', weights_only=False)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state

    loaded_keys = []
    remapped_state = {}
    for key, value in state_dict.items():
        if key.startswith('backbone.'):
            new_key = key.replace('backbone.', 'imagebind_model.', 1)
            remapped_state[new_key] = value
            loaded_keys.append(new_key)

    missing, unexpected = model.load_state_dict(remapped_state, strict=False)
    logger.info('Loaded audio init checkpoint: %s | remapped_keys=%d missing=%d unexpected=%d',
                init_checkpoint, len(loaded_keys), len(missing), len(unexpected))
    if missing:
        logger.info('Audio init checkpoint sample missing keys: %s', missing[:10])
    if unexpected:
        logger.info('Audio init checkpoint sample unexpected keys: %s', unexpected[:10])


def log_train_progress(
    global_step: int,
    total_steps: int,
    losses: AverageMeter,
    model,
    ogm_info,
    skipped_audio_batches: int,
    skipped_image_batches: int,
    skipped_audio_samples: int,
    loader_iter_count: int,
):
    alpha = float(torch.exp(model.audio_logit_scale.detach()).cpu().item())
    if ogm_info is not None:
        ogm_mode = str(ogm_info.get('mode', 'ogm_lite'))
        logger.info(
            'Step %d/%d | loss=%.5f avg=%.5f alpha=%.5f | %s dominant=%s ratio=%.4f score_v=%.4f score_a=%.4f | loader_iter=%d skipped_audio_batches=%d skipped_image_batches=%d skipped_audio_samples=%d',
            global_step, total_steps, losses.val, losses.avg, alpha,
            ogm_mode,
            ogm_info['dominant'], ogm_info['ratio'], ogm_info['score_v'], ogm_info['score_a'],
            loader_iter_count, skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
        )
    else:
        logger.info(
            'Step %d/%d | loss=%.5f avg=%.5f alpha=%.5f | loader_iter=%d skipped_audio_batches=%d skipped_image_batches=%d skipped_audio_samples=%d',
            global_step, total_steps, losses.val, losses.avg, alpha,
            loader_iter_count, skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
        )


def log_loader_waiting_status(
    loader_iter_count: int,
    global_step: int,
    eval_every: int,
    skipped_audio_batches: int,
    skipped_image_batches: int,
    skipped_audio_samples: int,
    failure_recorder: FailureRecorder,
    args=None,
):
    next_eval_step = ((global_step // eval_every) + 1) * eval_every
    logger.info(
        'Loader iter=%d | effective_global_step=%d | next_eval_at_step=%d | skipped_audio_batches=%d skipped_image_batches=%d skipped_audio_samples=%d | failed_summary=%s',
        loader_iter_count, global_step, next_eval_step,
        skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
        failure_recorder.summary(),
    )
    if args is not None and getattr(args, 'use_flow_spatial_mask', False) and getattr(args, 'flow_mask_auto_gate', False):
        logger.info('Loader-side flow mask gate summary: %s', summarize_flow_mask_stats(args))


def main():
    parser = argparse.ArgumentParser(description='FG-CLIP + ImageBind Fusion Training')
    parser.add_argument('--image_root', type=str, required=True)
    parser.add_argument('--audio_root', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--imagebind_root', type=str, required=True)
    parser.add_argument('--fgclip_root', type=str, required=True)
    parser.add_argument('--fgclip_model_path', type=str, default='qihoo360/fg-clip-base')
    parser.add_argument('--fgclip_model_base', type=str, default='qihoo360/fg-clip-base')
    parser.add_argument('--video_encoder_type', choices=['vit', 'fgclip'], default='vit')
    parser.add_argument('--vit_model_type', choices=['ViT-B_16', 'ViT-B_32'], default='ViT-B_16')
    parser.add_argument('--vit_pretrained_dir', type=str, default='/public/home/cit_bohandeng/deeplearning/vit_code/ViT-B_16.npz')
    parser.add_argument('--vit_checkpoint_path', type=str, default='',
                        help='可选：加载单视频训练好的 ViT checkpoint (.pth)，优先级高于 vit_pretrained_dir')
    parser.add_argument('--audio_checkpoint_path', type=str, default='',
                        help='可选：加载单音频训练好的 ImageBind checkpoint，用作融合训练初始化')
    parser.add_argument('--vit_img_size', type=int, default=448)
    parser.add_argument('--name', type=str, default='FGCLIP_ImageBind_Fusion')
    parser.add_argument('--seg_sep', type=str, default='_seg')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--split_manifest', type=str, default='',
                        help='可选：统一 split manifest csv；若提供，则优先按 manifest 构建 train/val')
    parser.add_argument('--pair_mode', choices=['first_image_all_audio', 'all_pairs'], default='first_image_all_audio')
    parser.add_argument('--match_mode', choices=['aligned_by_key', 'class_only'], default='class_only')
    parser.add_argument('--frame_indices', type=str, default='0,1,2',
                        help='若输入为抽帧图片目录，则按排序后帧序列取；若输入为原始视频目录，则当前脚本会做轻量视频解码并均匀采样')
    parser.add_argument('--num_sampled_frames', type=int, default=3,
                        help='当 --frame_indices 为空时，均匀采样多少帧')
    parser.add_argument('--max_train_videos_per_audio', type=int, default=4,
                        help='class_only 模式下每条 audio 在训练集中最多配多少条不同原始视频；0 表示不限制')

    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--num_steps', type=int, default=1200)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--eval_every', type=int, default=100)
    parser.add_argument('--train_log_every', type=int, default=20)
    parser.add_argument('--loader_debug_every', type=int, default=25)
    parser.add_argument('--early_stop_patience', type=int, default=6)
    parser.add_argument('--early_stop_min_steps', type=int, default=300)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--label_smoothing', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--fusion_dim', type=int, default=512)

    parser.add_argument('--audio_mode', choices=['freeze', 'partial', 'full'], default='partial')
    parser.add_argument('--vision_mode', choices=['freeze', 'partial', 'full'], default='freeze')
    parser.add_argument('--audio_unfreeze_last_n_blocks', type=int, default=2)
    parser.add_argument('--vision_unfreeze_last_n_layers', type=int, default=2)
    parser.add_argument('--lr_head', type=float, default=2e-4)
    parser.add_argument('--lr_audio', type=float, default=5e-6)
    parser.add_argument('--lr_vision', type=float, default=5e-6)
    parser.add_argument('--optimizer_type', choices=['AdamW', 'SGD'], default='AdamW')
    parser.add_argument('--optimizer_momentum', type=float, default=0.9)
    parser.add_argument('--loss_weight_fused', type=float, default=1.0)
    parser.add_argument('--loss_weight_vision', type=float, default=0.5)
    parser.add_argument('--loss_weight_audio', type=float, default=0.5)
    parser.add_argument('--audio_logit_alpha_init', type=float, default=0.3)
    parser.add_argument('--fusion_strategy', choices=['fixed_alpha', 'uncertainty_weighted', 'score_mean', 'concat_fc', 'confidence_select'], default='uncertainty_weighted')
    parser.add_argument('--fusion_backprop_mode', choices=['coupled', 'detached'], default='coupled',
                        help='coupled: fused loss反传到单模态分支；detached: fused loss只训练融合权重/规则，不反传到单模态分支')
    parser.add_argument('--uncertainty_metric', choices=['entropy', 'margin'], default='entropy')
    parser.add_argument('--uncertainty_temperature', type=float, default=1.0)
    parser.add_argument('--use_ogm_lite', action='store_true')
    parser.add_argument('--use_ogm_v2', action='store_true')
    parser.add_argument('--ogm_strength', type=float, default=1.0)
    parser.add_argument('--ogm_min_scale', type=float, default=0.3)
    parser.add_argument('--ogm_warmup_steps', type=int, default=100)
    parser.add_argument('--ogm_ratio_threshold', type=float, default=1.0)
    parser.add_argument('--ogm_ge_base_std', type=float, default=0.0,
                        help='OGM-GE v2: 额外加到梯度上的高斯噪声标准差基值，0 表示关闭')
    parser.add_argument('--audio_proto_loss_weight', type=float, default=0.0)
    parser.add_argument('--audio_proto_temperature', type=float, default=0.1)
    parser.add_argument('--audio_proto_momentum', type=float, default=0.9)
    parser.add_argument('--audio_proto_start_step', type=int, default=0)
    parser.add_argument('--audio_proto_end_step', type=int, default=1200)
    parser.add_argument('--best_ckpt_audio_weight', type=float, default=0.0)
    parser.add_argument('--best_ckpt_metric', choices=['selection_score', 'fused_pair_acc', 'fused_then_audio'], default='selection_score')
    parser.add_argument('--no_save_checkpoint', action='store_true',
                        help='评估刷新 best 指标时不写 checkpoint 文件，只保留日志指标。')
    parser.add_argument('--eval_alpha_sweep', action='store_true')
    parser.add_argument('--eval_alpha_candidates', type=str, default='0.0,0.05,0.1,0.2,0.3,0.5,1.0')

    parser.add_argument('--num_mel_bins', type=int, default=128)
    parser.add_argument('--target_length', type=int, default=204)
    parser.add_argument('--sample_rate', type=int, default=16000)
    parser.add_argument('--clip_duration', type=int, default=2)
    parser.add_argument('--clips_per_video', type=int, default=20)
    parser.add_argument('--norm_mean', type=float, default=-4.268)
    parser.add_argument('--norm_std', type=float, default=9.138)
    parser.add_argument('--min_duration_sec', type=float, default=1.0)
    parser.add_argument('--use_flow_spatial_mask', action='store_true')
    parser.add_argument('--flow_guide_root', type=str, default='',
                        help='预计算光流 guide 的根目录，布局应为 <root>/<class>/<video>.npy')
    parser.add_argument('--flow_meta_root', type=str, default='',
                        help='可选：flow meta 的根目录，用于 strict 对齐')
    parser.add_argument('--strict_guide_alignment', action='store_true',
                        help='启用后尝试读取 flow_meta 中的 sampled_frame_indices 对齐 RGB 帧与 guide')
    parser.add_argument('--flow_mask_alpha', type=float, default=0.85)
    parser.add_argument('--flow_mask_mode', choices=['frame', 'video'], default='video')
    parser.add_argument('--flow_mask_gamma', type=float, default=1.0)
    parser.add_argument('--flow_mask_auto_gate', action='store_true')
    parser.add_argument('--flow_mask_area_thresh', type=float, default=0.55)
    parser.add_argument('--flow_mask_area_ratio_low', type=float, default=0.20)
    parser.add_argument('--flow_mask_area_ratio_high', type=float, default=0.45)
    parser.add_argument('--require_cuda', action='store_true')
    args = parser.parse_args()

    if args.use_flow_spatial_mask:
        args.flow_guide_root = args.flow_guide_root.strip()
        args.flow_meta_root = args.flow_meta_root.strip()
        if not args.flow_guide_root:
            raise ValueError('use_flow_spatial_mask=True 时必须提供 --flow_guide_root')
        if not os.path.isdir(args.flow_guide_root):
            raise FileNotFoundError(f'flow_guide_root 不存在: {args.flow_guide_root}')
        if args.flow_meta_root and not os.path.isdir(args.flow_meta_root):
            raise FileNotFoundError(f'flow_meta_root 不存在: {args.flow_meta_root}')

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_cuda and args.device.type != 'cuda':
        raise RuntimeError('CUDA 不可用，已按 --require_cuda 要求终止训练。')

    setup_default_logging(log_path=os.path.join(args.output_dir, f'{args.name}_log.log'))
    logger.info('device: %s', args.device)

    failure_recorder = FailureRecorder(os.path.join(args.output_dir, f'{args.name}_failed_files.tsv'))

    ckpt_path = os.path.join(args.imagebind_root, '.checkpoints', 'imagebind_huge.pth')
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'未找到 ImageBind 预训练权重: {ckpt_path}')

    sys.path.insert(0, args.imagebind_root)
    from imagebind import data as ib_data
    from imagebind.models import imagebind_model
    from imagebind.models.imagebind_model import ModalityType

    sys.path.insert(0, args.fgclip_root)
    frame_indices = _parse_frame_indices(args.frame_indices)
    logger.info('video frame sampling | frame_indices=%s | num_sampled_frames=%d', frame_indices, args.num_sampled_frames)

    if args.split_manifest.strip():
        manifest_classes = sorted(set())
        with open(args.split_manifest.strip(), 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            manifest_classes = sorted({row['class_name'] for row in reader if row.get('class_name')})
        train_records, val_records = load_paired_records_from_manifest(
            manifest_path=args.split_manifest.strip(),
            classes=manifest_classes,
            match_mode=args.match_mode,
            pair_mode=args.pair_mode,
            frame_indices=frame_indices,
            num_sampled_frames=args.num_sampled_frames,
            max_train_videos_per_audio=args.max_train_videos_per_audio,
        )
        classes = list(manifest_classes)
        logger.info('using split manifest: %s', args.split_manifest)
    else:
        train_records, val_records, classes = build_paired_records(
            image_root=args.image_root,
            audio_root=args.audio_root,
            seg_sep=args.seg_sep,
            train_ratio=args.train_ratio,
            pair_mode=args.pair_mode,
            match_mode=args.match_mode,
            frame_indices=frame_indices,
            num_sampled_frames=args.num_sampled_frames,
            max_train_videos_per_audio=args.max_train_videos_per_audio,
        )
    logger.info('类别数: %d | train_pairs=%d | val_pairs=%d', len(classes), len(train_records), len(val_records))

    video_model = None
    image_processor = None
    if args.video_encoder_type == 'fgclip':
        from transformers import CLIPImageProcessor  # type: ignore[reportMissingImports]
        from fgclip.model.clip_strc.fgclip import FGCLIPModel  # type: ignore[reportMissingImports]
        video_model = FGCLIPModel.from_pretrained(args.fgclip_model_path)
        image_processor = CLIPImageProcessor.from_pretrained(args.fgclip_model_base)
        logger.info('Visual encoder: FG-CLIP | model=%s | processor=%s', args.fgclip_model_path, args.fgclip_model_base)
    else:
        sys.path.insert(0, '/public/home/cit_bohandeng/deeplearning/vit_code')
        from models.modeling_ib import VisionTransformer, CONFIGS  # type: ignore[reportMissingImports]
        vit_config = CONFIGS[args.vit_model_type]
        vit_config.device = args.device
        video_model = VisionTransformer(vit_config, img_size=args.vit_img_size, num_classes=len(classes), zero_head=True)
        vit_weight_path = args.vit_checkpoint_path.strip() or args.vit_pretrained_dir
        load_vit_backbone_weights(video_model, vit_weight_path)
        image_processor = SimpleVisionTransform(args.vit_img_size)
        logger.info('Visual encoder: ViT | model=%s | img_size=%d | init=%s', args.vit_model_type, args.vit_img_size, vit_weight_path)

    train_ds = PairedImageAudioDataset(train_records)
    val_ds = PairedImageAudioDataset(val_records)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=paired_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=paired_collate_fn)

    os.chdir(args.imagebind_root)
    imagebind_backbone = imagebind_model.imagebind_huge(pretrained=True)
    logger.info('Audio encoder: ImageBind | checkpoint=%s', ckpt_path)
    model = FusionClassifier(
        video_model=video_model,
        imagebind_model=imagebind_backbone,
        ModalityType=ModalityType,
        num_classes=len(classes),
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        video_encoder_type=args.video_encoder_type,
    ).to(args.device)
    maybe_load_audio_init_checkpoint(model, args.audio_checkpoint_path.strip())
    with torch.no_grad():
        init_alpha = max(args.audio_logit_alpha_init, 1e-6)
        model.audio_logit_scale.copy_(torch.log(torch.tensor(init_alpha, device=args.device)))

    configure_trainable_params(
        model,
        audio_mode=args.audio_mode,
        audio_unfreeze_last_n_blocks=args.audio_unfreeze_last_n_blocks,
        vision_mode=args.vision_mode,
        vision_unfreeze_last_n_layers=args.vision_unfreeze_last_n_layers,
    )
    model._optimizer_type = args.optimizer_type
    model._optimizer_momentum = args.optimizer_momentum
    optimizer = build_optimizer(model, args.lr_head, args.lr_audio, args.lr_vision, args.weight_decay)
    vision_mod_params, audio_mod_params = get_modality_param_groups(model)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.num_steps)
    ce_fct = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    global_step = 0
    best_acc = 0.0
    best_fused_acc = 0.0
    best_audio_acc = 0.0
    best_step = 0
    no_improve = 0
    start_time = time.time()

    log_training_header(args)
    logger.info('  Eval every = %d', args.eval_every)
    logger.info('  Fusion strategy = %s', args.fusion_strategy)
    logger.info('  Fusion backprop mode = %s', args.fusion_backprop_mode)
    logger.info('  Audio encoder = ImageBind | Visual encoder = %s', args.video_encoder_type)
    logger.info('  Optimizer = %s | momentum = %.3f | video_frames_per_clip = %d',
                args.optimizer_type, args.optimizer_momentum, get_video_sampling_frame_count(args))
    logger.info('  OGM lite = %s | OGM v2 = %s | OGM-GE base std = %.6f', args.use_ogm_lite, args.use_ogm_v2, args.ogm_ge_base_std)
    logger.info('  OGM ratio threshold = %.3f | audio_proto_loss_weight = %.3f | best_ckpt_audio_weight = %.3f',
                args.ogm_ratio_threshold, args.audio_proto_loss_weight, args.best_ckpt_audio_weight)
    logger.info('  Best checkpoint metric = %s', args.best_ckpt_metric)
    logger.info('  Flow spatial mask = %s | mode=%s | alpha=%.3f | gamma=%.3f | auto_gate=%s | strict_align=%s',
                args.use_flow_spatial_mask, args.flow_mask_mode, args.flow_mask_alpha, args.flow_mask_gamma,
                args.flow_mask_auto_gate, args.strict_guide_alignment)
    if args.use_flow_spatial_mask:
        logger.info('  Flow guide root = %s | flow meta root = %s',
                    args.flow_guide_root, args.flow_meta_root if args.flow_meta_root else 'N/A')

    while global_step < args.num_steps:
        model.train()
        losses = AverageMeter()
        fused_preds, fused_gts = [], []
        loader_iter_count = 0
        skipped_audio_batches = 0
        skipped_image_batches = 0
        skipped_audio_samples = 0

        epoch_iterator = tqdm(train_loader, desc='Training...', bar_format='{l_bar}{r_bar}', dynamic_ncols=True)
        for batch_image_paths, batch_audio_paths, batch_labels, _ in epoch_iterator:
            loader_iter_count += 1
            audio_tensor, valid_labels, _, valid_indices, _ = load_audio_batch(
                list(batch_audio_paths), batch_labels, ib_data, args.device, args, failure_recorder
            )
            if audio_tensor is None:
                skipped_audio_batches += 1
                skipped_audio_samples += int(len(batch_audio_paths))
                if loader_iter_count % args.loader_debug_every == 0:
                    log_loader_waiting_status(
                        loader_iter_count, global_step, args.eval_every,
                        skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                        failure_recorder,
                        args=args,
                    )
                continue
            assert valid_labels is not None
            skipped_audio_samples += max(0, len(batch_audio_paths) - len(valid_indices))
            valid_image_paths = _filter_by_indices(list(batch_image_paths), valid_indices)
            image_tensor = load_image_batch(valid_image_paths, image_processor, args.device, args, failure_recorder)
            if image_tensor is None:
                skipped_image_batches += 1
                if loader_iter_count % args.loader_debug_every == 0:
                    log_loader_waiting_status(
                        loader_iter_count, global_step, args.eval_every,
                        skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                        failure_recorder,
                        args=args,
                    )
                continue
            assert image_tensor is not None

            y = valid_labels.to(args.device)
            outputs = model(image_tensor, audio_tensor)
            learned_alpha = torch.exp(model.audio_logit_scale)
            fused_logits_train_v = outputs['logits_v']
            fused_logits_train_a = outputs['logits_a']
            if args.fusion_backprop_mode == 'detached':
                fused_logits_train_v = fused_logits_train_v.detach()
                fused_logits_train_a = fused_logits_train_a.detach()
            if args.fusion_strategy == 'concat_fc':
                fused_feat_v = outputs['feat_v']
                fused_feat_a = outputs['feat_a']
                if args.fusion_backprop_mode == 'detached':
                    fused_feat_v = fused_feat_v.detach()
                    fused_feat_a = fused_feat_a.detach()
                logits_va_train = model.classify_concat(fused_feat_v, fused_feat_a)
            else:
                logits_va_train = compute_fused_logits_by_strategy(
                    fused_logits_train_v,
                    fused_logits_train_a,
                    learned_alpha=learned_alpha,
                    fusion_strategy=args.fusion_strategy,
                    uncertainty_metric=args.uncertainty_metric,
                    uncertainty_temperature=args.uncertainty_temperature,
                )
            loss_va = ce_fct(logits_va_train, y)
            loss_v = ce_fct(outputs['logits_v'], y)
            loss_a = ce_fct(outputs['logits_a'], y)
            proto_weight = get_progressive_weight(
                global_step=global_step,
                start_step=args.audio_proto_start_step,
                end_step=args.audio_proto_end_step,
                max_weight=args.audio_proto_loss_weight,
            )
            loss_proto_a = outputs['logits_a'].new_tensor(0.0)
            if proto_weight > 0.0:
                update_prototypes_ema(model.audio_prototypes, outputs['feat_a'].detach(), y.detach(), args.audio_proto_momentum)
                proto_logits_a = prototype_logits(outputs['feat_a'], model.audio_prototypes.detach(), args.audio_proto_temperature)
                loss_proto_a = ce_fct(proto_logits_a, y)
            loss = (
                args.loss_weight_fused * loss_va
                + args.loss_weight_vision * loss_v
                + args.loss_weight_audio * loss_a
                + proto_weight * loss_proto_a
            )

            loss.backward()
            ogm_info = None
            if global_step >= args.ogm_warmup_steps:
                if args.use_ogm_v2:
                    scale_v, scale_a, ogm_info = compute_ogm_v2_scales(
                        outputs['logits_v'],
                        outputs['logits_a'],
                        y,
                        strength=args.ogm_strength,
                        min_scale=args.ogm_min_scale,
                        ratio_threshold=args.ogm_ratio_threshold,
                    )
                    scale_gradients(vision_mod_params, scale_v)
                    scale_gradients(audio_mod_params, scale_a)
                    if args.ogm_ge_base_std > 0.0:
                        add_gaussian_noise_to_gradients(vision_mod_params, scale_v, args.ogm_ge_base_std)
                        add_gaussian_noise_to_gradients(audio_mod_params, scale_a, args.ogm_ge_base_std)
                        assert ogm_info is not None
                        ogm_info['ge_base_std'] = args.ogm_ge_base_std
                elif args.use_ogm_lite:
                    scale_v, scale_a, ogm_info = compute_ogm_scales(
                        outputs['logits_v'],
                        outputs['logits_a'],
                        y,
                        strength=args.ogm_strength,
                        min_scale=args.ogm_min_scale,
                    )
                    scale_gradients(vision_mod_params, scale_v)
                    scale_gradients(audio_mod_params, scale_a)
                    assert ogm_info is not None
                    ogm_info['mode'] = 'ogm_lite'

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            losses.update(loss.item(), n=y.size(0))
            fused_preds.append(torch.argmax(logits_va_train, dim=-1).detach().cpu().numpy())
            fused_gts.append(y.detach().cpu().numpy())

            current_lr = max(group['lr'] for group in optimizer.param_groups)
            epoch_iterator.set_description(
                f'Step {global_step}/{args.num_steps} | Loss {losses.val:.4f} | LR {current_lr:.6f}'
            )

            if global_step % args.train_log_every == 0:
                log_train_progress(
                    global_step, args.num_steps, losses, model, ogm_info,
                    skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                    loader_iter_count,
                )

            if loader_iter_count % args.loader_debug_every == 0 and global_step % args.eval_every != 0:
                log_loader_waiting_status(
                    loader_iter_count, global_step, args.eval_every,
                    skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                    failure_recorder,
                    args=args,
                )

            if global_step % args.eval_every == 0:
                train_acc = simple_accuracy(np.concatenate(fused_preds), np.concatenate(fused_gts))
                logger.info('train accuracy so far: %f', train_acc)
                logger.info('train loss ===> fused_loss:%.5f vision_weighted:%.5f audio_weighted:%.5f audio_proto_weighted:%.5f',
                            losses.avg, args.loss_weight_vision * loss_v.item(), args.loss_weight_audio * loss_a.item(), proto_weight * loss_proto_a.item())
                eval_metrics = evaluate(args, model, val_loader, image_processor, ib_data, global_step, failure_recorder)
                acc = float(eval_metrics.get('checkpoint_score', eval_metrics['selection_score']))
                best_fused_acc = max(best_fused_acc, float(eval_metrics['fused_pair_acc']))
                best_audio_acc = max(best_audio_acc, float(eval_metrics['audio_pair_acc']))
                if acc > best_acc:
                    best_acc = acc
                    best_step = global_step
                    no_improve = 0
                    save_checkpoint(args, model, optimizer, scheduler, best_acc, best_step, best_audio_acc=best_audio_acc, best_fused_acc=best_fused_acc)
                else:
                    no_improve += 1
                logger.info('Best checkpoint score so far: %f', best_acc)
                logger.info('Best Fused Accuracy so far: %f | Best Audio Accuracy so far: %f', best_fused_acc, best_audio_acc)
                logger.info('best accuracy in step: %.0f', best_step)

                if global_step >= args.early_stop_min_steps and no_improve >= args.early_stop_patience:
                    logger.info('Early stopping: no improvement for %d evals', no_improve)
                    global_step = args.num_steps
                    break
                model.train()

            if global_step >= args.num_steps:
                break

    logger.info('Best checkpoint score:\t%f', best_acc)
    logger.info('Best Fused Accuracy:\t%f', best_fused_acc)
    logger.info('Best Audio Accuracy:\t%f', best_audio_acc)
    logger.info('Best accuracy step:\t%d', best_step)
    logger.info('Failed file summary: %s', failure_recorder.summary())
    logger.info('Failed file record saved to: %s', failure_recorder.output_path)
    logger.info('Total Training Time:\t%.2f hours', (time.time() - start_time) / 3600)
    logger.info('\n================================ END ====================================\n')


if __name__ == '__main__':
    main()

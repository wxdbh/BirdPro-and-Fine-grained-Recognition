#!/usr/bin/env python
# coding=utf-8

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from timm.utils.log import setup_default_logging
from torch.utils.data import DataLoader
from tqdm import tqdm


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_ROOT = os.path.join(PROJECT_ROOT, 'src')
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

import train_imagebind_fgclip_fusion_baseline as base  # noqa: E402
import train_imagebind_fgclip_fusion_vce as vce  # noqa: E402


logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = vce.build_parser()
    parser.description = 'Visualize t-SNE and attention figures for the VCE paper'
    parser.add_argument('--checkpoint_path', type=str, default='', help='Checkpoint to visualize. Defaults to <output_dir>/<name>_checkpoint.pth')
    parser.add_argument('--mode', choices=['tsne', 'attention', 'both'], default='both')
    parser.add_argument('--viz_split', choices=['train', 'val'], default='val')
    parser.add_argument('--tsne_style', choices=['modality_compactness', 'acf_compactness', 'paired'], default='acf_compactness')
    parser.add_argument('--tsne_sources', type=str, default='all', help='Comma list from vision,audio,concat or all')
    parser.add_argument('--tsne_perplexity', type=int, default=30)
    parser.add_argument('--tsne_random_state', type=int, default=42)
    parser.add_argument('--tsne_pca_dim', type=int, default=50)
    parser.add_argument('--max_samples_per_class', type=int, default=100)
    parser.add_argument('--max_total_samples', type=int, default=0)
    parser.add_argument('--attention_num_samples', type=int, default=8)
    parser.add_argument('--attention_seed', type=int, default=123)
    parser.add_argument('--attention_frame_strategy', choices=['first', 'mean'], default='first')
    parser.add_argument('--attention_frame_index', type=int, default=0)
    parser.add_argument('--attention_overlay_alpha', type=float, default=0.78)
    parser.add_argument('--attention_base_gain', type=float, default=0.72)
    parser.add_argument('--attention_gamma', type=float, default=0.75)
    parser.add_argument('--attention_cmap', type=str, default='inferno')
    parser.add_argument('--attention_save_individual', action='store_true')
    parser.add_argument('--attention_use_audio', action='store_true', help='Also dump audio VCE token heatmaps when audio VCE is enabled.')
    return parser.parse_args()


def read_manifest_classes(manifest_path: str) -> List[str]:
    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return sorted({row['class_name'] for row in reader if row.get('class_name')})


def load_records(args):
    frame_indices = base._parse_frame_indices(args.frame_indices)
    if args.split_manifest.strip():
        classes = read_manifest_classes(args.split_manifest.strip())
        train_records, val_records = base.load_paired_records_from_manifest(
            manifest_path=args.split_manifest.strip(),
            classes=classes,
            match_mode=args.match_mode,
            pair_mode=args.pair_mode,
            frame_indices=frame_indices,
            num_sampled_frames=args.num_sampled_frames,
            max_train_videos_per_audio=args.max_train_videos_per_audio,
        )
    else:
        train_records, val_records, classes = base.build_paired_records(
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
    records = train_records if args.viz_split == 'train' else val_records
    return records, classes


def build_video_model(args, num_classes: int, device: torch.device):
    if args.video_encoder_type == 'fgclip':
        from transformers import CLIPImageProcessor  # type: ignore[reportMissingImports]
        from fgclip.model.clip_strc.fgclip import FGCLIPModel  # type: ignore[reportMissingImports]

        video_model = FGCLIPModel.from_pretrained(args.fgclip_model_path)
        image_processor = CLIPImageProcessor.from_pretrained(args.fgclip_model_base)
        logger.info('Visual encoder: FG-CLIP | model=%s', args.fgclip_model_path)
        return video_model, image_processor

    sys.path.insert(0, '/public/home/cit_bohandeng/deeplearning/vit_code')
    from models.modeling_ib import CONFIGS, VisionTransformer  # type: ignore[reportMissingImports]

    vit_config = CONFIGS[args.vit_model_type]
    vit_config.device = device
    video_model = VisionTransformer(vit_config, img_size=args.vit_img_size, num_classes=num_classes, zero_head=True)
    vit_weight_path = args.vit_checkpoint_path.strip() or args.vit_pretrained_dir
    base.load_vit_backbone_weights(video_model, vit_weight_path)
    image_processor = base.SimpleVisionTransform(args.vit_img_size)
    logger.info('Visual encoder: ViT | model=%s | init=%s', args.vit_model_type, vit_weight_path)
    return video_model, image_processor


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str):
    if not checkpoint_path:
        logger.info('No checkpoint_path provided, using current weights.')
        return
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'checkpoint not found: {checkpoint_path}')
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info('Loaded checkpoint: %s | missing=%d unexpected=%d', checkpoint_path, len(missing), len(unexpected))
    if missing:
        logger.info('Sample missing keys: %s', missing[:10])
    if unexpected:
        logger.info('Sample unexpected keys: %s', unexpected[:10])


def build_model_and_loader(args):
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_cuda and args.device.type != 'cuda':
        raise RuntimeError('CUDA is required by --require_cuda')

    if args.use_flow_spatial_mask:
        args.flow_guide_root = args.flow_guide_root.strip()
        args.flow_meta_root = args.flow_meta_root.strip()
        if not args.flow_guide_root:
            raise ValueError('use_flow_spatial_mask=True requires --flow_guide_root')

    ckpt_path = os.path.join(args.imagebind_root, '.checkpoints', 'imagebind_huge.pth')
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'ImageBind checkpoint not found: {ckpt_path}')

    records, classes = load_records(args)
    logger.info('classes=%d | records=%d | split=%s', len(classes), len(records), args.viz_split)

    video_model, image_processor = build_video_model(args, len(classes), args.device)

    train_ds = base.PairedImageAudioDataset(records)
    loader = DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=base.paired_collate_fn,
    )

    os.chdir(args.imagebind_root)
    sys.path.insert(0, args.imagebind_root)
    from imagebind import data as ib_data  # type: ignore[reportMissingImports]
    from imagebind.models import imagebind_model  # type: ignore[reportMissingImports]
    from imagebind.models.imagebind_model import ModalityType  # type: ignore[reportMissingImports]

    imagebind_backbone = imagebind_model.imagebind_huge(pretrained=True)
    model = vce.FusionClassifierVCE(
        video_model=video_model,
        imagebind_model=imagebind_backbone,
        ModalityType=ModalityType,
        num_classes=len(classes),
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        video_encoder_type=args.video_encoder_type,
        vce_num_queries=args.vce_num_queries,
        vce_num_heads=args.vce_num_heads,
        vce_dropout=args.vce_dropout,
        vce_cls_residual_weight=args.vce_cls_residual_weight,
        use_audio_vce=args.use_audio_vce,
        audio_vce_num_queries=args.audio_vce_num_queries,
        audio_vce_num_heads=args.audio_vce_num_heads,
        audio_vce_dropout=args.audio_vce_dropout,
        audio_vce_cls_residual_weight=args.audio_vce_cls_residual_weight,
        fusion_attention_heads=args.fusion_attention_heads,
        bilinear_rank=args.bilinear_rank,
    ).to(args.device)

    load_checkpoint(model, args.checkpoint_path.strip() or os.path.join(args.output_dir, f'{args.name}_checkpoint.pth'))
    model.eval()

    failure_recorder = base.FailureRecorder(os.path.join(args.output_dir, f'{args.name}_visualize_failed.tsv'))
    return model, loader, image_processor, ib_data, classes, records, failure_recorder


def reduce_for_tsne(features: np.ndarray, pca_dim: int, random_state: int, perplexity: int) -> np.ndarray:
    if features.shape[0] < 3:
        raise ValueError('Need at least 3 samples for t-SNE.')
    scaled = StandardScaler().fit_transform(features)
    n_components = min(max(2, pca_dim), scaled.shape[1], scaled.shape[0] - 1)
    if n_components < scaled.shape[1]:
        reduced = PCA(n_components=n_components, random_state=random_state).fit_transform(scaled)
    else:
        reduced = scaled
    safe_perplexity = min(max(2, perplexity), max(2, (reduced.shape[0] - 1) // 3))
    safe_perplexity = min(safe_perplexity, reduced.shape[0] - 1)
    if safe_perplexity < 2:
        safe_perplexity = 2
    tsne = TSNE(
        n_components=2,
        perplexity=safe_perplexity,
        learning_rate='auto',
        init='pca',
        random_state=random_state,
        max_iter=1200,
        verbose=0,
    )
    return tsne.fit_transform(reduced)


def collect_tsne_features(args, model, loader, image_processor, ib_data, classes, failure_recorder):
    source_names = ['vision', 'audio', 'concat'] if args.tsne_sources.strip().lower() == 'all' else [x.strip() for x in args.tsne_sources.split(',') if x.strip()]
    source_to_feats: Dict[str, List[np.ndarray]] = {name: [] for name in source_names}
    source_to_labels: Dict[str, List[np.ndarray]] = {name: [] for name in source_names}
    source_to_pair_ids: Dict[str, List[str]] = {name: [] for name in source_names}
    source_to_class_ids: Dict[str, List[int]] = {name: [] for name in source_names}
    per_class_count = defaultdict(int)
    total_count = 0

    with torch.no_grad():
        for batch_image_paths, batch_audio_paths, batch_labels, batch_pair_ids in tqdm(loader, desc='Collecting features', dynamic_ncols=True):
            audio_tensor, valid_labels, _, valid_indices, _ = base.load_audio_batch(
                list(batch_audio_paths), batch_labels, ib_data, args.device, args, failure_recorder
            )
            if audio_tensor is None:
                continue
            valid_image_paths = base._filter_by_indices(list(batch_image_paths), valid_indices)
            valid_pair_ids = base._filter_by_indices(list(batch_pair_ids), valid_indices)
            image_tensor = base.load_image_batch(valid_image_paths, image_processor, args.device, args, failure_recorder)
            if image_tensor is None:
                continue

            outputs = model(image_tensor, audio_tensor)
            feat_v = outputs['feat_v'].detach().cpu().numpy()
            feat_a = outputs['feat_a'].detach().cpu().numpy()
            feat_c = np.concatenate([feat_v, feat_a], axis=-1)
            y = valid_labels.cpu().numpy()

            for idx, cls_id in enumerate(y.tolist()):
                if args.max_samples_per_class > 0 and per_class_count[int(cls_id)] >= args.max_samples_per_class:
                    continue
                if args.max_total_samples > 0 and total_count >= args.max_total_samples:
                    break
                per_class_count[int(cls_id)] += 1
                total_count += 1
                for source_name in source_names:
                    if source_name == 'vision':
                        source_to_feats[source_name].append(feat_v[idx])
                    elif source_name == 'audio':
                        source_to_feats[source_name].append(feat_a[idx])
                    elif source_name == 'concat':
                        source_to_feats[source_name].append(feat_c[idx])
                    else:
                        raise ValueError(f'Unknown tsne source: {source_name}')
                    source_to_labels[source_name].append(np.array(cls_id, dtype=np.int64))
                    source_to_pair_ids[source_name].append(valid_pair_ids[idx])
                    source_to_class_ids[source_name].append(int(cls_id))
            if args.max_total_samples > 0 and total_count >= args.max_total_samples:
                break

    return source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, source_names


def _batched(items: Sequence, batch_size: int):
    batch_size = max(1, int(batch_size))
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def load_unpaired_manifest_records(args, classes: Sequence[str]):
    if not args.split_manifest.strip():
        raise ValueError('--tsne_style modality_compactness requires --split_manifest so video/audio samples can be read independently.')

    class_to_idx = {name: i for i, name in enumerate(classes)}
    image_records = []
    audio_records = []
    with open(args.split_manifest.strip(), 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('split') != args.viz_split:
                continue
            cls_name = row.get('class_name', '')
            if cls_name not in class_to_idx:
                continue
            modality = row.get('modality', '')
            path = row.get('path', '')
            group_id = row.get('group_id', '')
            if not path:
                continue
            label = class_to_idx[cls_name]
            sample_id = f'{cls_name}/{group_id}|{os.path.basename(path)}'
            if modality == 'image':
                image_records.append({'paths': (path,), 'label': label, 'sample_id': sample_id})
            elif modality == 'audio':
                audio_records.append({'path': path, 'label': label, 'sample_id': sample_id})
    logger.info('unpaired manifest records | image=%d audio=%d split=%s', len(image_records), len(audio_records), args.viz_split)
    return image_records, audio_records


def _encode_vision_raw_and_acf(model, image_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if image_tensor.ndim == 5:
        bsz, num_frames = image_tensor.shape[:2]
        flat = image_tensor.reshape(bsz * num_frames, *image_tensor.shape[2:])
        cls_token, patch_tokens = model._encode_single_vision_tokens(flat)
        concept_feat, _, _ = model.visual_concept_head(patch_tokens)
        raw_feat = model.cls_proj(cls_token)
        acf_feat = concept_feat + model.vce_cls_residual_weight * raw_feat
        return raw_feat.reshape(bsz, num_frames, -1).mean(dim=1), acf_feat.reshape(bsz, num_frames, -1).mean(dim=1)

    cls_token, patch_tokens = model._encode_single_vision_tokens(image_tensor)
    concept_feat, _, _ = model.visual_concept_head(patch_tokens)
    raw_feat = model.cls_proj(cls_token)
    acf_feat = concept_feat + model.vce_cls_residual_weight * raw_feat
    return raw_feat, acf_feat


def _encode_audio_raw_and_acf(model, audio_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if not getattr(model, 'use_audio_vce', False):
        outputs = model.imagebind_model({model.ModalityType.AUDIO: audio_tensor})
        raw_feat = model.audio_proj(outputs[model.ModalityType.AUDIO])
        return raw_feat, raw_feat

    if audio_tensor.ndim >= 5:
        bsz, num_clips = audio_tensor.shape[:2]
        flat = audio_tensor.reshape(bsz * num_clips, *audio_tensor.shape[2:])
        cls_token, patch_tokens = model._encode_single_audio_tokens(flat)
        concept_feat, _, _ = model.audio_concept_head(patch_tokens)
        raw_feat = model.audio_cls_proj(cls_token)
        acf_feat = concept_feat + model.audio_vce_cls_residual_weight * raw_feat
        return raw_feat.reshape(bsz, num_clips, -1).mean(dim=1), acf_feat.reshape(bsz, num_clips, -1).mean(dim=1)

    cls_token, patch_tokens = model._encode_single_audio_tokens(audio_tensor)
    concept_feat, _, _ = model.audio_concept_head(patch_tokens)
    raw_feat = model.audio_cls_proj(cls_token)
    acf_feat = concept_feat + model.audio_vce_cls_residual_weight * raw_feat
    return raw_feat, acf_feat


def _append_tsne_sample(
    source_to_feats,
    source_to_labels,
    source_to_pair_ids,
    source_to_class_ids,
    source_name: str,
    feat: np.ndarray,
    label: int,
    sample_id: str,
):
    source_to_feats[source_name].append(feat)
    source_to_labels[source_name].append(np.array(label, dtype=np.int64))
    source_to_pair_ids[source_name].append(sample_id)
    source_to_class_ids[source_name].append(int(label))


def collect_modality_compactness_tsne_features(args, model, image_processor, ib_data, classes, failure_recorder):
    default_sources = ['raw_video', 'acf_video', 'raw_audio', 'acf_audio']
    source_names = default_sources if args.tsne_sources.strip().lower() == 'all' else [x.strip() for x in args.tsne_sources.split(',') if x.strip()]
    valid_source_names = set(default_sources)
    for source_name in source_names:
        if source_name not in valid_source_names:
            raise ValueError(f'Unknown modality compactness tsne source: {source_name}. Use one of {sorted(valid_source_names)} or all.')

    source_to_feats: Dict[str, List[np.ndarray]] = {name: [] for name in source_names}
    source_to_labels: Dict[str, List[np.ndarray]] = {name: [] for name in source_names}
    source_to_pair_ids: Dict[str, List[str]] = {name: [] for name in source_names}
    source_to_class_ids: Dict[str, List[int]] = {name: [] for name in source_names}
    image_records, audio_records = load_unpaired_manifest_records(args, classes)

    image_counts = defaultdict(int)
    image_total = 0
    audio_counts = defaultdict(int)
    audio_total = 0
    batch_size = max(1, int(args.eval_batch_size))

    with torch.no_grad():
        if {'raw_video', 'acf_video'} & set(source_names):
            selected_images = []
            for record in image_records:
                label = int(record['label'])
                if args.max_samples_per_class > 0 and image_counts[label] >= args.max_samples_per_class:
                    continue
                if args.max_total_samples > 0 and image_total >= args.max_total_samples:
                    break
                image_counts[label] += 1
                image_total += 1
                selected_images.append(record)
            for batch in tqdm(list(_batched(selected_images, batch_size)), desc='Collecting video raw/ACF features', dynamic_ncols=True):
                image_tensor = base.load_image_batch([r['paths'] for r in batch], image_processor, args.device, args, failure_recorder)
                if image_tensor is None:
                    continue
                raw_feat, acf_feat = _encode_vision_raw_and_acf(model, image_tensor)
                raw_np = raw_feat.detach().cpu().numpy()
                acf_np = acf_feat.detach().cpu().numpy()
                for idx, record in enumerate(batch):
                    label = int(record['label'])
                    if 'raw_video' in source_names:
                        _append_tsne_sample(source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, 'raw_video', raw_np[idx], label, record['sample_id'])
                    if 'acf_video' in source_names:
                        _append_tsne_sample(source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, 'acf_video', acf_np[idx], label, record['sample_id'])

        if {'raw_audio', 'acf_audio'} & set(source_names):
            selected_audio = []
            for record in audio_records:
                label = int(record['label'])
                if args.max_samples_per_class > 0 and audio_counts[label] >= args.max_samples_per_class:
                    continue
                if args.max_total_samples > 0 and audio_total >= args.max_total_samples:
                    break
                audio_counts[label] += 1
                audio_total += 1
                selected_audio.append(record)
            for batch in tqdm(list(_batched(selected_audio, batch_size)), desc='Collecting audio raw/ACF features', dynamic_ncols=True):
                batch_paths = [r['path'] for r in batch]
                batch_labels = torch.tensor([int(r['label']) for r in batch], dtype=torch.long)
                audio_tensor, valid_labels, _, valid_indices, _ = base.load_audio_batch(batch_paths, batch_labels, ib_data, args.device, args, failure_recorder)
                if audio_tensor is None:
                    continue
                valid_records = base._filter_by_indices(batch, valid_indices)
                raw_feat, acf_feat = _encode_audio_raw_and_acf(model, audio_tensor)
                raw_np = raw_feat.detach().cpu().numpy()
                acf_np = acf_feat.detach().cpu().numpy()
                for idx, record in enumerate(valid_records):
                    label = int(valid_labels[idx].item())
                    if 'raw_audio' in source_names:
                        _append_tsne_sample(source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, 'raw_audio', raw_np[idx], label, record['sample_id'])
                    if 'acf_audio' in source_names:
                        _append_tsne_sample(source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, 'acf_audio', acf_np[idx], label, record['sample_id'])

    return source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, source_names


def make_color_map(num_classes: int):
    cmap_name = 'tab20' if num_classes <= 20 else 'gist_ncar'
    return plt.get_cmap(cmap_name, num_classes)


def source_display_name(source_name: str) -> str:
    names = {
        'vision': 'Vision',
        'audio': 'Audio',
        'concat': 'Concat',
        'raw_video': 'Raw Video',
        'acf_video': 'ACF Video',
        'raw_audio': 'Raw Audio',
        'acf_audio': 'ACF Audio',
    }
    return names.get(source_name, source_name.replace('_', ' ').title())


def plot_tsne_panel(ax, xy: np.ndarray, labels: np.ndarray, classes: Sequence[str], title: str, cmap):
    num_classes = len(classes)
    for cls_id in range(num_classes):
        mask = labels == cls_id
        if not np.any(mask):
            continue
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=10,
            alpha=0.85,
            color=cmap(cls_id),
            linewidths=0,
            label=classes[cls_id],
        )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.grid(alpha=0.15, linewidth=0.5)


def reduce_for_joint_tsne(
    raw_feats: np.ndarray,
    acf_feats: np.ndarray,
    pca_dim: int,
    random_state: int,
    perplexity: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if raw_feats.shape[0] != acf_feats.shape[0]:
        raise ValueError('Raw and ACF features must contain the same number of samples for joint t-SNE.')
    joined = np.concatenate([raw_feats, acf_feats], axis=0)
    xy = reduce_for_tsne(joined, pca_dim, random_state, perplexity)
    return xy[: raw_feats.shape[0]], xy[raw_feats.shape[0] :]


def compute_compactness_metrics(feats: np.ndarray, labels: np.ndarray):
    if feats.shape[0] < 3:
        return {}
    scaled = StandardScaler().fit_transform(feats)
    centers = []
    intra_values = []
    class_sizes = []
    for cls_id in sorted(set(labels.tolist())):
        cls_feats = scaled[labels == cls_id]
        if cls_feats.shape[0] < 2:
            continue
        center = cls_feats.mean(axis=0)
        centers.append(center)
        class_sizes.append(int(cls_feats.shape[0]))
        intra_values.extend(np.linalg.norm(cls_feats - center, axis=1).tolist())
    if not centers or not intra_values:
        return {}
    centers_arr = np.stack(centers, axis=0)
    inter_values = []
    for i in range(centers_arr.shape[0]):
        for j in range(i + 1, centers_arr.shape[0]):
            inter_values.append(float(np.linalg.norm(centers_arr[i] - centers_arr[j])))
    mean_intra = float(np.mean(intra_values))
    mean_inter = float(np.mean(inter_values)) if inter_values else 0.0
    return {
        'num_samples': int(feats.shape[0]),
        'num_classes_used': int(len(centers)),
        'mean_class_size': float(np.mean(class_sizes)),
        'mean_intra_class_distance': mean_intra,
        'mean_inter_class_center_distance': mean_inter,
        'intra_inter_ratio': float(mean_intra / mean_inter) if mean_inter > 1e-8 else None,
    }


def compute_class_radii(feats: np.ndarray, labels: np.ndarray) -> Dict[int, float]:
    if feats.shape[0] < 3:
        return {}
    scaled = StandardScaler().fit_transform(feats)
    class_radii = {}
    for cls_id in sorted(set(labels.tolist())):
        cls_feats = scaled[labels == cls_id]
        if cls_feats.shape[0] < 2:
            continue
        center = cls_feats.mean(axis=0)
        class_radii[int(cls_id)] = float(np.linalg.norm(cls_feats - center, axis=1).mean())
    return class_radii


def _save_acf_compactness_summary(out_dir: str, compactness_metrics: Dict[str, dict], source_names: Sequence[str]):
    pairs = [('raw_video', 'acf_video', 'video'), ('raw_audio', 'acf_audio', 'audio')]
    summary = {}
    for raw_name, acf_name, modality in pairs:
        if raw_name not in compactness_metrics or acf_name not in compactness_metrics:
            continue
        raw_row = compactness_metrics[raw_name]
        acf_row = compactness_metrics[acf_name]
        summary[modality] = {
            'raw_source': raw_name,
            'acf_source': acf_name,
            'raw_intra_inter_ratio': raw_row.get('intra_inter_ratio'),
            'acf_intra_inter_ratio': acf_row.get('intra_inter_ratio'),
            'ratio_delta': (
                float(acf_row['intra_inter_ratio'] - raw_row['intra_inter_ratio'])
                if raw_row.get('intra_inter_ratio') is not None and acf_row.get('intra_inter_ratio') is not None
                else None
            ),
            'raw_mean_intra_class_distance': raw_row.get('mean_intra_class_distance'),
            'acf_mean_intra_class_distance': acf_row.get('mean_intra_class_distance'),
            'raw_mean_inter_class_center_distance': raw_row.get('mean_inter_class_center_distance'),
            'acf_mean_inter_class_center_distance': acf_row.get('mean_inter_class_center_distance'),
        }
    with open(os.path.join(out_dir, 'acf_compactness_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def _plot_acf_joint_tsne(
    out_dir: str,
    panel_results: Dict[str, dict],
    compactness_metrics: Dict[str, dict],
    classes: Sequence[str],
    args,
):
    required = ['raw_video', 'acf_video', 'raw_audio', 'acf_audio']
    if not all(name in panel_results for name in required):
        return
    pairs = [
        ('raw_video', 'acf_video', 'Video', 0),
        ('raw_audio', 'acf_audio', 'Audio', 1),
    ]
    cmap = make_color_map(len(classes))
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 12.0), constrained_layout=True)
    for raw_name, acf_name, modality, row in pairs:
        raw = panel_results[raw_name]
        acf = panel_results[acf_name]
        if raw['feats'].shape[0] != acf['feats'].shape[0] or not np.array_equal(raw['labels'], acf['labels']):
            logger.warning('Skip joint t-SNE for %s because raw/acf samples are not aligned.', modality)
            continue
        raw_xy, acf_xy = reduce_for_joint_tsne(raw['feats'], acf['feats'], args.tsne_pca_dim, args.tsne_random_state, args.tsne_perplexity)
        np.savez_compressed(
            os.path.join(out_dir, f'{modality.lower()}_raw_acf_joint_tsne.npz'),
            raw_xy=raw_xy,
            acf_xy=acf_xy,
            labels=raw['labels'],
            raw_feats=raw['feats'],
            acf_feats=acf['feats'],
        )
        raw_ratio = compactness_metrics[raw_name].get('intra_inter_ratio')
        acf_ratio = compactness_metrics[acf_name].get('intra_inter_ratio')
        plot_tsne_panel(axes[row, 0], raw_xy, raw['labels'], classes, f'Raw {modality} (ratio={raw_ratio:.3f})', cmap)
        plot_tsne_panel(axes[row, 1], acf_xy, acf['labels'], classes, f'ACF {modality} (ratio={acf_ratio:.3f})', cmap)
    fig.savefig(os.path.join(out_dir, 'acf_joint_tsne_all.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'acf_joint_tsne_all.pdf'), bbox_inches='tight')
    plt.close(fig)


def _plot_acf_radius_distribution(out_dir: str, panel_results: Dict[str, dict]):
    pairs = [
        ('raw_video', 'acf_video', 'Video'),
        ('raw_audio', 'acf_audio', 'Audio'),
    ]
    if not all(name in panel_results for pair in pairs for name in pair[:2]):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    colors = {'raw': '#4E79A7', 'acf': '#F28E2B'}
    radius_metrics = {}
    for ax, (raw_name, acf_name, modality) in zip(axes, pairs):
        raw = panel_results[raw_name]
        acf = panel_results[acf_name]
        raw_radii = compute_class_radii(raw['feats'], raw['labels'])
        acf_radii = compute_class_radii(acf['feats'], acf['labels'])
        common = sorted(set(raw_radii) & set(acf_radii))
        if not common:
            continue
        raw_vals = np.asarray([raw_radii[k] for k in common], dtype=np.float32)
        acf_vals = np.asarray([acf_radii[k] for k in common], dtype=np.float32)
        improved = int(np.sum(acf_vals < raw_vals))
        radius_metrics[modality.lower()] = {
            'num_classes': int(len(common)),
            'improved_classes': improved,
            'raw_mean_radius': float(raw_vals.mean()),
            'acf_mean_radius': float(acf_vals.mean()),
        }

        delta = float(acf_vals.mean() - raw_vals.mean())
        rel_delta = 100.0 * delta / max(1e-8, float(raw_vals.mean()))
        title_color = '#2E7D32' if delta < 0 else '#8C4A10'

        parts = ax.violinplot([raw_vals, acf_vals], positions=[1, 2], widths=0.62, showmeans=False, showextrema=False)
        for body, color in zip(parts['bodies'], [colors['raw'], colors['acf']]):
            body.set_facecolor(color)
            body.set_alpha(0.24)
            body.set_edgecolor(color)
            body.set_linewidth(1.2)

        box = ax.boxplot(
            [raw_vals, acf_vals],
            positions=[1, 2],
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            medianprops={'color': '#111111', 'linewidth': 1.4},
            boxprops={'facecolor': 'white', 'edgecolor': '#333333', 'linewidth': 1.1},
            whiskerprops={'color': '#555555', 'linewidth': 0.9},
            capprops={'color': '#555555', 'linewidth': 0.9},
        )
        for patch in box['boxes']:
            patch.set_alpha(0.82)

        rng = np.random.default_rng(123)
        for xpos, vals, color in [(1.0, raw_vals, colors['raw']), (2.0, acf_vals, colors['acf'])]:
            jitter = rng.normal(0.0, 0.025, size=vals.shape[0])
            ax.scatter(np.full_like(vals, xpos) + jitter, vals, s=10, color=color, alpha=0.38, linewidths=0)

        raw_mean = float(raw_vals.mean())
        acf_mean = float(acf_vals.mean())
        ax.plot([1, 2], [raw_mean, acf_mean], color=title_color, linewidth=2.2, marker='o', markersize=4.8, zorder=5)
        ax.text(
            1.5,
            max(raw_mean, acf_mean) + 0.04 * (float(max(raw_vals.max(), acf_vals.max())) - float(min(raw_vals.min(), acf_vals.min()))),
            f'{raw_mean:.2f} -> {acf_mean:.2f} ({rel_delta:+.1f}%)',
            ha='center',
            va='bottom',
            fontsize=10,
            color=title_color,
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Raw', 'ACF'])
        ax.set_ylabel('Class-wise intra-class radius')
        ax.set_title(f'{modality} compactness', fontsize=12, pad=10)
        ax.text(
            0.98,
            0.96,
            f'{improved}/{len(common)} classes improved',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=9,
            color='#555555',
        )
        ax.grid(axis='y', alpha=0.14, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.savefig(os.path.join(out_dir, 'acf_compactness_radius_distribution.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(out_dir, 'acf_compactness_radius_distribution.pdf'), bbox_inches='tight')
    plt.close(fig)
    with open(os.path.join(out_dir, 'acf_radius_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(radius_metrics, f, indent=2, ensure_ascii=False)


def save_tsne_figures(args, source_to_feats, source_to_labels, source_names, classes):
    out_dir = os.path.join(args.output_dir, 'tsne')
    os.makedirs(out_dir, exist_ok=True)
    cmap = make_color_map(len(classes))

    meta = {
        'classes': list(classes),
        'sources': source_names,
        'tsne_style': args.tsne_style,
    }

    panel_results = {}
    compactness_metrics = {}
    for source_name in source_names:
        if not source_to_feats[source_name]:
            logger.warning('No samples collected for tsne source=%s, skipping.', source_name)
            continue
        feats = np.stack(source_to_feats[source_name], axis=0)
        labels = np.asarray(source_to_labels[source_name], dtype=np.int64)
        if feats.shape[0] < 3:
            logger.warning('Too few samples for tsne source=%s, skipping.', source_name)
            continue
        compactness_metrics[source_name] = compute_compactness_metrics(feats, labels)
        xy = reduce_for_tsne(feats, args.tsne_pca_dim, args.tsne_random_state, args.tsne_perplexity)
        panel_results[source_name] = {'xy': xy, 'labels': labels, 'feats': feats}
        np.savez_compressed(
            os.path.join(out_dir, f'{source_name}_tsne.npz'),
            xy=xy,
            labels=labels,
            feats=feats,
        )
        fig, ax = plt.subplots(figsize=(7.4, 6.2), constrained_layout=True)
        plot_tsne_panel(ax, xy, labels, classes, f'{source_display_name(source_name)} t-SNE', cmap)
        if len(classes) <= 16:
            ax.legend(fontsize=7, markerscale=1.2, frameon=False, loc='best', ncol=2)
        fig.savefig(os.path.join(out_dir, f'{source_name}_tsne.png'), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, f'{source_name}_tsne.pdf'), bbox_inches='tight')
        plt.close(fig)

    if len(source_names) > 1:
        valid_sources = [name for name in source_names if name in panel_results]
        if not valid_sources:
            return
        if len(valid_sources) == 4:
            fig, axes = plt.subplots(2, 2, figsize=(14.4, 12.0), constrained_layout=True)
            axes = axes.ravel()
        else:
            fig, axes = plt.subplots(1, len(valid_sources), figsize=(7.2 * len(valid_sources), 6.2), constrained_layout=True)
            if len(valid_sources) == 1:
                axes = [axes]
        for ax, source_name in zip(axes, valid_sources):
            plot_tsne_panel(
                ax,
                panel_results[source_name]['xy'],
                panel_results[source_name]['labels'],
                classes,
                f'{source_display_name(source_name)} t-SNE',
                cmap,
            )
        fig.savefig(os.path.join(out_dir, 'tsne_all.png'), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, 'tsne_all.pdf'), bbox_inches='tight')
        plt.close(fig)

    if args.tsne_style == 'acf_compactness':
        _plot_acf_joint_tsne(out_dir, panel_results, compactness_metrics, classes, args)
        _plot_acf_radius_distribution(out_dir, panel_results)
        _save_acf_compactness_summary(out_dir, compactness_metrics, source_names)

    with open(os.path.join(out_dir, 'tsne_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, 'compactness_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(compactness_metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, 'compactness_metrics.tsv'), 'w', encoding='utf-8') as f:
        f.write('source\tnum_samples\tnum_classes_used\tmean_class_size\tmean_intra_class_distance\tmean_inter_class_center_distance\tintra_inter_ratio\n')
        for source_name in source_names:
            row = compactness_metrics.get(source_name) or {}
            f.write(
                f"{source_name}\t{row.get('num_samples', '')}\t{row.get('num_classes_used', '')}\t"
                f"{row.get('mean_class_size', '')}\t{row.get('mean_intra_class_distance', '')}\t"
                f"{row.get('mean_inter_class_center_distance', '')}\t{row.get('intra_inter_ratio', '')}\n"
            )


def _sample_video_raw(video_path: str, num_frames: int) -> Tuple[List[Image.Image], List[int]]:
    import cv2

    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open video: {video_path}')
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f'invalid frame count for video: {video_path}')
        positions = np.linspace(0, max(total_frames - 1, 0), num=max(1, int(num_frames)))
        sampled_indices = [int(round(p)) for p in positions]
        frames = []
        last_valid = None
        for idx in sampled_indices:
            frame_idx = min(idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                if last_valid is None:
                    raise RuntimeError(f'failed to decode first sampled frame from {video_path}')
                rgb = last_valid
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last_valid = rgb
            frames.append(Image.fromarray(rgb).convert('RGB'))
        return frames, sampled_indices
    finally:
        cap.release()


def _load_sample_frames(record, args):
    image_paths = list(record.image_paths)
    if len(image_paths) == 1 and base._is_video_path(image_paths[0]):
        return _sample_video_raw(image_paths[0], base.get_video_sampling_frame_count(args))
    frames = [Image.open(p).convert('RGB') for p in image_paths]
    return frames, list(range(len(frames)))


def _select_frame_for_attention(frames: Sequence[Image.Image], frame_index: int, strategy: str):
    if not frames:
        raise ValueError('empty frames')
    if strategy == 'mean':
        return None
    idx = max(0, min(int(frame_index), len(frames) - 1))
    return idx


def _attention_from_vce_head(head, patch_tokens: torch.Tensor):
    bsz = patch_tokens.size(0)
    queries = head.query_norm(head.concept_queries).unsqueeze(0).expand(bsz, -1, -1)
    tokens = head.token_norm(patch_tokens)
    concept_feats, attn_weights = head.cross_attn(
        query=queries,
        key=tokens,
        value=tokens,
        need_weights=True,
        average_attn_weights=False,
    )
    concept_feats = head.post_norm(concept_feats)
    attn_scores = head.aggregate_score(torch.tanh(head.aggregate_proj(concept_feats))).squeeze(-1)
    concept_weights = torch.softmax(attn_scores, dim=-1)
    token_scores = torch.einsum('bq,bqn->bn', concept_weights, attn_weights.mean(dim=1))
    return token_scores, concept_weights, attn_weights


def _make_heatmap_overlay(
    image: Image.Image,
    score_1d: np.ndarray,
    grid_hw: Tuple[int, int],
    out_path: str,
    alpha: float,
    cmap_name: str,
    base_gain: float = 1.0,
    gamma: float = 1.0,
    heatmap_path: Optional[str] = None,
):
    grid_h, grid_w = grid_hw
    heat = score_1d.reshape(grid_h, grid_w)
    heat = heat - heat.min()
    if heat.max() > 1e-8:
        heat = heat / heat.max()
    heat = np.power(np.clip(heat, 0.0, 1.0), max(1e-6, float(gamma)))

    base_img = np.asarray(image).astype(np.float32) / 255.0
    base_img = np.clip(base_img * float(base_gain), 0.0, 1.0)
    h, w = base_img.shape[:2]
    heat_t = torch.from_numpy(heat).float().unsqueeze(0).unsqueeze(0)
    heat_up = F.interpolate(heat_t, size=(h, w), mode='bilinear', align_corners=False).squeeze().cpu().numpy()
    if heatmap_path:
        plt.imsave(heatmap_path, heat_up, cmap=cmap_name)
    cmap = plt.get_cmap(cmap_name)
    colored = cmap(heat_up)[..., :3]
    overlay = np.clip((1.0 - alpha) * base_img + alpha * colored, 0.0, 1.0)
    Image.fromarray((overlay * 255.0).astype(np.uint8)).save(out_path)


def _visualize_one_attention_record(args, model, image_processor, record, out_dir):
    record_dir = os.path.join(out_dir, record.pair_id.replace('/', '_').replace('|', '__'))
    os.makedirs(record_dir, exist_ok=True)
    frames, sampled_indices = _load_sample_frames(record, args)
    image_tensor = base.load_image_batch([list(record.image_paths)], image_processor, args.device, args, base.FailureRecorder(os.path.join(record_dir, 'failed.tsv')))
    if image_tensor is None:
        return None

    if image_tensor.ndim == 4:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 5:
        raise RuntimeError(f'unexpected image tensor shape: {tuple(image_tensor.shape)}')

    sample_frames = [base.preprocess_visual_image(img, image_processor, args).to(args.device) for img in frames]
    per_frame_scores = []
    per_frame_weights = []
    per_frame_attn = []
    for idx, frame_tensor in enumerate(sample_frames):
        frame_tensor = frame_tensor.unsqueeze(0)
        cls_token, patch_tokens = model._encode_single_vision_tokens(frame_tensor)
        token_scores, concept_weights, attn_weights = _attention_from_vce_head(model.visual_concept_head, patch_tokens)
        per_frame_scores.append(token_scores.squeeze(0).detach().cpu())
        per_frame_weights.append(concept_weights.squeeze(0).detach().cpu())
        per_frame_attn.append(attn_weights.squeeze(0).detach().cpu())

    if args.attention_frame_strategy == 'mean':
        score_vec = torch.stack(per_frame_scores, dim=0).mean(dim=0).numpy()
        concept_weights = torch.stack(per_frame_weights, dim=0).mean(dim=0).numpy()
        chosen_frame_idx = args.attention_frame_index if frames else 0
        chosen_frame_idx = max(0, min(chosen_frame_idx, len(frames) - 1))
    else:
        chosen_frame_idx = max(0, min(args.attention_frame_index, len(frames) - 1))
        score_vec = per_frame_scores[chosen_frame_idx].numpy()
        concept_weights = per_frame_weights[chosen_frame_idx].numpy()

    patch_count = int(score_vec.shape[0])
    grid = int(round(math.sqrt(patch_count)))
    if grid * grid != patch_count:
        grid_h = grid
        grid_w = int(math.ceil(patch_count / max(1, grid_h)))
        padded = np.zeros(grid_h * grid_w, dtype=np.float32)
        padded[:patch_count] = score_vec
        score_vec = padded
    else:
        grid_h = grid_w = grid

    chosen_frame = frames[chosen_frame_idx]
    overlay_path = os.path.join(record_dir, 'vision_attention_overlay.png')
    heatmap_path = os.path.join(record_dir, 'vision_attention_heatmap.png')
    _make_heatmap_overlay(
        chosen_frame,
        score_vec,
        (grid_h, grid_w),
        overlay_path,
        args.attention_overlay_alpha,
        args.attention_cmap,
        base_gain=args.attention_base_gain,
        gamma=args.attention_gamma,
        heatmap_path=heatmap_path,
    )

    heat = score_vec.reshape(grid_h, grid_w)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), constrained_layout=True)
    axes[0].imshow(chosen_frame)
    axes[0].set_title('Input frame')
    axes[0].axis('off')
    axes[1].imshow(Image.open(overlay_path))
    axes[1].set_title('VCE attention overlay')
    axes[1].axis('off')
    im = axes[2].imshow(heat, cmap=args.attention_cmap)
    axes[2].set_title('Patch attention')
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.savefig(os.path.join(record_dir, 'vision_attention_figure.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(record_dir, 'vision_attention_figure.pdf'), bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    ax.bar(np.arange(len(concept_weights)), concept_weights, color='#8ab6ff', edgecolor='#1f2d3d', linewidth=0.6)
    ax.set_title('Concept query weights')
    ax.set_xlabel('Query index')
    ax.set_ylabel('Weight')
    ax.set_ylim(0, max(1e-3, float(concept_weights.max()) * 1.15))
    fig.savefig(os.path.join(record_dir, 'concept_weights_bar.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(record_dir, 'concept_weights_bar.pdf'), bbox_inches='tight')
    plt.close(fig)

    if args.attention_save_individual:
        Image.open(overlay_path).save(os.path.join(record_dir, 'vision_attention_overlay_copy.png'))
        Image.open(heatmap_path).save(os.path.join(record_dir, 'vision_attention_heatmap_copy.png'))

    audio_overlay_path = None
    if args.attention_use_audio and getattr(model, 'use_audio_vce', False):
        audio_tensor, valid_labels, _, valid_indices, _ = base.load_audio_batch(
            [record.audio_path],
            torch.tensor([record.label], dtype=torch.long),
            args._ib_data,
            args.device,
            args,
            base.FailureRecorder(os.path.join(record_dir, 'audio_failed.tsv')),
        )
        if audio_tensor is not None:
            audio_input = audio_tensor
            if audio_input.ndim >= 5:
                audio_input = audio_input.reshape(-1, *audio_input.shape[2:])
            cls_token, patch_tokens = model._encode_single_audio_tokens(audio_input)
            token_scores, concept_weights_a, _ = _attention_from_vce_head(model.audio_concept_head, patch_tokens)
            score_a = token_scores.mean(dim=0).detach().cpu().numpy()
            concept_weights_a = concept_weights_a.mean(dim=0).detach().cpu().numpy()
            if score_a.ndim == 0:
                score_a = np.asarray([float(score_a)])
            if concept_weights_a.ndim == 0:
                concept_weights_a = np.asarray([float(concept_weights_a)])
            if score_a.size > 0:
                grid_a = int(round(math.sqrt(score_a.shape[0])))
                if grid_a * grid_a != score_a.shape[0]:
                    grid_h_a = grid_a
                    grid_w_a = int(math.ceil(score_a.shape[0] / max(1, grid_h_a)))
                    padded = np.zeros(grid_h_a * grid_w_a, dtype=np.float32)
                    padded[:score_a.shape[0]] = score_a
                    score_a = padded
                else:
                    grid_h_a = grid_w_a = grid_a
                audio_overlay_path = os.path.join(record_dir, 'audio_attention_heatmap.png')
                heat_a = score_a.reshape(grid_h_a, grid_w_a)
                fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
                im = ax.imshow(heat_a, cmap=args.attention_cmap)
                ax.set_title('Audio VCE token attention')
                ax.set_xticks([])
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.savefig(audio_overlay_path, dpi=300, bbox_inches='tight')
                fig.savefig(os.path.join(record_dir, 'audio_attention_heatmap.pdf'), bbox_inches='tight')
                plt.close(fig)

    return {
        'pair_id': record.pair_id,
        'class_name': getattr(record, 'class_name', getattr(record, 'cls_name', '')),
        'overlay_path': overlay_path,
        'heatmap_path': heatmap_path,
        'audio_heatmap_path': audio_overlay_path,
    }


def run_attention_visualization(args, model, image_processor, records):
    out_dir = os.path.join(args.output_dir, 'attention')
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(args.attention_seed)
    selected = list(records)
    rng.shuffle(selected)
    selected = selected[: max(1, int(args.attention_num_samples))]

    results = []
    for record in tqdm(selected, desc='Attention samples', dynamic_ncols=True):
        try:
            result = _visualize_one_attention_record(args, model, image_processor, record, out_dir)
            if result is not None:
                results.append(result)
        except Exception as exc:
            logger.exception('attention visualization failed for pair_id=%s: %s', record.pair_id, exc)

    with open(os.path.join(out_dir, 'attention_selection.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def save_class_map(classes: Sequence[str], output_dir: str):
    path = os.path.join(output_dir, 'class_index_map.tsv')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('index\tclass_name\n')
        for idx, cls_name in enumerate(classes):
            f.write(f'{idx}\t{cls_name}\n')


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    setup_default_logging(log_path=os.path.join(args.output_dir, f'{args.name}_visualize.log'))
    set_seed(args.tsne_random_state)

    model, loader, image_processor, ib_data, classes, records, failure_recorder = build_model_and_loader(args)
    args._ib_data = ib_data
    save_class_map(classes, args.output_dir)

    logger.info('mode=%s | tsne_style=%s | tsne_sources=%s | attention_samples=%d', args.mode, args.tsne_style, args.tsne_sources, args.attention_num_samples)
    logger.info('checkpoint=%s', args.checkpoint_path.strip() or os.path.join(args.output_dir, f'{args.name}_checkpoint.pth'))
    logger.info('failed_files=%s', failure_recorder.output_path)

    if args.mode in {'tsne', 'both'}:
        if args.tsne_style in {'modality_compactness', 'acf_compactness'}:
            source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, source_names = collect_modality_compactness_tsne_features(
                args, model, image_processor, ib_data, classes, failure_recorder
            )
        else:
            source_to_feats, source_to_labels, source_to_pair_ids, source_to_class_ids, source_names = collect_tsne_features(
                args, model, loader, image_processor, ib_data, classes, failure_recorder
            )
        out_dir = os.path.join(args.output_dir, 'tsne')
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'selected_samples.json'), 'w', encoding='utf-8') as f:
            json.dump(
                {
                    source: [
                        {
                            'sample_id': pair_id,
                            'label': int(label),
                            'class_name': classes[int(label)],
                        }
                        for pair_id, label in zip(source_to_pair_ids[source], source_to_class_ids[source])
                    ]
                    for source in source_names
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        if args.tsne_style == 'paired':
            with open(os.path.join(out_dir, 'selected_pairs.json'), 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        source: [
                            {
                                'pair_id': pair_id,
                                'label': int(label),
                                'class_name': classes[int(label)],
                            }
                            for pair_id, label in zip(source_to_pair_ids[source], source_to_class_ids[source])
                        ]
                        for source in source_names
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        save_tsne_figures(args, source_to_feats, source_to_labels, source_names, classes)
        logger.info('t-SNE figures saved to: %s', out_dir)

    if args.mode in {'attention', 'both'}:
        run_attention_visualization(args, model, image_processor, records)
        logger.info('attention figures saved to: %s', os.path.join(args.output_dir, 'attention'))


if __name__ == '__main__':
    main()

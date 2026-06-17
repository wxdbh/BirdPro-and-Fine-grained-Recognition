#!/usr/bin/env python
# coding=utf-8
"""
Audio-teacher distillation variant for AV fusion training under mismatch settings.

This keeps the fusion training pipeline intact, but adds a frozen clean-audio
teacher so the student audio branch can retain semantic supervision even when the
training manifest intentionally mismatches audio class labels.
"""

import argparse
import copy
import csv
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.utils.log import setup_default_logging
from torch.utils.data import DataLoader
from tqdm import tqdm

import train_imagebind_fgclip_fusion_baseline as base
import train_imagebind_fgclip_fusion_vce as vce_mod


logger = logging.getLogger(__name__)


class AudioOnlyBackbone(nn.Module):
    def __init__(self, source_model: nn.Module, modality_key: str):
        super().__init__()
        self.modality_key = modality_key
        self.modality_preprocessors = nn.ModuleDict({
            modality_key: copy.deepcopy(source_model.modality_preprocessors[modality_key]),
        })
        self.modality_trunks = nn.ModuleDict({
            modality_key: copy.deepcopy(source_model.modality_trunks[modality_key]),
        })
        self.modality_heads = nn.ModuleDict({
            modality_key: copy.deepcopy(source_model.modality_heads[modality_key]),
        })
        self.modality_postprocessors = nn.ModuleDict({
            modality_key: copy.deepcopy(source_model.modality_postprocessors[modality_key]),
        })

    def forward(self, ModalityType, audio_tensor: torch.Tensor) -> torch.Tensor:
        reduce_list = audio_tensor.ndim >= 5
        modality_value = audio_tensor
        if reduce_list:
            batch_size, num_clips = modality_value.shape[:2]
            modality_value = modality_value.reshape(batch_size * num_clips, *modality_value.shape[2:])

        modality_value = self.modality_preprocessors[self.modality_key](**{ModalityType.AUDIO: modality_value})
        trunk_inputs = modality_value["trunk"]
        head_inputs = modality_value["head"]
        modality_value = self.modality_trunks[self.modality_key](**trunk_inputs)
        modality_value = self.modality_heads[self.modality_key](modality_value, **head_inputs)
        modality_value = self.modality_postprocessors[self.modality_key](modality_value)

        if reduce_list:
            modality_value = modality_value.reshape(batch_size, num_clips, -1).mean(dim=1)
        return modality_value


class AudioTeacherClassifier(nn.Module):
    def __init__(self, backbone: AudioOnlyBackbone, embed_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, ModalityType, audio_tensor: torch.Tensor) -> torch.Tensor:
        emb = self.backbone(ModalityType, audio_tensor)
        return self.classifier(emb)


class FusionClassifierAudioVCE(base.FusionClassifier):
    def __init__(
        self,
        *args,
        use_audio_vce: bool = False,
        audio_vce_num_queries: int = 4,
        audio_vce_num_heads: int = 8,
        audio_vce_dropout: float = 0.1,
        audio_vce_cls_residual_weight: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_audio_vce = bool(use_audio_vce)
        self.audio_vce_cls_residual_weight = float(audio_vce_cls_residual_weight)
        if self.use_audio_vce:
            self.audio_concept_head = vce_mod.VisualConceptHead(
                token_dim=768,
                fusion_dim=self.audio_proj.out_features,
                num_queries=audio_vce_num_queries,
                num_heads=audio_vce_num_heads,
                dropout=audio_vce_dropout,
            )
            self.audio_cls_proj = nn.Linear(768, self.audio_proj.out_features)

    def _encode_single_audio_tokens(self, audio_tensor: torch.Tensor):
        modality_value = self.imagebind_model.modality_preprocessors[self.ModalityType.AUDIO](
            **{self.ModalityType.AUDIO: audio_tensor}
        )
        trunk_inputs = modality_value["trunk"]
        tokens = self.imagebind_model.modality_trunks[self.ModalityType.AUDIO](**trunk_inputs)
        audio_head = self.imagebind_model.modality_heads[self.ModalityType.AUDIO]
        if isinstance(audio_head, nn.Sequential) and len(audio_head) > 0 and isinstance(audio_head[0], nn.LayerNorm):
            tokens = audio_head[0](tokens)
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:] if tokens.size(1) > 1 else tokens[:, :1]
        return cls_token, patch_tokens

    def encode_audio(self, audio_tensor: torch.Tensor):
        if self.use_audio_vce:
            if audio_tensor.ndim >= 5:
                bsz, num_clips = audio_tensor.shape[:2]
                flat = audio_tensor.reshape(bsz * num_clips, *audio_tensor.shape[2:])
                cls_token, patch_tokens = self._encode_single_audio_tokens(flat)
                concept_feat, concept_vectors, _ = self.audio_concept_head(patch_tokens)
                cls_feat = self.audio_cls_proj(cls_token)
                audio_feat = concept_feat + self.audio_vce_cls_residual_weight * cls_feat
                audio_feat = audio_feat.reshape(bsz, num_clips, -1).mean(dim=1)
                decouple_loss = vce_mod.VisualConceptHead.decoupling_loss(concept_vectors)
                return audio_feat, decouple_loss

            cls_token, patch_tokens = self._encode_single_audio_tokens(audio_tensor)
            concept_feat, concept_vectors, _ = self.audio_concept_head(patch_tokens)
            cls_feat = self.audio_cls_proj(cls_token)
            audio_feat = concept_feat + self.audio_vce_cls_residual_weight * cls_feat
            decouple_loss = vce_mod.VisualConceptHead.decoupling_loss(concept_vectors)
            return audio_feat, decouple_loss

        return super().encode_audio(audio_tensor), audio_tensor.new_tensor(0.0)

    def forward(self, image_tensor: torch.Tensor, audio_tensor: torch.Tensor):
        v_feat = self.encode_vision(image_tensor)
        a_feat, audio_decouple_loss = self.encode_audio(audio_tensor)
        logits_v = self.classify_vision(v_feat)
        logits_a = self.classify_audio(a_feat)
        return {
            'feat_v': v_feat,
            'feat_a': a_feat,
            'logits_v': logits_v,
            'logits_a': logits_a,
            'logits_va': self.fuse_logits(logits_v, logits_a),
            'loss_audio_vce_decouple': audio_decouple_loss,
        }


def configure_trainable_params_audio_vce(model: FusionClassifierAudioVCE, audio_mode: str, audio_unfreeze_last_n_blocks: int, vision_mode: str, vision_unfreeze_last_n_layers: int):
    base.configure_trainable_params(
        model,
        audio_mode=audio_mode,
        audio_unfreeze_last_n_blocks=audio_unfreeze_last_n_blocks,
        vision_mode=vision_mode,
        vision_unfreeze_last_n_layers=vision_unfreeze_last_n_layers,
    )
    if getattr(model, 'use_audio_vce', False):
        for module in [model.audio_concept_head, model.audio_cls_proj]:
            for p in module.parameters():
                p.requires_grad = True


def get_modality_param_groups_audio_vce(model):
    vision_params, audio_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(('video_model', 'vision_proj', 'pre_head_v', 'classifier_v')):
            vision_params.append(p)
        elif name.startswith(('imagebind_model', 'audio_proj', 'audio_concept_head', 'audio_cls_proj', 'pre_head_a', 'classifier_a', 'audio_logit_scale')):
            audio_params.append(p)
    return vision_params, audio_params


def _load_audio_classes_from_manifest(manifest_path: str):
    if not manifest_path or not os.path.isfile(manifest_path):
        return None
    audio_classes = set()
    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('modality') == 'audio' and row.get('class_name'):
                audio_classes.add(row['class_name'])
    return sorted(audio_classes)


def load_audio_teacher_checkpoint(model: AudioTeacherClassifier, checkpoint_path: str, classes):
    if not checkpoint_path:
        raise ValueError('audio_teacher_checkpoint_path 不能为空')
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'音频 teacher checkpoint 不存在: {checkpoint_path}')

    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state
    args = state.get('args', {}) if isinstance(state, dict) else {}

    teacher_weight_key = 'classifier.2.weight'
    teacher_bias_key = 'classifier.2.bias'
    if teacher_weight_key in state_dict and teacher_bias_key in state_dict:
        teacher_num_classes = int(state_dict[teacher_weight_key].shape[0])
        student_num_classes = int(model.classifier[2].weight.shape[0])
        if teacher_num_classes != student_num_classes:
            teacher_manifest = args.get('split_manifest', '') if isinstance(args, dict) else ''
            teacher_classes = _load_audio_classes_from_manifest(teacher_manifest)
            if teacher_classes is None or len(teacher_classes) != teacher_num_classes:
                raise RuntimeError(
                    f'无法对齐 audio teacher 分类头: teacher_num_classes={teacher_num_classes}, '
                    f'student_num_classes={student_num_classes}, teacher_manifest={teacher_manifest}'
                )

            logger.info(
                'Expand audio teacher classifier from %d to %d classes using manifest=%s',
                teacher_num_classes,
                student_num_classes,
                teacher_manifest,
            )
            class_to_teacher_idx = {name: idx for idx, name in enumerate(teacher_classes)}
            expanded_weight = model.classifier[2].weight.detach().cpu().clone()
            expanded_bias = model.classifier[2].bias.detach().cpu().clone()
            copied = 0
            for student_idx, cls_name in enumerate(classes):
                teacher_idx = class_to_teacher_idx.get(cls_name)
                if teacher_idx is None:
                    continue
                expanded_weight[student_idx].copy_(state_dict[teacher_weight_key][teacher_idx])
                expanded_bias[student_idx].copy_(state_dict[teacher_bias_key][teacher_idx])
                copied += 1
            logger.info('Audio teacher classifier rows copied: %d/%d', copied, student_num_classes)
            state_dict = dict(state_dict)
            state_dict[teacher_weight_key] = expanded_weight
            state_dict[teacher_bias_key] = expanded_bias

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    logger.info(
        'Loaded audio teacher checkpoint: %s | missing=%d unexpected=%d',
        checkpoint_path,
        len(missing),
        len(unexpected),
    )
    if missing:
        logger.info('Audio teacher checkpoint sample missing keys: %s', missing[:10])
    if unexpected:
        logger.info('Audio teacher checkpoint sample unexpected keys: %s', unexpected[:10])


def kl_distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    temp = float(max(temperature, 1e-6))
    student_log_probs = F.log_softmax(student_logits / temp, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temp, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * (temp * temp)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Audio-teacher distillation AV fusion training')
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
    parser.add_argument('--vit_checkpoint_path', type=str, default='')
    parser.add_argument('--audio_checkpoint_path', type=str, default='')
    parser.add_argument('--audio_teacher_checkpoint_path', type=str, required=True)
    parser.add_argument('--audio_teacher_dropout', type=float, default=0.1)
    parser.add_argument('--audio_distill_loss_weight', type=float, default=1.0)
    parser.add_argument('--audio_teacher_ce_weight', type=float, default=0.0)
    parser.add_argument('--audio_distill_temperature', type=float, default=1.0)
    parser.add_argument('--use_audio_vce', action='store_true')
    parser.add_argument('--audio_vce_num_queries', type=int, default=4)
    parser.add_argument('--audio_vce_num_heads', type=int, default=8)
    parser.add_argument('--audio_vce_dropout', type=float, default=0.1)
    parser.add_argument('--audio_vce_cls_residual_weight', type=float, default=0.5)
    parser.add_argument('--audio_vce_decouple_weight', type=float, default=0.05)
    parser.add_argument('--vit_img_size', type=int, default=448)
    parser.add_argument('--name', type=str, default='FGCLIP_ImageBind_Fusion_AudioTeacher')
    parser.add_argument('--seg_sep', type=str, default='_seg')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--split_manifest', type=str, default='')
    parser.add_argument('--pair_mode', choices=['first_image_all_audio', 'all_pairs'], default='first_image_all_audio')
    parser.add_argument('--match_mode', choices=['aligned_by_key', 'class_only'], default='class_only')
    parser.add_argument('--frame_indices', type=str, default='0,1,2')
    parser.add_argument('--num_sampled_frames', type=int, default=3)
    parser.add_argument('--max_train_videos_per_audio', type=int, default=4)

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
    parser.add_argument('--fusion_strategy', choices=['fixed_alpha', 'uncertainty_weighted', 'score_mean', 'concat_fc'], default='uncertainty_weighted')
    parser.add_argument('--fusion_backprop_mode', choices=['coupled', 'detached'], default='coupled')
    parser.add_argument('--uncertainty_metric', choices=['entropy', 'margin'], default='entropy')
    parser.add_argument('--uncertainty_temperature', type=float, default=1.0)
    parser.add_argument('--use_ogm_lite', action='store_true')
    parser.add_argument('--use_ogm_v2', action='store_true')
    parser.add_argument('--ogm_strength', type=float, default=1.0)
    parser.add_argument('--ogm_min_scale', type=float, default=0.3)
    parser.add_argument('--ogm_warmup_steps', type=int, default=100)
    parser.add_argument('--ogm_ratio_threshold', type=float, default=1.0)
    parser.add_argument('--ogm_ge_base_std', type=float, default=0.0)
    parser.add_argument('--audio_proto_loss_weight', type=float, default=0.0)
    parser.add_argument('--audio_proto_temperature', type=float, default=0.1)
    parser.add_argument('--audio_proto_momentum', type=float, default=0.9)
    parser.add_argument('--audio_proto_start_step', type=int, default=0)
    parser.add_argument('--audio_proto_end_step', type=int, default=1200)
    parser.add_argument('--best_ckpt_audio_weight', type=float, default=0.0)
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
    parser.add_argument('--flow_guide_root', type=str, default='')
    parser.add_argument('--flow_meta_root', type=str, default='')
    parser.add_argument('--strict_guide_alignment', action='store_true')
    parser.add_argument('--flow_mask_alpha', type=float, default=0.85)
    parser.add_argument('--flow_mask_mode', choices=['frame', 'video'], default='video')
    parser.add_argument('--flow_mask_gamma', type=float, default=1.0)
    parser.add_argument('--flow_mask_auto_gate', action='store_true')
    parser.add_argument('--flow_mask_area_thresh', type=float, default=0.55)
    parser.add_argument('--flow_mask_area_ratio_low', type=float, default=0.20)
    parser.add_argument('--flow_mask_area_ratio_high', type=float, default=0.45)
    parser.add_argument('--require_cuda', action='store_true')
    return parser


def main():
    args = build_parser().parse_args()

    if args.use_flow_spatial_mask:
        args.flow_guide_root = args.flow_guide_root.strip()
        args.flow_meta_root = args.flow_meta_root.strip()
        if not args.flow_guide_root:
            raise ValueError('use_flow_spatial_mask=True 时必须提供 --flow_guide_root')
        if not os.path.isdir(args.flow_guide_root):
            raise FileNotFoundError(f'flow_guide_root 不存在: {args.flow_guide_root}')
        if args.flow_meta_root and not os.path.isdir(args.flow_meta_root):
            raise FileNotFoundError(f'flow_meta_root 不存在: {args.flow_meta_root}')

    base.set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_cuda and args.device.type != 'cuda':
        raise RuntimeError('CUDA 不可用，已按 --require_cuda 要求终止训练。')

    setup_default_logging(log_path=os.path.join(args.output_dir, f'{args.name}_log.log'))
    logger.info('device: %s', args.device)

    failure_recorder = base.FailureRecorder(os.path.join(args.output_dir, f'{args.name}_failed_files.tsv'))

    ckpt_path = os.path.join(args.imagebind_root, '.checkpoints', 'imagebind_huge.pth')
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'未找到 ImageBind 预训练权重: {ckpt_path}')

    sys.path.insert(0, args.imagebind_root)
    from imagebind import data as ib_data
    from imagebind.models import imagebind_model
    from imagebind.models.imagebind_model import ModalityType

    sys.path.insert(0, args.fgclip_root)
    frame_indices = base._parse_frame_indices(args.frame_indices)
    logger.info('video frame sampling | frame_indices=%s | num_sampled_frames=%d', frame_indices, args.num_sampled_frames)

    if args.split_manifest.strip():
        with open(args.split_manifest.strip(), 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            manifest_classes = sorted({row['class_name'] for row in reader if row.get('class_name')})
        train_records, val_records = base.load_paired_records_from_manifest(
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
    logger.info('类别数: %d | train_pairs=%d | val_pairs=%d', len(classes), len(train_records), len(val_records))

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
        base.load_vit_backbone_weights(video_model, vit_weight_path)
        image_processor = base.SimpleVisionTransform(args.vit_img_size)
        logger.info('Visual encoder: ViT | model=%s | img_size=%d | init=%s', args.vit_model_type, args.vit_img_size, vit_weight_path)

    train_ds = base.PairedImageAudioDataset(train_records)
    val_ds = base.PairedImageAudioDataset(val_records)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=base.paired_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=base.paired_collate_fn)

    os.chdir(args.imagebind_root)
    imagebind_backbone = imagebind_model.imagebind_huge(pretrained=True)
    logger.info('Audio encoder: ImageBind | checkpoint=%s', ckpt_path)
    model = FusionClassifierAudioVCE(
        video_model=video_model,
        imagebind_model=imagebind_backbone,
        ModalityType=ModalityType,
        num_classes=len(classes),
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        video_encoder_type=args.video_encoder_type,
        use_audio_vce=args.use_audio_vce,
        audio_vce_num_queries=args.audio_vce_num_queries,
        audio_vce_num_heads=args.audio_vce_num_heads,
        audio_vce_dropout=args.audio_vce_dropout,
        audio_vce_cls_residual_weight=args.audio_vce_cls_residual_weight,
    ).to(args.device)
    base.maybe_load_audio_init_checkpoint(model, args.audio_checkpoint_path.strip())
    with torch.no_grad():
        init_alpha = max(args.audio_logit_alpha_init, 1e-6)
        model.audio_logit_scale.copy_(torch.log(torch.tensor(init_alpha, device=args.device)))

    configure_trainable_params_audio_vce(
        model,
        audio_mode=args.audio_mode,
        audio_unfreeze_last_n_blocks=args.audio_unfreeze_last_n_blocks,
        vision_mode=args.vision_mode,
        vision_unfreeze_last_n_layers=args.vision_unfreeze_last_n_layers,
    )
    model._optimizer_type = args.optimizer_type
    model._optimizer_momentum = args.optimizer_momentum
    optimizer = base.build_optimizer(model, args.lr_head, args.lr_audio, args.lr_vision, args.weight_decay)
    vision_mod_params, audio_mod_params = get_modality_param_groups_audio_vce(model)
    scheduler = base.get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.num_steps)
    ce_fct = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    teacher_ce_fct = nn.CrossEntropyLoss()

    teacher_backbone = AudioOnlyBackbone(model.imagebind_model, ModalityType.AUDIO)
    teacher_model = AudioTeacherClassifier(
        backbone=teacher_backbone,
        embed_dim=1024,
        num_classes=len(classes),
        dropout=args.audio_teacher_dropout,
    ).to(args.device)
    load_audio_teacher_checkpoint(teacher_model, args.audio_teacher_checkpoint_path.strip(), classes)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False

    global_step = 0
    best_acc = 0.0
    best_fused_acc = 0.0
    best_audio_acc = 0.0
    best_step = 0
    no_improve = 0
    start_time = time.time()

    base.log_training_header(args)
    logger.info('  Eval every = %d', args.eval_every)
    logger.info('  Fusion strategy = %s', args.fusion_strategy)
    logger.info('  Fusion backprop mode = %s', args.fusion_backprop_mode)
    logger.info('  Audio encoder = ImageBind | Visual encoder = %s', args.video_encoder_type)
    logger.info(
        '  Audio teacher distill = teacher:%s | kl_weight=%.3f | hard_weight=%.3f | temp=%.3f',
        args.audio_teacher_checkpoint_path,
        args.audio_distill_loss_weight,
        args.audio_teacher_ce_weight,
        args.audio_distill_temperature,
    )
    logger.info('  Audio-VCE = %s | queries:%d heads:%d dropout:%.3f cls_residual:%.3f decouple:%.4f',
                args.use_audio_vce, args.audio_vce_num_queries, args.audio_vce_num_heads,
                args.audio_vce_dropout, args.audio_vce_cls_residual_weight, args.audio_vce_decouple_weight)
    logger.info('  OGM lite = %s | OGM v2 = %s | OGM-GE base std = %.6f', args.use_ogm_lite, args.use_ogm_v2, args.ogm_ge_base_std)
    logger.info('  OGM ratio threshold = %.3f | audio_proto_loss_weight = %.3f | best_ckpt_audio_weight = %.3f',
                args.ogm_ratio_threshold, args.audio_proto_loss_weight, args.best_ckpt_audio_weight)
    logger.info('  Flow spatial mask = %s | mode=%s | alpha=%.3f | gamma=%.3f | auto_gate=%s | strict_align=%s',
                args.use_flow_spatial_mask, args.flow_mask_mode, args.flow_mask_alpha, args.flow_mask_gamma,
                args.flow_mask_auto_gate, args.strict_guide_alignment)
    if args.use_flow_spatial_mask:
        logger.info('  Flow guide root = %s | flow meta root = %s',
                    args.flow_guide_root, args.flow_meta_root if args.flow_meta_root else 'N/A')

    while global_step < args.num_steps:
        model.train()
        losses = base.AverageMeter()
        fused_preds, fused_gts = [], []
        loader_iter_count = 0
        skipped_audio_batches = 0
        skipped_image_batches = 0
        skipped_audio_samples = 0

        epoch_iterator = tqdm(train_loader, desc='Training...', bar_format='{l_bar}{r_bar}', dynamic_ncols=True)
        for batch_image_paths, batch_audio_paths, batch_labels, _ in epoch_iterator:
            loader_iter_count += 1
            audio_tensor, valid_labels, _, valid_indices, _ = base.load_audio_batch(
                list(batch_audio_paths), batch_labels, ib_data, args.device, args, failure_recorder
            )
            if audio_tensor is None:
                skipped_audio_batches += 1
                skipped_audio_samples += int(len(batch_audio_paths))
                if loader_iter_count % args.loader_debug_every == 0:
                    base.log_loader_waiting_status(
                        loader_iter_count, global_step, args.eval_every,
                        skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                        failure_recorder,
                        args=args,
                    )
                continue
            assert valid_labels is not None
            skipped_audio_samples += max(0, len(batch_audio_paths) - len(valid_indices))
            valid_image_paths = base._filter_by_indices(list(batch_image_paths), valid_indices)
            image_tensor = base.load_image_batch(valid_image_paths, image_processor, args.device, args, failure_recorder)
            if image_tensor is None:
                skipped_image_batches += 1
                if loader_iter_count % args.loader_debug_every == 0:
                    base.log_loader_waiting_status(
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
                logits_va_train = base.compute_fused_logits_by_strategy(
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
            proto_weight = base.get_progressive_weight(
                global_step=global_step,
                start_step=args.audio_proto_start_step,
                end_step=args.audio_proto_end_step,
                max_weight=args.audio_proto_loss_weight,
            )
            loss_proto_a = outputs['logits_a'].new_tensor(0.0)
            if proto_weight > 0.0:
                base.update_prototypes_ema(model.audio_prototypes, outputs['feat_a'].detach(), y.detach(), args.audio_proto_momentum)
                proto_logits_a = base.prototype_logits(outputs['feat_a'], model.audio_prototypes.detach(), args.audio_proto_temperature)
                loss_proto_a = ce_fct(proto_logits_a, y)

            with torch.no_grad():
                teacher_logits_a = teacher_model(ModalityType, audio_tensor)
            loss_audio_distill = outputs['logits_a'].new_tensor(0.0)
            if args.audio_distill_loss_weight > 0.0:
                loss_audio_distill = kl_distill_loss(outputs['logits_a'], teacher_logits_a, args.audio_distill_temperature)
            loss_audio_teacher_ce = outputs['logits_a'].new_tensor(0.0)
            if args.audio_teacher_ce_weight > 0.0:
                teacher_targets = teacher_logits_a.argmax(dim=-1)
                loss_audio_teacher_ce = teacher_ce_fct(outputs['logits_a'], teacher_targets)
            loss_audio_vce_decouple = outputs.get('loss_audio_vce_decouple', outputs['logits_a'].new_tensor(0.0))

            loss = (
                args.loss_weight_fused * loss_va
                + args.loss_weight_vision * loss_v
                + args.loss_weight_audio * loss_a
                + proto_weight * loss_proto_a
                + args.audio_distill_loss_weight * loss_audio_distill
                + args.audio_teacher_ce_weight * loss_audio_teacher_ce
                + args.audio_vce_decouple_weight * loss_audio_vce_decouple
            )

            loss.backward()
            ogm_info = None
            if global_step >= args.ogm_warmup_steps:
                if args.use_ogm_v2:
                    scale_v, scale_a, ogm_info = base.compute_ogm_v2_scales(
                        outputs['logits_v'],
                        outputs['logits_a'],
                        y,
                        strength=args.ogm_strength,
                        min_scale=args.ogm_min_scale,
                        ratio_threshold=args.ogm_ratio_threshold,
                    )
                    base.scale_gradients(vision_mod_params, scale_v)
                    base.scale_gradients(audio_mod_params, scale_a)
                    if args.ogm_ge_base_std > 0.0:
                        base.add_gaussian_noise_to_gradients(vision_mod_params, scale_v, args.ogm_ge_base_std)
                        base.add_gaussian_noise_to_gradients(audio_mod_params, scale_a, args.ogm_ge_base_std)
                        assert ogm_info is not None
                        ogm_info['ge_base_std'] = args.ogm_ge_base_std
                elif args.use_ogm_lite:
                    scale_v, scale_a, ogm_info = base.compute_ogm_scales(
                        outputs['logits_v'],
                        outputs['logits_a'],
                        y,
                        strength=args.ogm_strength,
                        min_scale=args.ogm_min_scale,
                    )
                    base.scale_gradients(vision_mod_params, scale_v)
                    base.scale_gradients(audio_mod_params, scale_a)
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
                base.log_train_progress(
                    global_step, args.num_steps, losses, model, ogm_info,
                    skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                    loader_iter_count,
                )

            if loader_iter_count % args.loader_debug_every == 0 and global_step % args.eval_every != 0:
                base.log_loader_waiting_status(
                    loader_iter_count, global_step, args.eval_every,
                    skipped_audio_batches, skipped_image_batches, skipped_audio_samples,
                    failure_recorder,
                    args=args,
                )

            if global_step % args.eval_every == 0:
                train_acc = base.simple_accuracy(np.concatenate(fused_preds), np.concatenate(fused_gts))
                logger.info('train accuracy so far: %f', train_acc)
                logger.info(
                    'train loss ===> total_avg:%.5f vision_weighted:%.5f audio_weighted:%.5f audio_proto_weighted:%.5f audio_distill_weighted:%.5f audio_teacher_ce_weighted:%.5f audio_vce_decouple_weighted:%.5f',
                    losses.avg,
                    args.loss_weight_vision * loss_v.item(),
                    args.loss_weight_audio * loss_a.item(),
                    proto_weight * loss_proto_a.item(),
                    args.audio_distill_loss_weight * loss_audio_distill.item(),
                    args.audio_teacher_ce_weight * loss_audio_teacher_ce.item(),
                    args.audio_vce_decouple_weight * loss_audio_vce_decouple.item(),
                )
                eval_metrics = base.evaluate(args, model, val_loader, image_processor, ib_data, global_step, failure_recorder)
                acc = float(eval_metrics['selection_score'])
                best_fused_acc = max(best_fused_acc, float(eval_metrics['fused_pair_acc']))
                best_audio_acc = max(best_audio_acc, float(eval_metrics['audio_pair_acc']))
                if acc > best_acc:
                    best_acc = acc
                    best_step = global_step
                    no_improve = 0
                    base.save_checkpoint(args, model, optimizer, scheduler, best_acc, best_step, best_audio_acc=best_audio_acc, best_fused_acc=best_fused_acc)
                else:
                    no_improve += 1
                logger.info('Best Selection Score so far: %f', best_acc)
                logger.info('Best Fused Accuracy so far: %f | Best Audio Accuracy so far: %f', best_fused_acc, best_audio_acc)
                logger.info('best accuracy in step: %.0f', best_step)

                if global_step >= args.early_stop_min_steps and no_improve >= args.early_stop_patience:
                    logger.info('Early stopping: no improvement for %d evals', no_improve)
                    global_step = args.num_steps
                    break
                model.train()

            if global_step >= args.num_steps:
                break

    logger.info('Best Selection Score:\t%f', best_acc)
    logger.info('Best Fused Accuracy:\t%f', best_fused_acc)
    logger.info('Best Audio Accuracy:\t%f', best_audio_acc)
    logger.info('Best accuracy step:\t%d', best_step)
    logger.info('Failed file summary: %s', failure_recorder.summary())
    logger.info('Failed file record saved to: %s', failure_recorder.output_path)
    logger.info('Total Training Time:\t%.2f hours', (time.time() - start_time) / 3600)
    logger.info('\n================================ END ====================================\n')


if __name__ == '__main__':
    main()

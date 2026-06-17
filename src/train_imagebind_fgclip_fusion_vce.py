#!/usr/bin/env python
# coding=utf-8
"""
VCE-lite variant for FG-CLIP/ViT + ImageBind fusion training.

This file intentionally does not modify the existing training scripts. It reuses
their data loading, evaluation, OGM, PRM, and checkpoint utilities, but replaces
the visual CLS-only branch with a lightweight Visual Concept Embedding head:

  ViT/FG-CLIP patch tokens -> learnable concept queries -> cross-attention
  -> attention aggregation -> visual classification/fusion feature

The extra decoupling loss encourages different concept queries to capture
complementary fine-grained regions.
"""

import argparse
import csv
import logging
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.utils.log import setup_default_logging
from torch.utils.data import DataLoader
from tqdm import tqdm

import train_imagebind_fgclip_fusion_baseline as base


logger = logging.getLogger(__name__)


class VisualConceptHead(nn.Module):
    """Learnable concept-query cross-attention over visual patch tokens."""

    def __init__(
        self,
        token_dim: int,
        fusion_dim: int,
        num_queries: int = 5,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_queries < 1:
            raise ValueError('vce_num_queries must be >= 1')
        if token_dim % num_heads != 0:
            raise ValueError(f'vce_num_heads={num_heads} must divide token_dim={token_dim}')

        self.num_queries = int(num_queries)
        self.concept_queries = nn.Parameter(torch.randn(num_queries, token_dim) * 0.02)
        self.query_norm = nn.LayerNorm(token_dim)
        self.token_norm = nn.LayerNorm(token_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.post_norm = nn.LayerNorm(token_dim)
        self.aggregate_proj = nn.Linear(token_dim, token_dim)
        self.aggregate_score = nn.Linear(token_dim, 1, bias=False)
        self.out_proj = nn.Linear(token_dim, fusion_dim)

    def forward(self, patch_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if patch_tokens.ndim != 3:
            raise ValueError(f'patch_tokens should be [B, N, D], got {tuple(patch_tokens.shape)}')

        bsz = patch_tokens.size(0)
        queries = self.query_norm(self.concept_queries).unsqueeze(0).expand(bsz, -1, -1)
        tokens = self.token_norm(patch_tokens)
        concept_feats, _ = self.cross_attn(
            query=queries,
            key=tokens,
            value=tokens,
            need_weights=False,
        )
        concept_feats = self.post_norm(concept_feats)
        attn_scores = self.aggregate_score(torch.tanh(self.aggregate_proj(concept_feats))).squeeze(-1)
        concept_weights = torch.softmax(attn_scores, dim=-1)
        global_feat = torch.sum(concept_weights.unsqueeze(-1) * concept_feats, dim=1)
        return self.out_proj(global_feat), concept_feats, concept_weights

    @staticmethod
    def decoupling_loss(concept_feats: torch.Tensor) -> torch.Tensor:
        if concept_feats.ndim != 3 or concept_feats.size(1) < 2:
            return concept_feats.new_tensor(0.0)
        feats = F.normalize(concept_feats.float(), dim=-1)
        corr = torch.matmul(feats, feats.transpose(1, 2))
        num_queries = corr.size(1)
        off_diag = ~torch.eye(num_queries, dtype=torch.bool, device=corr.device)
        return corr[:, off_diag].pow(2).mean().to(dtype=concept_feats.dtype)


class FusionClassifierVCE(nn.Module):
    def __init__(
        self,
        video_model,
        imagebind_model,
        ModalityType,
        num_classes: int,
        fusion_dim: int,
        dropout: float,
        video_encoder_type: str,
        vce_num_queries: int,
        vce_num_heads: int,
        vce_dropout: float,
        vce_cls_residual_weight: float,
        use_audio_vce: bool,
        audio_vce_num_queries: int,
        audio_vce_num_heads: int,
        audio_vce_dropout: float,
        audio_vce_cls_residual_weight: float,
        fusion_attention_heads: int,
        bilinear_rank: int,
    ):
        super().__init__()
        self.video_model = video_model
        self.imagebind_model = imagebind_model
        self.ModalityType = ModalityType
        self.video_encoder_type = video_encoder_type
        self.vce_cls_residual_weight = float(vce_cls_residual_weight)
        self.use_audio_vce = bool(use_audio_vce)
        self.audio_vce_cls_residual_weight = float(audio_vce_cls_residual_weight)

        if video_encoder_type == 'fgclip':
            vision_config = getattr(video_model.config, 'vision_config', None)
            token_dim = int(getattr(vision_config, 'hidden_size', getattr(video_model, 'vision_embed_dim', 768)))
        else:
            token_dim = 768
        audio_token_dim = 768
        audio_dim = 1024
        if fusion_attention_heads < 1:
            raise ValueError('fusion_attention_heads must be >= 1')
        if fusion_dim % fusion_attention_heads != 0:
            raise ValueError(f'fusion_attention_heads={fusion_attention_heads} must divide fusion_dim={fusion_dim}')
        if bilinear_rank < 1:
            raise ValueError('bilinear_rank must be >= 1')

        self.visual_concept_head = VisualConceptHead(
            token_dim=token_dim,
            fusion_dim=fusion_dim,
            num_queries=vce_num_queries,
            num_heads=vce_num_heads,
            dropout=vce_dropout,
        )
        self.cls_proj = nn.Linear(token_dim, fusion_dim)
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)
        if self.use_audio_vce:
            self.audio_concept_head = VisualConceptHead(
                token_dim=audio_token_dim,
                fusion_dim=fusion_dim,
                num_queries=audio_vce_num_queries,
                num_heads=audio_vce_num_heads,
                dropout=audio_vce_dropout,
            )
            self.audio_cls_proj = nn.Linear(audio_token_dim, fusion_dim)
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
        self.gate_net = nn.Sequential(
            nn.LayerNorm(fusion_dim * 2),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )
        self.classifier_va_gated = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )
        self.cross_attn_norm = nn.LayerNorm(fusion_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=fusion_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_post_norm = nn.LayerNorm(fusion_dim)
        self.classifier_va_cross_attn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )
        self.bilinear_v = nn.Linear(fusion_dim, bilinear_rank, bias=False)
        self.bilinear_a = nn.Linear(fusion_dim, bilinear_rank, bias=False)
        self.classifier_va_bilinear = nn.Sequential(
            nn.LayerNorm(bilinear_rank),
            nn.Dropout(dropout),
            nn.Linear(bilinear_rank, num_classes),
        )
        self.audio_logit_scale = nn.Parameter(torch.tensor(0.0))
        self.register_buffer('audio_prototypes', torch.zeros(num_classes, fusion_dim))
        self.register_buffer('vision_prototypes', torch.zeros(num_classes, fusion_dim))

    def _encode_single_vision_tokens(self, image_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.video_encoder_type == 'fgclip':
            vision_outputs = self.video_model.vision_model(
                pixel_values=image_tensor,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden = vision_outputs.last_hidden_state
            cls_token = hidden[:, 0]
            patch_tokens = hidden[:, 1:]
            post_norm = getattr(self.video_model.vision_model, 'post_layernorm', None)
            if post_norm is not None:
                cls_token = post_norm(cls_token)
                patch_tokens = post_norm(patch_tokens)
            return cls_token, patch_tokens

        encoded, _, _ = self.video_model.transformer(image_tensor)
        return encoded[:, 0], encoded[:, 1:]

    def encode_vision(self, image_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if image_tensor.ndim == 5:
            bsz, num_frames = image_tensor.shape[:2]
            flat = image_tensor.reshape(bsz * num_frames, *image_tensor.shape[2:])
            cls_token, patch_tokens = self._encode_single_vision_tokens(flat)
            concept_feat, concept_vectors, _ = self.visual_concept_head(patch_tokens)
            cls_feat = self.cls_proj(cls_token)
            frame_feat = concept_feat + self.vce_cls_residual_weight * cls_feat
            video_feat = frame_feat.reshape(bsz, num_frames, -1).mean(dim=1)
            decouple_loss = VisualConceptHead.decoupling_loss(concept_vectors)
            return video_feat, decouple_loss

        cls_token, patch_tokens = self._encode_single_vision_tokens(image_tensor)
        concept_feat, concept_vectors, _ = self.visual_concept_head(patch_tokens)
        cls_feat = self.cls_proj(cls_token)
        visual_feat = concept_feat + self.vce_cls_residual_weight * cls_feat
        decouple_loss = VisualConceptHead.decoupling_loss(concept_vectors)
        return visual_feat, decouple_loss

    def _encode_single_audio_tokens(self, audio_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

    def encode_audio(self, audio_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_audio_vce:
            if audio_tensor.ndim >= 5:
                bsz, num_clips = audio_tensor.shape[:2]
                flat = audio_tensor.reshape(bsz * num_clips, *audio_tensor.shape[2:])
                cls_token, patch_tokens = self._encode_single_audio_tokens(flat)
                concept_feat, concept_vectors, _ = self.audio_concept_head(patch_tokens)
                cls_feat = self.audio_cls_proj(cls_token)
                audio_feat = concept_feat + self.audio_vce_cls_residual_weight * cls_feat
                audio_feat = audio_feat.reshape(bsz, num_clips, -1).mean(dim=1)
                decouple_loss = VisualConceptHead.decoupling_loss(concept_vectors)
                return audio_feat, decouple_loss

            cls_token, patch_tokens = self._encode_single_audio_tokens(audio_tensor)
            concept_feat, concept_vectors, _ = self.audio_concept_head(patch_tokens)
            cls_feat = self.audio_cls_proj(cls_token)
            audio_feat = concept_feat + self.audio_vce_cls_residual_weight * cls_feat
            decouple_loss = VisualConceptHead.decoupling_loss(concept_vectors)
            return audio_feat, decouple_loss

        outputs = self.imagebind_model({self.ModalityType.AUDIO: audio_tensor})
        feats = outputs[self.ModalityType.AUDIO]
        return self.audio_proj(feats), feats.new_tensor(0.0)

    def classify_vision(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier_v(self.pre_head_v(feat))

    def classify_audio(self, feat: torch.Tensor) -> torch.Tensor:
        return self.classifier_a(self.pre_head_a(feat))

    def classify_concat(self, feat_v: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        return self.classifier_va_concat(torch.cat([feat_v, feat_a], dim=-1))

    def classify_gated(self, feat_v: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_net(torch.cat([feat_v, feat_a], dim=-1)))
        fused_feat = gate * feat_v + (1.0 - gate) * feat_a
        return self.classifier_va_gated(fused_feat)

    def classify_cross_attn(self, feat_v: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([feat_v, feat_a], dim=1)
        norm_tokens = self.cross_attn_norm(tokens)
        attn_tokens, _ = self.cross_attn(
            query=norm_tokens,
            key=norm_tokens,
            value=norm_tokens,
            need_weights=False,
        )
        fused_feat = self.cross_attn_post_norm(tokens + attn_tokens).mean(dim=1)
        return self.classifier_va_cross_attn(fused_feat)

    def classify_bilinear(self, feat_v: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        fused_feat = self.bilinear_v(feat_v) * self.bilinear_a(feat_a)
        return self.classifier_va_bilinear(fused_feat)

    def compute_fusion_logits_by_strategy(
        self,
        outputs,
        learned_alpha: Union[float, torch.Tensor],
        fusion_strategy: str,
        uncertainty_metric: str,
        uncertainty_temperature: float,
        fusion_backprop_mode: str = 'coupled',
    ) -> torch.Tensor:
        logits_v = outputs['logits_v']
        logits_a = outputs['logits_a']
        feat_v = outputs['feat_v']
        feat_a = outputs['feat_a']
        if fusion_backprop_mode == 'detached':
            logits_v = logits_v.detach()
            logits_a = logits_a.detach()
            feat_v = feat_v.detach()
            feat_a = feat_a.detach()

        if fusion_strategy == 'concat_fc':
            return self.classify_concat(feat_v, feat_a)
        if fusion_strategy == 'gated':
            return self.classify_gated(feat_v, feat_a)
        if fusion_strategy == 'cross_attn':
            return self.classify_cross_attn(feat_v, feat_a)
        if fusion_strategy == 'lowrank_bilinear':
            return self.classify_bilinear(feat_v, feat_a)

        return base.compute_fused_logits_by_strategy(
            logits_v,
            logits_a,
            learned_alpha=learned_alpha,
            fusion_strategy=fusion_strategy,
            uncertainty_metric=uncertainty_metric,
            uncertainty_temperature=uncertainty_temperature,
        )

    def fuse_logits(self, logits_v: torch.Tensor, logits_a: torch.Tensor, alpha_override: Optional[float] = None) -> torch.Tensor:
        alpha = torch.exp(self.audio_logit_scale)
        if alpha_override is not None:
            alpha = logits_v.new_tensor(alpha_override)
        return logits_v + alpha * logits_a

    def forward(self, image_tensor: torch.Tensor, audio_tensor: torch.Tensor):
        v_feat, decouple_loss = self.encode_vision(image_tensor)
        a_feat, audio_decouple_loss = self.encode_audio(audio_tensor)
        logits_v = self.classify_vision(v_feat)
        logits_a = self.classify_audio(a_feat)
        return {
            'feat_v': v_feat,
            'feat_a': a_feat,
            'logits_v': logits_v,
            'logits_a': logits_a,
            'logits_va_concat': self.classify_concat(v_feat, a_feat),
            'logits_va': self.fuse_logits(logits_v, logits_a),
            'loss_vce_decouple': decouple_loss + audio_decouple_loss,
            'loss_vce_decouple_v': decouple_loss,
            'loss_vce_decouple_a': audio_decouple_loss,
        }


def configure_trainable_params_vce(
    model: FusionClassifierVCE,
    audio_mode: str,
    audio_unfreeze_last_n_blocks: int,
    vision_mode: str,
    vision_unfreeze_last_n_layers: int,
):
    for p in model.parameters():
        p.requires_grad = False

    trainable_heads = [
        model.visual_concept_head,
        model.cls_proj,
        model.audio_proj,
        model.pre_head_v,
        model.pre_head_a,
        model.classifier_v,
        model.classifier_a,
        model.classifier_va_concat,
        model.gate_net,
        model.classifier_va_gated,
        model.cross_attn_norm,
        model.cross_attn,
        model.cross_attn_post_norm,
        model.classifier_va_cross_attn,
        model.bilinear_v,
        model.bilinear_a,
        model.classifier_va_bilinear,
    ]
    if getattr(model, 'use_audio_vce', False):
        trainable_heads.extend([model.audio_concept_head, model.audio_cls_proj])
    for module in trainable_heads:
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
                layers = vit_model.transformer.encoder.layer
                start_idx = max(0, len(layers) - vision_unfreeze_last_n_layers)
                for idx in range(start_idx, len(layers)):
                    for p in layers[idx].parameters():
                        p.requires_grad = True
                logger.info('vision partial finetune for vit: unfreeze last %d encoder layers + encoder_norm', len(layers) - start_idx)
            elif vision_mode == 'full':
                for name, p in vit_model.named_parameters():
                    if not name.startswith('head.'):
                        p.requires_grad = True
                logger.info('vision full finetune for vit enabled, unused classifier head kept frozen')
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


def get_modality_param_groups_vce(model) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    vision_params: List[torch.nn.Parameter] = []
    audio_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(('video_model', 'visual_concept_head', 'cls_proj', 'pre_head_v', 'classifier_v', 'classifier_va_concat')):
            vision_params.append(p)
        elif name.startswith(('imagebind_model', 'audio_proj', 'audio_concept_head', 'audio_cls_proj', 'pre_head_a', 'classifier_a', 'audio_logit_scale')):
            audio_params.append(p)
    return vision_params, audio_params


def _load_model_state_dict(checkpoint_path: str):
    if not checkpoint_path:
        return None
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'checkpoint 不存在: {checkpoint_path}')
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = state['model'] if isinstance(state, dict) and 'model' in state else state
    return {k.replace('module.', ''): v for k, v in state_dict.items()}


def maybe_load_partial_fusion_checkpoint(model: nn.Module, checkpoint_path: str, prefixes: Sequence[str], tag: str):
    if not checkpoint_path:
        return
    state_dict = _load_model_state_dict(checkpoint_path)
    assert state_dict is not None
    model_state = model.state_dict()
    filtered = {}
    for key, value in state_dict.items():
        if key not in model_state:
            continue
        if not any(key.startswith(prefix) for prefix in prefixes):
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            logger.info('[%s init] skip shape mismatch key=%s ckpt=%s model=%s',
                        tag, key, tuple(value.shape), tuple(model_state[key].shape))
            continue
        filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    logger.info('[%s init] checkpoint=%s | loaded=%d missing=%d unexpected=%d',
                tag, checkpoint_path, len(filtered), len(missing), len(unexpected))
    if missing:
        logger.info('[%s init] sample missing keys: %s', tag, missing[:10])
    if unexpected:
        logger.info('[%s init] sample unexpected keys: %s', tag, unexpected[:10])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='VCE-lite FG-CLIP/ViT + ImageBind Fusion Training')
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
    parser.add_argument('--init_vision_fusion_checkpoint', type=str, default='')
    parser.add_argument('--init_audio_fusion_checkpoint', type=str, default='')
    parser.add_argument('--vit_img_size', type=int, default=448)
    parser.add_argument('--name', type=str, default='FGCLIP_ImageBind_Fusion_VCE')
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
    parser.add_argument('--fusion_strategy', choices=['fixed_alpha', 'uncertainty_weighted', 'score_mean', 'concat_fc', 'confidence_select', 'gated', 'cross_attn', 'lowrank_bilinear'], default='score_mean')
    parser.add_argument('--fusion_backprop_mode', choices=['coupled', 'detached'], default='coupled')
    parser.add_argument('--uncertainty_metric', choices=['entropy', 'margin'], default='entropy')
    parser.add_argument('--uncertainty_temperature', type=float, default=1.0)
    parser.add_argument('--fusion_attention_heads', type=int, default=8)
    parser.add_argument('--bilinear_rank', type=int, default=512)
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
    parser.add_argument('--best_ckpt_metric', choices=['selection_score', 'fused_pair_acc', 'fused_then_audio'], default='selection_score')
    parser.add_argument('--no_save_checkpoint', action='store_true',
                        help='评估刷新 best 指标时不写 checkpoint 文件，只保留日志指标。')
    parser.add_argument('--eval_alpha_sweep', action='store_true')
    parser.add_argument('--eval_alpha_candidates', type=str, default='0.0,0.05,0.1,0.2,0.3,0.5,1.0')

    parser.add_argument('--vce_num_queries', type=int, default=5)
    parser.add_argument('--vce_num_heads', type=int, default=8)
    parser.add_argument('--vce_dropout', type=float, default=0.1)
    parser.add_argument('--vce_cls_residual_weight', type=float, default=0.5)
    parser.add_argument('--vce_decouple_weight', type=float, default=0.05)
    parser.add_argument('--vce_decouple_start_step', type=int, default=100)
    parser.add_argument('--vce_decouple_end_step', type=int, default=800)
    parser.add_argument('--use_audio_vce', action='store_true')
    parser.add_argument('--audio_vce_num_queries', type=int, default=4)
    parser.add_argument('--audio_vce_num_heads', type=int, default=8)
    parser.add_argument('--audio_vce_dropout', type=float, default=0.1)
    parser.add_argument('--audio_vce_cls_residual_weight', type=float, default=0.5)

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
        from models.modeling_ib import CONFIGS, VisionTransformer  # type: ignore[reportMissingImports]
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
    model = FusionClassifierVCE(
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
    base.maybe_load_audio_init_checkpoint(model, args.audio_checkpoint_path.strip())
    maybe_load_partial_fusion_checkpoint(
        model,
        args.init_vision_fusion_checkpoint.strip(),
        prefixes=['video_model.', 'visual_concept_head.', 'cls_proj.', 'pre_head_v.', 'classifier_v.', 'vision_prototypes'],
        tag='vision',
    )
    maybe_load_partial_fusion_checkpoint(
        model,
        args.init_audio_fusion_checkpoint.strip(),
        prefixes=['imagebind_model.', 'audio_proj.', 'audio_concept_head.', 'audio_cls_proj.', 'pre_head_a.', 'classifier_a.', 'audio_logit_scale', 'audio_prototypes'],
        tag='audio',
    )
    with torch.no_grad():
        init_alpha = max(args.audio_logit_alpha_init, 1e-6)
        model.audio_logit_scale.copy_(torch.log(torch.tensor(init_alpha, device=args.device)))

    configure_trainable_params_vce(
        model,
        audio_mode=args.audio_mode,
        audio_unfreeze_last_n_blocks=args.audio_unfreeze_last_n_blocks,
        vision_mode=args.vision_mode,
        vision_unfreeze_last_n_layers=args.vision_unfreeze_last_n_layers,
    )
    model._optimizer_type = args.optimizer_type
    model._optimizer_momentum = args.optimizer_momentum
    optimizer = base.build_optimizer(model, args.lr_head, args.lr_audio, args.lr_vision, args.weight_decay)
    vision_mod_params, audio_mod_params = get_modality_param_groups_vce(model)
    scheduler = base.get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.num_steps)
    ce_fct = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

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
    logger.info('  Fusion attention heads = %d | bilinear rank = %d', args.fusion_attention_heads, args.bilinear_rank)
    logger.info('  Audio encoder = ImageBind | Visual encoder = %s', args.video_encoder_type)
    logger.info('  VCE-lite = queries:%d heads:%d dropout:%.3f cls_residual:%.3f decouple:%.4f [%d,%d]',
                args.vce_num_queries, args.vce_num_heads, args.vce_dropout, args.vce_cls_residual_weight,
                args.vce_decouple_weight, args.vce_decouple_start_step, args.vce_decouple_end_step)
    logger.info('  Audio-VCE = %s | queries:%d heads:%d dropout:%.3f cls_residual:%.3f',
                args.use_audio_vce, args.audio_vce_num_queries, args.audio_vce_num_heads,
                args.audio_vce_dropout, args.audio_vce_cls_residual_weight)
    logger.info('  Optimizer = %s | momentum = %.3f | video_frames_per_clip = %d',
                args.optimizer_type, args.optimizer_momentum, base.get_video_sampling_frame_count(args))
    logger.info('  OGM lite = %s | OGM v2 = %s | OGM-GE base std = %.6f', args.use_ogm_lite, args.use_ogm_v2, args.ogm_ge_base_std)
    logger.info('  OGM ratio threshold = %.3f | audio_proto_loss_weight = %.3f | best_ckpt_audio_weight = %.3f',
                args.ogm_ratio_threshold, args.audio_proto_loss_weight, args.best_ckpt_audio_weight)
    logger.info('  Best checkpoint metric = %s', args.best_ckpt_metric)
    logger.info('  Save checkpoint = %s', not args.no_save_checkpoint)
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
            logits_va_train = model.compute_fusion_logits_by_strategy(
                outputs,
                learned_alpha=learned_alpha,
                fusion_strategy=args.fusion_strategy,
                uncertainty_metric=args.uncertainty_metric,
                uncertainty_temperature=args.uncertainty_temperature,
                fusion_backprop_mode=args.fusion_backprop_mode,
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
            vce_decouple_weight = base.get_progressive_weight(
                global_step=global_step,
                start_step=args.vce_decouple_start_step,
                end_step=args.vce_decouple_end_step,
                max_weight=args.vce_decouple_weight,
            )
            loss_vce_decouple = outputs.get('loss_vce_decouple', outputs['logits_v'].new_tensor(0.0))
            loss = (
                args.loss_weight_fused * loss_va
                + args.loss_weight_vision * loss_v
                + args.loss_weight_audio * loss_a
                + proto_weight * loss_proto_a
                + vce_decouple_weight * loss_vce_decouple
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
                    'train loss ===> total_avg:%.5f vision_weighted:%.5f audio_weighted:%.5f audio_proto_weighted:%.5f vce_decouple_weighted:%.5f raw_vce_decouple:%.5f',
                    losses.avg,
                    args.loss_weight_vision * loss_v.item(),
                    args.loss_weight_audio * loss_a.item(),
                    proto_weight * loss_proto_a.item(),
                    vce_decouple_weight * loss_vce_decouple.item(),
                    loss_vce_decouple.item(),
                )
                eval_metrics = base.evaluate(args, model, val_loader, image_processor, ib_data, global_step, failure_recorder)
                acc = float(eval_metrics.get('checkpoint_score', eval_metrics['selection_score']))
                best_fused_acc = max(best_fused_acc, float(eval_metrics['fused_pair_acc']))
                best_audio_acc = max(best_audio_acc, float(eval_metrics['audio_pair_acc']))
                if acc > best_acc:
                    best_acc = acc
                    best_step = global_step
                    no_improve = 0
                    base.save_checkpoint(args, model, optimizer, scheduler, best_acc, best_step, best_audio_acc=best_audio_acc, best_fused_acc=best_fused_acc)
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

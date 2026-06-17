#!/usr/bin/env python
# coding=utf-8

import argparse
import json
import os
import random
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

import train_imagebind_fgclip_fusion_baseline as base  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize OFM flow masks for one video.')
    parser.add_argument('--video_path', type=str, default='')
    parser.add_argument('--manifest_path', type=str, default='')
    parser.add_argument('--class_name', type=str, default='')
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--sample_count', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--flow_guide_root', type=str, required=True)
    parser.add_argument('--flow_meta_root', type=str, default='')
    parser.add_argument('--num_frames', type=int, default=4)
    parser.add_argument('--flow_mask_alpha', type=float, default=0.85)
    parser.add_argument('--flow_mask_mode', choices=['frame', 'video'], default='video')
    parser.add_argument('--flow_mask_gamma', type=float, default=1.0)
    parser.add_argument('--flow_mask_auto_gate', action='store_true')
    parser.add_argument('--flow_mask_area_thresh', type=float, default=0.55)
    parser.add_argument('--flow_mask_area_ratio_low', type=float, default=0.20)
    parser.add_argument('--flow_mask_area_ratio_high', type=float, default=0.45)
    parser.add_argument('--strict_guide_alignment', action='store_true')
    parser.add_argument('--make_contact_sheet', action='store_true')
    return parser.parse_args()


def sample_video_frames(video_path: str, num_frames: int):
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


def save_mask(mask_2d: torch.Tensor, out_path: str):
    arr = mask_2d.clamp(0.0, 1.0).cpu().numpy()
    Image.fromarray((arr * 255.0).astype(np.uint8), mode='L').save(out_path)


def save_overlay(img: Image.Image, mask_2d: torch.Tensor, out_path: str):
    np_img = np.asarray(img).astype(np.float32)
    h, w = np_img.shape[:2]
    mask = mask_2d.unsqueeze(0).unsqueeze(0)
    mask = torch.nn.functional.interpolate(mask, size=(h, w), mode='bilinear', align_corners=False)
    mask = mask.squeeze(0).squeeze(0).clamp(0.0, 1.0).cpu().numpy()
    heat = np.zeros_like(np_img)
    heat[..., 0] = mask * 255.0
    heat[..., 1] = (1.0 - mask) * 80.0
    overlay = np.clip(0.65 * np_img + 0.35 * heat, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(overlay).save(out_path)


def collect_video_paths_from_manifest(manifest_path: str, split: str, class_name: str):
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f'manifest not found: {manifest_path}')
    video_paths = []
    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = json.load(f) if manifest_path.endswith('.json') else None
    if reader is not None:
        raise ValueError('JSON manifest is not supported here.')

    import csv
    with open(manifest_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('split') != split:
                continue
            if row.get('modality') != 'image':
                continue
            if class_name and row.get('class_name') != class_name:
                continue
            path = row.get('path', '')
            if path.lower().endswith(tuple(base.VIDEO_EXT)):
                video_paths.append(path)
    return sorted(set(video_paths))


def make_contact_sheet(image_paths, out_path: str, thumb_size=(256, 256), num_cols: int = 4):
    if not image_paths:
        return
    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert('RGB')
        img.thumbnail(thumb_size)
        canvas = Image.new('RGB', thumb_size, (255, 255, 255))
        x = (thumb_size[0] - img.size[0]) // 2
        y = (thumb_size[1] - img.size[1]) // 2
        canvas.paste(img, (x, y))
        thumbs.append(canvas)

    num_cols = max(1, int(num_cols))
    num_rows = (len(thumbs) + num_cols - 1) // num_cols
    sheet = Image.new('RGB', (thumb_size[0] * num_cols, thumb_size[1] * num_rows), (240, 240, 240))
    for idx, thumb in enumerate(thumbs):
        row = idx // num_cols
        col = idx % num_cols
        sheet.paste(thumb, (col * thumb_size[0], row * thumb_size[1]))
    sheet.save(out_path)


def visualize_one_video(video_path: str, args, base_output_dir: str):
    safe_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(base_output_dir, safe_name)
    os.makedirs(output_dir, exist_ok=True)

    frames, sampled_indices = sample_video_frames(video_path, args.num_frames)
    recorder = base.FailureRecorder(os.path.join(output_dir, 'flow_mask_visualize_failed.tsv'))
    helper_args = SimpleNamespace(
        flow_guide_root=args.flow_guide_root,
        flow_meta_root=args.flow_meta_root,
        strict_guide_alignment=bool(args.strict_guide_alignment),
        flow_mask_alpha=float(args.flow_mask_alpha),
        flow_mask_mode=str(args.flow_mask_mode),
        flow_mask_gamma=float(args.flow_mask_gamma),
        flow_mask_auto_gate=bool(args.flow_mask_auto_gate),
        flow_mask_area_thresh=float(args.flow_mask_area_thresh),
        flow_mask_area_ratio_low=float(args.flow_mask_area_ratio_low),
        flow_mask_area_ratio_high=float(args.flow_mask_area_ratio_high),
    )

    guides = base._load_flow_guide_aligned(video_path, sampled_indices, helper_args, recorder)
    if guides is None:
        raise RuntimeError(f'failed to load aligned flow guide for {video_path}')

    masks = base._build_flow_masks(guides, helper_args)
    summary = {
        'video_path': video_path,
        'sampled_indices': sampled_indices,
        'frames': [],
    }
    contact_paths = []

    for t, img in enumerate(frames):
        frame_dir_name = f'frame_{t:02d}'
        effective_alpha = float(args.flow_mask_alpha)
        gate = 1.0
        area_ratio = None
        if args.flow_mask_auto_gate:
            gate, area_ratio = base._compute_area_gate(
                masks[t],
                area_thresh=args.flow_mask_area_thresh,
                area_ratio_low=args.flow_mask_area_ratio_low,
                area_ratio_high=args.flow_mask_area_ratio_high,
            )
            effective_alpha = 1.0 - gate * (1.0 - float(args.flow_mask_alpha))
        masked = base._apply_spatial_mask_to_pil(img, masks[t], effective_alpha)

        original_path = os.path.join(output_dir, f'{frame_dir_name}_orig.png')
        mask_path = os.path.join(output_dir, f'{frame_dir_name}_mask.png')
        masked_path = os.path.join(output_dir, f'{frame_dir_name}_masked.png')
        overlay_path = os.path.join(output_dir, f'{frame_dir_name}_overlay.png')

        img.save(original_path)
        save_mask(masks[t], mask_path)
        masked.save(masked_path)
        save_overlay(img, masks[t], overlay_path)
        contact_paths.append(overlay_path)

        summary['frames'].append({
            'frame_index': int(sampled_indices[t]),
            'orig': original_path,
            'mask': mask_path,
            'masked': masked_path,
            'overlay': overlay_path,
            'effective_alpha': float(effective_alpha),
            'gate': float(gate),
            'area_ratio': None if area_ratio is None else float(area_ratio),
        })

    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.make_contact_sheet:
        make_contact_sheet(contact_paths, os.path.join(output_dir, 'contact_sheet.png'))

    print(f'saved visualization to: {output_dir}')
    print(f'summary_json: {summary_path}')
    for item in summary['frames']:
        print(
            f"frame={item['frame_index']} gate={item['gate']:.3f} "
            f"alpha={item['effective_alpha']:.3f} area_ratio={item['area_ratio']}"
        )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.video_path:
        visualize_one_video(args.video_path, args, args.output_dir)
        return

    if not args.manifest_path:
        raise ValueError('需要提供 --video_path 或 --manifest_path')

    video_paths = collect_video_paths_from_manifest(args.manifest_path, args.split, args.class_name)
    if not video_paths:
        raise RuntimeError(f'no video paths found from manifest={args.manifest_path} split={args.split} class={args.class_name}')

    rng = random.Random(args.seed)
    rng.shuffle(video_paths)
    selected = video_paths[: max(1, int(args.sample_count))]
    class_label = args.class_name if args.class_name else 'ALL'
    print(f'selected_videos={len(selected)} from manifest={args.manifest_path} split={args.split} class={class_label}')
    for path in selected:
        print(f'video: {path}')
        visualize_one_video(path, args, args.output_dir)


if __name__ == '__main__':
    main()

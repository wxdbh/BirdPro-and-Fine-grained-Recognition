#!/usr/bin/env python
# coding=utf-8

import argparse
import csv
import hashlib
import os
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple


IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEO_EXT = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
AUDIO_EXT = ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac')


def _md5_score(cls_name: str, rec_id: str) -> float:
    key = f"{cls_name}/{rec_id}".encode('utf-8')
    return int(hashlib.md5(key).hexdigest(), 16) / (2 ** 128)


def _list_class_dirs(root: str) -> List[str]:
    skip_dirs = {'train', 'test', 'val', '__pycache__'}
    return sorted([
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and not d.startswith('.') and d not in skip_dirs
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


def _split_keys_legacy(cls_name: str, keys: Sequence[str], train_ratio: float) -> Tuple[List[str], List[str]]:
    keys = sorted(keys)
    if len(keys) <= 1:
        return list(keys), []
    target_val = max(1, round(len(keys) * (1.0 - train_ratio)))
    sorted_keys = sorted(keys, key=lambda k: _md5_score(cls_name, k))
    val_keys = sorted_keys[:target_val]
    train_keys = sorted_keys[target_val:]
    if not train_keys:
        train_keys = val_keys[:1]
        val_keys = val_keys[1:]
    return train_keys, val_keys


def _split_keys_balanced(
    cls_name: str,
    keys: Sequence[str],
    train_ratio: float,
    min_train: int,
    min_val: int,
    target_val: Optional[int] = None,
) -> Tuple[Optional[List[str]], Optional[List[str]], Optional[str]]:
    keys = sorted(keys)
    total = len(keys)
    if total == 0:
        return None, None, 'no_keys'
    if total < (min_train + min_val):
        return None, None, f'need_at_least_{min_train + min_val}_keys'

    sorted_keys = sorted(keys, key=lambda k: _md5_score(cls_name, k))
    if target_val is None or target_val <= 0:
        val_count = round(total * (1.0 - train_ratio))
    else:
        val_count = int(target_val)
    val_count = max(int(min_val), int(val_count))
    val_count = min(val_count, total - int(min_train))
    train_count = total - val_count

    if val_count < min_val or train_count < min_train:
        return None, None, f'cannot_satisfy_train{min_train}_val{min_val}'

    val_keys = sorted_keys[:val_count]
    train_keys = sorted_keys[val_count:]
    return train_keys, val_keys, None


def _safe_mean(values: Sequence[int]) -> float:
    return float(mean(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description='生成统一的 audio/video split manifest，防止泄露')
    parser.add_argument('--image_root', type=str, required=True)
    parser.add_argument('--audio_root', type=str, required=True)
    parser.add_argument('--output_csv', type=str, required=True)
    parser.add_argument('--seg_sep', type=str, default='_seg')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument(
        '--split_mode',
        choices=['audio_aware_balanced', 'legacy_independent'],
        default='audio_aware_balanced',
        help='audio_aware_balanced: 优先保证 audio 每类都有稳定 train/val 支撑；legacy_independent: 保留旧版按模态独立切分逻辑',
    )
    parser.add_argument('--min_audio_train_groups', type=int, default=6)
    parser.add_argument('--min_audio_val_groups', type=int, default=2)
    parser.add_argument(
        '--audio_val_target_groups',
        type=int,
        default=2,
        help='audio_aware_balanced 模式下每类目标 val audio group 数；<=0 表示按 train_ratio 自动算',
    )
    parser.add_argument('--min_image_train_groups', type=int, default=1)
    parser.add_argument('--min_image_val_groups', type=int, default=1)
    parser.add_argument(
        '--image_val_target_groups',
        type=int,
        default=0,
        help='audio_aware_balanced 模式下每类目标 val image group 数；<=0 表示按 train_ratio 自动算',
    )
    parser.add_argument(
        '--dropped_report_csv',
        type=str,
        default='',
        help='可选：输出被过滤类别的统计报告 CSV',
    )
    args = parser.parse_args()

    image_classes = set(_list_class_dirs(args.image_root))
    audio_classes = set(_list_class_dirs(args.audio_root))
    classes = sorted(image_classes & audio_classes)
    if not classes:
        raise ValueError('image_root 与 audio_root 没有共同类别目录')

    out_dir = os.path.dirname(args.output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dropped_rows = []
    kept_classes = []
    split_counts = defaultdict(int)
    group_stats = defaultdict(list)
    raw_audio_group_counts = []

    with open(args.output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['split', 'modality', 'class_name', 'group_id', 'path'],
        )
        writer.writeheader()

        for cls_name in classes:
            image_groups = _collect_grouped_files(os.path.join(args.image_root, cls_name), IMAGE_EXT + VIDEO_EXT, args.seg_sep)
            audio_groups = _collect_grouped_files(os.path.join(args.audio_root, cls_name), AUDIO_EXT, args.seg_sep)
            image_keys = list(image_groups.keys())
            audio_keys = list(audio_groups.keys())
            raw_audio_group_counts.append((cls_name, len(audio_keys)))

            if args.split_mode == 'legacy_independent':
                train_image_keys, val_image_keys = _split_keys_legacy(cls_name, image_keys, args.train_ratio)
                train_audio_keys, val_audio_keys = _split_keys_legacy(cls_name, audio_keys, args.train_ratio)
                skip_reason = None
            else:
                train_audio_keys, val_audio_keys, audio_reason = _split_keys_balanced(
                    cls_name,
                    audio_keys,
                    args.train_ratio,
                    min_train=args.min_audio_train_groups,
                    min_val=args.min_audio_val_groups,
                    target_val=args.audio_val_target_groups,
                )
                train_image_keys, val_image_keys, image_reason = _split_keys_balanced(
                    cls_name,
                    image_keys,
                    args.train_ratio,
                    min_train=args.min_image_train_groups,
                    min_val=args.min_image_val_groups,
                    target_val=args.image_val_target_groups if args.image_val_target_groups > 0 else None,
                )
                skip_reason = None
                if audio_reason is not None:
                    skip_reason = f'audio:{audio_reason}'
                elif image_reason is not None:
                    skip_reason = f'image:{image_reason}'

            if skip_reason is not None:
                dropped_rows.append({
                    'class_name': cls_name,
                    'reason': skip_reason,
                    'num_image_groups': len(image_keys),
                    'num_audio_groups': len(audio_keys),
                })
                continue

            assert train_image_keys is not None and val_image_keys is not None
            assert train_audio_keys is not None and val_audio_keys is not None
            kept_classes.append(cls_name)
            group_stats['train_image_groups'].append(len(train_image_keys))
            group_stats['val_image_groups'].append(len(val_image_keys))
            group_stats['train_audio_groups'].append(len(train_audio_keys))
            group_stats['val_audio_groups'].append(len(val_audio_keys))

            for split, keys, groups, modality in [
                ('train', train_image_keys, image_groups, 'image'),
                ('val', val_image_keys, image_groups, 'image'),
                ('train', train_audio_keys, audio_groups, 'audio'),
                ('val', val_audio_keys, audio_groups, 'audio'),
            ]:
                for key in keys:
                    split_counts[(split, modality)] += len(groups.get(key, []))
                    for path in sorted(groups.get(key, [])):
                        writer.writerow({
                            'split': split,
                            'modality': modality,
                            'class_name': cls_name,
                            'group_id': key,
                            'path': path,
                        })

    if args.dropped_report_csv:
        report_dir = os.path.dirname(args.dropped_report_csv)
        if report_dir:
            os.makedirs(report_dir, exist_ok=True)
        with open(args.dropped_report_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=['class_name', 'reason', 'num_image_groups', 'num_audio_groups'],
            )
            writer.writeheader()
            writer.writerows(dropped_rows)

    print(f'split_mode: {args.split_mode}')
    print(f'manifest saved to: {args.output_csv}')
    low_audio_classes = [(cls_name, n_audio) for cls_name, n_audio in raw_audio_group_counts if n_audio < 10]
    print(f'classes_with_audio_groups_lt_10: {len(low_audio_classes)} / {len(raw_audio_group_counts)}')
    if low_audio_classes:
        print('sample_audio_groups_lt_10:')
        for cls_name, n_audio in low_audio_classes[:20]:
            print(f'  {cls_name} | audio_groups={n_audio}')
    print(f'kept_classes: {len(kept_classes)} / {len(classes)}')
    print(f'dropped_classes: {len(dropped_rows)}')
    for key in [('train', 'image'), ('val', 'image'), ('train', 'audio'), ('val', 'audio')]:
        print(f'count[{key[0]}][{key[1]}]: {split_counts[key]}')
    if kept_classes:
        print(
            'group_stats: '
            f"train_image_mean={_safe_mean(group_stats['train_image_groups']):.2f}, "
            f"val_image_mean={_safe_mean(group_stats['val_image_groups']):.2f}, "
            f"train_audio_mean={_safe_mean(group_stats['train_audio_groups']):.2f}, "
            f"val_audio_mean={_safe_mean(group_stats['val_audio_groups']):.2f}"
        )
    if dropped_rows:
        print('sample_dropped_classes:')
        for row in dropped_rows[:20]:
            print(
                f"  {row['class_name']} | reason={row['reason']} | "
                f"image_groups={row['num_image_groups']} | audio_groups={row['num_audio_groups']}"
            )
    if args.dropped_report_csv:
        print(f'dropped_report_csv: {args.dropped_report_csv}')


if __name__ == '__main__':
    main()

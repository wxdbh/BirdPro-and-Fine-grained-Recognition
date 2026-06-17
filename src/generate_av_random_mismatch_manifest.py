#!/usr/bin/env python
# coding=utf-8

import argparse
import csv
import os
import random
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成随机类别错配的 AV manifest（通过重标 audio 的 class_name 实现跨模态语义错配）"
    )
    parser.add_argument("--input_csv", type=str, required=True, help="/public/home/cit_bohandeng/deeplearning/ImageBind-main/output_av_splits/av_train_val_manifest.csv")
    parser.add_argument("--output_csv", type=str, required=True, help="/public/home/cit_bohandeng/deeplearning/ImageBind-main/output_av_splits/av_train_val_mismatch_manifest.csv")
    parser.add_argument("--mapping_csv", type=str, default="", help="可选：保存类别错配置换表，便于论文复现与检查")
    parser.add_argument(
        "--apply_to",
        type=str,
        choices=["train", "val", "both"],
        default="train",
        help="在哪个 split 上应用类别错配，默认 train（推荐）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def build_derangement(labels: List[str], rng: random.Random) -> Dict[str, str]:
    if len(labels) < 2:
        raise ValueError("类别数少于 2，无法构造错配（无固定点置换）。")
    shuffled = list(labels)
    for _ in range(500):
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(labels, shuffled)):
            return {a: b for a, b in zip(labels, shuffled)}
    # Fallback: cyclic shift (deterministic, always derangement for n>=2)
    shuffled = labels[1:] + labels[:1]
    return {a: b for a, b in zip(labels, shuffled)}


def should_mismatch(split: str, apply_to: str) -> bool:
    if apply_to == "both":
        return split in {"train", "val"}
    return split == apply_to


def main() -> None:
    args = parse_args()
    if not os.path.isfile(args.input_csv):
        raise FileNotFoundError(f"input_csv 不存在: {args.input_csv}")

    rows: List[dict] = []
    classes = set()
    with open(args.input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"split", "modality", "class_name", "group_id", "path"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"输入 manifest 缺少必要列: {required_cols}")
        for row in reader:
            rows.append(row)
            cls = row.get("class_name", "")
            if cls:
                classes.add(cls)

    sorted_classes = sorted(classes)
    mapping = build_derangement(sorted_classes, random.Random(args.seed))

    out_rows: List[dict] = []
    changed_audio_rows = 0
    for row in rows:
        new_row = dict(row)
        split = (row.get("split") or "").strip()
        modality = (row.get("modality") or "").strip()
        cls = row.get("class_name", "")
        if modality == "audio" and should_mismatch(split, args.apply_to) and cls in mapping:
            new_row["class_name"] = mapping[cls]
            changed_audio_rows += 1
        out_rows.append(new_row)

    out_dir = os.path.dirname(args.output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "modality", "class_name", "group_id", "path"]
        )
        writer.writeheader()
        writer.writerows(out_rows)

    if args.mapping_csv:
        mapping_dir = os.path.dirname(args.mapping_csv)
        if mapping_dir:
            os.makedirs(mapping_dir, exist_ok=True)
        with open(args.mapping_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["source_class_name", "mismatched_class_name"]
            )
            writer.writeheader()
            for src in sorted_classes:
                writer.writerow({
                    "source_class_name": src,
                    "mismatched_class_name": mapping[src],
                })

    fixed_points = sum(1 for k, v in mapping.items() if k == v)
    print(f"input_csv: {args.input_csv}")
    print(f"output_csv: {args.output_csv}")
    print(f"seed: {args.seed}")
    print(f"apply_to: {args.apply_to}")
    if args.mapping_csv:
        print(f"mapping_csv: {args.mapping_csv}")
    print(f"num_classes: {len(sorted_classes)}")
    print(f"fixed_points: {fixed_points}")
    print(f"changed_audio_rows: {changed_audio_rows}")
    print("sample_mapping:")
    for idx, (src, dst) in enumerate(mapping.items()):
        if idx >= 10:
            break
        print(f"  {src} -> {dst}")


if __name__ == "__main__":
    main()

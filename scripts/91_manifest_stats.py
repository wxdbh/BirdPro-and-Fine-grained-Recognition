#!/usr/bin/env python3
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize train/val(test) sample counts from an AV manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("OFM_ACAF_VCE-main/manifests/av_train_val_manifest_audio_3_2.csv"),
        help="Path to manifest CSV.",
    )
    parser.add_argument(
        "--test-split-name",
        type=str,
        default="val",
        help="Which split should be treated as test when printing summary. Default: val",
    )
    parser.add_argument(
        "--max-train-videos-per-audio",
        type=int,
        default=4,
        help="Training-time cap used to compute effective train pair count. Default: 4",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    raw_rows = Counter()
    unique_paths = defaultdict(set)
    unique_groups = defaultdict(set)
    by_split_class = defaultdict(lambda: {"image": defaultdict(set), "audio": defaultdict(set)})

    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"split", "modality", "class_name", "group_id", "path"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest missing required fields. Found: {reader.fieldnames}")

        for row in reader:
            split = row["split"].strip()
            modality = row["modality"].strip()
            cls_name = row["class_name"].strip()
            group_id = row["group_id"].strip()
            path = row["path"].strip()
            if split not in {"train", "val", "test"}:
                continue
            if modality not in {"image", "audio"}:
                continue
            raw_rows[(split, modality)] += 1
            unique_paths[(split, modality)].add(path)
            unique_groups[(split, modality)].add((cls_name, group_id))
            by_split_class[(split, cls_name)][modality][group_id].add(path)

    class_only_pairs = Counter()
    effective_pairs = Counter()
    for (split, cls_name), payload in by_split_class.items():
        num_image_groups = len(payload["image"])
        num_audio_groups = len(payload["audio"])
        class_only_pairs[split] += num_image_groups * num_audio_groups
        if split == "train":
            effective_pairs[split] += min(num_image_groups, args.max_train_videos_per_audio) * num_audio_groups
        else:
            effective_pairs[split] += num_image_groups * num_audio_groups

    ordered_splits = [s for s in ("train", "val", "test") if any((s, m) in raw_rows for m in ("image", "audio"))]

    print(f"Manifest: {manifest_path}")
    print(f"Test split alias: {args.test_split_name}")
    print(f"Training pair cap: max_train_videos_per_audio={args.max_train_videos_per_audio}")
    print()
    print(
        "split\tvideo_rows\taudio_rows\tvideo_files\taudio_files\tvideo_groups\taudio_groups\tclass_only_pairs\teffective_pairs"
    )
    for split in ordered_splits:
        print(
            f"{split}\t"
            f"{raw_rows[(split, 'image')]}\t"
            f"{raw_rows[(split, 'audio')]}\t"
            f"{len(unique_paths[(split, 'image')])}\t"
            f"{len(unique_paths[(split, 'audio')])}\t"
            f"{len(unique_groups[(split, 'image')])}\t"
            f"{len(unique_groups[(split, 'audio')])}\t"
            f"{class_only_pairs[split]}\t"
            f"{effective_pairs[split]}"
        )

    alias = args.test_split_name
    if alias in ordered_splits:
        print()
        print("Summary")
        print(
            f"Train: video={len(unique_groups[('train', 'image')])}, "
            f"audio={len(unique_groups[('train', 'audio')])}, "
            f"pair={effective_pairs['train']}"
        )
        print(
            f"Test({alias}): video={len(unique_groups[(alias, 'image')])}, "
            f"audio={len(unique_groups[(alias, 'audio')])}, "
            f"pair={effective_pairs[alias]}"
        )


if __name__ == "__main__":
    main()

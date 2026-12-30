"""Check a media CSV against BirdPro.zip without extracting or decoding files."""

import argparse
import csv
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1] / "manifests" / "av_train_val_manifest_audio_3_2.csv"
)


def references(manifest):
    with manifest.open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != ["split", "modality", "class_name", "group_id", "path"]:
            raise ValueError("expected a media CSV, not a mapping or dropped-class report")
        for line, row in enumerate(reader, start=2):
            # Match relocate_manifest.py. A mismatch label may differ from the folder.
            parts = PurePosixPath(row["path"] or "").parts
            folder = {"image": "videos", "audio": "audio"}.get(row["modality"])
            if None in row or len(parts) < 3 or ".." in parts or parts[-3] != folder:
                raise ValueError(f"unexpected media path or row format at line {line}")
            media = PurePosixPath(*parts[-3:])
            yield folder, str(media)
            if folder == "videos":
                clip = PurePosixPath(media.parent.name, media.name)
                yield "flow", f"stream/flow_npy/{clip.with_suffix('.npy')}"
                yield "metadata", f"stream/flow_meta/{clip.with_suffix('.json')}"


def check(archive, manifest):
    with ZipFile(archive) as bundle:
        entries = Counter(item.filename for item in bundle.infolist() if not item.is_dir())
        total, found = Counter(), Counter()
        failed = 0
        for kind, name in references(manifest):
            total[kind] += 1
            if not entries[name]:
                problem = "missing"
            elif entries[name] > 1:
                problem = "duplicate"
            elif not bundle.getinfo(name).file_size:
                problem = "empty"
            else:
                found[kind] += 1
                continue
            failed += 1
            if failed <= 5:
                print(f"{problem}: {name}")
    if not total:
        raise ValueError("empty media manifest")
    for kind, count in total.items():
        print(f"{kind}: {found[kind]}/{count}")
    if failed:
        raise ValueError(f"{failed} failed references (showing up to five above)")
    print("All referenced paths are present. File contents were not read.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to BirdPro.zip")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Media CSV (default: the tracked audio_3_2 split)")
    args = parser.parse_args()
    try:
        check(args.archive, args.manifest)
    except (BadZipFile, OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

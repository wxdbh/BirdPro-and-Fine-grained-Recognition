"""Copy a BirdPro media manifest under a new data root without re-splitting."""

import argparse
import csv
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="One of the media CSVs in manifests/")
    parser.add_argument("--data-root", type=Path, required=True, help="Parent of videos/ and audio/")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the new CSV")
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")
    root = args.data_root.absolute()
    folders = {"image": "videos", "audio": "audio"}
    with args.manifest.open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != ["split", "modality", "class_name", "group_id", "path"]:
            parser.error("expected a media manifest, not a mapping or dropped-class report")
        fields = reader.fieldnames
        rows = list(reader)
        if not rows:
            parser.error("empty media manifest")
        for line, row in enumerate(rows, start=2):
            # Mismatched audio labels can differ from the physical class folder.
            parts = PurePosixPath(row["path"] or "").parts
            if (
                None in row or len(parts) < 3 or ".." in parts
                or parts[-3] != folders.get(row["modality"])
            ):
                parser.error(f"unexpected media path or row format at line {line}")
            row["path"] = str(root.joinpath(*parts[-3:]))

    dest = args.output_dir / args.manifest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    except FileExistsError:
        parser.error(f"refusing to overwrite {dest}")
    print(f"Wrote {len(rows)} rows to {dest} (paths only, media availability unchecked)")


if __name__ == "__main__":
    main()

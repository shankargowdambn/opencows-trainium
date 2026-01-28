from __future__ import annotations

import argparse
import csv
import io
import os
import tarfile
from typing import Iterable, Tuple


def _iter_manifest_rows(manifest_csv: str) -> Iterable[Tuple[str, int]]:
    """
    Manifest format: csv with headers at least [path,label]
    """
    with open(manifest_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row["path"], int(row["label"])


def build_shard(
    *,
    manifest_csv: str,
    out_tar: str,
    base_dir: str = "",
) -> str:
    """
    Builds a single WebDataset-compatible tar with paired:
      <key>.jpg
      <key>.cls
    """
    os.makedirs(os.path.dirname(out_tar) or ".", exist_ok=True)
    with tarfile.open(out_tar, "w") as tar:
        for i, (rel_path, label) in enumerate(_iter_manifest_rows(manifest_csv)):
            img_path = os.path.join(base_dir, rel_path) if base_dir else rel_path
            key = f"{i:09d}"

            # Add image
            with open(img_path, "rb") as f:
                data = f.read()
            img_info = tarfile.TarInfo(name=f"{key}.jpg")
            img_info.size = len(data)
            tar.addfile(img_info, io.BytesIO(data))

            # Add label
            cls_bytes = f"{label}\n".encode("utf-8")
            cls_info = tarfile.TarInfo(name=f"{key}.cls")
            cls_info.size = len(cls_bytes)
            tar.addfile(cls_info, io.BytesIO(cls_bytes))

    return out_tar


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="CSV manifest with columns: path,label")
    ap.add_argument("--out", required=True, help="Output .tar path")
    ap.add_argument("--base_dir", default="", help="Optional base dir prepended to manifest paths")
    args = ap.parse_args()
    print(build_shard(manifest_csv=args.manifest, out_tar=args.out, base_dir=args.base_dir))


if __name__ == "__main__":
    main()

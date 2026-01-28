import argparse
from typing import Any, Dict, Hashable

import torch

from gallery.versioning import load_gallery, save_gallery


def merge_galleries(*galleries: Dict[Hashable, Dict[str, Any]]) -> Dict[Hashable, Dict[str, Any]]:
    """
    Simple merge strategy:
    - Identity keys are merged; later galleries win on key collisions.
    """
    out: Dict[Hashable, Dict[str, Any]] = {}
    for g in galleries:
        out.update(g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True, help="Input gallery .pt files")
    ap.add_argument("--out_dir", required=True, help="Output directory for versioned gallery")
    ap.add_argument("--tag", default="gallery", help="Output file tag prefix")
    args = ap.parse_args()

    galleries = [load_gallery(p) for p in args.inputs]
    merged = merge_galleries(*galleries)
    out_path = save_gallery(merged, args.out_dir, tag=args.tag)
    print(out_path)


if __name__ == "__main__":
    main()

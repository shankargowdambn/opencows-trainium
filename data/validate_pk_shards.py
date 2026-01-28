import argparse
import collections
import sys
import tarfile


def validate_shard(path: str, P: int, K: int) -> bool:
    label_counts: dict[int, int] = collections.defaultdict(int)

    with tarfile.open(path, "r") as tar:
        for member in tar.getmembers():
            if member.name.endswith(".cls"):
                f = tar.extractfile(member)
                if f is None:
                    continue
                label = int(f.read().decode().strip())
                label_counts[label] += 1

    valid_ids = [lbl for lbl, cnt in label_counts.items() if cnt >= K]

    if len(valid_ids) < P:
        raise ValueError(
            f"Shard {path} invalid: needs >= {P} identities with >= {K} images, "
            f"found {len(valid_ids)}"
        )

    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--P", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    args = ap.parse_args()

    try:
        validate_shard(args.shard, args.P, args.K)
        print(f"OK: {args.shard}")
    except Exception as e:
        print(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()

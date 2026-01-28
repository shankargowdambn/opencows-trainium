import glob
import subprocess
import sys


P = 32
K = 16

shards = glob.glob("data/train/*.tar")
failed = False

for shard in shards:
    result = subprocess.call(
        [
            sys.executable,
            "data/validate_pk_shards.py",
            "--shard",
            shard,
            "--P",
            str(P),
            "--K",
            str(K),
        ]
    )
    if result != 0:
        failed = True

if failed:
    print("\nPK shard validation FAILED")
    sys.exit(1)
else:
    print("\nAll shards are PK-valid")

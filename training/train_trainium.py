import json
import os
import signal
import time
from datetime import datetime, timezone
from subprocess import call

import boto3
import torch
import torch.nn as nn
import torch.optim as optim
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import webdataset as wds

from config.load import load_config
from training.arcface import ArcFace
from training.git_utils import git_commit
from training.reproducibility import get_rng_state, seed_everything, set_rng_state
from training.utils import preprocess

s3 = boto3.client("s3")
stop = False

# PHASE 1.2 — Dataset & PK-Shard Validation (fail-fast)
assert (
    call(["python", "data/validate_all_shards.py"]) == 0
), "PK shard validation failed – aborting training"

# PHASE 1.3 — Determinism & Reproducibility (fixed seed)
SEED = 42
seed_everything(SEED)

cfg = load_config()

def sigterm_handler(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, sigterm_handler)

class Model(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = torch.hub.load("pytorch/vision", "resnet50", pretrained=False)
        self.backbone.fc = nn.Linear(2048, cfg.training.embed_dim)
        self.arc = ArcFace(
            cfg.training.embed_dim,
            num_classes,
            cfg.training.arcface.scale,
            cfg.training.arcface.margin,
        )

    def forward(self, x, labels):
        emb = nn.functional.normalize(self.backbone(x), dim=1)
        return self.arc(emb, labels), emb

def train(rank):
    device = xm.xla_device()

    P = cfg.training.P
    K = cfg.training.K
    BATCH_SIZE = P * K
    EPOCHS = cfg.training.epochs
    LR = cfg.training.learning_rate
    TRAIN_SHARDS = cfg.s3.train_shards
    S3_BUCKET = cfg.s3.bucket
    CHECKPOINTS_PREFIX = cfg.s3.checkpoints_prefix.rstrip("/")

    dataset = (
        wds.WebDataset(TRAIN_SHARDS)
        .decode("pil")
        .to_tuple("jpg", "cls")
        .map_tuple(preprocess, int)
        .batched(BATCH_SIZE)
    )
    loader = wds.WebLoader(dataset)
    model = Model(num_classes=1000).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    # PHASE 1.3 — Spot-resumable checkpointing
    ckpt_local_path = "/tmp/checkpoint.pt"
    ckpt_s3_key = f"{CHECKPOINTS_PREFIX}/latest.pt"

    start_epoch = 0
    if xm.is_master_ordinal():
        try:
            if not os.path.exists(ckpt_local_path):
                s3.download_file(S3_BUCKET, ckpt_s3_key, ckpt_local_path)
        except Exception:
            pass

    # Ensure all ranks wait for potential download.
    xm.rendezvous("ckpt_download")

    if os.path.exists(ckpt_local_path):
        ckpt = torch.load(ckpt_local_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        set_rng_state(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1

    # Training metadata log (S3)
    if xm.is_master_ordinal():
        run_id = datetime.now(timezone.utc).strftime("run-%Y%m%d")
        metadata_key = f"runs/{run_id}/metadata.json"
        cfg_dump = cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.dict()
        metadata = {
            "git_commit": git_commit(),
            "seed": SEED,
            "config": cfg_dump,
            "start_time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=metadata_key,
            Body=json.dumps(metadata, indent=2).encode("utf-8"),
            ContentType="application/json",
        )

    for epoch in range(start_epoch, EPOCHS):
        if stop:
            break
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.autocast("xla", dtype=torch.bfloat16):
                logits, _ = model(imgs, labels)
                loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            xm.optimizer_step(optimizer)
        xm.master_print(f"Epoch {epoch} done")

        if xm.is_master_ordinal():
            cfg_dump = cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.dict()
            checkpoint = {
                "epoch": epoch,
                "model": xm._maybe_convert_to_cpu(model.state_dict()),
                "optimizer": optimizer.state_dict(),
                "rng_state": get_rng_state(),
                "git_commit": git_commit(),
                "config": cfg_dump,
            }
            torch.save(checkpoint, ckpt_local_path)
            try:
                s3.upload_file(ckpt_local_path, S3_BUCKET, ckpt_s3_key)
            except Exception:
                pass

    if xm.is_master_ordinal():
        torch.save(model.state_dict(), "/tmp/final.pt")
        s3.upload_file("/tmp/final.pt", S3_BUCKET, "models/final.pt")

if cfg.trainium.multi_core:
    xmp.spawn(train, nprocs=8)
else:
    train(0)

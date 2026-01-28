import json
import threading

import boto3
import faiss
import torch


class GalleryStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.gallery = None
        self.index = None
        self.ids = None

    def load_from_s3(self, gallery_json_s3, faiss_s3):
        s3 = boto3.client("s3")
        bkt, key = gallery_json_s3.replace("s3://", "").split("/", 1)
        data = json.loads(s3.get_object(Bucket=bkt, Key=key)["Body"].read())

        embs, ids = [], []
        for cid, obj in data.items():
            embs.append(torch.tensor(obj["centroid"]))
            ids.append(cid)

        embs = torch.stack(embs).numpy().astype("float32")
        index = faiss.IndexHNSWFlat(embs.shape[1], 32)
        index.add(embs)

        with self.lock:
            self.index = index
            self.ids = ids
            self.gallery = data


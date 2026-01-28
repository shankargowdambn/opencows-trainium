from fastapi import FastAPI
import torch
from inference_service.core import infer_embedding
from inference_service.loaders import GalleryStore

app = FastAPI()
store = GalleryStore()


@app.on_event("startup")
def load():
    store.load_from_s3(
        "s3://opencows-gallery/current/gallery.json",
        "s3://opencows-gallery/current/faiss.index"
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer")
def infer(vec: list[float]):
    emb = torch.tensor(vec)
    return infer_embedding(
        emb,
        store.index,
        store.ids,
        threshold=0.63
    )


import grpc
from concurrent import futures
import torch
from inference_service.core import infer_embedding
from inference_service.loaders import GalleryStore
import inference_service.proto.infer_pb2 as pb2
import inference_service.proto.infer_pb2_grpc as pb2_grpc


class InferServicer(pb2_grpc.InferServiceServicer):
    def __init__(self):
        self.store = GalleryStore()
        self.store.load_from_s3(
            "s3://opencows-gallery/current/gallery.json",
            "s3://opencows-gallery/current/faiss.index"
        )

    def Infer(self, request, context):
        emb = torch.tensor(request.embedding)
        res = infer_embedding(
            emb, self.store.index, self.store.ids, threshold=0.63
        )
        # select the correct response message class from generated pb2 module
        for name in ("InferResponse", "InferReply", "InferResult", "Response"):
            cls = getattr(pb2, name, None)
            if cls is not None:
                return cls(**res)
        raise AttributeError(
            "No response message class found in inference_service.proto.infer_pb2; "
            "available: %s" % ", ".join([n for n in dir(pb2) if n[0].isupper()])
        )


server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
pb2_grpc.add_InferServiceServicer_to_server(InferServicer(), server)
server.add_insecure_port("[::]:50051")
server.start()
server.wait_for_termination()


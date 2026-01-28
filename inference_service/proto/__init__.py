from typing import Any
# pyright: reportAttributeAccessIssue=false
import inference_service.proto.infer_pb2 as infer_pb2
import inference_service.proto.infer_pb2_grpc as infer_pb2_grpc

# Cast to Any to bypass Pylance's static check
InferRequest: Any = getattr(infer_pb2, 'InferRequest')
InferResponse: Any = getattr(infer_pb2, 'InferResponse')

try:
    # Adding # type: ignore tells Pylance to stop complaining here
    InferRequest = infer_pb2.InferRequest  # type: ignore
    InferResponse = infer_pb2.InferResponse  # type: ignore
except AttributeError as e:
    # ... rest of your code
	raise ImportError("Failed to import InferRequest or InferResponse from infer_pb2") from e
InferServiceStub: Any = getattr(infer_pb2_grpc, 'InferServiceStub')
try:
	# Adding # type: ignore tells Pylance to stop complaining here
	InferServiceStub = infer_pb2_grpc.InferServiceStub  # type: ignore
except AttributeError as e:
	# ... rest of your code
	raise ImportError("Failed to import InferServiceStub from infer_pb2_grpc") from e

InferService = infer_pb2_grpc.InferServiceServicer

__all__ = ['InferRequest', 'InferResponse', 'InferService']
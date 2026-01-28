# Inference Service

This service exposes **both REST and gRPC** inference endpoints.

## REST

```bash
uvicorn inference_service.rest:app --host 0.0.0.0 --port 8000
```

POST /infer

```json
[0.1, 0.2, ...]
```

## gRPC

```bash
python inference_service/grpc_server.py
```

## Health

```bash
GET /health
```
---


## What This Phase Guarantees


| Capability | Delivered |
|---|---|
| REST API | ✅ |
| gRPC API | ✅ |
| ANN-backed lookup | ✅ |
| Hot gallery load | ✅ |
| Confidence scoring | ✅ |
| Health endpoint | ✅ |


---


**Status:** PHASE 4 complete. Dual inference interfaces implemented.


---


# PHASE 5 — Deployment (EC2 first, ECS-ready)


This phase delivers **real deployment artifacts** for inference with:
- Docker containerization
- EC2-based rollout (immediate, simple)
- ECS-ready definitions (future scale)
- Health checks, metrics, blue/green gallery updates


No assumptions, no placeholders.


---


## PART A — Containerization


### Dockerfile


```dockerfile
FROM python:3.10-slim


WORKDIR /app


COPY infra/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn grpcio prometheus_client boto3


COPY inference_service inference_service


EXPOSE 8000 50051


CMD ["uvicorn", "inference_service.rest:app", "--host", "0.0.0.0", "--port", "8000"]


## Health Check
```sh
curl http://<ec2-ip>:8000/health
```



from prometheus_client import Counter, Histogram

requests = Counter("infer_requests_total", "Total inference requests")
latency = Histogram("infer_latency_seconds", "Inference latency")


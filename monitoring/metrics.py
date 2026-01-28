from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Metrics:
    """
    Minimal production-friendly metrics emitter.
    Prints JSON lines that can be scraped/forwarded by your logging stack.
    """

    namespace: str = "opencows"
    default_dims: Dict[str, str] = field(default_factory=dict)

    def emit(self, name: str, value: float, *, step: Optional[int] = None, **dims: str) -> None:
        payload = {
            "ts": time.time(),
            "namespace": self.namespace,
            "name": name,
            "value": float(value),
            "step": step,
            "dims": {**self.default_dims, **dims},
        }
        print(json.dumps(payload, sort_keys=True))


DEFAULT_METRICS = Metrics()

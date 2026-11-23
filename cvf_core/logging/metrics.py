"""Internal logging-pipeline metrics.

Plain counters + a small latency ring buffer — no Prometheus dependency.
The API exposes these via ``GET /api/logs/metrics`` (Phase 3); the publisher
also logs a WARNING when a threshold trips so an operator sees trouble even
without the endpoint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from cvf_core.logging.sanitize import SanitizationStats


@dataclass
class PublisherMetrics:
    published: int = 0
    dropped: int = 0
    dropped_by_level: dict[str, int] = field(default_factory=dict)
    publish_failures: int = 0
    error_delivery_failures: int = 0
    batch_count: int = 0
    queue_high_watermark: int = 0
    # Publish latency (seconds), sampled per batch publish.
    latency_samples: list[float] = field(default_factory=list)
    latency_sample_cap: int = 1024
    started_at: float = field(default_factory=time.time)
    sanitization: SanitizationStats = field(default_factory=SanitizationStats)

    def record_dropped(self, level: str) -> None:
        self.dropped += 1
        self.dropped_by_level[level] = self.dropped_by_level.get(level, 0) + 1

    def record_latency(self, seconds: float) -> None:
        samples = self.latency_samples
        samples.append(seconds)
        if len(samples) > self.latency_sample_cap:
            del samples[: len(samples) - self.latency_sample_cap]

    def latency_percentile(self, pct: float) -> float | None:
        """p50/p99 over the sampled window; None when no samples yet."""
        if not self.latency_samples:
            return None
        ordered = sorted(self.latency_samples)
        idx = min(len(ordered) - 1, int(pct / 100.0 * len(ordered)))
        return ordered[idx]

    def snapshot(self, queue_depth: int) -> dict[str, Any]:
        return {
            "published": self.published,
            "dropped": self.dropped,
            "droppedByLevel": dict(self.dropped_by_level),
            "publishFailures": self.publish_failures,
            "errorDeliveryFailures": self.error_delivery_failures,
            "batchCount": self.batch_count,
            "queueDepth": queue_depth,
            "queueHighWatermark": self.queue_high_watermark,
            "publishLatencyMs": {
                "p50": _ms(self.latency_percentile(50)),
                "p99": _ms(self.latency_percentile(99)),
            },
            "sanitization": {
                "droppedKeys": self.sanitization.dropped_keys,
                "redactions": self.sanitization.redactions,
                "rejectedValues": self.sanitization.rejected_values,
            },
            "uptimeSeconds": round(time.time() - self.started_at, 1),
        }


def _ms(value: float | None) -> float | None:
    return None if value is None else round(value * 1000.0, 3)


__all__ = ["PublisherMetrics"]

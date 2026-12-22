from __future__ import annotations

from prometheus_client import REGISTRY, Counter, Histogram


def _get_or_create_counter(
    name: str, documentation: str, labelnames: tuple[str, ...]
) -> Counter:
    existing = REGISTRY._names_to_collectors.get(name)
    if existing is not None:
        return existing  # type: ignore[return-value]
    return Counter(name, documentation, labelnames)


def _get_or_create_histogram(
    name: str,
    documentation: str,
    labelnames: tuple[str, ...] = (),
    buckets: tuple[float, ...] = Histogram.DEFAULT_BUCKETS,
) -> Histogram:
    existing = REGISTRY._names_to_collectors.get(name)
    if existing is not None:
        return existing  # type: ignore[return-value]
    return Histogram(name, documentation, labelnames, buckets=buckets)


AGENT_REQUESTS_TOTAL = _get_or_create_counter(
    "agent_requests_total",
    "Total agent requests handled by worker and status",
    ("worker", "status"),
)

AGENT_STEP_DURATION_SECONDS = _get_or_create_histogram(
    "agent_step_duration_seconds",
    "Duration of individual agent loop steps in seconds",
    ("role",),
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

AGENT_TOOL_CALLS_TOTAL = _get_or_create_counter(
    "agent_tool_calls_total",
    "Total tool invocations by tool name, risk level, and status",
    ("tool_name", "risk_level", "status"),
)

AGENT_HITL_APPROVALS_TOTAL = _get_or_create_counter(
    "agent_hitl_approvals_total",
    "Total human-in-the-loop approval decisions",
    ("decision",),
)

AGENT_SECURITY_BLOCKS_TOTAL = _get_or_create_counter(
    "agent_security_blocks_total",
    "Total requests or tool calls blocked by SafetyGuard",
    ("category",),
)

AGENT_RAG_RETRIEVAL_SCORE = _get_or_create_histogram(
    "agent_rag_retrieval_score",
    "Similarity score of retrieved policy chunks",
    (),
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0),
)

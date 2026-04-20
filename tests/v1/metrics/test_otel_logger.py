# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.v1.metrics.otel_logger import _SPAN_NAME, OpenTelemetryStatLogger
from vllm.v1.metrics.stats import IterationStats, PrefixCacheStats, SchedulerStats


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeSpan:
    """Minimal OTel span substitute that records attribute and end() calls."""

    def __init__(self, name: str, attributes: dict):
        self.name = name
        self.attributes = dict(attributes)
        self.ended = False

    def end(self):
        self.ended = True


class FakeTracer:
    """Minimal OTel tracer substitute that collects FakeSpan instances."""

    def __init__(self):
        self.spans: list[FakeSpan] = []

    def start_span(self, name: str, *, attributes: dict | None = None, **_) -> FakeSpan:
        span = FakeSpan(name, attributes or {})
        self.spans.append(span)
        return span


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_vllm_config(endpoint: str | None = None) -> SimpleNamespace:
    """Minimal vllm_config containing only fields OpenTelemetryStatLogger reads."""
    obs = SimpleNamespace(otlp_traces_endpoint=endpoint)
    return SimpleNamespace(observability_config=obs)


def _install_fake_tracer(monkeypatch) -> FakeTracer:
    """Patch opentelemetry.trace.get_tracer to return a FakeTracer."""
    import opentelemetry.trace as otel_trace

    fake = FakeTracer()
    monkeypatch.setattr(otel_trace, "get_tracer", lambda *a, **kw: fake)
    return fake


# ---------------------------------------------------------------------------
# Disabled-path tests
# ---------------------------------------------------------------------------


def test_record_no_span_when_endpoint_not_configured():
    """_tracer is None and record() is a pure no-op when no endpoint is set."""
    logger = OpenTelemetryStatLogger(_make_vllm_config(endpoint=None))

    assert logger._tracer is None

    # None of these should raise.
    logger.record(SchedulerStats(), IterationStats())
    logger.record(SchedulerStats(), None)
    logger.record(None, IterationStats())
    logger.log()
    logger.log_engine_initialized()


def test_record_no_span_when_otel_unavailable(monkeypatch):
    """_tracer is None when opentelemetry-sdk is missing at import time."""
    import vllm.v1.metrics.otel_logger as mod

    monkeypatch.setattr(mod, "_OTEL_AVAILABLE", False)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )

    assert logger._tracer is None
    # record() must still be safe to call.
    logger.record(SchedulerStats(), IterationStats())


# ---------------------------------------------------------------------------
# Span-emission tests
# ---------------------------------------------------------------------------


def test_record_emits_span_with_correct_attributes(monkeypatch):
    """record() emits exactly one vllm.engine_step span with every expected attribute."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )

    sched = SchedulerStats(
        num_running_reqs=5,
        num_waiting_reqs=2,
        kv_cache_usage=0.35,
        prefix_cache_stats=PrefixCacheStats(requests=3, queries=120, hits=90),
    )
    it = IterationStats()
    it.num_generation_tokens = 12
    it.num_preempted_reqs = 1
    it.prompt_token_stats.computed = 700
    it.prompt_token_stats.local_cache_hit = 200
    it.prompt_token_stats.external_kv_transfer = 100
    it.prompt_token_stats.total = 1000

    logger.record(sched, it, engine_idx=0)

    assert len(fake.spans) == 1
    span = fake.spans[0]
    assert span.name == _SPAN_NAME

    attrs = span.attributes
    assert attrs["vllm.engine_index"] == 0
    assert attrs["vllm.num_running_reqs"] == 5
    assert attrs["vllm.num_waiting_reqs"] == 2
    assert attrs["vllm.kv_cache_usage"] == pytest.approx(0.35)
    # 90 hits / 120 queries = 0.75
    assert attrs["vllm.prefix_cache_hit_rate"] == pytest.approx(0.75)
    assert attrs["vllm.prefix_cache_queries"] == 120
    assert attrs["vllm.prefix_cache_hits"] == 90
    assert attrs["vllm.num_generation_tokens"] == 12
    assert attrs["vllm.num_preempted_reqs"] == 1
    assert attrs["vllm.prompt_tokens_computed"] == 700
    assert attrs["vllm.prompt_tokens_local_cache_hit"] == 200
    assert attrs["vllm.prompt_tokens_external_kv_transfer"] == 100
    assert attrs["vllm.prompt_tokens_total"] == 1000


def test_record_span_is_ended(monkeypatch):
    """span.end() must be called so the span is exported by BatchSpanProcessor."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )
    logger.record(SchedulerStats(), IterationStats(), engine_idx=0)

    assert len(fake.spans) == 1
    assert fake.spans[0].ended


def test_record_without_scheduler_stats_omits_scheduler_keys(monkeypatch):
    """Scheduler attributes are absent when scheduler_stats=None."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )
    logger.record(None, IterationStats(), engine_idx=0)

    assert len(fake.spans) == 1
    attrs = fake.spans[0].attributes
    assert "vllm.num_running_reqs" not in attrs
    assert "vllm.num_waiting_reqs" not in attrs
    assert "vllm.kv_cache_usage" not in attrs
    assert "vllm.prefix_cache_hit_rate" not in attrs
    assert "vllm.prefix_cache_queries" not in attrs
    assert "vllm.prefix_cache_hits" not in attrs
    # engine_index is always present.
    assert "vllm.engine_index" in attrs


def test_record_without_iteration_stats_omits_iteration_keys(monkeypatch):
    """Iteration attributes are absent when iteration_stats=None."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )
    logger.record(SchedulerStats(), None, engine_idx=0)

    assert len(fake.spans) == 1
    attrs = fake.spans[0].attributes
    assert "vllm.num_generation_tokens" not in attrs
    assert "vllm.num_preempted_reqs" not in attrs
    assert "vllm.prompt_tokens_computed" not in attrs
    assert "vllm.prompt_tokens_total" not in attrs
    # Scheduler attributes are present.
    assert "vllm.num_running_reqs" in attrs


# ---------------------------------------------------------------------------
# Rolling hit-rate tests
# ---------------------------------------------------------------------------


def test_rolling_hit_rate_accumulates_across_calls(monkeypatch):
    """Hit rate reflects the cumulative queries/hits over all prior record() calls."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )

    # Step 1: 100 queries, 50 hits → 50 %
    logger.record(
        SchedulerStats(
            prefix_cache_stats=PrefixCacheStats(requests=3, queries=100, hits=50)
        ),
        None,
        engine_idx=0,
    )
    assert fake.spans[-1].attributes["vllm.prefix_cache_hit_rate"] == pytest.approx(0.50)

    # Step 2: 100 queries, 90 hits → rolling (50+90)/(100+100) = 70 %
    logger.record(
        SchedulerStats(
            prefix_cache_stats=PrefixCacheStats(requests=3, queries=100, hits=90)
        ),
        None,
        engine_idx=0,
    )
    assert fake.spans[-1].attributes["vllm.prefix_cache_hit_rate"] == pytest.approx(0.70)

    # Step 3: 100 queries, 60 hits → rolling (50+90+60)/(300) = 200/300 ≈ 66.67 %
    logger.record(
        SchedulerStats(
            prefix_cache_stats=PrefixCacheStats(requests=3, queries=100, hits=60)
        ),
        None,
        engine_idx=0,
    )
    assert fake.spans[-1].attributes["vllm.prefix_cache_hit_rate"] == pytest.approx(
        200 / 300
    )


def test_rolling_hit_rate_is_independent_per_engine(monkeypatch):
    """Each engine index maintains its own independent CachingMetrics window."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0, 1],
    )

    # Feed hits only to engine 0.
    for _ in range(3):
        logger.record(
            SchedulerStats(
                prefix_cache_stats=PrefixCacheStats(requests=1, queries=100, hits=80)
            ),
            None,
            engine_idx=0,
        )

    # Engine 1 has never been observed: hit rate should be 0.0.
    logger.record(
        SchedulerStats(
            prefix_cache_stats=PrefixCacheStats(requests=1, queries=100, hits=0)
        ),
        None,
        engine_idx=1,
    )

    engine0_span = next(s for s in reversed(fake.spans) if s.attributes["vllm.engine_index"] == 0)
    engine1_span = next(s for s in reversed(fake.spans) if s.attributes["vllm.engine_index"] == 1)

    assert engine0_span.attributes["vllm.prefix_cache_hit_rate"] == pytest.approx(0.80)
    assert engine1_span.attributes["vllm.prefix_cache_hit_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------


def test_unexpected_engine_idx_emits_no_span(monkeypatch):
    """record() skips span emission and logs a warning for an unknown engine_idx."""
    fake = _install_fake_tracer(monkeypatch)

    logger = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )

    logger.record(SchedulerStats(), IterationStats(), engine_idx=99)

    assert len(fake.spans) == 0


def test_log_and_log_engine_initialized_are_no_ops(monkeypatch):
    """log() and log_engine_initialized() must not raise in either state."""
    _install_fake_tracer(monkeypatch)

    enabled = OpenTelemetryStatLogger(
        _make_vllm_config(endpoint="grpc://localhost:4317"),
        engine_indexes=[0],
    )
    enabled.log()
    enabled.log_engine_initialized()

    disabled = OpenTelemetryStatLogger(_make_vllm_config(endpoint=None))
    disabled.log()
    disabled.log_engine_initialized()


# ---------------------------------------------------------------------------
# Registration test
# ---------------------------------------------------------------------------


def test_logger_registers_as_aggregate_via_stat_loggers():
    """StatLoggerManager treats OpenTelemetryStatLogger as an AggregateStatLoggerBase,
    instantiating it directly rather than wrapping it in PerEngineStatLoggerAdapter."""
    from vllm.v1.metrics.loggers import (
        AggregateStatLoggerBase,
        PerEngineStatLoggerAdapter,
        PrometheusStatLogger,
        StatLoggerManager,
    )

    cfg = _make_vllm_config(endpoint=None)

    with patch.object(PrometheusStatLogger, "__init__", return_value=None):
        manager = StatLoggerManager(
            vllm_config=cfg,
            custom_stat_loggers=[OpenTelemetryStatLogger],
            enable_default_loggers=False,
        )

    otel_loggers = [
        lg for lg in manager.stat_loggers if isinstance(lg, OpenTelemetryStatLogger)
    ]
    assert len(otel_loggers) == 1, (
        "Expected exactly one OpenTelemetryStatLogger in stat_loggers"
    )

    otel_logger = otel_loggers[0]
    # Must be an AggregateStatLoggerBase, not a per-engine adapter.
    assert isinstance(otel_logger, AggregateStatLoggerBase)
    assert not isinstance(otel_logger, PerEngineStatLoggerAdapter)
    # engine_indexes defaults to [0] when StatLoggerManager uses a single engine.
    assert otel_logger.engine_indexes == [0]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""OpenTelemetry stat logger that emits one span per engine step.

The logger is a full no-op when ``otlp_traces_endpoint`` is not configured,
so it is safe to register unconditionally.

Registration
------------
Pass the class (not an instance) in the ``stat_loggers`` list::

    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.metrics.otel_logger import OpenTelemetryStatLogger

    engine = LLMEngine(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=True,
        stat_loggers=[OpenTelemetryStatLogger],
    )

Configuration
-------------
The only required setting is the OTLP endpoint, which already exists in
``ObservabilityConfig``::

    # CLI
    --otlp-traces-endpoint grpc://collector:4317

    # Python
    vllm_config.observability_config.otlp_traces_endpoint = "grpc://collector:4317"

The exporter protocol is selected via the standard env var::

    OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=grpc          # default
    OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf

Throughput note
---------------
Each engine step produces one span.  On high-throughput workloads the
``BatchSpanProcessor`` queue (default 2 048 spans) can fill up and silently
drop spans.  Tune via::

    OTEL_BSP_MAX_QUEUE_SIZE=8192
    OTEL_BSP_MAX_EXPORT_BATCH_SIZE=512
    OTEL_BSP_SCHEDULE_DELAY=100
"""

from typing import Any

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.metrics.loggers import AggregateStatLoggerBase
from vllm.v1.metrics.stats import (
    CachingMetrics,
    IterationStats,
    MultiModalCacheStats,
    SchedulerStats,
)

logger = init_logger(__name__)

try:
    from opentelemetry import trace as otel_trace
    _OTEL_AVAILABLE = True
except ImportError:
    _OTEL_AVAILABLE = False
    otel_trace = None  # type: ignore[assignment]

_SPAN_NAME = "vllm.engine_step"


class OpenTelemetryStatLogger(AggregateStatLoggerBase):
    """Emits one OpenTelemetry span per engine step with scheduler and
    iteration stats attached as span attributes.

    Disabled entirely (all methods are no-ops) when either:
    - ``vllm_config.observability_config.otlp_traces_endpoint`` is ``None``, or
    - the ``opentelemetry-sdk`` package is not installed.

    The logger obtains a tracer from the process-global ``TracerProvider``
    that ``LLMEngine.__init__`` already configured via
    ``vllm.tracing.init_tracer``.  It does **not** create a second provider.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_indexes: list[int] | None = None,
    ):
        if engine_indexes is None:
            engine_indexes = [0]
        self.engine_indexes = engine_indexes

        self._tracer: Any = None

        endpoint = vllm_config.observability_config.otlp_traces_endpoint
        if endpoint is None:
            logger.debug(
                "OpenTelemetryStatLogger: no OTLP endpoint configured, "
                "record() calls will be no-ops."
            )
            return

        if not _OTEL_AVAILABLE:
            logger.warning(
                "OpenTelemetryStatLogger: opentelemetry-sdk is not "
                "installed; engine-step spans will not be exported."
            )
            return

        # LLMEngine.__init__ calls vllm.tracing.init_tracer() before
        # StatLoggerManager (and therefore before this __init__) runs, so
        # the TracerProvider is already configured at this point.
        self._tracer = otel_trace.get_tracer("vllm.metrics")
        logger.debug(
            "OpenTelemetryStatLogger: exporting engine-step spans to %s",
            endpoint,
        )

        # One rolling prefix-cache hit-rate window per engine index.
        # Mirrors the pattern in LoggingStatLogger.prefix_caching_metrics.
        self._prefix_caching_metrics: dict[int, CachingMetrics] = {
            idx: CachingMetrics() for idx in engine_indexes
        }

    # ------------------------------------------------------------------
    # AggregateStatLoggerBase interface
    # ------------------------------------------------------------------

    def record(
        self,
        scheduler_stats: SchedulerStats | None,
        iteration_stats: IterationStats | None,
        mm_cache_stats: MultiModalCacheStats | None = None,
        engine_idx: int = 0,
    ):
        """Emit a single span carrying all available step metrics.

        Returns immediately when the logger is disabled (no-op path has
        zero allocations after the ``self._tracer is None`` check).
        """
        if self._tracer is None:
            return

        if engine_idx not in self.engine_indexes:
            logger.warning(
                "OpenTelemetryStatLogger: unexpected engine_idx %d", engine_idx
            )
            return

        # OTel attribute values must be bool | int | float | str (or
        # homogeneous sequences thereof).  We build the dict incrementally
        # so that missing stats objects are simply absent from the span
        # rather than causing a KeyError.
        attributes: dict[str, int | float | str | bool] = {
            "vllm.engine_index": engine_idx,
        }

        if scheduler_stats is not None:
            self._prefix_caching_metrics[engine_idx].observe(
                scheduler_stats.prefix_cache_stats
            )
            hit_rate = self._prefix_caching_metrics[engine_idx].hit_rate

            attributes.update({
                "vllm.num_running_reqs": scheduler_stats.num_running_reqs,
                "vllm.num_waiting_reqs": scheduler_stats.num_waiting_reqs,
                "vllm.kv_cache_usage": scheduler_stats.kv_cache_usage,
                # Rolling hit rate over the last 1 000 requests (same
                # window as LoggingStatLogger's "Prefix cache hit rate").
                "vllm.prefix_cache_hit_rate": hit_rate,
                # Step-local raw counts for downstream aggregation.
                "vllm.prefix_cache_queries": (
                    scheduler_stats.prefix_cache_stats.queries
                ),
                "vllm.prefix_cache_hits": (
                    scheduler_stats.prefix_cache_stats.hits
                ),
            })

        if iteration_stats is not None:
            pt = iteration_stats.prompt_token_stats
            attributes.update({
                "vllm.num_generation_tokens": (
                    iteration_stats.num_generation_tokens
                ),
                "vllm.num_preempted_reqs": iteration_stats.num_preempted_reqs,
                # prompt_token_stats breakdown matches PromptTokenStats fields.
                "vllm.prompt_tokens_computed": pt.computed,
                "vllm.prompt_tokens_local_cache_hit": pt.local_cache_hit,
                "vllm.prompt_tokens_external_kv_transfer": (
                    pt.external_kv_transfer
                ),
                "vllm.prompt_tokens_total": pt.total,
            })

        span = self._tracer.start_span(_SPAN_NAME, attributes=attributes)
        span.end()

    def log(self):
        # Spans are emitted immediately in record(); nothing to flush here.
        pass

    def log_engine_initialized(self):
        pass

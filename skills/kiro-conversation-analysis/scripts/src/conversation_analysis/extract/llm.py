# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0

"""Strands agent factory with concurrency control for LLM extraction."""

import asyncio
import logging
import time
from dataclasses import dataclass, field

from pydantic import BaseModel
from strands import Agent
from strands.handlers.callback_handler import null_callback_handler
from strands.models.bedrock import BedrockModel

logger = logging.getLogger(__name__)


@dataclass
class AnalysisMetrics:
    """Tracks LLM usage metrics for the analysis pipeline itself."""

    model_id: str = ""
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    timed_out_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: int = 0
    call_details: list[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def avg_latency_ms(self) -> float:
        return (
            self.total_latency_ms / self.successful_calls
            if self.successful_calls
            else 0
        )

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "model_id": self.model_id,
            "total_calls": self.total_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "timed_out_calls": self.timed_out_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "avg_latency_ms": round(self.avg_latency_ms, 1),
        }


class ExtractionLLM:
    """Manages LLM calls with concurrency limiting and error handling."""

    def __init__(
        self, model_id: str, max_concurrency: int = 5, region: str | None = None
    ):
        self._model_id = model_id
        self._region = region
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.metrics = AnalysisMetrics(model_id=model_id)
        self._lock = asyncio.Lock()

    async def extract(
        self,
        prompt: str,
        output_model: type[BaseModel],
        timeout: float = 120.0,
    ) -> BaseModel | None:
        """Run a single structured extraction call.

        Returns the validated Pydantic model on success, None on failure.
        Failures are logged but do not raise — the pipeline continues.
        Accumulates token/latency metrics from each call.
        """
        async with self._semaphore:
            start_time = time.monotonic()
            try:
                model_kwargs = {"model_id": self._model_id}
                if self._region:
                    model_kwargs["region_name"] = self._region
                model = BedrockModel(**model_kwargs)
                agent = Agent(
                    model=model,
                    structured_output_model=output_model,
                    callback_handler=null_callback_handler,
                )
                result = await asyncio.wait_for(
                    asyncio.to_thread(agent, prompt),
                    timeout=timeout,
                )

                # Extract metrics from the result
                elapsed_ms = int((time.monotonic() - start_time) * 1000)
                usage = getattr(result, "metrics", None)
                input_tokens = 0
                output_tokens = 0
                latency_ms = elapsed_ms

                if usage:
                    accumulated = getattr(usage, "accumulated_usage", {})
                    if isinstance(accumulated, dict):
                        input_tokens = accumulated.get("inputTokens", 0)
                        output_tokens = accumulated.get("outputTokens", 0)
                    acc_metrics = getattr(usage, "accumulated_metrics", {})
                    if isinstance(acc_metrics, dict):
                        latency_ms = acc_metrics.get("latencyMs", elapsed_ms)

                async with self._lock:
                    self.metrics.total_calls += 1
                    self.metrics.successful_calls += 1
                    self.metrics.total_input_tokens += input_tokens
                    self.metrics.total_output_tokens += output_tokens
                    self.metrics.total_latency_ms += latency_ms

                return result.structured_output

            except asyncio.TimeoutError:
                async with self._lock:
                    self.metrics.total_calls += 1
                    self.metrics.timed_out_calls += 1
                logger.warning(
                    "LLM extraction timed out after %.1fs for model %s",
                    timeout,
                    output_model.__name__,
                )
                return None
            except Exception as exc:  # noqa: BLE001
                async with self._lock:
                    self.metrics.total_calls += 1
                    self.metrics.failed_calls += 1
                logger.error(
                    "LLM extraction failed for model %s: %s",
                    output_model.__name__,
                    exc,
                )
                return None

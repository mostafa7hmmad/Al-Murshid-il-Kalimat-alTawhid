"""Resilient OpenAI-compatible LLM factory for Deploy.com (zai-org/glm-5.3-flash)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Type

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config.settings import Settings


logger = logging.getLogger("al_murshid_rag")

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought|thinking|reasoning)>.*?</(?:think|thought|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class ModelCircuitBreaker:
    """Cooldown tracker avoiding repeated stalls on quota-exhausted or unavailable endpoints."""

    def __init__(self) -> None:
        self._disabled_until: dict[str, float] = {}

    def is_available(self, endpoint_key: str) -> bool:
        return time.monotonic() >= self._disabled_until.get(endpoint_key, 0.0)

    def trip(self, endpoint_key: str, exc: Exception) -> None:
        msg = str(exc).upper()
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg:
            cooldown = 900.0
            self._disabled_until[endpoint_key] = time.monotonic() + cooldown
            logger.warning("Circuit breaker tripped for '%s' (cooldown=900s): %s", endpoint_key, str(exc)[:160])
        elif "401" in msg or "404" in msg:
            cooldown = 3600.0
            self._disabled_until[endpoint_key] = time.monotonic() + cooldown
            logger.warning("Circuit breaker tripped for '%s' (cooldown=3600s): %s", endpoint_key, str(exc)[:160])
        else:
            logger.warning("Transient error on '%s': %s", endpoint_key, str(exc)[:160])


_GLOBAL_CIRCUIT_BREAKER = ModelCircuitBreaker()


def _extract_json_payload(raw_text: str) -> str:
    """Clean thinking blocks and markdown fences, then extract the JSON object."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class ResilientStructuredLLM:
    """Structured-output runnable over OpenAI-compatible endpoints with JSON fallback & regional failover."""

    def __init__(
        self,
        candidates: list[dict[str, Any]],
        role: str,
        breaker: ModelCircuitBreaker | None = None,
    ) -> None:
        self.candidates = candidates
        self.role = role
        self.breaker = breaker or _GLOBAL_CIRCUIT_BREAKER
        self._clients: dict[str, ChatOpenAI] = {}
        for idx, cfg in enumerate(self.candidates):
            key = f"{cfg['model']}@{cfg['base_url']}#{idx}"
            extra_kwargs: dict[str, Any] = {}
            if "glm-5.3" in cfg["model"]:
                extra_kwargs["extra_body"] = {"reasoning_effort": "low"}
            self._clients[key] = ChatOpenAI(
                model=cfg["model"],
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                temperature=cfg.get("temperature", 0.0 if role == "query" else 0.2),
                timeout=cfg.get("timeout", 20 if role == "query" else 35),
                max_retries=0,
                **extra_kwargs,
            )

    def with_structured_output(
        self,
        schema: Type[BaseModel],
        method: str = "json_schema",
    ) -> RunnableLambda:
        """Return a Runnable invoking native structured output with robust JSON-parsing fallback."""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        structured_map = {
            k: client.with_structured_output(schema, method="json_schema")
            for k, client in self._clients.items()
        }

        def _invoke_single(key: str, prompt_value: Any) -> BaseModel:
            client = self._clients[key]
            # 1. Try native OpenAI-compatible structured output
            try:
                res = structured_map[key].invoke(prompt_value)
                if res is not None:
                    return res
            except Exception as native_exc:
                # If rate-limited/auth/server unavailable, re-raise immediately to trigger failover
                upper = str(native_exc).upper()
                if any(
                    code in upper
                    for code in ("429", "401", "404", "503", "504", "TIMEOUT", "TIMED OUT", "CONNECTION")
                ):
                    raise
                logger.info("Falling back to explicit JSON extraction on '%s': %s", key, str(native_exc)[:120])

            # 2. Explicit JSON-mode / JSON-instruction fallback for open-weight models
            messages = list(prompt_value.to_messages()) if hasattr(prompt_value, "to_messages") else list(prompt_value)
            json_instruction = SystemMessage(
                content=(
                    "CRITICAL OUTPUT FORMAT: Return ONLY a single valid JSON object matching this exact JSON Schema "
                    "(no markdown fences, no commentary, no <think> tags):\n"
                    f"{schema_json}"
                )
            )
            raw_msg = client.invoke([json_instruction, *messages])
            content = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
            json_str = _extract_json_payload(content)
            return schema.model_validate_json(json_str)

        def _invoke_with_fallback(prompt_value: Any) -> BaseModel:
            last_exc: Exception | None = None
            keys = list(self._clients.keys())
            for attempt in range(2):
                available = [k for k in keys if self.breaker.is_available(k)]
                ordered = available if available else keys
                for key in ordered:
                    try:
                        return _invoke_single(key, prompt_value)
                    except Exception as exc:
                        last_exc = exc
                        self.breaker.trip(key, exc)
                        continue
                if attempt == 0:
                    time.sleep(1.0)
            assert last_exc is not None
            raise last_exc

        return RunnableLambda(_invoke_with_fallback)


def _build_main_llm_candidates(
    settings: Settings,
    *,
    temperature: float,
    timeout: int,
) -> list[dict[str, Any]]:
    """Build primary and regional failover endpoint configs for the main LLM."""
    api_key = settings.generation_llm_api_key.strip()
    if not api_key:
        raise ValueError("GENERATION_LLM_API_KEY is not configured in .env.")
    candidates = [
        {
            "model": settings.generation_llm_model,
            "api_key": api_key,
            "base_url": settings.generation_llm_base_url,
            "temperature": temperature,
            "timeout": timeout,
        }
    ]
    if settings.generation_llm_fallback_base_url.strip():
        candidates.append({
            "model": settings.generation_llm_model,
            "api_key": api_key,
            "base_url": settings.generation_llm_fallback_base_url,
            "temperature": temperature,
            "timeout": timeout,
        })
    return candidates


def create_query_clarifier_llm(settings: Settings) -> ResilientStructuredLLM:
    """Create Query Understanding LLM using the main model (zai-org/glm-5.3-flash) with failover."""
    candidates = _build_main_llm_candidates(settings, temperature=0.0, timeout=20)
    return ResilientStructuredLLM(candidates=candidates, role="query")


def create_answer_generator_llm(settings: Settings) -> ResilientStructuredLLM:
    """Create Answer Generation LLM using the main model (zai-org/glm-5.3-flash) with failover."""
    candidates = _build_main_llm_candidates(settings, temperature=0.18, timeout=35)
    return ResilientStructuredLLM(candidates=candidates, role="generation")

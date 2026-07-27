"""Canonical MiniMax streaming transport used by ORBIT and experiments."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import contextvars
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
import os
import time
from typing import Any, Awaitable, Callable, Iterator

import httpx


logger = logging.getLogger(__name__)

TransportEventSink = Callable[[dict[str, Any]], Awaitable[None] | None]
_event_sink: contextvars.ContextVar[TransportEventSink | None] = contextvars.ContextVar(
    "orbit_minimax_event_sink", default=None
)


@dataclass(frozen=True)
class StreamCompletion:
    content: str
    assistant_message: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class MiniMaxGenerationResult:
    content: str
    assistant_message: dict[str, Any]
    metadata: dict[str, Any]
    error_type: str | None = None
    error_message: str | None = None


@contextmanager
def bind_minimax_event_sink(sink: TransportEventSink | None) -> Iterator[None]:
    """Bind a per-task event sink without leaking it across concurrent requests."""
    token = _event_sink.set(sink)
    try:
        yield
    finally:
        _event_sink.reset(token)


def minimax_api_host() -> str:
    return (
        "https://api.minimax.io"
        if os.getenv("MINIMAX_EN", "0") == "1"
        else "https://api.minimaxi.com"
    )


def minimax_chat_completions_url() -> str:
    return f"{minimax_api_host()}/v1/chat/completions"


def _merge_stream_text(buffer: str, value: str) -> str:
    if not value:
        return buffer
    if value.startswith(buffer):
        return value
    if buffer.endswith(value):
        return buffer
    return buffer + value


def _merge_reasoning_details(
    accumulated: dict[int, dict[str, Any]], details: list[Any]
) -> None:
    for position, raw_detail in enumerate(details):
        if not isinstance(raw_detail, dict):
            continue
        detail = deepcopy(raw_detail)
        raw_index = detail.get("index", position)
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            index = position
        previous = accumulated.get(index, {})
        value = detail.get("text") or detail.get("content")
        prior_value = previous.get("text") or previous.get("content")
        if isinstance(value, str):
            merged = _merge_stream_text(
                prior_value if isinstance(prior_value, str) else "", value
            )
            if "text" in detail or "content" not in detail:
                detail["text"] = merged
            else:
                detail["content"] = merged
        accumulated[index] = {**previous, **detail}


def _reasoning_from_details(details: list[dict[str, Any]]) -> str:
    return "".join(
        str(detail.get("text") or detail.get("content") or "")
        for detail in details
    )


async def _emit(
    event_type: str,
    *,
    sink: TransportEventSink | None,
    segment_kind: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    callback = sink or _event_sink.get()
    if callback is None:
        return
    event = {
        "event_type": event_type,
        "segment_kind": segment_kind,
        "monotonic_s": time.monotonic(),
        "metadata": metadata or {},
    }
    try:
        result = callback(event)
        if inspect.isawaitable(result):
            await result
    except Exception as exc:  # Event recording must not break the provider call.
        logger.warning("MiniMax event sink failed: %s", exc)


async def _progress_heartbeat(started: float, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=30.0)
        except TimeoutError:
            logger.info("MiniMax stream active elapsed_s=%.1f", time.monotonic() - started)


def _transport_error_type(exc: BaseException) -> str:
    if isinstance(exc, ImportError) and "socksio" in str(exc).lower():
        return "proxy_dependency_missing"
    if isinstance(exc, httpx.ConnectTimeout):
        return "connect_timeout"
    if isinstance(exc, httpx.ReadTimeout):
        return "read_timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return "rate_limited"
        return "http_5xx" if status >= 500 else "http_4xx"
    if isinstance(exc, (httpx.ReadError, httpx.RemoteProtocolError)):
        return "incomplete_stream"
    if isinstance(exc, httpx.TransportError):
        return "transport_error"
    if isinstance(exc, TimeoutError):
        return "request_timeout"
    return "provider_error"


def classify_empty_completion(metadata: dict[str, Any]) -> str:
    if metadata.get("error_type"):
        return str(metadata["error_type"])
    if metadata.get("finish_reason") == "length":
        return "token_exhausted"
    if metadata.get("stream_error") or not metadata.get("terminal_event_received"):
        return "incomplete_stream"
    return "empty_final"


def _completion_is_usable(completion: StreamCompletion) -> bool:
    metadata = completion.metadata
    return bool(completion.content) and bool(
        metadata.get("terminal_event_received")
    ) and metadata.get("finish_reason") != "length" and not metadata.get("error_type")


async def query_minimax_openai_stream_messages(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
    event_sink: TransportEventSink | None = None,
    segment_kind: str = "initial",
    expected_endpoint: str | None = None,
) -> StreamCompletion:
    """Return final content, preserved assistant state, and transport metadata."""
    api_key = os.getenv("MINIMAX_API_KEY", "").strip()
    endpoint = minimax_chat_completions_url()
    if expected_endpoint and endpoint != expected_endpoint:
        metadata = {
            "api_path": "openai_chat_completions_stream",
            "endpoint": endpoint,
            "expected_endpoint": expected_endpoint,
            "error_type": "endpoint_mismatch",
            "terminal_event_received": False,
            "final_content_received": False,
        }
        await _emit(
            "provider_failed",
            sink=event_sink,
            segment_kind=segment_kind,
            metadata=metadata,
        )
        return StreamCompletion("", {"role": "assistant", "content": ""}, metadata)
    if not api_key:
        metadata = {
            "api_path": "openai_chat_completions_stream",
            "endpoint": endpoint,
            "error_type": "missing_api_key",
            "terminal_event_received": False,
            "final_content_received": False,
        }
        await _emit(
            "provider_failed",
            sink=event_sink,
            segment_kind=segment_kind,
            metadata=metadata,
        )
        return StreamCompletion("", {"role": "assistant", "content": ""}, metadata)

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature if temperature > 0 else 0.1,
        "max_completion_tokens": max_tokens,
        "reasoning_split": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(
        connect=min(60.0, request_timeout_s),
        read=request_timeout_s,
        write=min(60.0, request_timeout_s),
        pool=min(60.0, request_timeout_s),
    )

    started = time.monotonic()
    stop = asyncio.Event()
    heartbeat = asyncio.create_task(_progress_heartbeat(started, stop))
    content = ""
    reasoning_content = ""
    reasoning_details: dict[int, dict[str, Any]] = {}
    event_count = 0
    malformed_events = 0
    first_event_s: float | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    base_resp: dict[str, Any] = {}
    response_id: str | None = None
    response_model: str | None = None
    response_created: int | None = None
    stream_error: str | None = None
    error_type: str | None = None
    reasoning_emitted = False
    content_emitted = False

    await _emit(
        "request_started",
        sink=event_sink,
        segment_kind=segment_kind,
        metadata={"endpoint": endpoint, "model": model, "max_tokens": max_tokens},
    )
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            async with client.stream(
                "POST", endpoint, headers=headers, json=payload
            ) as response:
                response.raise_for_status()
                await _emit(
                    "connected",
                    sink=event_sink,
                    segment_kind=segment_kind,
                    metadata={"endpoint": endpoint, "http_status": response.status_code},
                )
                try:
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw_event = line[5:].strip()
                        if not raw_event or raw_event == "[DONE]":
                            continue
                        event_count += 1
                        if first_event_s is None:
                            first_event_s = time.monotonic() - started
                        try:
                            event = json.loads(raw_event)
                        except json.JSONDecodeError:
                            malformed_events += 1
                            continue
                        if isinstance(event.get("usage"), dict):
                            usage = event["usage"]
                        if isinstance(event.get("base_resp"), dict):
                            base_resp = event["base_resp"]
                        if event.get("id") is not None:
                            response_id = str(event["id"])
                        if event.get("model") is not None:
                            response_model = str(event["model"])
                        if isinstance(event.get("created"), int):
                            response_created = event["created"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0] or {}
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or choice.get("message") or {}
                        value = delta.get("content")
                        if isinstance(value, str):
                            content = _merge_stream_text(content, value)
                            if value and not content_emitted:
                                content_emitted = True
                                await _emit(
                                    "final_content",
                                    sink=event_sink,
                                    segment_kind=segment_kind,
                                )
                        details = delta.get("reasoning_details")
                        if isinstance(details, list):
                            _merge_reasoning_details(reasoning_details, details)
                        reasoning_value = delta.get("reasoning_content")
                        if isinstance(reasoning_value, str):
                            reasoning_content = _merge_stream_text(
                                reasoning_content, reasoning_value
                            )
                        if (details or reasoning_value) and not reasoning_emitted:
                            reasoning_emitted = True
                            await _emit(
                                "reasoning",
                                sink=event_sink,
                                segment_kind=segment_kind,
                            )
                except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                    if event_count == 0:
                        raise
                    stream_error = f"{type(exc).__name__}: {exc}"
                    error_type = "incomplete_stream"
    except Exception as exc:
        error_type = _transport_error_type(exc)
        stream_error = f"{type(exc).__name__}: {exc}"
    finally:
        stop.set()
        await heartbeat

    if base_resp.get("status_code") not in (None, 0):
        error_type = "provider_error"
        stream_error = str(base_resp.get("status_msg") or "MiniMax returned an error")

    ordered_details = [reasoning_details[index] for index in sorted(reasoning_details)]
    reasoning = (
        _reasoning_from_details(ordered_details)
        if ordered_details
        else reasoning_content
    )
    final_content = content.strip()
    assistant_message: dict[str, Any] = {"role": "assistant", "content": final_content}
    if ordered_details:
        assistant_message["reasoning_details"] = ordered_details
    elif reasoning_content:
        assistant_message["reasoning_content"] = reasoning_content

    if not error_type:
        if finish_reason == "length":
            error_type = "token_exhausted"
        elif finish_reason is None:
            error_type = "incomplete_stream"
        elif not final_content:
            error_type = "empty_final"

    segment_complete = (
        bool(final_content)
        and finish_reason not in {None, "length"}
        and not error_type
    )
    metadata = {
        "api_path": "openai_chat_completions_stream",
        "endpoint": endpoint,
        "stream": True,
        "reasoning_split": True,
        "segment_kind": segment_kind,
        "max_completion_tokens": max_tokens,
        "first_event_s": first_event_s,
        "duration_s": time.monotonic() - started,
        "event_count": event_count,
        "malformed_events": malformed_events,
        "stream_error": stream_error,
        "error_type": error_type,
        "finish_reason": finish_reason,
        "terminal_event_received": finish_reason is not None,
        "final_content_received": bool(final_content),
        "usable_final_content": segment_complete,
        "response_id": response_id,
        "response_model": response_model,
        "response_created": response_created,
        "reasoning_content_len": len(reasoning),
        "content_len": len(final_content),
        "content_sha256": (
            hashlib.sha256(final_content.encode("utf-8")).hexdigest()
            if final_content
            else None
        ),
        "usage": usage,
        "base_resp": base_resp,
    }
    await _emit(
        "provider_completed" if segment_complete else "provider_incomplete",
        sink=event_sink,
        segment_kind=segment_kind,
        metadata=metadata,
    )
    return StreamCompletion(final_content, assistant_message, metadata)


async def query_minimax_openai_stream(
    system_prompt: str,
    question: str,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
    event_sink: TransportEventSink | None = None,
) -> tuple[str, dict[str, Any]]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    result = await query_minimax_openai_stream_messages(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        request_timeout_s=request_timeout_s,
        transport=transport,
        event_sink=event_sink,
    )
    return result.content, result.metadata


async def generate_minimax(
    system_prompt: str,
    question: str,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    request_timeout_s: float,
    max_retries: int = 1,
    continuation: bool = True,
    continuation_max_tokens: int = 8192,
    transport: httpx.AsyncBaseTransport | None = None,
    event_sink: TransportEventSink | None = None,
    expected_endpoint: str | None = None,
) -> MiniMaxGenerationResult:
    """Run a bounded initial stream and one final-only continuation when useful."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    attempts: list[dict[str, Any]] = []
    initial: StreamCompletion | None = None
    continuation_used = False
    for attempt in range(max(1, max_retries)):
        initial = await query_minimax_openai_stream_messages(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
            transport=transport,
            event_sink=event_sink,
            segment_kind="initial" if attempt == 0 else "transport_retry",
            expected_endpoint=expected_endpoint,
        )
        attempts.append(initial.metadata)
        if _completion_is_usable(initial):
            return MiniMaxGenerationResult(
                initial.content,
                initial.assistant_message,
                {"attempts": attempts, "continuation_used": False, **initial.metadata},
            )
        error_type = classify_empty_completion(initial.metadata)
        if error_type not in {
            "connect_timeout",
            "read_timeout",
            "request_timeout",
            "http_5xx",
            "rate_limited",
            "transport_error",
        }:
            break
        if attempt + 1 < max_retries:
            await asyncio.sleep(min(2**attempt, 4))

    assert initial is not None
    reasoning_len = int(initial.metadata.get("reasoning_content_len") or 0)
    if continuation and (reasoning_len > 0 or bool(initial.content)):
        continuation_used = True
        final_messages = [
            *messages,
            initial.assistant_message,
            {
                "role": "user",
                "content": (
                    "Return the pending final answer now. Do not restart the analysis. "
                    "Follow the original requested schema exactly, return no commentary "
                    "outside that schema, and ensure the payload is complete."
                ),
            },
        ]
        continued = await query_minimax_openai_stream_messages(
            final_messages,
            model=model,
            temperature=min(max(temperature, 0.1), 0.3),
            max_tokens=max(256, min(max_tokens, continuation_max_tokens)),
            request_timeout_s=request_timeout_s,
            transport=transport,
            event_sink=event_sink,
            segment_kind="finalization_continuation",
            expected_endpoint=expected_endpoint,
        )
        attempts.append(continued.metadata)
        if _completion_is_usable(continued):
            return MiniMaxGenerationResult(
                continued.content,
                continued.assistant_message,
                {"attempts": attempts, "continuation_used": True, **continued.metadata},
            )
        initial = continued

    error_type = classify_empty_completion(initial.metadata)
    return MiniMaxGenerationResult(
        "",
        initial.assistant_message,
        {
            "attempts": attempts,
            "continuation_used": continuation_used,
            **initial.metadata,
        },
        error_type=error_type,
        error_message=str(initial.metadata.get("stream_error") or error_type),
    )

"""Make Mistral's chat completions look like OpenAI's to the OpenAI SDK.

With ``reasoning_effort`` set, Mistral reasoning models (e.g. ``mistral-5-flash``)
return ``message.content`` (and streamed ``delta.content``) as a list of chunks::

    [{"type": "thinking", "thinking": [{"type": "text", "text": "..."}]},
     {"type": "text", "text": "final answer"}]

The OpenAI SDK and Honcho expect ``content`` to be a string, so ``parse()``
(structured output) fails and plain completions return a list. This httpx
transport rewrites the response body: text chunks are joined into ``content``
and thinking chunks go to ``reasoning_content``, which Honcho already reads as
thinking. Responses whose ``content`` is already a string pass through unchanged.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

MISTRAL_BASE_URL_PREFIX = "https://api.mistral.ai"


def is_mistral_base_url(base_url: str | None) -> bool:
    return bool(base_url) and str(base_url).startswith(MISTRAL_BASE_URL_PREFIX)


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, str):
        return chunk
    if not isinstance(chunk, dict):
        return ""
    if isinstance(chunk.get("text"), str):
        return chunk["text"]
    inner = chunk.get("thinking")
    if isinstance(inner, list):
        return "".join(_chunk_text(c) for c in inner)
    if isinstance(inner, str):
        return inner
    return ""


def _split_content(content: list[Any]) -> tuple[str, str]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for chunk in content:
        if isinstance(chunk, dict) and chunk.get("type") == "thinking":
            thinking_parts.append(_chunk_text(chunk))
        else:
            text_parts.append(_chunk_text(chunk))
    return "".join(text_parts), "".join(thinking_parts)


def _normalize_message(message: Any) -> None:
    if not isinstance(message, dict):
        return
    content = message.get("content")
    if not isinstance(content, list):
        return
    text, thinking = _split_content(content)
    message["content"] = text
    if thinking:
        existing = message.get("reasoning_content")
        message["reasoning_content"] = (existing or "") + thinking


def normalize_completion_payload(payload: Any) -> bool:
    """Normalize a chat.completion or chat.completion.chunk dict in place.

    Returns True if anything was changed.
    """
    if not isinstance(payload, dict):
        return False
    changed = False
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        for key in ("message", "delta"):
            msg = choice.get(key)
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                _normalize_message(msg)
                changed = True
    return changed


class _SSERewriteStream(httpx.AsyncByteStream):
    def __init__(self, inner: httpx.AsyncByteStream) -> None:
        self._inner = inner

    async def __aiter__(self) -> AsyncIterator[bytes]:
        buffer = b""
        async for raw in self._inner:
            buffer += raw
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                yield _rewrite_sse_line(line) + b"\n"
        if buffer:
            yield _rewrite_sse_line(buffer)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _rewrite_sse_line(line: bytes) -> bytes:
    stripped = line.rstrip(b"\r")
    if not stripped.startswith(b"data:"):
        return line
    data = stripped[5:].strip()
    if not data or data == b"[DONE]":
        return line
    try:
        payload = json.loads(data)
    except ValueError:
        return line
    if not normalize_completion_payload(payload):
        return line
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8")


class MistralCompatTransport(httpx.AsyncBaseTransport):
    """Wraps an httpx transport and normalizes Mistral chat completion bodies."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        is_chat = request.url.path.endswith("/chat/completions")
        if is_chat:
            # Raw bytes are rewritten line by line, so ask for an unencoded body.
            request.headers["accept-encoding"] = "identity"
        response = await self._inner.handle_async_request(request)
        if not is_chat:
            return response
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_SSERewriteStream(response.stream),  # pyright: ignore[reportArgumentType]
                extensions=response.extensions,
                request=request,
            )
        if "application/json" not in content_type:
            return response
        body = await response.aread()
        await response.aclose()
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        if payload is not None and normalize_completion_payload(payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = httpx.Headers(response.headers)
        headers.pop("content-encoding", None)
        headers.pop("transfer-encoding", None)
        headers["content-length"] = str(len(body))
        return httpx.Response(
            status_code=response.status_code,
            headers=headers,
            content=body,
            extensions=response.extensions,
            request=request,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def mistral_http_client() -> httpx.AsyncClient:
    """httpx client for AsyncOpenAI(http_client=...) pointed at Mistral."""
    return httpx.AsyncClient(
        transport=MistralCompatTransport(),
        timeout=httpx.Timeout(600.0, connect=10.0),
        follow_redirects=True,
    )

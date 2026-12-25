"""Stdlib OpenAI-compatible HTTP adapter for chat-completions + tool-image extension.

Design guarantees:
- Zero external HTTP dependencies (uses urllib.request).
- Never silently reorders tool messages unless client_sorted=True is explicitly requested.
- Preserves exact arrival order p, exact tool_call_ids, neutral filenames, and exact PNG bytes.
- Distinguishes capability rejection (unsupported / order_restricted) from execution errors
  (auth, 404, 5xx, network/timeout).
- Retries only transient transport/5xx errors; never cherry-picks valid or wrong model outputs.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..assets import get_assets_by_id
from ..cases import Case, build_neutral_messages
from ..constants import TOOL_NAME
from ..scoring import build_behavior_result_row, parse_color_answer

TOOL_DEFINITION = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "Read an image file and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the image file.",
                    }
                },
                "required": ["path"],
            },
        },
    }
]


def _encode_image_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def validate_extra_body(extra_body: dict[str, Any] | None) -> None:
    if extra_body is None:
        return
    if not isinstance(extra_body, dict):
        raise ValueError("--extra-body must be a JSON object")
    controlled = {"model", "messages", "tools", "temperature", "seed", "max_tokens",
                  "max_completion_tokens", "stream", "n", "tool_choice"}
    overlap = controlled.intersection(extra_body)
    if overlap:
        raise ValueError(f"--extra-body cannot override {', '.join(sorted(overlap))}")


def build_chat_completions_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int | None = 0,
    client_sorted: bool = False,
    extra_body: dict[str, Any] | None = None,
    include_tools: bool = True,
) -> dict[str, Any]:
    """Convert neutral messages into an OpenAI chat-completions + tool-image payload.

    By default (client_sorted=False), preserves exact arrival order, exact tool_call_id,
    exact neutral filenames, and exact PNG bytes.
    """
    validate_extra_body(extra_body)
    wire_messages: list[dict[str, Any]] = []
    tool_buffer: list[dict[str, Any]] = []
    call_order_ids: list[str] = []

    def _flush_tools() -> None:
        nonlocal tool_buffer
        if not tool_buffer:
            return
        if client_sorted and call_order_ids:
            by_id = {tm["tool_call_id"]: tm for tm in tool_buffer}
            ordered = [by_id[cid] for cid in call_order_ids if cid in by_id]
            # Append any unexpected extras in original order without dropping data
            seen = set(call_order_ids)
            extras = [tm for tm in tool_buffer if tm["tool_call_id"] not in seen]
            wire_messages.extend(ordered + extras)
        else:
            wire_messages.extend(tool_buffer)
        tool_buffer = []

    for msg in messages:
        role = msg["role"]
        if role == "tool":
            content_parts: list[dict[str, Any]] = []
            for block in msg.get("content", []):
                if block["type"] == "text":
                    content_parts.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image":
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": _encode_image_data_url(block["png_bytes"])},
                        }
                    )
            tool_buffer.append(
                {
                    "role": "tool",
                    "tool_call_id": msg["tool_call_id"],
                    "name": msg.get("name", TOOL_NAME),
                    "content": content_parts,
                }
            )
            continue

        _flush_tools()
        if role == "assistant" and msg.get("tool_calls"):
            call_order_ids = [tc["id"] for tc in msg["tool_calls"]]
            wire_tcs = []
            for tc in msg["tool_calls"]:
                args = tc["function"]["arguments"]
                args_str = args if isinstance(args, str) else json.dumps(args, separators=(",", ":"))
                wire_tcs.append(
                    {
                        "id": tc["id"],
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": args_str,
                        },
                    }
                )
            wire_messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": wire_tcs,
                }
            )
        else:
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for block in content:
                    if block["type"] == "text":
                        parts.append({"type": "text", "text": block["text"]})
                    elif block["type"] == "image":
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": _encode_image_data_url(block["png_bytes"])},
                            }
                        )
                wire_messages.append({"role": role, "content": parts})
            else:
                wire_messages.append({"role": role, "content": content})

    _flush_tools()

    payload: dict[str, Any] = {
        "model": model,
        "messages": wire_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if include_tools:
        payload["tools"] = TOOL_DEFINITION
    if seed is not None:
        payload["seed"] = seed
    if extra_body:
        payload.update(extra_body)
    return payload


def classify_http_error(http_status: int | None, body_text: str) -> tuple[str, str]:
    """Classify an HTTP error into (primary_status, reason).

    - Auth (401/403), missing model/route (404), server error (5xx), or network error -> request_error
    - 400/422 indicating tool result order requirement -> order_restricted
    - 400/422 indicating unsupported multimodal/image/array tool content -> unsupported
    """
    snippet = body_text.strip().replace("\n", " ")[:300]
    lower = snippet.lower()

    if http_status is None or http_status in (401, 403, 404, 408, 429) or http_status >= 500:
        return "request_error", f"http_{http_status}:{snippet}"

    if http_status in (400, 422):
        order_markers = (
            "tool_call_id order",
            "must match tool_calls order",
            "out of order",
            "out-of-order",
            "strict order",
            "expected tool_call_id",
            "order mismatch",
            "must follow tool call order",
        )
        if any(m in lower for m in order_markers):
            return "order_restricted", f"http_{http_status}:{snippet}"

        # A bad parameter (e.g. an invalid temperature) is a request error.
        # Only explicit capability rejections establish lack of support.
        modality = any(m in lower for m in ("image", "multimodal", "multi-modal", "vision"))
        tool_role = any(m in lower for m in ("tool message", "role 'tool'", 'role "tool"', "tool result"))
        rejected = any(m in lower for m in (
            "unsupported", "not supported", "does not support", "only supports text",
            "not allowed", "requires the rust frontend", "cannot contain",
        ))
        text_required = any(m in lower for m in (
            "content must be a string", "text only", "text-only", "expected a string",
        ))
        if (modality and rejected) or (tool_role and text_required):
            return "unsupported", f"http_{http_status}:{snippet}"

    return "request_error", f"http_{http_status}:{snippet}"


@dataclass
class HttpAttemptResult:
    http_status: int | None
    ok: bool
    final_text: str | None
    finish_reason: str | None
    error_class: str | None
    error_detail: str | None
    latency_ms: float
    raw_usage: dict[str, Any] | None = None
    has_reasoning_content: bool = False


class OpenAIHttpAdapter:
    """HTTP adapter for probing OpenAI-compatible chat-completions endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 0,
        timeout: float = 120.0,
        max_retries: int = 2,
        retry_backoff_s: float = 1.0,
        client_sorted: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.client_sorted = client_sorted
        self.extra_body = dict(extra_body or {})

        parsed = urllib.parse.urlparse(self.endpoint)
        is_loopback = parsed.hostname in ("127.0.0.1", "localhost", "::1")
        if is_loopback:
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    @property
    def adapter_name(self) -> str:
        return "http_openai_client_sorted" if self.client_sorted else "http_openai"

    def _post_json(self, payload: dict[str, Any]) -> HttpAttemptResult:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        t0 = time.monotonic()
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except urllib.error.HTTPError as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            err_cls, detail = classify_http_error(exc.code, err_body)
            return HttpAttemptResult(
                http_status=exc.code,
                ok=False,
                final_text=None,
                finish_reason=None,
                error_class=err_cls,
                error_detail=detail,
                latency_ms=latency_ms,
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            return HttpAttemptResult(
                http_status=None,
                ok=False,
                final_text=None,
                finish_reason=None,
                error_class="request_error",
                error_detail=f"transport_error:{type(exc).__name__}:{exc}",
                latency_ms=latency_ms,
            )

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return HttpAttemptResult(
                http_status=status,
                ok=False,
                final_text=None,
                finish_reason=None,
                error_class="request_error",
                error_detail=f"invalid_json_response:{exc}",
                latency_ms=latency_ms,
            )

        choices = data.get("choices") or []
        if not choices:
            return HttpAttemptResult(
                http_status=status,
                ok=False,
                final_text=None,
                finish_reason=None,
                error_class="request_error",
                error_detail="missing_choices_in_response",
                latency_ms=latency_ms,
            )

        choice0 = choices[0]
        msg = choice0.get("message") or {}
        final_text = msg.get("content")
        finish_reason = choice0.get("finish_reason")
        has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
        return HttpAttemptResult(
            http_status=status,
            ok=True,
            final_text=final_text if final_text is None else str(final_text),
            finish_reason=None if finish_reason is None else str(finish_reason),
            error_class=None,
            error_detail=None,
            latency_ms=latency_ms,
            raw_usage=data.get("usage"),
            has_reasoning_content=has_reasoning,
        )

    def send_with_transport_retries(
        self,
        payload: dict[str, Any],
        *,
        case_id: str,
        attempts_sink: list[dict[str, Any]] | None = None,
        attempts_file: Path | None = None,
    ) -> tuple[HttpAttemptResult, int]:
        """Send request, retrying ONLY transient transport/5xx errors (never model outputs)."""
        attempt_num = 0
        last_res: HttpAttemptResult | None = None
        while True:
            attempt_num += 1
            res = self._post_json(payload)
            last_res = res
            record = {
                "case_id": case_id,
                "attempt": attempt_num,
                "http_status": res.http_status,
                "ok": res.ok,
                "finish_reason": res.finish_reason,
                "error_class": res.error_class,
                "error_detail": res.error_detail,
                "latency_ms": res.latency_ms,
                "has_reasoning_content": res.has_reasoning_content,
            }
            if attempts_sink is not None:
                attempts_sink.append(record)
            if attempts_file is not None:
                with attempts_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            is_transient = (
                not res.ok
                and res.error_class == "request_error"
                and (res.http_status is None or res.http_status >= 500 or res.http_status in (408, 429))
            )
            if not is_transient or attempt_num > self.max_retries:
                return last_res, attempt_num
            time.sleep(self.retry_backoff_s * attempt_num)

    def run_capability_preflight(self) -> dict[str, Any]:
        """Run 4 lightweight capability checks before sending the benchmark suite."""
        assets = get_assets_by_id()
        red = assets["asset_0"]
        blue = assets["asset_1"]
        checks: dict[str, Any] = {}

        # 1. Single-image vision
        p1 = build_chat_completions_payload(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What color is this image? Answer with one color word."},
                        {"type": "image", "png_bytes": red.png_bytes},
                    ],
                }
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            extra_body=self.extra_body,
            include_tools=False,
        )
        r1, a1 = self.send_with_transport_retries(p1, case_id="preflight_single_image")
        checks["single_image_vision"] = {
            "ok": r1.ok,
            "http_status": r1.http_status,
            "finish_reason": r1.finish_reason,
            "error_class": r1.error_class,
            "error_detail": r1.error_detail,
            "attempts": a1,
        }

        # 2. Text-only tool result
        p2 = build_chat_completions_payload(
            model=self.model,
            messages=[
                {"role": "user", "content": "What color was returned for item_m4.png? Answer with one color word."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_pf_txt",
                            "type": "function",
                            "function": {"name": TOOL_NAME, "arguments": {"path": "item_m4.png"}},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_pf_txt",
                    "name": TOOL_NAME,
                    "content": [{"type": "text", "text": "red"}],
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            extra_body=self.extra_body,
        )
        r2, a2 = self.send_with_transport_retries(p2, case_id="preflight_text_tool")
        checks["text_only_tool"] = {
            "ok": r2.ok,
            "http_status": r2.http_status,
            "finish_reason": r2.finish_reason,
            "error_class": r2.error_class,
            "error_detail": r2.error_detail,
            "attempts": a2,
        }

        # 3. Single tool-image result
        p3 = build_chat_completions_payload(
            model=self.model,
            messages=[
                {"role": "user", "content": "What color is the image returned for item_m4.png? Answer with exactly one color word."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_pf_img1",
                            "type": "function",
                            "function": {"name": TOOL_NAME, "arguments": {"path": "item_m4.png"}},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_pf_img1",
                    "name": TOOL_NAME,
                    "content": [{"type": "image", "png_bytes": red.png_bytes}],
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            extra_body=self.extra_body,
        )
        r3, a3 = self.send_with_transport_retries(p3, case_id="preflight_single_tool_image")
        checks["single_tool_image"] = {
            "ok": r3.ok,
            "http_status": r3.http_status,
            "finish_reason": r3.finish_reason,
            "error_class": r3.error_class,
            "error_detail": r3.error_detail,
            "attempts": a3,
        }

        # 4. Two same-name parallel tool-image results (ordered + reversed)
        p4_ord = build_chat_completions_payload(
            model=self.model,
            messages=[
                {"role": "user", "content": "What color is the image returned for item_m4.png? Answer with exactly one color word."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_m4v9", "type": "function", "function": {"name": TOOL_NAME, "arguments": {"path": "item_m4.png"}}},
                        {"id": "call_b9k2", "type": "function", "function": {"name": TOOL_NAME, "arguments": {"path": "item_b9.png"}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_m4v9", "name": TOOL_NAME, "content": [{"type": "image", "png_bytes": red.png_bytes}]},
                {"role": "tool", "tool_call_id": "call_b9k2", "name": TOOL_NAME, "content": [{"type": "image", "png_bytes": blue.png_bytes}]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            client_sorted=self.client_sorted,
            extra_body=self.extra_body,
        )
        p4_rev = build_chat_completions_payload(
            model=self.model,
            messages=[
                {"role": "user", "content": "What color is the image returned for item_m4.png? Answer with exactly one color word."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_m4v9", "type": "function", "function": {"name": TOOL_NAME, "arguments": {"path": "item_m4.png"}}},
                        {"id": "call_b9k2", "type": "function", "function": {"name": TOOL_NAME, "arguments": {"path": "item_b9.png"}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_b9k2", "name": TOOL_NAME, "content": [{"type": "image", "png_bytes": blue.png_bytes}]},
                {"role": "tool", "tool_call_id": "call_m4v9", "name": TOOL_NAME, "content": [{"type": "image", "png_bytes": red.png_bytes}]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            client_sorted=self.client_sorted,
            extra_body=self.extra_body,
        )
        r4o, a4o = self.send_with_transport_retries(p4_ord, case_id="preflight_parallel_ordered")
        r4r, a4r = self.send_with_transport_retries(p4_rev, case_id="preflight_parallel_reversed")
        checks["two_same_name_tool_images_ordered"] = {
            "ok": r4o.ok,
            "http_status": r4o.http_status,
            "finish_reason": r4o.finish_reason,
            "error_class": r4o.error_class,
            "error_detail": r4o.error_detail,
            "attempts": a4o,
        }
        checks["two_same_name_tool_images_reversed"] = {
            "ok": r4r.ok,
            "http_status": r4r.http_status,
            "finish_reason": r4r.finish_reason,
            "error_class": r4r.error_class,
            "error_detail": r4r.error_detail,
            "attempts": a4r,
        }

        if r4o.ok and r4r.ok:
            overall = "supported"
        elif r4o.ok and not r4r.ok and r4r.error_class == "order_restricted":
            overall = "order_restricted"
        elif (r3.error_class == "unsupported") or (r4o.error_class == "unsupported") or (r4r.error_class == "unsupported"):
            overall = "unsupported"
        elif (r4r.error_class == "order_restricted") or (r4o.error_class == "order_restricted"):
            overall = "order_restricted"
        else:
            overall = "request_error"

        return {
            "request_format": "chat-completions + tool-image extension",
            "overall": overall,
            "checks": checks,
            "truncation_observed": any(
                (c.get("finish_reason") or "").lower() in ("length", "max_tokens")
                for c in checks.values()
            ),
        }

    def probe_case(
        self,
        *,
        run_id: str,
        case: Case,
        attempts_sink: list[dict[str, Any]] | None = None,
        attempts_file: Path | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a single behavior case over HTTP and return (result_row, sanitized_evidence)."""
        messages = build_neutral_messages(case)
        payload = build_chat_completions_payload(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
            client_sorted=self.client_sorted,
            extra_body=self.extra_body,
        )
        res, attempt_num = self.send_with_transport_retries(
            payload,
            case_id=case.case_id,
            attempts_sink=attempts_sink,
            attempts_file=attempts_file,
        )

        if not res.ok:
            status = res.error_class or "request_error"
            pred = None
            detail = res.error_detail
        else:
            assert case.expected_color is not None
            status, pred, detail = parse_color_answer(
                res.final_text, res.finish_reason, case.expected_color
            )

        evidence_ref = (
            f"failures/{case.case_id}.json"
            if status != "correct"
            else None
        )
        row = build_behavior_result_row(
            run_id=run_id,
            case=case,
            status=status,
            prediction=pred,
            finish_reason=res.finish_reason,
            attempt=attempt_num,
            failure_reason=detail,
            evidence_ref=evidence_ref,
        )
        evidence = {
            "case_id": case.case_id,
            "status": status,
            "expected": case.expected_color,
            "prediction": pred,
            "position_prediction": case.position_prediction if case.target_moved else None,
            "target_moved": case.target_moved,
            "finish_reason": res.finish_reason,
            "raw_final_text": res.final_text,
            "http_status": res.http_status,
            "error_detail": res.error_detail,
            "attempt": attempt_num,
            "latency_ms": res.latency_ms,
            "has_reasoning_content": res.has_reasoning_content,
            "client_sorted": self.client_sorted,
            "b": list(case.b),
            "p": list(case.p),
            "v": list(case.v),
            "t": case.t,
            "target_arrival": case.target_arrival,
        }
        return row, evidence

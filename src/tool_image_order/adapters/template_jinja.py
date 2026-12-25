"""Real Jinja2 chat_template inspection adapter.

Strictly distinguishes:
- evidence_level='template_only' (media_order=None): observes only rendered text / tokens;
  never pretends missing media_order is empty to claim end-to-end collision or pass.
- evidence_level='simulated': explicitly pairs a real Jinja template with a simulated
  media collector (e.g., arrival order) to demonstrate split-order behavior.
- evidence_level='processor': pairs a real Jinja template with a real media extractor callback.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from ..cases import Case
from ..trace import EvidenceLevel, Trace, summarize_messages_for_trace


def _to_jinja_messages(messages: list[dict[str, Any]], *, json_encode_arguments: bool = False) -> list[dict[str, Any]]:
    """Convert neutral messages into Hugging Face chat_template message dicts."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            tcs = []
            for tc in msg.get("tool_calls", []):
                args = tc["function"]["arguments"]
                if json_encode_arguments and not isinstance(args, str):
                    args = json.dumps(args, separators=(",", ":"))
                tcs.append(
                    {
                        "id": tc["id"],
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": args,
                        },
                    }
                )
            out.append({"role": "assistant", "content": "", "tool_calls": tcs})
        elif role == "tool":
            blocks = []
            for b in msg.get("content", []):
                if b["type"] == "text":
                    blocks.append({"type": "text", "text": b["text"]})
                elif b["type"] == "image":
                    blocks.append({"type": "image"})
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": msg["tool_call_id"],
                    "name": msg.get("name"),
                    "content": blocks,
                }
            )
    return out


class JinjaTemplateAdapter:
    """Render an actual chat_template.jinja file on neutral tool-image-order cases."""

    def __init__(
        self,
        template_path: str | Path,
        *,
        name: str | None = None,
        media_collector: Callable[[list[dict[str, Any]]], list[Any]] | None = None,
        evidence_level: EvidenceLevel | None = None,
        extra_template_kwargs: dict[str, Any] | None = None,
        json_encode_arguments: bool = False,
    ) -> None:
        try:
            from jinja2 import BaseLoader, Environment
            from jinja2.ext import Extension
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "JinjaTemplateAdapter requires jinja2. Install with `pip install 'tool-image-order[templates]'`."
            ) from exc

        class _GenerationExtension(Extension):
            """Pass-through support for HF chat_template {% generation %}...{% endgeneration %} blocks."""

            tags = {"generation"}

            def parse(self, parser: Any) -> Any:
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                from jinja2 import nodes

                return nodes.Scope(body, lineno=lineno)

        path = Path(template_path)
        self.template_path = path
        self.template_source = path.read_text(encoding="utf-8")
        self.template_digest = hashlib.sha256(self.template_source.encode("utf-8")).hexdigest()
        self.name = name or f"jinja:{path.name}"
        self.media_collector = media_collector
        self.extra_template_kwargs = dict(extra_template_kwargs or {})
        self.json_encode_arguments = json_encode_arguments

        if evidence_level is not None:
            self.evidence_level: EvidenceLevel = evidence_level
        elif media_collector is None:
            self.evidence_level = "template_only"
        else:
            self.evidence_level = "simulated"

        env = Environment(
            loader=BaseLoader(),
            autoescape=False,
            extensions=["jinja2.ext.loopcontrols", _GenerationExtension],
        )
        env.filters["tojson"] = lambda v, **kw: json.dumps(
            v,
            ensure_ascii=kw.get("ensure_ascii", False),
            sort_keys=kw.get("sort_keys", False),
            separators=tuple(kw["separators"]) if "separators" in kw else None,
        )
        env.globals["raise_exception"] = self._raise_template_error
        self._template = env.from_string(self.template_source)

    @staticmethod
    def _raise_template_error(msg: str) -> None:
        raise ValueError(f"Template error: {msg}")

    def run_case(self, case: Case, messages: list[dict[str, Any]]) -> Trace:
        jinja_msgs = _to_jinja_messages(
            messages, json_encode_arguments=self.json_encode_arguments
        )
        kwargs = {
            "messages": jinja_msgs,
            "add_generation_prompt": True,
            "bos_token": "",
            "eos_token": "",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": case.tool_name,
                        "description": "Read an image file and return its contents.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
        }
        kwargs.update(self.extra_template_kwargs)
        rendered_text = self._template.render(**kwargs)

        # Inspect strictly model-visible ID retention
        ids_in_rendered = [cid for cid in case.call_ids if cid in rendered_text]
        # Check whether any tool_call_id appears more than once (both in call and in result)
        ids_repeated = [cid for cid in case.call_ids if rendered_text.count(cid) >= 2]

        media_order = None
        if self.media_collector is not None:
            media_order = self.media_collector(messages)

        return Trace(
            case_id=case.case_id,
            adapter=self.name,
            evidence_level=self.evidence_level,
            observed_layer="chat_template" if media_order is None else "template_plus_media",
            rendered_text=rendered_text,
            media_order=media_order,
            binding_signals={
                "template_digest": self.template_digest,
                "visible_call_ids_in_calls": len(ids_in_rendered) == case.k,
                "visible_call_ids_repeated_in_results": ids_repeated,
                "drops_tool_call_id_in_results": len(ids_repeated) == 0,
            },
            messages_received_summary=summarize_messages_for_trace(messages),
            hidden_debug={"template_name": self.template_path.name},
        )

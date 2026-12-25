"""Five canonical synthetic adapters for positive and negative control verification.

All synthetic adapters are explicitly tagged with evidence_level='simulated' (or
'template_only' for template-only diagnostic control) so synthetic tests can never be
mistaken for real deployment evidence.
"""

from __future__ import annotations

import json
from typing import Any

from ..cases import Case
from ..trace import Trace, summarize_messages_for_trace


def _render_tool_calls_block(tool_calls: list[dict[str, Any]], *, include_id: bool) -> str:
    lines: list[str] = []
    for tc in tool_calls:
        args_json = json.dumps(tc["function"]["arguments"], sort_keys=True, separators=(",", ":"))
        if include_id:
            lines.append(f"<tool_call id={tc['id']}>{tc['function']['name']}({args_json})</tool_call>")
        else:
            lines.append(f"<tool_call>{tc['function']['name']}({args_json})</tool_call>")
    return "\n".join(lines)


def _extract_tool_text(tool_msg: dict[str, Any]) -> str | None:
    parts = [b["text"] for b in tool_msg.get("content", []) if b.get("type") == "text"]
    return "\n".join(parts) if parts else None


def _extract_tool_image(tool_msg: dict[str, Any]) -> dict[str, Any]:
    imgs = [b for b in tool_msg.get("content", []) if b.get("type") == "image"]
    if len(imgs) != 1:
        raise ValueError(f"Expected 1 image block per tool message, got {len(imgs)}")
    return imgs[0]


def _extract_filename_from_text(text: str | None) -> str | None:
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("File: "):
            return line[len("File: ") :].strip()
    return None


class SyntheticAdapter:
    """Deterministic synthetic pipeline simulator for validator self-testing."""

    def __init__(self, name: str) -> None:
        if name not in SYNTHETIC_ADAPTERS:
            raise ValueError(
                f"Unknown synthetic adapter {name!r}; expected one of {sorted(SYNTHETIC_ADAPTERS)}"
            )
        self.name = name

    @property
    def evidence_level(self) -> str:
        if self.name == "template-only":
            return "template_only"
        return "simulated"

    def run_case(self, case: Case, messages: list[dict[str, Any]]) -> Trace:
        user_msg = messages[0]
        asst_msg = messages[1]
        tool_msgs = messages[2:]
        tool_calls = asst_msg["tool_calls"]
        call_order_ids = [tc["id"] for tc in tool_calls]
        tool_by_id = {tm["tool_call_id"]: tm for tm in tool_msgs}
        reordered_tools = [tool_by_id[cid] for cid in call_order_ids]

        include_id = self.name == "keep-id"
        if self.name in ("reference", "split-order", "wrong-map", "template-only"):
            text_msgs = reordered_tools
        elif self.name in ("keep-id", "drop-id"):
            text_msgs = tool_msgs
        else:
            raise AssertionError(f"Unhandled synthetic adapter: {self.name}")

        if self.name == "reference":
            media_msgs = reordered_tools
        elif self.name in ("keep-id", "split-order", "drop-id"):
            media_msgs = tool_msgs
        elif self.name == "wrong-map":
            media_msgs = list(reordered_tools)
            if len(media_msgs) >= 2:
                media_msgs[0], media_msgs[1] = media_msgs[1], media_msgs[0]
        elif self.name == "template-only":
            media_msgs = None
        else:
            raise AssertionError(f"Unhandled synthetic adapter: {self.name}")

        parts = [
            f"<user>{user_msg['content']}</user>",
            "<assistant>\n" + _render_tool_calls_block(tool_calls, include_id=include_id) + "\n</assistant>",
        ]
        placeholders: list[dict[str, Any]] = []
        for slot_idx, tm in enumerate(text_msgs):
            txt = _extract_tool_text(tm)
            vis_fname = _extract_filename_from_text(txt)
            vis_cid = tm["tool_call_id"] if include_id else None
            header = f"<tool_response tool_call_id={vis_cid}>" if include_id else "<tool_response>"
            body = f"{txt}\n<image>" if txt else "<image>"
            parts.append(f"{header}{body}</tool_response>")
            placeholders.append(
                {
                    "slot": slot_idx,
                    "marker": "<image>",
                    "visible_call_id": vis_cid,
                    "visible_filename": vis_fname,
                    "media_index": slot_idx,
                }
            )

        rendered_text = "\n".join(parts)
        media_order = (
            None
            if media_msgs is None
            else [_extract_tool_image(tm) for tm in media_msgs]
        )

        return Trace(
            case_id=case.case_id,
            adapter=self.name,
            evidence_level=self.evidence_level,  # type: ignore[arg-type]
            observed_layer="chat_template" if self.name == "template-only" else "synthetic_pipeline",
            rendered_text=rendered_text,
            placeholders=placeholders,
            media_order=media_order,
            binding_signals={
                "visible_call_ids_in_calls": include_id,
                "visible_call_ids_in_results": [p["visible_call_id"] for p in placeholders],
                "visible_filenames_in_results": [p["visible_filename"] for p in placeholders],
                "reorders_text_to_call_order": self.name in ("reference", "split-order", "wrong-map", "template-only"),
                "reorders_media_to_call_order": (
                    None if media_msgs is None else self.name in ("reference", "wrong-map")
                ),
            },
            messages_received_summary=summarize_messages_for_trace(messages),
            hidden_debug={"synthetic": True, "adapter_mode": self.name},
        )


SYNTHETIC_ADAPTERS: frozenset[str] = frozenset(
    {"reference", "keep-id", "split-order", "drop-id", "wrong-map", "template-only"}
)


def get_synthetic_adapter(name: str) -> SyntheticAdapter:
    return SyntheticAdapter(name)

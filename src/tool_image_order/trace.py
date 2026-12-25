"""Standardized observation trace and canonical visible-input fingerprinting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from .assets import classify_image_bytes

EvidenceLevel = Literal["complete", "processor", "template_only", "http_only", "simulated"]


def normalize_media_item(item: Any) -> dict[str, Any]:
    """Normalize a media item (bytes, PIL Image, Asset, or dict) into a comparable record.

    Comparison uses decoded RGB SHA-256 so different container encodings of identical
    RGB pixels compare equal while hidden file paths or random UUIDs are excluded.
    """
    if isinstance(item, bytes):
        color, rgb_sha = classify_image_bytes(item)
        return {"color": color, "rgb_sha256": rgb_sha}

    if hasattr(item, "png_bytes") and hasattr(item, "rgb_sha256"):
        color, rgb_sha = classify_image_bytes(item.png_bytes)
        return {
            "asset_id": getattr(item, "asset_id", None),
            "color": color,
            "rgb_sha256": rgb_sha,
        }

    # PIL.Image.Image duck-typing
    if hasattr(item, "convert") and hasattr(item, "tobytes") and hasattr(item, "getextrema"):
        rgb_img = item.convert("RGB")
        extrema = rgb_img.getextrema()
        rgb_sha = hashlib.sha256(rgb_img.tobytes()).hexdigest()
        from .constants import PALETTE_RGB

        color = None
        if all(lo == hi for lo, hi in extrema):
            rgb = tuple(lo for lo, _ in extrema)
            for cname, expected_rgb in PALETTE_RGB.items():
                if rgb == expected_rgb:
                    color = cname
                    break
        return {"color": color, "rgb_sha256": rgb_sha}

    if isinstance(item, dict):
        if "png_bytes" in item and item["png_bytes"] is not None:
            color, rgb_sha = classify_image_bytes(item["png_bytes"])
            return {
                "asset_id": item.get("asset_id"),
                "color": color,
                "rgb_sha256": rgb_sha,
            }
        if "rgb_sha256" in item:
            return {
                "asset_id": item.get("asset_id"),
                "color": item.get("color"),
                "rgb_sha256": str(item["rgb_sha256"]),
            }
        raise ValueError(f"Media dict must contain 'png_bytes' or 'rgb_sha256': {sorted(item)}")

    raise TypeError(f"Unsupported media item type: {type(item).__name__}")


def compute_visible_fingerprint(
    *,
    rendered_text: str | None,
    rendered_tokens: list[int] | None,
    media_order: list[dict[str, Any]] | None,
    media_index_map: list[int] | None = None,
) -> str | None:
    """Compute canonical SHA-256 of strictly model-visible inputs.

    Excludes hidden request IDs, timestamps, file paths, image UUIDs, and debug metadata.
    Returns None if neither rendered text/tokens nor media_order is present.
    """
    if rendered_text is None and rendered_tokens is None and media_order is None:
        return None
    payload: dict[str, Any] = {
        "rendered_text": rendered_text,
        "rendered_tokens": rendered_tokens,
        "media_rgb_sha256": (
            None if media_order is None else [m["rgb_sha256"] for m in media_order]
        ),
        "media_index_map": media_index_map,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class Trace:
    """Model-visible execution trace captured at a specific pipeline layer."""

    case_id: str
    adapter: str
    evidence_level: EvidenceLevel
    observed_layer: str
    rendered_text: str | None = None
    rendered_tokens: list[int] | None = None
    placeholders: list[dict[str, Any]] | None = None
    media_order: list[dict[str, Any]] | None = None
    media_index_map: list[int] | None = None
    binding_signals: dict[str, Any] = field(default_factory=dict)
    messages_received_summary: list[dict[str, Any]] = field(default_factory=list)
    visible_fingerprint: str | None = None
    hidden_debug: dict[str, Any] = field(default_factory=dict)
    first_divergence: dict[str, Any] | None = None
    unsupported_reason: str | None = None
    order_restricted_reason: str | None = None

    def __post_init__(self) -> None:
        if self.media_order is not None:
            self.media_order = [normalize_media_item(m) for m in self.media_order]
        if self.visible_fingerprint is None:
            self.visible_fingerprint = compute_visible_fingerprint(
                rendered_text=self.rendered_text,
                rendered_tokens=self.rendered_tokens,
                media_order=self.media_order,
                media_index_map=self.media_index_map,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "adapter": self.adapter,
            "evidence_level": self.evidence_level,
            "observed_layer": self.observed_layer,
            "rendered_text": self.rendered_text,
            "rendered_tokens": self.rendered_tokens,
            "placeholders": self.placeholders,
            "media_order": self.media_order,
            "media_index_map": self.media_index_map,
            "binding_signals": self.binding_signals,
            "messages_received_summary": self.messages_received_summary,
            "visible_fingerprint": self.visible_fingerprint,
            "first_divergence": self.first_divergence,
            "unsupported_reason": self.unsupported_reason,
            "order_restricted_reason": self.order_restricted_reason,
            "hidden_debug": self.hidden_debug,
        }


def summarize_messages_for_trace(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce a sanitized summary of input messages without raw image byte blobs."""
    summary: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        entry: dict[str, Any] = {"role": role}
        if role == "assistant" and msg.get("tool_calls"):
            entry["tool_calls"] = [
                {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
                for tc in msg["tool_calls"]
            ]
        elif role == "tool":
            entry["tool_call_id"] = msg.get("tool_call_id")
            entry["name"] = msg.get("name")
            blocks = []
            for block in msg.get("content", []):
                if block.get("type") == "text":
                    blocks.append({"type": "text", "text": block.get("text")})
                elif block.get("type") == "image":
                    blocks.append(
                        {
                            "type": "image",
                            "asset_id": block.get("asset_id"),
                            "rgb_sha256": block.get("rgb_sha256"),
                        }
                    )
            entry["content"] = blocks
        else:
            entry["content"] = msg.get("content")
        summary.append(entry)
    return summary

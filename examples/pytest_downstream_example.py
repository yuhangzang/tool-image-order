"""Copy-pasteable pytest regression example for model processor or serving engine repos.

Run with:
    pytest examples/pytest_downstream_example.py
"""

from __future__ import annotations

from typing import Any

from tool_image_order import assert_tool_image_order


def example_reordering_processor(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Example processor that reorders BOTH tool text and media into call order."""
    asst = messages[1]
    tools = messages[2:]
    by_id = {m["tool_call_id"]: m for m in tools}
    ordered_tools = [by_id[tc["id"]] for tc in asst["tool_calls"]]

    parts = [f"<user>{messages[0]['content']}</user>"]
    media: list[dict[str, Any]] = []
    for tm in ordered_tools:
        text_chunks = [b["text"] for b in tm["content"] if b["type"] == "text"]
        img_chunks = [b for b in tm["content"] if b["type"] == "image"]
        prefix = ("\n".join(text_chunks) + "\n") if text_chunks else ""
        parts.append(f"<tool_response>{prefix}<image></tool_response>")
        media.extend(img_chunks)

    return {
        "rendered_text": "\n".join(parts),
        "media_order": media,
        "evidence_level": "processor",
        "observed_layer": "example_processor",
    }


def test_processor_preserves_out_of_order_tool_images() -> None:
    assert_tool_image_order(
        example_reordering_processor,
        modes=("pure", "named"),
        ks=(2, 3),
        name="example_reordering_processor",
    )

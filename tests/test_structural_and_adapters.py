"""Tests for all 5 synthetic adapters, template-only handling, callbacks, and CLI exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tool_image_order import (
    assert_tool_image_order,
    build_neutral_messages,
    generate_structural_cases,
)
from tool_image_order.adapters.synthetic import get_synthetic_adapter
from tool_image_order.cli import main as cli_main
from tool_image_order.oracle import evaluate_structural_suite


@pytest.mark.parametrize(
    ("adapter_name", "expected_pure", "expected_named", "expected_exit"),
    [
        ("reference", "pass", "pass", 0),
        ("keep-id", "pass", "pass", 0),
        ("split-order", "fail", "fail", 1),
        ("drop-id", "fail", "pass", 1),
        ("wrong-map", "fail", "fail", 1),
        ("template-only", "unsupported", "unsupported", 3),
    ],
)
def test_synthetic_adapters_structural_suite(
    tmp_path: Path,
    adapter_name: str,
    expected_pure: str,
    expected_named: str,
    expected_exit: int,
) -> None:
    out_dir = tmp_path / adapter_name
    rc = cli_main(
        [
            "check",
            "--adapter",
            adapter_name,
            "--suite",
            "structural",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == expected_exit
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_cases"] == 1232
    assert summary["by_mode"]["pure"]["verdict"] == expected_pure
    assert summary["by_mode"]["named"]["verdict"] == expected_named
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "report.md").exists()

    # Recompute report from results.jsonl must preserve exact exit code
    recomp_dir = tmp_path / f"{adapter_name}_recomp"
    rc_recomp = cli_main(["report", "--run", str(out_dir), "--out", str(recomp_dir)])
    assert rc_recomp == expected_exit


def test_split_order_named_reports_text_pixel_conflict() -> None:
    cases = generate_structural_cases(modes=("named",), ks=(2,))
    adapter = get_synthetic_adapter("split-order")
    traces = {c.case_id: adapter.run_case(c, build_neutral_messages(c)) for c in cases}
    ev = evaluate_structural_suite(cases, traces)
    assert ev["exit_code"] == 1
    swapped = [r for r in ev["results"] if r["status"] == "wrong"]
    assert swapped
    assert any(
        (r.get("first_divergence") or {}).get("type") == "text_pixel_conflict"
        for r in swapped
    )


def test_wrong_map_caught_despite_distinct_visible_fingerprints() -> None:
    cases = generate_structural_cases(modes=("pure",), ks=(2, 3))
    adapter = get_synthetic_adapter("wrong-map")
    traces = {c.case_id: adapter.run_case(c, build_neutral_messages(c)) for c in cases}
    ev = evaluate_structural_suite(cases, traces)
    assert ev["exit_code"] == 1
    # Zero fixed-v collisions, yet 100% of cases fail truth-vs-observed binding check!
    assert ev["by_mode"]["pure"]["fixed_v"]["groups_with_collisions"] == 0
    assert ev["by_mode"]["pure"]["status_counts"].get("wrong") == len(cases)


def test_empty_and_incomplete_runs_never_pass(tmp_path: Path) -> None:
    # Empty structural evaluation
    ev_empty = evaluate_structural_suite([], {})
    assert ev_empty["exit_code"] == 2

    # Missing traces -> exit 2
    cases = generate_structural_cases(modes=("pure",), ks=(2,))
    adapter = get_synthetic_adapter("reference")
    partial_traces = {cases[0].case_id: adapter.run_case(cases[0], build_neutral_messages(cases[0]))}
    ev_partial = evaluate_structural_suite(cases, partial_traces)
    assert ev_partial["exit_code"] == 2

    # Invalid adapter via CLI -> exit 2
    rc = cli_main(["check", "--adapter", "does-not-exist", "--out", str(tmp_path / "bad")])
    assert rc == 2


def test_callback_assert_helper() -> None:
    def good_processor(messages: list[dict]) -> dict:
        asst = messages[1]
        tools = messages[2:]
        by_id = {t["tool_call_id"]: t for t in tools}
        ordered = [by_id[tc["id"]] for tc in asst["tool_calls"]]
        text = "\n".join(
            f"<tool_result><image></tool_result>" for _ in ordered
        )
        media = [
            b for tm in ordered for b in tm["content"] if b["type"] == "image"
        ]
        return {"rendered_text": text, "media_order": media}

    def broken_split_processor(messages: list[dict]) -> dict:
        asst = messages[1]
        tools = messages[2:]
        by_id = {t["tool_call_id"]: t for t in tools}
        ordered = [by_id[tc["id"]] for tc in asst["tool_calls"]]
        text = "\n".join(f"<tool_result><image></tool_result>" for _ in ordered)
        # Bug: media collected in arrival order instead of reordered order!
        media = [b for tm in tools for b in tm["content"] if b["type"] == "image"]
        return {"rendered_text": text, "media_order": media}

    res = assert_tool_image_order(good_processor, modes=("pure",), two_image_minimal=True)
    assert res["exit_code"] == 0

    with pytest.raises(AssertionError, match="tool-image-order check failed"):
        assert_tool_image_order(broken_split_processor, modes=("pure",), two_image_minimal=True)

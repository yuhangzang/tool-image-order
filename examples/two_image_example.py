"""Minimal two-image red/blue contrast example (zero network or GPU required)."""

from __future__ import annotations

import json

from tool_image_order import (
    build_neutral_messages,
    compute_oracle_truth,
    get_two_image_regression_cases,
)
from tool_image_order.adapters.synthetic import get_synthetic_adapter
from tool_image_order.oracle import evaluate_structural_suite


def main() -> None:
    cases = get_two_image_regression_cases(mode="pure")
    print("=== Three Canonical Two-Image Red/Blue Contrast Cases ===")
    for c in cases:
        oracle = compute_oracle_truth(build_neutral_messages(c))
        print(
            f"- {c.case_id}: b={list(c.b)} p={list(c.p)} v={list(c.v)} "
            f"oracle_by_call={list(oracle.truth_colors_by_call)}"
        )

    for name in ("reference", "keep-id", "split-order", "drop-id", "wrong-map"):
        adapter = get_synthetic_adapter(name)
        traces = {c.case_id: adapter.run_case(c, build_neutral_messages(c)) for c in cases}
        ev = evaluate_structural_suite(cases, traces)
        print(
            f"\n[{name}] status={ev['overall_status']} exit={ev['exit_code']} "
            f"collisions={ev['collisions_count']}"
        )
        if ev.get("minimal_failure"):
            print("  minimal_failure:", json.dumps(ev["minimal_failure"], ensure_ascii=False))


if __name__ == "__main__":
    main()

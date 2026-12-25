"""Downstream callback adapter and pytest assertion helper."""

from __future__ import annotations

from typing import Any, Callable

from ..cases import (
    Case,
    Mode,
    build_neutral_messages,
    generate_structural_cases,
    get_two_image_regression_cases,
)
from ..constants import EXIT_PASS
from ..oracle import evaluate_structural_suite
from ..trace import EvidenceLevel, Trace, summarize_messages_for_trace

# A callback accepts raw neutral messages and returns either a Trace or a dict with
# keys: rendered_text, media_order, and optional placeholders / rendered_tokens /
# media_index_map / binding_signals / evidence_level / observed_layer / unsupported_reason.
ProcessorCallback = Callable[[list[dict[str, Any]]], Trace | dict[str, Any]]


class CallbackAdapter:
    """Wrap any downstream template/processor callable into a tool-image-order adapter."""

    def __init__(
        self,
        callback: ProcessorCallback,
        *,
        name: str = "custom_callback",
        default_evidence_level: EvidenceLevel = "processor",
        default_observed_layer: str = "processor",
    ) -> None:
        self.callback = callback
        self.name = name
        self.default_evidence_level = default_evidence_level
        self.default_observed_layer = default_observed_layer

    def run_case(self, case: Case, messages: list[dict[str, Any]]) -> Trace:
        raw = self.callback(messages)
        if isinstance(raw, Trace):
            return raw
        if not isinstance(raw, dict):
            raise TypeError(
                f"Callback must return Trace or dict, got {type(raw).__name__}"
            )
        return Trace(
            case_id=case.case_id,
            adapter=self.name,
            evidence_level=raw.get("evidence_level", self.default_evidence_level),
            observed_layer=raw.get("observed_layer", self.default_observed_layer),
            rendered_text=raw.get("rendered_text"),
            rendered_tokens=raw.get("rendered_tokens"),
            placeholders=raw.get("placeholders"),
            media_order=raw.get("media_order"),
            media_index_map=raw.get("media_index_map"),
            binding_signals=dict(raw.get("binding_signals", {})),
            messages_received_summary=summarize_messages_for_trace(messages),
            hidden_debug=dict(raw.get("hidden_debug", {})),
            unsupported_reason=raw.get("unsupported_reason"),
            order_restricted_reason=raw.get("order_restricted_reason"),
        )


def assert_tool_image_order(
    callback: ProcessorCallback,
    *,
    modes: tuple[Mode, ...] = ("pure", "named"),
    ks: tuple[int, ...] = (2,),
    variant: str = "default",
    two_image_minimal: bool = False,
    name: str = "custom_callback",
) -> dict[str, Any]:
    """Pytest-friendly assertion verifying a processor/renderer preserves call-to-image binding.

    Raises AssertionError with the minimal counterexample if any structural check fails
    or if evidence is insufficient.
    """
    adapter = CallbackAdapter(callback, name=name)
    if two_image_minimal:
        cases: list[Case] = []
        for mode in modes:
            cases.extend(get_two_image_regression_cases(mode=mode, variant=variant))
    else:
        cases = generate_structural_cases(variant=variant, modes=modes, ks=ks)

    traces: dict[str, Trace] = {}
    for c in cases:
        msgs = build_neutral_messages(c)
        traces[c.case_id] = adapter.run_case(c, msgs)

    evaluation = evaluate_structural_suite(cases, traces)
    if evaluation["exit_code"] != EXIT_PASS:
        mf = evaluation.get("minimal_failure")
        mc = evaluation.get("minimal_collision")
        msg_parts = [
            f"tool-image-order check failed for {name!r} "
            f"(status={evaluation['overall_status']}, exit_code={evaluation['exit_code']})."
        ]
        if mf:
            msg_parts.append(
                f"Minimal failure: case_id={mf['case_id']} mode={mf['mode']} k={mf['k']} "
                f"expected={mf['expected_mapping']} observed={mf['observed_mapping']} "
                f"divergence={mf['first_divergence']}"
            )
        if mc:
            msg_parts.append(
                f"Minimal fixed-v collision: mode={mc['mode']} k={mc['k']} v={mc['v']} "
                f"cases=({mc['example_case_a']}, {mc['example_case_b']})"
            )
        raise AssertionError(" ".join(msg_parts))
    return evaluation

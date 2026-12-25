"""Strict final-answer parsing and behavior metric aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .cases import Case
from .constants import (
    EXIT_FAIL,
    EXIT_INCOMPLETE,
    EXIT_PASS,
    EXIT_UNSUPPORTED,
    LENGTH_FINISH_REASONS,
    PALETTE,
    PRIMARY_STATUSES,
)


def parse_color_answer(
    final_text: str | None,
    finish_reason: str | None,
    expected_color: str,
) -> tuple[str, str | None, str | None]:
    """Parse ONLY the final answer field into a mutually exclusive primary status.

    Rules:
    - Never guesses from reasoning traces.
    - Explicit length termination signal -> 'truncated'.
    - Empty/whitespace without length signal -> 'empty'.
    - Strips surrounding whitespace, allows at most one trailing period '.', lowercases,
      and requires an exact full-string match against PALETTE.
    - Multiple colors, prose sentences, or non-palette tokens -> 'invalid_format'.

    Returns (status, prediction, failure_detail).
    """
    fr_norm = (finish_reason or "").strip().lower()
    if fr_norm in LENGTH_FINISH_REASONS:
        return "truncated", None, f"finish_reason={finish_reason}"

    if final_text is None or final_text.strip() == "":
        return "empty", None, "empty_final_text"

    cleaned = final_text.strip()
    if len(cleaned) >= 2 and cleaned.endswith(".") and not cleaned.endswith(".."):
        cleaned = cleaned[:-1].strip()
    lowered = cleaned.lower()

    if lowered in PALETTE:
        if lowered == expected_color:
            return "correct", lowered, None
        return "wrong", lowered, f"predicted={lowered},expected={expected_color}"

    return "invalid_format", None, f"non_exact_color_output={final_text[:80]!r}"


def build_behavior_result_row(
    *,
    run_id: str,
    case: Case,
    status: str,
    prediction: str | None,
    finish_reason: str | None,
    attempt: int,
    failure_reason: str | None = None,
    evidence_ref: str | None = None,
) -> dict[str, Any]:
    """Build a schema-compliant result row for one behavior case."""
    if status not in PRIMARY_STATUSES:
        raise ValueError(f"Invalid primary status: {status!r}")
    target_moved = bool(case.target_moved)
    # Critical rule: when target did NOT move, NEVER label as matched_position_error!
    if target_moved and status in ("correct", "wrong"):
        matched_pos_err: bool | None = prediction == case.position_prediction
    else:
        matched_pos_err = None

    return {
        "run_id": run_id,
        "case_id": case.case_id,
        "track": case.track,
        "mode": case.mode,
        "k": case.k,
        "stratum": case.stratum,
        "pair_key": case.pair_key,
        "status": status,
        "prediction": prediction,
        "expected": case.expected_color,
        "target_moved": target_moved,
        "position_prediction": case.position_prediction if target_moved else None,
        "matched_position_error": matched_pos_err,
        "finish_reason": finish_reason,
        "attempt": attempt,
        "failure_reason": failure_reason,
        "evidence_ref": evidence_ref,
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {
        "numerator": num,
        "denominator": den,
        "value": None if den == 0 else round(num / den, 6),
    }


def _summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    planned = len(rows)
    counts = {s: 0 for s in PRIMARY_STATUSES}
    for r in rows:
        counts[r["status"]] += 1

    # Preflight can stop a whole batch. Its placeholder rows have attempt=0.
    sent = [r for r in rows if r["status"] != "not_run" and r.get("attempt", 1) > 0]
    attempted = len(sent)
    skipped = planned - counts["not_run"] - attempted
    valid = counts["correct"] + counts["wrong"]
    correct = counts["correct"]
    unsupported_total = sum(r["status"] in ("unsupported", "order_restricted") for r in sent)
    supported_attempted = attempted - unsupported_total

    # If every attempted row is unsupported / order_restricted, accuracy MUST be N/A (None)
    fully_unsupported = attempted > 0 and supported_attempted == 0

    moved_valid_rows = [
        r
        for r in rows
        if r.get("target_moved") is True and r["status"] in ("correct", "wrong")
    ]
    moved_pos_err_hits = sum(
        1 for r in moved_valid_rows if r.get("matched_position_error") is True
    )

    return {
        "planned": planned,
        "attempted": attempted,
        "skipped_preflight": skipped,
        "requests_including_retries": sum(r.get("attempt", 1) for r in sent),
        "rejected_after_send": unsupported_total,
        "valid": valid,
        "status_counts": counts,
        "accuracy_all": (
            {"numerator": 0, "denominator": 0, "value": None}
            if fully_unsupported
            else _rate(correct, attempted)
        ),
        "valid_rate": (
            {"numerator": 0, "denominator": 0, "value": None}
            if fully_unsupported
            else _rate(valid, attempted)
        ),
        "accuracy_valid": (
            {"numerator": 0, "denominator": 0, "value": None}
            if fully_unsupported
            else _rate(correct, valid)
        ),
        "position_swap_when_moved_valid": _rate(moved_pos_err_hits, len(moved_valid_rows)),
    }


def compute_paired_transitions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute paired (k, mode, r, t) ordered-to-moved transition statistics."""
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pk = r.get("pair_key")
        if pk:
            by_pair[pk].append(r)

    totals = {
        "pair_groups": len(by_pair),
        "ordered_correct_pairs": 0,
        "ordered_not_correct_pairs": 0,
        "moved_total_under_ordered_correct": 0,
        "ordered_correct_to_moved_correct": 0,
        "ordered_correct_to_moved_wrong": 0,
        "ordered_correct_to_moved_invalid": 0,
        "ordered_correct_to_moved_other": 0,
        "moved_valid_under_ordered_correct": 0,
        "moved_predicted_vt_under_ordered_correct": 0,
    }
    by_mode_k: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "ordered_correct_pairs": 0,
            "moved_total_under_ordered_correct": 0,
            "ordered_correct_to_moved_correct": 0,
            "ordered_correct_to_moved_wrong": 0,
            "ordered_correct_to_moved_invalid": 0,
            "ordered_correct_to_moved_other": 0,
            "moved_valid_under_ordered_correct": 0,
            "moved_predicted_vt_under_ordered_correct": 0,
        }
    )

    for _pk, group in by_pair.items():
        ordered_rows = [r for r in group if r.get("stratum") == "ordered"]
        moved_rows = [r for r in group if r.get("stratum") == "moved"]
        if len(ordered_rows) != 1:
            continue
        ord_row = ordered_rows[0]
        mk_key = f"{ord_row['mode']}_k{ord_row['k']}"
        if ord_row["status"] != "correct":
            totals["ordered_not_correct_pairs"] += 1
            continue

        totals["ordered_correct_pairs"] += 1
        by_mode_k[mk_key]["ordered_correct_pairs"] += 1

        for mr in moved_rows:
            totals["moved_total_under_ordered_correct"] += 1
            by_mode_k[mk_key]["moved_total_under_ordered_correct"] += 1
            st = mr["status"]
            if st == "correct":
                totals["ordered_correct_to_moved_correct"] += 1
                by_mode_k[mk_key]["ordered_correct_to_moved_correct"] += 1
            elif st == "wrong":
                totals["ordered_correct_to_moved_wrong"] += 1
                by_mode_k[mk_key]["ordered_correct_to_moved_wrong"] += 1
            elif st in ("invalid_format", "empty", "truncated"):
                totals["ordered_correct_to_moved_invalid"] += 1
                by_mode_k[mk_key]["ordered_correct_to_moved_invalid"] += 1
            else:
                totals["ordered_correct_to_moved_other"] += 1
                by_mode_k[mk_key]["ordered_correct_to_moved_other"] += 1

            if st in ("correct", "wrong"):
                totals["moved_valid_under_ordered_correct"] += 1
                by_mode_k[mk_key]["moved_valid_under_ordered_correct"] += 1
                if mr.get("matched_position_error") is True:
                    totals["moved_predicted_vt_under_ordered_correct"] += 1
                    by_mode_k[mk_key]["moved_predicted_vt_under_ordered_correct"] += 1

    totals["by_mode_k"] = dict(sorted(by_mode_k.items()))
    return totals


def summarize_behavior_results(
    rows: list[dict[str, Any]],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Summarize behavior results with explicit denominators, k-macro averages, and exit codes."""
    if not rows:
        return {
            "planned": 0,
            "attempted": 0,
            "overall": _summarize_bucket([]),
            "macro_by_k": {"accuracy_all": None, "accuracy_valid": None, "ks": []},
            "by_mode": {},
            "by_k": {},
            "by_stratum": {},
            "by_mode_k_stratum": {},
            "paired_transitions": compute_paired_transitions([]),
            "minimal_failure": None,
            "exit_code_collect": EXIT_INCOMPLETE,
            "exit_code": EXIT_INCOMPLETE,
            "exit_code_strict": EXIT_INCOMPLETE,
            "verdict": "incomplete",
        }

    overall = _summarize_bucket(rows)

    by_mode: dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in rows}):
        by_mode[mode] = _summarize_bucket([r for r in rows if r["mode"] == mode])

    by_k: dict[str, Any] = {}
    ks_present = sorted({int(r["k"]) for r in rows})
    acc_all_vals: list[float] = []
    acc_valid_vals: list[float] = []
    for k in ks_present:
        k_bucket = _summarize_bucket([r for r in rows if int(r["k"]) == k])
        by_k[str(k)] = k_bucket
        if k_bucket["accuracy_all"]["value"] is not None:
            acc_all_vals.append(k_bucket["accuracy_all"]["value"])
        if k_bucket["accuracy_valid"]["value"] is not None:
            acc_valid_vals.append(k_bucket["accuracy_valid"]["value"])

    macro_by_k = {
        "ks": ks_present,
        "accuracy_all": (
            round(sum(acc_all_vals) / len(acc_all_vals), 6)
            if len(acc_all_vals) == len(ks_present) and ks_present
            else None
        ),
        "accuracy_valid": (
            round(sum(acc_valid_vals) / len(acc_valid_vals), 6)
            if len(acc_valid_vals) == len(ks_present) and ks_present
            else None
        ),
    }

    by_stratum: dict[str, Any] = {}
    for st in ("ordered", "moved", "unordered_fixed"):
        st_rows = [r for r in rows if r.get("stratum") == st]
        if st_rows:
            by_stratum[st] = _summarize_bucket(st_rows)

    by_mode_k_stratum: dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in rows}):
        for k in ks_present:
            for st in ("ordered", "moved", "unordered_fixed"):
                sub = [
                    r
                    for r in rows
                    if r["mode"] == mode and int(r["k"]) == k and r.get("stratum") == st
                ]
                if sub:
                    by_mode_k_stratum[f"{mode}_k{k}_{st}"] = _summarize_bucket(sub)

    paired = compute_paired_transitions([r for r in rows if r["attempt"] > 0])

    # Minimal failure: smallest k, prefer moved -> wrong -> pure
    failure_rows = [
        r
        for r in rows
        if r["status"] in ("wrong", "invalid_format", "empty", "truncated")
    ]
    failure_rows.sort(
        key=lambda r: (
            int(r["k"]),
            0 if r.get("stratum") == "moved" else 1,
            0 if r["mode"] == "pure" else 1,
            r["case_id"],
        )
    )
    minimal_failure = failure_rows[0] if failure_rows else None

    counts = overall["status_counts"]
    has_incomplete = bool(counts["not_run"] or counts["request_error"])
    rejected = counts["unsupported"] + counts["order_restricted"]
    all_rejected = rejected == len(rows)
    has_model_fail = any(counts[s] for s in ("wrong", "invalid_format", "empty", "truncated"))

    # A preflight refusal has no benchmark requests but still establishes capability.
    if has_incomplete:
        exit_collect = exit_strict = EXIT_INCOMPLETE
        verdict = "partial" if overall["attempted"] else "incomplete"
    elif all_rejected:
        exit_collect = exit_strict = EXIT_UNSUPPORTED
        verdict = "unsupported" if counts["unsupported"] >= counts["order_restricted"] else "order_restricted"
    elif not overall["attempted"]:
        exit_collect = exit_strict = EXIT_INCOMPLETE
        verdict = "incomplete"
    else:
        exit_collect = EXIT_PASS
        exit_strict = EXIT_FAIL if has_model_fail else EXIT_UNSUPPORTED if rejected else EXIT_PASS
        verdict = "fail" if has_model_fail else "partial_unsupported" if rejected else "pass"

    return {
        "planned": overall["planned"],
        "attempted": overall["attempted"],
        "overall": overall,
        "macro_by_k": macro_by_k,
        "by_mode": by_mode,
        "by_k": by_k,
        "by_stratum": by_stratum,
        "by_mode_k_stratum": by_mode_k_stratum,
        "paired_transitions": paired,
        "minimal_failure": minimal_failure,
        "exit_code": exit_strict if strict else exit_collect,
        "exit_code_collect": exit_collect,
        "exit_code_strict": exit_strict,
        "verdict": verdict,
    }

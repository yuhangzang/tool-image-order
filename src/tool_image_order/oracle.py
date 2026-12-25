"""Independent ground-truth oracle and structural binding verifier.

The oracle derives ground truth solely from raw neutral messages (assistant tool_calls,
tool_call_id, and decoded image RGB pixels), never from adapter sorting logic or case labels.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .assets import classify_image_bytes
from .cases import Case, build_neutral_messages
from .constants import EXIT_FAIL, EXIT_INCOMPLETE, EXIT_PASS, EXIT_UNSUPPORTED
from .trace import Trace

_FILE_RE = re.compile(r"File:\s*([^\s<>\"']+)")


@dataclass(frozen=True)
class OracleTruth:
    """Independently computed ground truth from raw neutral messages."""

    k: int
    call_ids: tuple[str, ...]
    filenames: tuple[str, ...]
    arrival_call_indices: tuple[int, ...]
    truth_colors_by_call: tuple[str, ...]
    truth_rgb_by_call: tuple[str, ...]
    arrival_colors: tuple[str, ...]
    arrival_rgb: tuple[str, ...]
    target_call_index: int | None
    target_color: str | None


def compute_oracle_truth(messages: list[dict[str, Any]]) -> OracleTruth:
    """Compute ground-truth call->image mapping solely from raw messages & pixel bytes.

    Validates input integrity (missing, duplicate, or unknown tool_call_ids; missing images;
    named-mode text consistency) without consulting Case.b, Case.p, or adapter output.
    """
    user_msgs = [m for m in messages if m.get("role") == "user"]
    asst_msgs = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")]
    tool_msgs = [m for m in messages if m.get("role") == "tool"]

    if len(asst_msgs) != 1:
        raise ValueError(f"Expected exactly 1 assistant tool-call message, found {len(asst_msgs)}")
    tool_calls = asst_msgs[0]["tool_calls"]
    k = len(tool_calls)
    if k < 1:
        raise ValueError("Assistant message must contain at least 1 tool call")

    call_ids: list[str] = []
    filenames: list[str] = []
    call_id_to_idx: dict[str, int] = {}
    for idx, tc in enumerate(tool_calls):
        cid = str(tc["id"])
        if cid in call_id_to_idx:
            raise ValueError(f"Duplicate tool_call id in assistant message: {cid!r}")
        args = tc["function"]["arguments"]
        if isinstance(args, str):
            import json

            args = json.loads(args)
        fname = str(args["path"])
        call_id_to_idx[cid] = idx
        call_ids.append(cid)
        filenames.append(fname)

    if len(tool_msgs) != k:
        raise ValueError(f"Expected {k} tool messages, found {len(tool_msgs)}")

    seen_call_ids: set[str] = set()
    truth_colors: list[str | None] = [None] * k
    truth_rgb: list[str | None] = [None] * k
    arrival_call_indices: list[int] = []
    arrival_colors: list[str] = []
    arrival_rgb: list[str] = []

    for j, tm in enumerate(tool_msgs):
        cid = str(tm.get("tool_call_id", ""))
        if cid not in call_id_to_idx:
            raise ValueError(f"Unknown tool_call_id at arrival {j}: {cid!r}")
        if cid in seen_call_ids:
            raise ValueError(f"Duplicate tool_call_id in tool results: {cid!r}")
        seen_call_ids.add(cid)
        call_idx = call_id_to_idx[cid]
        arrival_call_indices.append(call_idx)

        content = tm.get("content", [])
        image_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "image"]
        if len(image_blocks) != 1:
            raise ValueError(
                f"Expected exactly 1 image block in tool result {j}, got {len(image_blocks)}"
            )
        img_block = image_blocks[0]
        if "png_bytes" not in img_block or img_block["png_bytes"] is None:
            raise ValueError(f"Missing png_bytes in tool result {j}")
        color, rgb_sha = classify_image_bytes(img_block["png_bytes"])

        # Verify named-mode filename consistency if present
        text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]
        for tb in text_blocks:
            m = _FILE_RE.search(str(tb.get("text", "")))
            if m and m.group(1) != filenames[call_idx]:
                raise ValueError(
                    f"Tool result {j} text filename {m.group(1)!r} disagrees with "
                    f"call {cid!r} filename {filenames[call_idx]!r}"
                )

        truth_colors[call_idx] = color
        truth_rgb[call_idx] = rgb_sha
        arrival_colors.append(color)
        arrival_rgb.append(rgb_sha)

    if len(seen_call_ids) != k:
        missing = sorted(set(call_ids) - seen_call_ids)
        raise ValueError(f"Missing tool results for call IDs: {missing}")

    # Determine target call index from user question if single-file question
    target_idx: int | None = None
    target_color: str | None = None
    if user_msgs:
        q = str(user_msgs[0].get("content", ""))
        matched = [i for i, fname in enumerate(filenames) if fname in q]
        if len(matched) == 1:
            target_idx = matched[0]
            target_color = truth_colors[target_idx]

    return OracleTruth(
        k=k,
        call_ids=tuple(call_ids),
        filenames=tuple(filenames),
        arrival_call_indices=tuple(arrival_call_indices),
        truth_colors_by_call=tuple(c for c in truth_colors if c is not None),
        truth_rgb_by_call=tuple(r for r in truth_rgb if r is not None),
        arrival_colors=tuple(arrival_colors),
        arrival_rgb=tuple(arrival_rgb),
        target_call_index=target_idx,
        target_color=target_color,
    )


def _extract_visible_placeholders(
    trace: Trace,
    oracle: OracleTruth,
) -> list[dict[str, Any]]:
    """Return ordered placeholder records from trace, extracting visible cues if not pre-parsed."""
    if trace.placeholders is not None:
        return list(trace.placeholders)

    # Fallback: parse visible cues from rendered_text if placeholders weren't explicitly populated.
    text = trace.rendered_text or ""
    # Split on common image placeholders
    marker_re = re.compile(
        r"(<\|content_image\|><\|unused_200054\|>|"
        r"<｜deepseek_image｜>|"
        r"<\|vision_start\|><\|image_pad\|><\|vision_end\|>|"
        r"<\|begin_of_image\|><\|image\|><\|end_of_image\|>|"
        r"<\|image\|>|<image>|<image_pad>)"
    )
    matches = list(marker_re.finditer(text))
    placeholders: list[dict[str, Any]] = []
    for idx, m in enumerate(matches):
        # Inspect local window immediately before this placeholder (after previous placeholder)
        prev_end = matches[idx - 1].end() if idx > 0 else 0
        window = text[prev_end : m.start()]
        vis_cid = None
        for cid in oracle.call_ids:
            if cid in window:
                vis_cid = cid
        vis_fname = None
        fm = _FILE_RE.search(window)
        if fm:
            vis_fname = fm.group(1)
        placeholders.append(
            {
                "slot": idx,
                "marker": m.group(0),
                "visible_call_id": vis_cid,
                "visible_filename": vis_fname,
                "media_index": idx,
            }
        )
    return placeholders


def evaluate_single_trace(
    case: Case,
    trace: Trace,
    oracle: OracleTruth,
) -> dict[str, Any]:
    """Evaluate a single Trace against independent OracleTruth using strictly model-visible info."""
    if trace.unsupported_reason:
        return {
            "case_id": case.case_id,
            "mode": case.mode,
            "k": case.k,
            "status": "unsupported",
            "evidence_level": trace.evidence_level,
            "observed_layer": trace.observed_layer,
            "binding_mechanism": None,
            "expected_mapping": list(oracle.truth_colors_by_call),
            "observed_mapping": None,
            "first_divergence": {
                "type": "unsupported",
                "reason": trace.unsupported_reason,
            },
            "visible_fingerprint": trace.visible_fingerprint,
        }

    if trace.order_restricted_reason:
        return {
            "case_id": case.case_id,
            "mode": case.mode,
            "k": case.k,
            "status": "order_restricted",
            "evidence_level": trace.evidence_level,
            "observed_layer": trace.observed_layer,
            "binding_mechanism": None,
            "expected_mapping": list(oracle.truth_colors_by_call),
            "observed_mapping": None,
            "first_divergence": {
                "type": "order_restricted",
                "reason": trace.order_restricted_reason,
            },
            "visible_fingerprint": trace.visible_fingerprint,
        }

    # Template-only or partial traces without media_order CANNOT prove end-to-end pass or
    # end-to-end media collision (never treat missing media_order as empty list).
    if trace.media_order is None:
        return {
            "case_id": case.case_id,
            "mode": case.mode,
            "k": case.k,
            "status": "unsupported",
            "evidence_level": trace.evidence_level,
            "observed_layer": trace.observed_layer,
            "binding_mechanism": "template_only_no_media",
            "expected_mapping": list(oracle.truth_colors_by_call),
            "observed_mapping": None,
            "first_divergence": {
                "type": "insufficient_evidence",
                "reason": (
                    "media_order is not observable at this layer; cannot verify end-to-end "
                    "call-to-image binding from rendered text alone."
                ),
                "binding_signals": trace.binding_signals,
            },
            "visible_fingerprint": trace.visible_fingerprint,
        }

    k = oracle.k
    placeholders = _extract_visible_placeholders(trace, oracle)
    media_order = trace.media_order

    if len(media_order) != k:
        return {
            "case_id": case.case_id,
            "mode": case.mode,
            "k": case.k,
            "status": "wrong",
            "evidence_level": trace.evidence_level,
            "observed_layer": trace.observed_layer,
            "binding_mechanism": "media_count_mismatch",
            "expected_mapping": list(oracle.truth_colors_by_call),
            "observed_mapping": None,
            "first_divergence": {
                "type": "media_count_mismatch",
                "expected_media_count": k,
                "observed_media_count": len(media_order),
            },
            "visible_fingerprint": trace.visible_fingerprint,
        }

    if len(placeholders) != k:
        return {
            "case_id": case.case_id,
            "mode": case.mode,
            "k": case.k,
            "status": "wrong",
            "evidence_level": trace.evidence_level,
            "observed_layer": trace.observed_layer,
            "binding_mechanism": "placeholder_count_mismatch",
            "expected_mapping": list(oracle.truth_colors_by_call),
            "observed_mapping": None,
            "first_divergence": {
                "type": "placeholder_count_mismatch",
                "expected_placeholder_count": k,
                "observed_placeholder_count": len(placeholders),
            },
            "visible_fingerprint": trace.visible_fingerprint,
        }

    # Resolve slot -> media item using explicit media_index_map if provided, else positional 1:1
    slot_media: list[dict[str, Any]] = []
    for slot_idx in range(k):
        if trace.media_index_map is not None:
            m_idx = trace.media_index_map[slot_idx]
        else:
            m_idx = placeholders[slot_idx].get("media_index", slot_idx)
        if not (0 <= m_idx < len(media_order)):
            return {
                "case_id": case.case_id,
                "mode": case.mode,
                "k": case.k,
                "status": "wrong",
                "evidence_level": trace.evidence_level,
                "observed_layer": trace.observed_layer,
                "binding_mechanism": "invalid_media_index",
                "expected_mapping": list(oracle.truth_colors_by_call),
                "observed_mapping": None,
                "first_divergence": {
                    "type": "invalid_media_index",
                    "slot": slot_idx,
                    "media_index": m_idx,
                },
                "visible_fingerprint": trace.visible_fingerprint,
            }
        slot_media.append(media_order[m_idx])

    call_id_to_idx = {cid: i for i, cid in enumerate(oracle.call_ids)}
    filename_to_idx = {fn: i for i, fn in enumerate(oracle.filenames)}

    # Check Mechanism A: explicit visible tool_call_id or explicit visible call_index
    vis_cids = [ph.get("visible_call_id") for ph in placeholders]
    vis_cidxs = [ph.get("visible_call_index") for ph in placeholders]
    vis_fnames = [ph.get("visible_filename") for ph in placeholders]

    # Verify calls themselves expose call_ids if relying on call_id matching
    calls_expose_ids = trace.binding_signals.get("visible_call_ids_in_calls", True)

    observed_rgb: list[str | None] = [None] * k
    observed_colors: list[str | None] = [None] * k
    mechanism: str
    first_div: dict[str, Any] | None = None

    if (
        calls_expose_ids
        and all(c in call_id_to_idx for c in vis_cids)
        and len(set(vis_cids)) == k
    ):
        mechanism = "explicit_call_id"
        for slot_idx in range(k):
            cidx = call_id_to_idx[vis_cids[slot_idx]]
            observed_rgb[cidx] = slot_media[slot_idx]["rgb_sha256"]
            observed_colors[cidx] = slot_media[slot_idx]["color"]
            # If named mode also shows a filename, ensure text agrees with call_id & pixels
            vf = vis_fnames[slot_idx]
            if vf is not None and vf != oracle.filenames[cidx] and first_div is None:
                first_div = {
                    "type": "call_id_filename_conflict",
                    "slot": slot_idx,
                    "visible_call_id": vis_cids[slot_idx],
                    "expected_filename": oracle.filenames[cidx],
                    "observed_filename": vf,
                }
    elif all(isinstance(ci, int) and 0 <= ci < k for ci in vis_cidxs) and len(set(vis_cidxs)) == k:
        mechanism = "explicit_call_index"
        for slot_idx in range(k):
            cidx = int(vis_cidxs[slot_idx])
            observed_rgb[cidx] = slot_media[slot_idx]["rgb_sha256"]
            observed_colors[cidx] = slot_media[slot_idx]["color"]
    elif all(fn in filename_to_idx for fn in vis_fnames) and len(set(vis_fnames)) == k:
        mechanism = "visible_filename"
        for slot_idx in range(k):
            fname = vis_fnames[slot_idx]
            cidx = filename_to_idx[fname]
            obs_rgb = slot_media[slot_idx]["rgb_sha256"]
            obs_col = slot_media[slot_idx]["color"]
            observed_rgb[cidx] = obs_rgb
            observed_colors[cidx] = obs_col
            if obs_rgb != oracle.truth_rgb_by_call[cidx] and first_div is None:
                first_div = {
                    "type": "text_pixel_conflict",
                    "slot": slot_idx,
                    "call_index": cidx,
                    "filename": fname,
                    "expected_color": oracle.truth_colors_by_call[cidx],
                    "observed_color": obs_col,
                    "expected_rgb_sha256": oracle.truth_rgb_by_call[cidx],
                    "observed_rgb_sha256": obs_rgb,
                }
    else:
        mechanism = "positional_call_order"
        for slot_idx in range(k):
            observed_rgb[slot_idx] = slot_media[slot_idx]["rgb_sha256"]
            observed_colors[slot_idx] = slot_media[slot_idx]["color"]

    # Check exact truth vs observed binding
    if first_div is None:
        for cidx in range(k):
            if observed_rgb[cidx] != oracle.truth_rgb_by_call[cidx]:
                first_div = {
                    "type": "mapping_mismatch",
                    "call_index": cidx,
                    "call_id": oracle.call_ids[cidx],
                    "filename": oracle.filenames[cidx],
                    "expected_color": oracle.truth_colors_by_call[cidx],
                    "observed_color": observed_colors[cidx],
                    "expected_rgb_sha256": oracle.truth_rgb_by_call[cidx],
                    "observed_rgb_sha256": observed_rgb[cidx],
                }
                break

    status = "correct" if first_div is None else "wrong"
    return {
        "case_id": case.case_id,
        "mode": case.mode,
        "k": case.k,
        "status": status,
        "evidence_level": trace.evidence_level,
        "observed_layer": trace.observed_layer,
        "binding_mechanism": mechanism,
        "expected_mapping": list(oracle.truth_colors_by_call),
        "observed_mapping": list(observed_colors),
        "first_divergence": first_div,
        "visible_fingerprint": trace.visible_fingerprint,
    }


def evaluate_structural_suite(
    cases: list[Case],
    traces: dict[str, Trace],
) -> dict[str, Any]:
    """Run full structural analysis across fixed-b and fixed-v groups + per-case truth checks.

    Returns a comprehensive dict containing per-case results, fixed-b stability,
    fixed-v collision analysis, per-mode pass/fail, minimal counterexamples, and exit_code.
    """
    if not cases:
        return {
            "total_cases": 0,
            "exit_code": EXIT_INCOMPLETE,
            "overall_status": "incomplete",
            "reason": "Empty structural case list cannot pass.",
            "results": [],
            "by_mode": {},
            "fixed_b_groups": {},
            "fixed_v_groups": {},
        }

    per_case_results: list[dict[str, Any]] = []
    oracle_by_case: dict[str, OracleTruth] = {}
    missing_cases: list[str] = []

    for case in cases:
        msgs = build_neutral_messages(case)
        oracle = compute_oracle_truth(msgs)
        oracle_by_case[case.case_id] = oracle
        if case.case_id not in traces:
            missing_cases.append(case.case_id)
            per_case_results.append(
                {
                    "case_id": case.case_id,
                    "mode": case.mode,
                    "k": case.k,
                    "status": "not_run",
                    "evidence_level": None,
                    "observed_layer": None,
                    "binding_mechanism": None,
                    "expected_mapping": list(oracle.truth_colors_by_call),
                    "observed_mapping": None,
                    "first_divergence": {"type": "missing_trace"},
                    "visible_fingerprint": None,
                }
            )
            continue
        tr = traces[case.case_id]
        res = evaluate_single_trace(case, tr, oracle)
        per_case_results.append(res)

    result_by_id = {r["case_id"]: r for r in per_case_results}

    # Group by fixed b: (mode, k, b)
    fixed_b_buckets: dict[tuple[str, int, tuple[int, ...]], list[Case]] = defaultdict(list)
    # Group by fixed v: (mode, k, v)
    fixed_v_buckets: dict[tuple[str, int, tuple[int, ...]], list[Case]] = defaultdict(list)
    for c in cases:
        fixed_b_buckets[(c.mode, c.k, c.b)].append(c)
        fixed_v_buckets[(c.mode, c.k, c.v)].append(c)

    # Fixed-b analysis: for identical ground truth b across arrival permutations p,
    # every case must recover b accurately.
    fixed_b_summary_by_mode: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total_groups": 0, "all_correct_groups": 0, "failing_groups": 0}
    )
    for (mode, _k, _b), group_cases in fixed_b_buckets.items():
        fixed_b_summary_by_mode[mode]["total_groups"] += 1
        statuses = [result_by_id[c.case_id]["status"] for c in group_cases]
        if all(s == "correct" for s in statuses):
            fixed_b_summary_by_mode[mode]["all_correct_groups"] += 1
        elif any(s == "wrong" for s in statuses):
            fixed_b_summary_by_mode[mode]["failing_groups"] += 1

    # Fixed-v collision analysis: for identical arrival image sequence v, distinct ground truths b
    # MUST NOT share the exact same model-visible fingerprint (when media_order is observed!).
    collisions: list[dict[str, Any]] = []
    fixed_v_summary_by_mode: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total_groups": 0,
            "collision_free_groups": 0,
            "groups_with_collisions": 0,
            "total_collision_pairs": 0,
            "recoverable_mappings_min_ratio": None,
        }
    )

    for (mode, k, v), group_cases in sorted(fixed_v_buckets.items()):
        bucket_info = fixed_v_summary_by_mode[mode]
        bucket_info["total_groups"] += 1

        # Only evaluate collisions when media_order is actually observed (not template_only!)
        observable = [
            c
            for c in group_cases
            if c.case_id in traces
            and traces[c.case_id].media_order is not None
            and traces[c.case_id].visible_fingerprint is not None
        ]
        if len(observable) != len(group_cases):
            continue

        fp_to_cases: dict[str, list[Case]] = defaultdict(list)
        for c in observable:
            fp_to_cases[traces[c.case_id].visible_fingerprint].append(c)  # type: ignore[index]

        group_has_collision = False
        distinct_fp_count = len(fp_to_cases)
        ratio = distinct_fp_count / len(group_cases)
        prev_min = bucket_info["recoverable_mappings_min_ratio"]
        if prev_min is None or ratio < prev_min:
            bucket_info["recoverable_mappings_min_ratio"] = ratio

        for fp, collided in fp_to_cases.items():
            # Distinct ground truths b colliding on the exact same visible input
            distinct_bs = {c.b for c in collided}
            if len(distinct_bs) > 1:
                group_has_collision = True
                # Count distinct colliding pairs (ordered by case_id for determinism)
                sorted_c = sorted(collided, key=lambda x: x.case_id)
                bucket_info["total_collision_pairs"] += len(sorted_c) - 1
                # Tag each involved case with collision evidence if not already failed
                c0, c1 = sorted_c[0], sorted_c[1]
                collisions.append(
                    {
                        "mode": mode,
                        "k": k,
                        "v": list(v),
                        "visible_fingerprint": fp,
                        "distinct_truths_colliding": len(distinct_bs),
                        "example_case_a": c0.case_id,
                        "example_b_a": list(c0.b),
                        "example_p_a": list(c0.p),
                        "example_case_b": c1.case_id,
                        "example_b_b": list(c1.b),
                        "example_p_b": list(c1.p),
                    }
                )
                for cx in sorted_c:
                    r = result_by_id[cx.case_id]
                    r["collision_fingerprint"] = fp
                    r["collision_peer_case_id"] = c1.case_id if cx.case_id == c0.case_id else c0.case_id
                    if r["status"] == "correct":
                        r["status"] = "wrong"
                        r["first_divergence"] = {
                            "type": "visible_fingerprint_collision",
                            "visible_fingerprint": fp,
                            "peer_case_id": r["collision_peer_case_id"],
                        }

        if group_has_collision:
            bucket_info["groups_with_collisions"] += 1
        else:
            bucket_info["collision_free_groups"] += 1

    # Aggregate per-mode verdicts and overall exit code (precedence: 2 > 1 > 3 > 0)
    by_mode: dict[str, dict[str, Any]] = {}
    modes_present = sorted({c.mode for c in cases})
    overall_has_incomplete = bool(missing_cases)
    overall_has_fail = False
    overall_has_unsupported = False

    for mode in modes_present:
        m_results = [r for r in per_case_results if r["mode"] == mode]
        counts = defaultdict(int)
        for r in m_results:
            counts[r["status"]] += 1

        if counts["not_run"] > 0 or len(m_results) == 0:
            mode_verdict = "incomplete"
            overall_has_incomplete = True
        elif counts["wrong"] > 0 or fixed_v_summary_by_mode[mode]["groups_with_collisions"] > 0:
            mode_verdict = "fail"
            overall_has_fail = True
        elif counts["unsupported"] > 0 or counts["order_restricted"] > 0:
            mode_verdict = "unsupported"
            overall_has_unsupported = True
        else:
            mode_verdict = "pass"

        # Minimal failing example for this mode (smallest k first)
        failing_sorted = sorted(
            [r for r in m_results if r["status"] == "wrong"],
            key=lambda r: (r["k"], r["case_id"]),
        )
        by_mode[mode] = {
            "verdict": mode_verdict,
            "total": len(m_results),
            "status_counts": dict(counts),
            "fixed_b": dict(fixed_b_summary_by_mode[mode]),
            "fixed_v": dict(fixed_v_summary_by_mode[mode]),
            "minimal_failure": failing_sorted[0] if failing_sorted else None,
        }

    if overall_has_incomplete:
        exit_code = EXIT_INCOMPLETE
        overall_status = "incomplete"
    elif overall_has_fail:
        exit_code = EXIT_FAIL
        overall_status = "fail"
    elif overall_has_unsupported:
        exit_code = EXIT_UNSUPPORTED
        overall_status = "unsupported"
    else:
        exit_code = EXIT_PASS
        overall_status = "pass"

    # Pick minimal overall counterexample (smallest k) + k=3 non-involution + k=4 partial-shift if present
    all_failures = sorted(
        [r for r in per_case_results if r["status"] == "wrong"],
        key=lambda r: (r["k"], 0 if r["mode"] == "pure" else 1, r["case_id"]),
    )

    return {
        "total_cases": len(cases),
        "missing_cases": len(missing_cases),
        "overall_status": overall_status,
        "exit_code": exit_code,
        "by_mode": by_mode,
        "fixed_b_groups_total": len(fixed_b_buckets),
        "fixed_v_groups_total": len(fixed_v_buckets),
        "collisions_count": len(collisions),
        "minimal_collision": collisions[0] if collisions else None,
        "minimal_failure": all_failures[0] if all_failures else None,
        "results": per_case_results,
    }

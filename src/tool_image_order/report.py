"""Run artifacts, Markdown reporting, report recomputation, and run-to-run comparison."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .assets import generate_assets
from .cases import Case, generate_cases
from .constants import (
    EXIT_INCOMPLETE,
    PARSER_VERSION,
    SCHEMA_VERSION,
    SUITE_VERSION,
)
from .oracle import evaluate_structural_suite
from .schemas import validate_record, validate_run_bundle
from .scoring import summarize_behavior_results
from .trace import Trace


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_digest() -> str:
    """Identify the running package independently of checkout paths and build products."""
    root = Path(__file__).parent
    files = sorted([*root.rglob("*.py"), *(root / "schemas").glob("*.json")])
    h = hashlib.sha256()
    for path in files:
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def compute_dataset_digest(cases: list[Case]) -> str:
    """Compute a deterministic logical SHA-256 over assets and sorted cases."""
    h = hashlib.sha256()
    for a in generate_assets():
        h.update(
            json.dumps(a.to_metadata_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        h.update(b"\n")
    for c in sorted(cases, key=lambda x: x.case_id):
        h.update(json.dumps(c.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def make_run_manifest(
    *,
    run_id: str,
    suite: str,
    track: str,
    adapter: str,
    evidence_level: str,
    cases: list[Case],
    source_digest: str | None = None,
    model: str | None = None,
    model_revision: str | None = None,
    quantization: str | None = None,
    tokenizer_digest: str | None = None,
    template_digest: str | None = None,
    engine_version: str | None = None,
    frontend: str | None = None,
    request_format: str | None = None,
    decoding: dict[str, Any] | None = None,
    capabilities: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "source_digest": source_digest or package_digest(),
        "source_kind": "declared" if source_digest else "package_sha256",
        "suite_version": SUITE_VERSION,
        "dataset_digest": compute_dataset_digest(cases),
        "suite": suite,
        "track": track,
        "adapter": adapter,
        "evidence_level": evidence_level,
        "model": model,
        "model_revision": model_revision,
        "quantization": quantization,
        "tokenizer_digest": tokenizer_digest,
        "template_digest": template_digest,
        "engine_version": engine_version,
        "frontend": frontend,
        "request_format": request_format,
        "decoding": dict(decoding or {}),
        "capabilities": dict(capabilities or {}),
        "created_at": utc_now_iso(),
        "parser_version": PARSER_VERSION,
    }
    if extra:
        manifest.update(extra)
    validate_record("run", manifest)
    return manifest


def _fmt_rate(rate: dict[str, Any] | None) -> str:
    if not rate or rate.get("value") is None:
        den = 0 if not rate else rate.get("denominator", 0)
        num = 0 if not rate else rate.get("numerator", 0)
        return f"N/A ({num}/{den})"
    return f"{rate['value'] * 100:.1f}% ({rate['numerator']}/{rate['denominator']})"


def render_structural_report(manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Tool Image Order — Structural Check Report (`{manifest['run_id']}`)",
        "",
        f"- **Verdict**: `{summary['overall_status']}` (exit code `{summary['exit_code']}`)",
        f"- **Adapter**: `{manifest['adapter']}`",
        f"- **Evidence Level**: `{manifest['evidence_level']}`",
        f"- **Suite**: `{manifest['suite']}` (`suite_version={manifest['suite_version']}`, `cases={summary['total_cases']}`)",
        "",
    ]

    mf = summary.get("minimal_failure")
    mc = summary.get("minimal_collision")
    if mf or mc:
        lines.append("## Minimal Failure")
        lines.append("")
        if mf:
            lines.extend(
                [
                    f"- **Case ID**: `{mf['case_id']}` (`mode={mf['mode']}`, `k={mf['k']}`)",
                    f"- **Observed Layer**: `{mf.get('observed_layer')}` (`evidence_level={mf.get('evidence_level')}`)",
                    f"- **Expected Mapping (by call)**: `{mf.get('expected_mapping')}`",
                    f"- **Observed Mapping (by call)**: `{mf.get('observed_mapping')}`",
                    f"- **First Divergence**: `{json.dumps(mf.get('first_divergence'), ensure_ascii=False)}`",
                    f"- **Replay Command**: `tool-image-order replay --run <run_dir> --case-id {mf['case_id']} --dry-run`",
                    "",
                ]
            )
        if mc:
            lines.extend(
                [
                    "### Fixed-v Visible Input Collision Example",
                    "",
                    f"- **Mode / k / v**: `mode={mc['mode']}`, `k={mc['k']}`, `v={mc['v']}`",
                    f"- **Distinct Ground Truths Colliding**: `{mc['distinct_truths_colliding']}`",
                    f"- **Pair**: `{mc['example_case_a']}` (`b={mc['example_b_a']}, p={mc['example_p_a']}`) vs `{mc['example_case_b']}` (`b={mc['example_b_b']}, p={mc['example_p_b']}`)",
                    f"- **Visible Fingerprint**: `{mc['visible_fingerprint'][:16]}...`",
                    "",
                ]
            )

    lines.append("## Summary by Mode")
    lines.append("")
    lines.append(
        "| Mode | Verdict | Total | Correct | Wrong | Unsupported | Fixed-b All-Correct | Fixed-v Collision-Free |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for mode, info in sorted(summary.get("by_mode", {}).items()):
        sc = info.get("status_counts", {})
        fb = info.get("fixed_b", {})
        fv = info.get("fixed_v", {})
        lines.append(
            f"| `{mode}` | `{info['verdict']}` | {info['total']} | "
            f"{sc.get('correct', 0)} | {sc.get('wrong', 0)} | "
            f"{sc.get('unsupported', 0) + sc.get('order_restricted', 0)} | "
            f"{fb.get('all_correct_groups', 0)}/{fb.get('total_groups', 0)} | "
            f"{fv.get('collision_free_groups', 0)}/{fv.get('total_groups', 0)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _preflight_requests(manifest: dict[str, Any]) -> int:
    checks = manifest.get("capabilities", {}).get("checks", {})
    return sum(check.get("attempts", 0) for check in checks.values())


def render_behavior_report(manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    sc = ov["status_counts"]
    lines: list[str] = [
        f"# Tool Image Order — Behavior Probe Report (`{manifest['run_id']}`)",
        "",
        f"- **Verdict**: `{summary['verdict']}` (collect exit `{summary['exit_code_collect']}`, strict exit `{summary['exit_code_strict']}`)",
        f"- **Model**: `{manifest.get('model')}` (revision: `{manifest.get('model_revision')}`)",
        f"- **Engine / Frontend**: `{manifest.get('engine_version')}` / `{manifest.get('frontend')}`",
        f"- **Adapter / Request Format**: `{manifest['adapter']}` / `{manifest.get('request_format')}`",
        f"- **Evidence Level**: `{manifest['evidence_level']}`",
        f"- **Suite**: `{manifest['suite']}` (`planned={ov['planned']}`, `attempted={ov['attempted']}`, `valid={ov['valid']}`, `correct={sc['correct']}`, `wrong={sc['wrong']}`, `not_run={sc['not_run']}`)",
        f"- **Request accounting**: preflight={_preflight_requests(manifest)}, skipped after preflight={ov['skipped_preflight']}, benchmark attempts including retries={ov['requests_including_retries']}, rejected after sending={ov['rejected_after_send']}",
        "",
    ]

    mf = summary.get("minimal_failure")
    if mf:
        lines.extend(
            [
                "## Minimal Failure",
                "",
                f"- **Case ID**: `{mf['case_id']}` (`mode={mf['mode']}`, `k={mf['k']}`, `stratum={mf.get('stratum')}`)",
                f"- **Status**: `{mf['status']}` (`finish_reason={mf.get('finish_reason')}`)",
                f"- **Expected vs Predicted**: expected `{mf.get('expected')}`, predicted `{mf.get('prediction')}`, position-error prediction `{mf.get('position_prediction')}` (`matched_position_error={mf.get('matched_position_error')}`)",
                f"- **Replay Command**: `tool-image-order replay --run <run_dir> --case-id {mf['case_id']} --dry-run`",
                "",
            ]
        )

    macro_all = summary["macro_by_k"]["accuracy_all"]
    macro_valid = summary["macro_by_k"]["accuracy_valid"]
    macro_all_str = "N/A" if macro_all is None else f"{macro_all * 100:.1f}%"
    macro_valid_str = "N/A" if macro_valid is None else f"{macro_valid * 100:.1f}%"

    lines.extend(
        [
            "## Overall Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Accuracy (all attempted) | {_fmt_rate(ov['accuracy_all'])} |",
            f"| Valid answer rate | {_fmt_rate(ov['valid_rate'])} |",
            f"| Accuracy (valid answers) | {_fmt_rate(ov['accuracy_valid'])} |",
            f"| Macro-average across k (all) | {macro_all_str} |",
            f"| Macro-average across k (valid) | {macro_valid_str} |",
            f"| Predicted v[t] when target moved & valid | {_fmt_rate(ov['position_swap_when_moved_valid'])} |",
            "",
            "## Breakdown by Mode, k, and Stratum",
            "",
            "| Slice | Planned | Attempted | Valid | Acc (All) | Acc (Valid) | v[t] Swap (Moved) |",
            "|---|---:|---:|---:|---|---|---|",
        ]
    )
    for slice_name, b in sorted(summary.get("by_mode_k_stratum", {}).items()):
        lines.append(
            f"| `{slice_name}` | {b['planned']} | {b['attempted']} | {b['valid']} | "
            f"{_fmt_rate(b['accuracy_all'])} | {_fmt_rate(b['accuracy_valid'])} | "
            f"{_fmt_rate(b['position_swap_when_moved_valid'])} |"
        )

    pt = summary.get("paired_transitions", {})
    lines.extend(
        [
            "",
            "## Paired Ordered-to-Moved Transitions `(k, mode, r, t)`",
            "",
            f"- Pair groups where ordered baseline was correct: **{pt.get('ordered_correct_pairs', 0)} / {pt.get('pair_groups', 0)}**",
            f"- Moved cases under ordered-correct pairs: **{pt.get('moved_total_under_ordered_correct', 0)}**",
            f"  - Still correct: **{pt.get('ordered_correct_to_moved_correct', 0)}**",
            f"  - Correct -> Wrong: **{pt.get('ordered_correct_to_moved_wrong', 0)}**",
            f"  - Correct -> Invalid/Empty/Truncated: **{pt.get('ordered_correct_to_moved_invalid', 0)}**",
            f"  - Predicted `v[t]` when both ordered & moved valid: **{pt.get('moved_predicted_vt_under_ordered_correct', 0)} / {pt.get('moved_valid_under_ordered_correct', 0)}**",
            "",
        ]
    )
    return "\n".join(lines)


def write_structural_run(
    out_dir: Path,
    manifest: dict[str, Any],
    cases: list[Case],
    evaluation: dict[str, Any],
    traces: dict[str, Trace],
) -> dict[str, Any]:
    """Persist manifest.json, results.jsonl, summary.json, report.md, and representative failures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    failures_dir = out_dir / "failures"

    case_by_id = {c.case_id: c for c in cases}

    # Select failure files to persist: minimal failure per (mode, k), plus k=3 non-involution
    # and k=4 partial shift examples, plus minimal collision pair.
    failure_ids_to_save: set[str] = set()
    seen_mk: set[tuple[str, int]] = set()
    for r in sorted(evaluation["results"], key=lambda x: (x["k"], x["mode"], x["case_id"])):
        if r["status"] in ("wrong", "unsupported", "order_restricted"):
            mk = (r["mode"], int(r["k"]))
            if mk not in seen_mk:
                seen_mk.add(mk)
                failure_ids_to_save.add(r["case_id"])
            c = case_by_id[r["case_id"]]
            # Explicitly capture k=3 non-involution (2,0,1) and k=4 partial-shift (3,1,2,0)
            if c.k == 3 and c.p == (2, 0, 1) and len(failure_ids_to_save) < 20:
                failure_ids_to_save.add(r["case_id"])
            if c.k == 4 and c.p == (3, 1, 2, 0) and len(failure_ids_to_save) < 24:
                failure_ids_to_save.add(r["case_id"])

    mc = evaluation.get("minimal_collision")
    if mc:
        failure_ids_to_save.add(mc["example_case_a"])
        failure_ids_to_save.add(mc["example_case_b"])

    result_rows: list[dict[str, Any]] = []
    for r in evaluation["results"]:
        cid = r["case_id"]
        c = case_by_id[cid]
        ev_ref = None
        if cid in failure_ids_to_save and cid in traces:
            failures_dir.mkdir(parents=True, exist_ok=True)
            ev_ref = f"failures/{cid}.json"
            fail_payload = {
                "case": c.to_dict(),
                "evaluation": r,
                "trace": traces[cid].to_dict(),
            }
            (out_dir / ev_ref).write_text(
                json.dumps(fail_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        row = {
            "run_id": manifest["run_id"],
            "case_id": cid,
            "track": "structural",
            "mode": c.mode,
            "k": c.k,
            "stratum": None,
            "pair_key": None,
            "status": r["status"],
            "prediction": r["observed_mapping"],
            "expected": r["expected_mapping"],
            "target_moved": None,
            "position_prediction": None,
            "matched_position_error": None,
            "finish_reason": None,
            "attempt": 1 if r["status"] != "not_run" else 0,
            "failure_reason": (
                None
                if r.get("first_divergence") is None
                else json.dumps(r["first_divergence"], sort_keys=True, ensure_ascii=False)
            ),
            "evidence_ref": ev_ref,
            "visible_fingerprint": r.get("visible_fingerprint"),
            "binding_mechanism": r.get("binding_mechanism"),
            "observed_layer": r.get("observed_layer"),
            "evidence_level": r.get("evidence_level"),
        }
        result_rows.append(row)

    validate_run_bundle(manifest, result_rows, valid_case_ids=set(case_by_id))

    summary = {k: v for k, v in evaluation.items() if k != "results"}
    summary["run_id"] = manifest["run_id"]
    summary["track"] = "structural"

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in result_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        render_structural_report(manifest, summary), encoding="utf-8"
    )
    return summary


def write_behavior_run(
    out_dir: Path,
    manifest: dict[str, Any],
    result_rows: list[dict[str, Any]],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate and write manifest.json, results.jsonl, summary.json, and report.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_run_bundle(manifest, result_rows)
    summary = summarize_behavior_results(result_rows, strict=strict)
    summary["run_id"] = manifest["run_id"]
    summary["track"] = "behavior"
    summary["preflight_requests"] = _preflight_requests(manifest)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in result_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        render_behavior_report(manifest, summary), encoding="utf-8"
    )
    return summary


def load_run_dir(run_dir: Path, *, allow_partial: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and validate manifest.json + results.jsonl from a run directory."""
    manifest_path = run_dir / "manifest.json"
    results_path = run_dir / "results.jsonl"
    if not manifest_path.exists() or not results_path.exists():
        raise FileNotFoundError(
            f"Run directory {run_dir} must contain manifest.json and results.jsonl"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    validate_run_bundle(manifest, rows)
    if not allow_partial:
        # A probe flushes each row to disk. A partial file is valid for resume
        # but cannot determine a verdict for the original selection.
        planned = generate_cases(manifest["suite"], **manifest.get("selection", {}))
        if compute_dataset_digest(planned) != manifest["dataset_digest"]:
            raise ValueError("Saved dataset digest does not match the run selection")
        expected = {case.case_id for case in planned}
        saved = {row["case_id"] for row in rows}
        if not expected or saved != expected:
            raise ValueError(
                f"Incomplete run: {len(expected - saved)} missing, "
                f"{len(saved - expected)} unexpected cases. Finish the run before scoring."
            )
    return manifest, rows


def recompute_report_from_run(
    run_dir: Path,
    out_dir: Path | None = None,
    *,
    strict: bool = False,
) -> tuple[dict[str, Any], str]:
    """Recompute summary.json and report.md directly from manifest.json + results.jsonl."""
    manifest, rows = load_run_dir(run_dir)
    target_dir = out_dir if out_dir is not None else run_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if manifest["track"] == "behavior":
        summary = summarize_behavior_results(rows, strict=strict)
        summary["run_id"] = manifest["run_id"]
        summary["track"] = "behavior"
        summary["preflight_requests"] = _preflight_requests(manifest)
        md = render_behavior_report(manifest, summary)
    else:
        # Recompute structural summary strictly from result rows
        if not rows:
            summary = {
                "run_id": manifest["run_id"],
                "track": "structural",
                "total_cases": 0,
                "overall_status": "incomplete",
                "exit_code": EXIT_INCOMPLETE,
                "by_mode": {},
            }
        else:
            from collections import defaultdict
            from .constants import EXIT_FAIL, EXIT_PASS, EXIT_UNSUPPORTED

            by_mode: dict[str, Any] = {}
            has_inc = False
            has_fail = False
            has_unsup = False
            for mode in sorted({r["mode"] for r in rows}):
                m_rows = [r for r in rows if r["mode"] == mode]
                sc: dict[str, int] = defaultdict(int)
                for r in m_rows:
                    sc[r["status"]] += 1
                if sc["not_run"] > 0 or not m_rows:
                    mv = "incomplete"
                    has_inc = True
                elif sc["wrong"] > 0:
                    mv = "fail"
                    has_fail = True
                elif sc["unsupported"] > 0 or sc["order_restricted"] > 0:
                    mv = "unsupported"
                    has_unsup = True
                else:
                    mv = "pass"
                fails = sorted(
                    [r for r in m_rows if r["status"] == "wrong"],
                    key=lambda x: (x["k"], x["case_id"]),
                )
                by_mode[mode] = {
                    "verdict": mv,
                    "total": len(m_rows),
                    "status_counts": dict(sc),
                    "minimal_failure": (
                        {
                            "case_id": fails[0]["case_id"],
                            "mode": fails[0]["mode"],
                            "k": fails[0]["k"],
                            "expected_mapping": fails[0]["expected"],
                            "observed_mapping": fails[0]["prediction"],
                            "first_divergence": fails[0].get("failure_reason"),
                            "observed_layer": fails[0].get("observed_layer"),
                            "evidence_level": fails[0].get("evidence_level"),
                        }
                        if fails
                        else None
                    ),
                }
            if has_inc:
                ec, st = EXIT_INCOMPLETE, "incomplete"
            elif has_fail:
                ec, st = EXIT_FAIL, "fail"
            elif has_unsup:
                ec, st = EXIT_UNSUPPORTED, "unsupported"
            else:
                ec, st = EXIT_PASS, "pass"
            all_fails = sorted(
                [r for r in rows if r["status"] == "wrong"],
                key=lambda x: (x["k"], x["mode"], x["case_id"]),
            )
            summary = {
                "run_id": manifest["run_id"],
                "track": "structural",
                "total_cases": len(rows),
                "overall_status": st,
                "exit_code": ec,
                "by_mode": by_mode,
                "minimal_failure": (
                    {
                        "case_id": all_fails[0]["case_id"],
                        "mode": all_fails[0]["mode"],
                        "k": all_fails[0]["k"],
                        "expected_mapping": all_fails[0]["expected"],
                        "observed_mapping": all_fails[0]["prediction"],
                        "first_divergence": all_fails[0].get("failure_reason"),
                        "observed_layer": all_fails[0].get("observed_layer"),
                        "evidence_level": all_fails[0].get("evidence_level"),
                    }
                    if all_fails
                    else None
                ),
            }
        md = render_structural_report(manifest, summary)

    (target_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (target_dir / "report.md").write_text(md, encoding="utf-8")
    return summary, md


def compare_runs(base_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Compare two runs strictly on common case_ids with matching track and suite_version."""
    m_base, rows_base = load_run_dir(base_dir)
    m_cand, rows_cand = load_run_dir(candidate_dir)

    protocol_compatible = (
        m_base["track"] == m_cand["track"]
        and m_base["suite_version"] == m_cand["suite_version"]
    )
    by_id_base = {r["case_id"]: r for r in rows_base}
    by_id_cand = {r["case_id"]: r for r in rows_cand}

    all_ids = sorted(set(by_id_base) | set(by_id_cand))
    common_ids = sorted(set(by_id_base) & set(by_id_cand))
    missing_in_base = sorted(set(by_id_cand) - set(by_id_base))
    missing_in_cand = sorted(set(by_id_base) - set(by_id_cand))

    new_failures: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    unchanged_pass: list[str] = []
    unchanged_fail: list[str] = []
    incomparable: list[dict[str, Any]] = []

    non_comparable_statuses = {"not_run", "request_error", "unsupported", "order_restricted"}

    for cid in common_ids:
        rb = by_id_base[cid]
        rc = by_id_cand[cid]
        if not protocol_compatible or (
            rb["status"] in non_comparable_statuses or rc["status"] in non_comparable_statuses
        ):
            incomparable.append(
                {"case_id": cid, "base_status": rb["status"], "candidate_status": rc["status"]}
            )
            continue
        b_ok = rb["status"] == "correct"
        c_ok = rc["status"] == "correct"
        if b_ok and c_ok:
            unchanged_pass.append(cid)
        elif b_ok and not c_ok:
            new_failures.append(
                {
                    "case_id": cid,
                    "base_status": rb["status"],
                    "candidate_status": rc["status"],
                    "expected": rc.get("expected"),
                    "candidate_prediction": rc.get("prediction"),
                }
            )
        elif not b_ok and c_ok:
            fixed.append(
                {
                    "case_id": cid,
                    "base_status": rb["status"],
                    "candidate_status": rc["status"],
                    "base_prediction": rb.get("prediction"),
                    "expected": rc.get("expected"),
                }
            )
        else:
            unchanged_fail.append(cid)

    return {
        "protocol_compatible": protocol_compatible,
        "base_run_id": m_base["run_id"],
        "candidate_run_id": m_cand["run_id"],
        "track": m_base["track"],
        "suite_version": m_base["suite_version"],
        "total_union_cases": len(all_ids),
        "common_cases": len(common_ids),
        "missing_in_base_count": len(missing_in_base),
        "missing_in_candidate_count": len(missing_in_cand),
        "counts": {
            "new_failures": len(new_failures),
            "fixed": len(fixed),
            "unchanged_pass": len(unchanged_pass),
            "unchanged_fail": len(unchanged_fail),
            "incomparable": len(incomparable),
        },
        "new_failures": new_failures[:50],
        "fixed": fixed[:50],
        "incomparable": incomparable[:50],
        "missing_in_base": missing_in_base[:50],
        "missing_in_candidate": missing_in_cand[:50],
    }

"""Generate docs/results.md tables directly from validated run directories.

Separates:
1. Synthetic validator controls (evidence_level='simulated', adapter in synthetic set)
2. Real offline structural checks (processor vs template_only vs simulated)
3. Measured real-model behavior runs (processor / http_only, non-synthetic)

Never fabricates rows or mixes legacy/simulated runs into measured deployment tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tool_image_order.adapters.synthetic import SYNTHETIC_ADAPTERS
from tool_image_order.report import load_run_dir
from tool_image_order.scoring import summarize_behavior_results


def _fmt_pct(rate: dict[str, Any] | None) -> str:
    if not rate or rate.get("value") is None:
        return "N/A"
    return f"{rate['value'] * 100:.1f}% ({rate['numerator']}/{rate['denominator']})"


def generate_results_markdown(run_dirs: list[Path]) -> str:
    synth_rows: list[str] = []
    offline_real_rows: list[str] = []
    measured_behavior_rows: list[str] = []
    simulated_behavior_rows: list[str] = []

    for rdir in sorted(run_dirs):
        manifest, rows = load_run_dir(rdir)
        summary_path = rdir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

        track = manifest["track"]
        adapter = manifest["adapter"]
        ev_level = manifest["evidence_level"]

        if track == "structural":
            by_mode = summary.get("by_mode", {})
            pure_v = by_mode.get("pure", {}).get("verdict", "N/A")
            named_v = by_mode.get("named", {}).get("verdict", "N/A")
            pure_fv = by_mode.get("pure", {}).get("fixed_v", {})
            named_fv = by_mode.get("named", {}).get("fixed_v", {})
            fv_str = (
                f"pure `{pure_fv.get('collision_free_groups', 0)}/{pure_fv.get('total_groups', 0)}`, "
                f"named `{named_fv.get('collision_free_groups', 0)}/{named_fv.get('total_groups', 0)}`"
            )
            exit_code = summary.get("exit_code", "?")
            if adapter in SYNTHETIC_ADAPTERS:
                synth_rows.append(
                    f"| `{adapter}` | `{ev_level}` | `{pure_v}` | `{named_v}` | {fv_str} | `{exit_code}` |"
                )
            else:
                model = manifest.get("model") or "N/A"
                rev = (manifest.get("model_revision") or "")[:12]
                frontend = manifest.get("frontend") or adapter
                offline_real_rows.append(
                    f"| `{model}` (`{rev}`) | `{frontend}` | `{ev_level}` | `{pure_v}` | `{named_v}` | {fv_str} | `{exit_code}` |"
                )
        else:
            s = summarize_behavior_results(rows)
            by_mode = s["by_mode"]
            by_st = s["by_stratum"]
            ov = s["overall"]
            pt = s["paired_transitions"]

            # Split ordered vs moved per mode
            bmks = s["by_mode_k_stratum"]
            def _agg_mode_stratum(mode_name: str, st_name: str) -> str:
                sub = [r for r in rows if r["mode"] == mode_name and r.get("stratum") == st_name]
                if not sub:
                    return "N/A"
                att = sum(1 for r in sub if r["attempt"] > 0 and r["status"] != "not_run")
                uns = sum(1 for r in sub if r["status"] in ("unsupported", "order_restricted"))
                if att > 0 and att == uns:
                    return "N/A"
                cor = sum(1 for r in sub if r["status"] == "correct")
                return f"{cor / att * 100:.1f}% ({cor}/{att})" if att else "N/A"

            model = manifest.get("model") or "N/A"
            rev = (manifest.get("model_revision") or "")[:10]
            engine = manifest.get("engine_version") or "N/A"
            frontend = manifest.get("frontend") or adapter
            suite = manifest["suite"]
            transitions = pt["moved_total_under_ordered_correct"]
            paired = f"{pt['ordered_correct_to_moved_wrong']}/{transitions}" if transitions else "N/A"
            row_md = (
                f"| `{model}` (`{rev}`) | `{engine}` | `{frontend}` | `{suite}` ({ov['attempted']}/{ov['planned']}) | "
                f"{_agg_mode_stratum('pure', 'ordered')} | {_agg_mode_stratum('pure', 'moved')} | "
                f"{_agg_mode_stratum('named', 'ordered')} | {_agg_mode_stratum('named', 'moved')} | "
                f"{_fmt_pct(ov['position_swap_when_moved_valid'])} | "
                f"{paired} | "
                f"`{ev_level}` |"
            )
            if ev_level == "simulated":
                simulated_behavior_rows.append(row_md)
            else:
                measured_behavior_rows.append(row_md)

    lines = [
        "# Verified Results (`v0.1.0`)",
        "",
        "All tables below are generated programmatically from schema-validated `results.jsonl` files.",
        "Results are compared strictly by **model revision × template × engine × frontend × request format** — never collapsed into a single model leaderboard score.",
        "",
        "## 1. Synthetic Validator Controls (`1,232` Structural Cases)",
        "",
        "These runs verify the test harness itself (`evidence_level=simulated` / `template_only`). They are **not** deployment evidence.",
        "",
        "| Adapter | Evidence Level | `pure` | `named` | Fixed-`v` Collision-Free | Exit |",
        "|---|---|---|---|---|---:|",
        *(synth_rows or ["| *(none)* | — | — | — | — | — |"]),
        "",
        "## 2. Offline Real Model Template & Processor Checks (`1,232` Structural Cases)",
        "",
        "- `processor`: real upstream encoder/processor producing both rendered text and real media order.",
        "- `template_only`: real upstream `chat_template.jinja` without media observation (exit `3` — never over-attributed).",
        "- `simulated`: real upstream `chat_template.jinja` paired with a simulated arrival-order media collector (diagnostic only).",
        "",
        "| Model (Rev) | Component / Path | Evidence Level | `pure` | `named` | Fixed-`v` Collision-Free | Exit |",
        "|---|---|---|---|---|---|---:|",
        *(offline_real_rows or ["| *(none)* | — | — | — | — | — | — |"]),
        "",
        "## 3. Measured Open-Source Model & Serving Runs (`behavior` Track)",
        "",
        "The suite column counts attempted cases out of planned cases. Preflight requests are separate. "
        "A preflight rejection skips the benchmark and has no accuracy score. "
        "Moved means the queried image changed position. Each comparison applies only to the listed configurations.",
        "",
        "| Model (Rev) | Engine | Frontend / Path | Suite (attempted/planned) | `pure` Ordered | `pure` Moved | `named` Ordered | `named` Moved | `v[t]` Swap (Moved Valid) | Ordered-OK -> Moved-Wrong | Evidence |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(measured_behavior_rows or ["| *(no measured runs attached yet)* | — | — | — | — | — | — | — | — | — | — |"]),
        "",
    ]
    if simulated_behavior_rows:
        lines.extend(
            [
                "## 4. Artificial / Simulated Behavior Controls (Non-Default Diagnostics)",
                "",
                "These runs intentionally construct a split-order or simulated path on real weights for mechanistic verification and must **not** be read as default serving behavior.",
                "",
                "| Model (Rev) | Engine | Control Path | Suite (attempted/planned) | `pure` Ordered | `pure` Moved | `named` Ordered | `named` Moved | `v[t]` Swap (Moved Valid) | Ordered-OK -> Moved-Wrong | Evidence |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
                *simulated_behavior_rows,
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenerate docs/results.md from validated run dirs.")
    ap.add_argument("--runs-root", required=True, help="Directory containing run subdirectories.")
    ap.add_argument("--out", required=True, help="Output markdown path.")
    args = ap.parse_args()

    root = Path(args.runs_root)
    run_dirs = [
        p for p in sorted(root.iterdir()) if p.is_dir() and (p / "manifest.json").exists()
    ]
    md = generate_results_markdown(run_dirs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out} from {len(run_dirs)} validated runs.")


if __name__ == "__main__":
    main()

"""Command-line interface for tool-image-order."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from jsonschema import ValidationError

from .adapters.callback import CallbackAdapter
from .adapters.http_openai import OpenAIHttpAdapter, build_chat_completions_payload, validate_extra_body
from .adapters.synthetic import SYNTHETIC_ADAPTERS, get_synthetic_adapter
from .adapters.template_jinja import JinjaTemplateAdapter
from .assets import get_assets_by_id
from .cases import (
    Case,
    build_neutral_messages,
    generate_behavior_cases,
    generate_cases,
    generate_structural_cases,
)
from .constants import (
    EXIT_FAIL,
    EXIT_INCOMPLETE,
    EXIT_PASS,
    EXIT_UNSUPPORTED,
    SUITE_VERSION,
)
from .hf_export import export_hf_dataset
from .oracle import evaluate_structural_suite
from .report import (
    compare_runs,
    compute_dataset_digest,
    package_digest,
    load_run_dir,
    make_run_manifest,
    recompute_report_from_run,
    write_behavior_run,
    write_structural_run,
)
from .scoring import build_behavior_result_row
from .trace import Trace


def _load_adapter(spec: str, *, jinja_media: str = "none") -> Any:
    if spec in SYNTHETIC_ADAPTERS:
        return get_synthetic_adapter(spec)
    if spec.startswith("jinja:"):
        tpl_path = Path(spec[len("jinja:") :])
        if jinja_media == "arrival":
            def _arrival_media(messages: list[dict[str, Any]]) -> list[Any]:
                media = []
                for m in messages:
                    if m.get("role") == "tool":
                        for b in m.get("content", []):
                            if b.get("type") == "image":
                                media.append(b)
                return media

            return JinjaTemplateAdapter(tpl_path, media_collector=_arrival_media, evidence_level="simulated")
        return JinjaTemplateAdapter(tpl_path, media_collector=None, evidence_level="template_only")
    if ":" in spec:
        mod_name, attr_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr_name)
        if callable(obj) and not hasattr(obj, "run_case"):
            return CallbackAdapter(obj, name=spec)
        return obj
    raise ValueError(
        f"Unknown adapter {spec!r}. Use one of {sorted(SYNTHETIC_ADAPTERS)}, "
        "'jinja:/path/to/chat_template.jinja', or 'module.path:callable'."
    )


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        adapter = _load_adapter(args.adapter, jinja_media=args.jinja_media)
    except Exception as exc:
        print(f"ERROR: failed to load adapter {args.adapter!r}: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE

    modes = ("pure", "named") if args.mode == "all" else (args.mode,)
    ks = tuple(int(x) for x in args.k.split(",")) if args.k else (2, 3, 4)

    try:
        cases = generate_cases(args.suite, variant=args.variant, modes=modes, ks=ks)  # type: ignore[arg-type]
    except Exception as exc:
        print(f"ERROR: invalid suite configuration: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE

    if not cases:
        print("ERROR: zero cases selected; empty run cannot pass.", file=sys.stderr)
        return EXIT_INCOMPLETE

    traces: dict[str, Trace] = {}
    for c in cases:
        msgs = build_neutral_messages(c)
        traces[c.case_id] = adapter.run_case(c, msgs)

    evaluation = evaluate_structural_suite(cases, traces)
    ev_level = getattr(adapter, "evidence_level", None)
    if ev_level is None:
        first_trace = next(iter(traces.values()))
        ev_level = first_trace.evidence_level

    out_dir = Path(args.out)
    run_id = args.run_id or f"check_{args.adapter.replace(':', '_').replace('/', '_')}_{args.suite}"
    manifest = make_run_manifest(
        run_id=run_id,
        suite=args.suite,
        track="structural",
        adapter=args.adapter,
        evidence_level=ev_level,
        cases=cases,
        source_digest=args.source_digest,
        model=args.model,
        model_revision=args.model_revision,
        template_digest=getattr(adapter, "template_digest", None),
        engine_version=args.engine_version,
        frontend=args.frontend,
        request_format="neutral_messages",
        extra={"selection": {"modes": list(modes), "ks": list(ks), "variant": args.variant}},
    )
    summary = write_structural_run(out_dir, manifest, cases, evaluation, traces)

    print(
        f"[check] adapter={args.adapter} suite={args.suite} cases={summary['total_cases']} "
        f"status={summary['overall_status']} exit={summary['exit_code']} out={out_dir}"
    )
    for mode, info in sorted(summary["by_mode"].items()):
        print(
            f"  - mode={mode}: verdict={info['verdict']} "
            f"counts={info['status_counts']} "
            f"fixed_v_collision_free={info['fixed_v']['collision_free_groups']}/{info['fixed_v']['total_groups']}"
        )
    return int(summary["exit_code"])


def _check_resume(previous: dict[str, Any], current: dict[str, Any],
                  rows: list[dict[str, Any]], cases: list[Case], run_id: str | None) -> None:
    """Check identity and the full previous selection before any I/O to the endpoint."""
    if run_id is not None and previous["run_id"] != run_id:
        raise ValueError("different run_id")
    for field in (
        "track", "schema_version", "suite_version", "parser_version", "model",
        "model_revision", "quantization", "tokenizer_digest", "template_digest",
        "engine_version", "frontend", "adapter", "request_format", "decoding",
        "endpoint_digest", "source_digest", "package_digest",
    ):
        if previous.get(field) != current[field]:
            raise ValueError(f"different or missing {field}")
    # The whole-suite digest changes on quick -> full. Rebuild the old subset
    # independently so that an interrupted run can still verify missing cases.
    old_cases = generate_cases(previous["suite"], **previous["selection"])
    if compute_dataset_digest(old_cases) != previous["dataset_digest"]:
        raise ValueError("previous dataset digest does not match this generator")
    requested = {c.case_id: c for c in cases}
    old = {c.case_id: c for c in old_cases}
    if not old or any(requested.get(cid) != c for cid, c in old.items()):
        raise ValueError("new selection must contain the unchanged previous cases")
    for row in rows:
        case = old.get(row["case_id"])
        if case is None or row["expected"] != case.expected_color:
            raise ValueError("saved result does not belong to the previous selection")


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.suite not in ("quick", "smoke", "full"):
        print(f"ERROR: probe requires behavior suite quick|smoke|full, got {args.suite!r}", file=sys.stderr)
        return EXIT_INCOMPLETE

    modes = ("pure", "named") if args.mode == "all" else (args.mode,)
    ks = tuple(int(x) for x in args.k.split(",")) if args.k else (2, 3, 4)
    cases = generate_cases(
        args.suite,
        variant=args.variant,
        modes=modes,
        ks=ks,
        sort_by_execution_order=True,
    )
    if not cases:
        print("ERROR: zero cases selected; empty run cannot pass.", file=sys.stderr)
        return EXIT_INCOMPLETE

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    try:
        extra_body = json.loads(args.extra_body) if args.extra_body is not None else None
        validate_extra_body(extra_body)
    except ValueError as exc:
        print(f"ERROR: invalid --extra-body: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE

    adapter = OpenAIHttpAdapter(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_backoff_s=args.retry_backoff,
        client_sorted=args.client_sorted,
        extra_body=extra_body,
    )

    out_dir = Path(args.out)
    failures_dir = out_dir / "failures"
    attempts_file = out_dir / "attempts.jsonl"
    results_file = out_dir / "results.jsonl"
    run_id = args.run_id or f"probe_{args.model.replace('/', '_')}_{args.suite}"
    existing_rows: dict[str, dict[str, Any]] = {}
    capabilities: dict[str, Any] = {}

    decoding_cfg = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "client_sorted": args.client_sorted,
        "extra_body": extra_body or {},
    }

    manifest = make_run_manifest(
        run_id=run_id,
        suite=args.suite,
        track="behavior",
        adapter=adapter.adapter_name,
        evidence_level="http_only",
        cases=cases,
        source_digest=args.source_digest,
        model=args.model,
        model_revision=args.model_revision,
        quantization=args.quantization,
        tokenizer_digest=args.tokenizer_digest,
        template_digest=args.template_digest,
        engine_version=args.engine_version,
        frontend=args.frontend,
        request_format="chat-completions + tool-image extension",
        decoding=decoding_cfg,
        extra={
            "selection": {"modes": list(modes), "ks": list(ks), "variant": args.variant},
            "endpoint_digest": hashlib.sha256(args.base_url.rstrip("/").encode()).hexdigest(),
            "package_digest": package_digest(),
        },
    )
    if args.resume and any((out_dir / name).exists() for name in
                           ("manifest.json", "results.jsonl", "attempts.jsonl")):
        try:
            previous, rows = load_run_dir(out_dir, allow_partial=True)
            _check_resume(previous, manifest, rows, cases, args.run_id)
        except (ValueError, OSError, KeyError, TypeError, ValidationError) as exc:
            print(f"ERROR: cannot resume run: {exc}", file=sys.stderr)
            return EXIT_INCOMPLETE
        manifest["run_id"] = run_id = previous["run_id"]
        manifest["created_at"] = previous["created_at"]
        capabilities = previous.get("capabilities", {})
        for row in rows:
            if row["attempt"] > 0 and row["status"] != "not_run":
                existing_rows[row["case_id"]] = row

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_preflight and not capabilities:
        capabilities = adapter.run_capability_preflight()
    elif args.skip_preflight and not capabilities:
        capabilities = {"request_format": "chat-completions + tool-image extension", "overall": "skipped"}

    manifest["capabilities"] = capabilities
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    preflight_status = capabilities.get("overall")
    final_rows: list[dict[str, Any]] = []

    if preflight_status in ("unsupported", "order_restricted", "request_error") and not args.force_after_preflight:
        # Stop before flooding an endpoint that failed capability preflight; record every planned case cleanly.
        for c in cases:
            if c.case_id in existing_rows:
                final_rows.append(existing_rows[c.case_id])
                continue
            final_rows.append(
                build_behavior_result_row(
                    run_id=run_id,
                    case=c,
                    status=preflight_status,
                    prediction=None,
                    finish_reason=None,
                    attempt=0,
                    failure_reason=f"preflight_{preflight_status}",
                    evidence_ref=None,
                )
            )
        summary = write_behavior_run(out_dir, manifest, final_rows, strict=args.strict)
        print(
            f"[probe] preflight={preflight_status} stopped before full suite; "
            f"exit={summary['exit_code']} out={out_dir}"
        )
        return int(summary["exit_code"])

    # Execute cases in fixed shuffled execution order, flushing after every case for safe resume
    if not existing_rows and results_file.exists():
        results_file.unlink()

    completed_by_id: dict[str, dict[str, Any]] = dict(existing_rows)
    pending_cases = [c for c in cases if c.case_id not in completed_by_id]

    if args.concurrency <= 1:
        for idx, c in enumerate(pending_cases, 1):
            row, evidence = adapter.probe_case(
                run_id=run_id,
                case=c,
                attempts_file=attempts_file,
            )
            if row["evidence_ref"]:
                failures_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / row["evidence_ref"]).write_text(
                    json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            completed_by_id[c.case_id] = row
            with results_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if args.progress and (idx % 20 == 0 or idx == len(pending_cases)):
                print(
                    f"  progress: {len(completed_by_id)}/{len(cases)} ({c.case_id} -> {row['status']})",
                    flush=True,
                )
    else:
        import concurrent.futures
        import threading

        write_lock = threading.Lock()

        def _worker(case_obj: Case) -> tuple[Case, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
            local_attempts: list[dict[str, Any]] = []
            row, evidence = adapter.probe_case(
                run_id=run_id,
                case=case_obj,
                attempts_sink=local_attempts,
            )
            return case_obj, row, evidence, local_attempts

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_worker, c) for c in pending_cases]
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                c, row, evidence, local_attempts = fut.result()
                with write_lock:
                    done_cnt += 1
                    with attempts_file.open("a", encoding="utf-8") as af:
                        for rec in local_attempts:
                            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if row["evidence_ref"]:
                        failures_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / row["evidence_ref"]).write_text(
                            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                    completed_by_id[c.case_id] = row
                    with results_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if args.progress and (done_cnt % 20 == 0 or done_cnt == len(pending_cases)):
                        print(
                            f"  progress: {len(completed_by_id)}/{len(cases)} ({c.case_id} -> {row['status']})",
                            flush=True,
                        )

    # Order rows canonically by execution_order for clean output
    ordered_rows = [completed_by_id[c.case_id] for c in cases]
    summary = write_behavior_run(out_dir, manifest, ordered_rows, strict=args.strict)
    ov = summary["overall"]
    print(
        f"[probe] model={args.model} suite={args.suite} attempted={ov['attempted']}/{ov['planned']} "
        f"acc_all={ov['accuracy_all']['value']} verdict={summary['verdict']} "
        f"exit={summary['exit_code']} out={out_dir}"
    )
    return int(summary["exit_code"])


def _find_case_by_id(case_id: str) -> Case:
    for variant in ("default", "renamed"):
        for c in generate_structural_cases(variant=variant):
            if c.case_id == case_id:
                return c
        for c in generate_behavior_cases(preset="full", variant=variant):
            if c.case_id == case_id:
                return c
    raise KeyError(f"Unknown case_id: {case_id!r}")


def _cmd_replay(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    try:
        manifest, rows = load_run_dir(run_dir, allow_partial=True)
    except Exception as exc:
        print(f"ERROR: could not load run {run_dir}: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE

    row_by_id = {r["case_id"]: r for r in rows}
    if args.case_id not in row_by_id:
        print(f"ERROR: case_id {args.case_id!r} not found in {run_dir}", file=sys.stderr)
        return EXIT_INCOMPLETE

    try:
        case = _find_case_by_id(args.case_id)
    except KeyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE

    messages = build_neutral_messages(case)
    decoding = manifest.get("decoding") or {}
    payload = build_chat_completions_payload(
        model=args.model or manifest.get("model") or "MODEL",
        messages=messages,
        temperature=float(decoding.get("temperature", 0.0)),
        max_tokens=int(decoding.get("max_tokens", 512)),
        seed=decoding.get("seed", 0),
        client_sorted=bool(decoding.get("client_sorted", False)),
        extra_body=decoding.get("extra_body") or None,
    )

    if args.dry_run or not args.base_url:
        if not args.dry_run and not args.base_url:
            print(
                "ERROR: re-sending a replay requires explicit --base-url (or pass --dry-run).",
                file=sys.stderr,
            )
            return EXIT_INCOMPLETE
        # Sanitize inline base64 in dry-run display unless --include-base64 is requested
        display_payload = json.loads(json.dumps(payload))
        if not args.include_base64:
            assets = get_assets_by_id()
            arr_idx = 0
            for m in display_payload["messages"]:
                if m.get("role") == "tool" and isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if b.get("type") == "image_url":
                            aid = case.asset_ids_by_arrival[arr_idx]
                            arr_idx += 1
                            a = assets[aid]
                            b["image_url"]["url"] = (
                                f"<data:image/png;base64;bytes={len(a.png_bytes)};"
                                f"raw_sha256={a.raw_sha256[:16]};rgb_sha256={a.rgb_sha256[:16]}>"
                            )
        output = {
            "dry_run": True,
            "run_id": manifest["run_id"],
            "case": case.to_dict(),
            "recorded_result": row_by_id[args.case_id],
            "reconstructed_payload": display_payload,
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return EXIT_PASS

    # Explicit live replay against user-specified --base-url
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    adapter = OpenAIHttpAdapter(
        base_url=args.base_url,
        model=args.model or manifest.get("model") or "MODEL",
        api_key=api_key,
        temperature=float(decoding.get("temperature", 0.0)),
        max_tokens=int(decoding.get("max_tokens", 512)),
        seed=decoding.get("seed", 0),
        client_sorted=bool(decoding.get("client_sorted", False)),
        extra_body=decoding.get("extra_body") or None,
    )
    row, evidence = adapter.probe_case(run_id=f"replay_{manifest['run_id']}", case=case)
    print(json.dumps({"replay_result": row, "evidence": evidence}, indent=2, ensure_ascii=False))
    if row["status"] == "correct":
        return EXIT_PASS
    if row["status"] in ("unsupported", "order_restricted"):
        return EXIT_UNSUPPORTED
    if row["status"] in ("request_error", "not_run"):
        return EXIT_INCOMPLETE
    return EXIT_FAIL


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        summary, _md = recompute_report_from_run(
            Path(args.run),
            Path(args.out) if args.out else None,
            strict=args.strict,
        )
    except Exception as exc:
        print(f"ERROR: failed to recompute report: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE
    target = args.out or args.run
    print(f"[report] run={args.run} recomputed to {target} exit={summary['exit_code']}")
    return int(summary["exit_code"])


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        diff = compare_runs(Path(args.base), Path(args.candidate))
    except Exception as exc:
        print(f"ERROR: failed to compare runs: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE
    text = json.dumps(diff, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return EXIT_PASS if diff["protocol_compatible"] else EXIT_INCOMPLETE


def _cmd_export_hf(args: argparse.Namespace) -> int:
    run_dirs = [Path(p) for p in (args.run_dir or [])]
    if args.runs_root:
        root = Path(args.runs_root)
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "manifest.json").exists():
                run_dirs.append(child)
    try:
        checksums = export_hf_dataset(
            Path(args.out),
            run_dirs=run_dirs,
            source_digest=args.source_digest,
        )
    except Exception as exc:
        print(f"ERROR: HF export failed: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE
    print(json.dumps(checksums, indent=2, ensure_ascii=False))
    return EXIT_PASS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tool-image-order",
        description="Regression suite for out-of-order multimodal parallel tool results.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {SUITE_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    # check
    p_check = sub.add_parser("check", help="Run offline CPU structural checks on an adapter.")
    p_check.add_argument("--adapter", required=True, help="Synthetic name, 'jinja:<path>', or 'mod:callable'.")
    p_check.add_argument("--suite", default="structural", choices=["structural"])
    p_check.add_argument("--mode", default="all", choices=["all", "pure", "named"])
    p_check.add_argument("--k", default=None, help="Comma-separated k subset, e.g. '2,3,4'.")
    p_check.add_argument("--variant", default="default", choices=["default", "renamed"])
    p_check.add_argument("--jinja-media", default="none", choices=["none", "arrival"])
    p_check.add_argument("--out", required=True, help="Output directory for run artifacts.")
    p_check.add_argument("--run-id", default=None)
    p_check.add_argument("--source-digest", default=None)
    p_check.add_argument("--model", default=None)
    p_check.add_argument("--model-revision", default=None)
    p_check.add_argument("--engine-version", default=None)
    p_check.add_argument("--frontend", default=None)
    p_check.set_defaults(func=_cmd_check)

    # probe
    p_probe = sub.add_parser("probe", help="Probe an OpenAI-compatible HTTP endpoint.")
    p_probe.add_argument("--base-url", required=True)
    p_probe.add_argument("--model", required=True)
    p_probe.add_argument("--suite", default="quick", choices=["quick", "smoke", "full"])
    p_probe.add_argument("--mode", default="all", choices=["all", "pure", "named"])
    p_probe.add_argument("--k", default=None)
    p_probe.add_argument("--variant", default="default", choices=["default", "renamed"])
    p_probe.add_argument("--out", required=True)
    p_probe.add_argument("--run-id", default=None)
    p_probe.add_argument("--api-key-env", default=None, help="Environment variable holding optional Bearer token.")
    p_probe.add_argument("--temperature", type=float, default=0.0)
    p_probe.add_argument("--max-tokens", type=int, default=512)
    p_probe.add_argument("--seed", type=int, default=0)
    p_probe.add_argument("--timeout", type=float, default=120.0)
    p_probe.add_argument("--max-retries", type=int, default=2)
    p_probe.add_argument("--retry-backoff", type=float, default=1.0)
    p_probe.add_argument("--client-sorted", action="store_true")
    p_probe.add_argument("--extra-body", default=None, help="JSON object merged into request body.")
    p_probe.add_argument("--skip-preflight", action="store_true")
    p_probe.add_argument("--force-after-preflight", action="store_true")
    p_probe.add_argument("--resume", action="store_true")
    p_probe.add_argument("--strict", action="store_true")
    p_probe.add_argument("--progress", action="store_true")
    p_probe.add_argument("--concurrency", type=int, default=1, help="Concurrent HTTP workers (default 1).")
    p_probe.add_argument("--source-digest", default=None)
    p_probe.add_argument("--model-revision", default=None)
    p_probe.add_argument("--quantization", default=None)
    p_probe.add_argument("--tokenizer-digest", default=None)
    p_probe.add_argument("--template-digest", default=None)
    p_probe.add_argument("--engine-version", default=None)
    p_probe.add_argument("--frontend", default=None)
    p_probe.set_defaults(func=_cmd_probe)

    # replay
    p_replay = sub.add_parser("replay", help="Reconstruct or replay a single recorded case.")
    p_replay.add_argument("--run", required=True, help="Existing run directory.")
    p_replay.add_argument("--case-id", required=True)
    p_replay.add_argument("--dry-run", action="store_true")
    p_replay.add_argument("--include-base64", action="store_true")
    p_replay.add_argument("--base-url", default=None, help="Explicit endpoint required for live replay.")
    p_replay.add_argument("--model", default=None)
    p_replay.add_argument("--api-key-env", default=None)
    p_replay.set_defaults(func=_cmd_replay)

    # report
    p_report = sub.add_parser("report", help="Recompute summary.json and report.md from results.jsonl.")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--out", default=None)
    p_report.add_argument("--strict", action="store_true")
    p_report.set_defaults(func=_cmd_report)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare two runs on common case_ids.")
    p_cmp.add_argument("--base", required=True)
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--out", default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    # export-hf
    p_hf = sub.add_parser("export-hf", help="Export static Parquet Hugging Face Dataset snapshot.")
    p_hf.add_argument("--out", required=True)
    p_hf.add_argument("--run-dir", action="append", default=None)
    p_hf.add_argument("--runs-root", default=None)
    p_hf.add_argument("--source-digest", default=None)
    p_hf.set_defaults(func=_cmd_export_hf)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

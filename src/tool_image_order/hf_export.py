"""Hugging Face Dataset Parquet exporter with Dataset Card and logical checksums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .assets import generate_assets
from .cases import generate_behavior_cases, generate_structural_cases
from .constants import SUITE_VERSION
from .report import compute_dataset_digest, load_run_dir

ALLOWED_PUBLIC_RESULT_FIELDS = (
    "run_id",
    "case_id",
    "track",
    "mode",
    "k",
    "stratum",
    "pair_key",
    "status",
    "prediction",
    "expected",
    "target_moved",
    "position_prediction",
    "matched_position_error",
    "finish_reason",
    "attempt",
)

ALLOWED_PUBLIC_RUN_FIELDS = (
    "run_id",
    "source_digest",
    "source_kind",
    "runner_digest",
    "suite_version",
    "dataset_digest",
    "suite",
    "track",
    "adapter",
    "evidence_level",
    "model",
    "model_revision",
    "quantization",
    "tokenizer_digest",
    "template_digest",
    "engine_version",
    "frontend",
    "request_format",
    "decoding_json",
    "capabilities_json",
    "created_at",
    "parser_version",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _logical_rows_sha256(rows: list[dict[str, Any]], *, sort_key: str) -> str:
    """Compute canonical SHA-256 over sorted logical rows (ignoring Parquet container metadata)."""
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: str(r[sort_key])):
        canonical: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, bytes):
                canonical[k] = {"bytes_sha256": hashlib.sha256(v).hexdigest(), "len": len(v)}
            else:
                canonical[k] = v
        h.update(
            json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "utf-8"
            )
        )
        h.update(b"\n")
    return h.hexdigest()


def _build_dataset_card(
    *,
    dataset_digest: str,
    include_results: bool,
    run_count: int,
    result_count: int,
    source_digest: str | None,
) -> str:
    configs_yaml = [
        "configs:",
        "  - config_name: cases",
        "    default: true",
        "    data_files:",
        "      - split: structural",
        "        path: data/cases/structural.parquet",
        "      - split: behavior",
        "        path: data/cases/behavior.parquet",
        "  - config_name: assets",
        "    data_files:",
        "      - split: test",
        "        path: data/assets/test.parquet",
    ]
    if include_results:
        configs_yaml.extend(
            [
                "  - config_name: runs",
                "    data_files:",
                "      - split: test",
                "        path: data/runs/test.parquet",
                "  - config_name: results",
                "    data_files:",
                "      - split: test",
                "        path: data/results/test.parquet",
            ]
        )

    results_status_note = (
        f"This snapshot includes **{run_count} recorded configurations** and **{result_count} per-case result rows** "
        "in the `runs` and `results` configurations (synthetically prompted, sanitized, with no private traces or reasoning logs)."
        if include_results
        else "This snapshot intentionally omits `runs` and `results` because no verified public deployment runs were attached at export time. No placeholder rows are generated."
    )

    yaml_block = "\n".join(
        [
            "---",
            "language:",
            "  - en",
            "license: apache-2.0",
            "pretty_name: Tool Image Order Regression Suite",
            "size_categories:",
            "  - 1K<n<10K",
            "task_categories:",
            "  - visual-question-answering",
            "tags:",
            "  - multimodal",
            "  - tool-calling",
            "  - regression-testing",
            "  - synthetic",
            *configs_yaml,
            "---",
        ]
    )

    body = f"""
# Tool Image Order Dataset (`v{SUITE_VERSION}`)

*When parallel tool calls return images out of order, can your stack still tell which image belongs to which call?*

This static Parquet dataset accompanies the [`tool-image-order`](https://github.com/yuhangzang/tool-image-order) regression suite. It distributes the exact synthetic test cases and 4 deterministic solid-color PNG assets (`suite_version={SUITE_VERSION}`, `dataset_digest={dataset_digest[:16]}...`) used to test chat templates, multimodal processors, and OpenAI-compatible serving stacks.

## Configurations & Splits

| Config | Split | Rows | Description |
|---|---|---:|---|
| `cases` *(default)* | `structural` | 1,232 | Exhaustive `(b, p)` permutations for `k in {{2,3,4}}` across `pure` and `named` modes (`64` fixed-`b` groups, `64` fixed-`v` groups). |
| `cases` *(default)* | `behavior` | 892 | Color-balanced cyclic assignments (`r in range(k)`) and single-target questions across all permutations `p` (`quick=8 ⊂ smoke=32 ⊂ full=892`). |
| `assets` | `test` | 4 | Four 224×224 pure RGB PNG images (`red`, `blue`, `green`, `yellow`) with zero EXIF/text metadata and verified pixel hashes. |
{f"| `runs` | `test` | {run_count} | Environment, revision, template/tokenizer digests, and capability metadata for the recorded configurations. |" if include_results else ""}
{f"| `results` | `test` | {result_count} | Sanitized per-case scoring rows joined by `run_id` and `case_id`. |" if include_results else ""}

{results_status_note}

## Why Two Controls?

1. **Same binding `b`, different arrival order `p`**: Reordering tool responses without changing `tool_call_id` must preserve the decoded mapping from each call to its image.
2. **Same arrival image order `v`, different binding `b`**: If two distinct ground-truth assignments produce the exact same model-visible text and image sequence, at least one assignment is information-theoretically unrecoverable from model-visible inputs.

## Synthetic Assets & Leak Prevention

- The 4 images (`asset_0`..`asset_3`) are synthetically generated solid 224×224 RGB PNGs (`red=(220,38,38)`, `blue=(37,99,235)`, `green=(22,163,74)`, `yellow=(234,179,8)`), stripped of all EXIF/text metadata chunks.
- Every case uses neutral, non-lexicographic filenames (`item_m4.png`, `item_b9.png`, `item_q2.png`, `item_f7.png`) and call IDs (`call_m4v9`, `call_b9k2`, `call_q2x7`, `call_f7n3`), and never embeds `case_id`, color labels, or image hashes in the prompt.

## Loading Locally or from Hub

```python
from datasets import load_dataset

# For a local snapshot directory (or replace with "yuhangzang/tool-image-order" and a pinned revision after release):
behavior = load_dataset("<local_or_repo_id>", "cases", split="behavior")
assets = load_dataset("<local_or_repo_id>", "assets", split="test")
quick = behavior.filter(lambda row: "quick" in row["presets"])
print(len(behavior), len(quick), len(assets))
```

See `load_example.py` in this directory for a standalone script that reconstructs the two-image red/blue contrast input without installing `tool-image-order`.

## Counting requests and tracing runs

Filter behavior results to `attempt > 0` to count attempted cases. Each case appears once, even after a retry. A preflight refusal produces `attempt = 0` rows for the skipped cases. The preflight checks are separate requests. An unsupported configuration has no accuracy score.

The snapshot digest identifies the exporter. In the optional runs table, `source_kind` describes the per-run `source_digest`. For `archive_sha256` it covers the original execution archive. For `package_sha256` it covers the installed Python sources and schema files. A separate `runner_digest` identifies the launch script when available. A missing historical identity is marked `unverified`.

## Intended Use, Limitations, and Provenance

- **Intended use**: Regression testing and debugging of multimodal chat templates, processors, and serving engines. **Not intended for model training or general multimodal agent ranking.**
- **Limitations**: Tests pre-filled parallel tool histories with solid-color synthetic images (`chat-completions + tool-image extension` on HTTP endpoints). Endpoints that explicitly reject multimodal tool messages or require strict call-order responses are recorded separately as `unsupported` or `order_restricted`, not as silent wrong answers.
- **License & Source**: Synthetic data is marked `Apache-2.0` in the card. Export snapshot digest: `{source_digest or "uncommitted-local-snapshot"}`.
"""
    return yaml_block + "\n" + body.lstrip()


STANDALONE_LOAD_EXAMPLE = '''"""Standalone example: load cases & assets via Hugging Face datasets and rebuild a two-image input.

Requires only `datasets` and `Pillow` (does NOT depend on the `tool-image-order` package).
Usage:
    python load_example.py <local_hf_candidate_dir_or_repo_id>
"""

from __future__ import annotations

import io
import json
import os
import sys

from PIL import Image


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else "."
    if os.path.isdir(source):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import DownloadConfig, load_dataset

    dc = DownloadConfig(local_files_only=True) if os.path.isdir(source) else None
    cases = load_dataset(source, "cases", split="behavior", download_config=dc)
    assets_ds = load_dataset(source, "assets", split="test", download_config=dc)
    assets = {row["asset_id"]: row for row in assets_ds}

    quick_pure = [
        row for row in cases if "quick" in row["presets"] and row["mode"] == "pure" and row["t"] == 0
    ]
    quick_pure.sort(key=lambda r: r["p"])
    for row in quick_pure:
        # Verify each arrival-ordered image directly from raw PNG bytes
        arrival_rgb = []
        for aid in row["asset_ids_by_arrival"]:
            with Image.open(io.BytesIO(assets[aid]["png_bytes"])) as img:
                arrival_rgb.append(img.convert("RGB").getpixel((0, 0)))

        rebuilt = {
            "case_id": row["case_id"],
            "b": row["b"],
            "p": row["p"],
            "v": row["v"],
            "expected_color": row["expected_color"],
            "messages": [
                {"role": "user", "content": row["question"]},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": row["call_ids"][i],
                            "type": "function",
                            "function": {
                                "name": row["tool_name"],
                                "arguments": json.dumps({"path": row["filenames"][i]}),
                            },
                        }
                        for i in range(row["k"])
                    ],
                },
                *[
                    {
                        "role": "tool",
                        "tool_call_id": row["call_ids"][row["p"][j]],
                        "name": row["tool_name"],
                        "asset_id": row["asset_ids_by_arrival"][j],
                        "decoded_rgb": arrival_rgb[j],
                    }
                    for j in range(row["k"])
                ],
            ],
        }
        print(json.dumps(rebuilt, indent=2))


if __name__ == "__main__":
    main()
'''


def _public_decoding(config: dict[str, Any]) -> dict[str, Any]:
    """Keep known decoding parameters without copying arbitrary request extensions."""
    allowed = ("temperature", "max_tokens", "max_new_tokens", "seed", "client_sorted",
               "enable_thinking", "do_sample", "use_kernels")
    result = {k: config[k] for k in allowed if k in config and
              (config[k] is None or isinstance(config[k], (int, float)))}
    extra = config.get("extra_body")
    kwargs = extra.get("chat_template_kwargs") if isinstance(extra, dict) else None
    if isinstance(kwargs, dict):
        safe = {}
        if kwargs.get("reasoning_effort") in ("none", "minimal", "low", "medium", "high", "xhigh"):
            safe["reasoning_effort"] = kwargs["reasoning_effort"]
        if isinstance(kwargs.get("enable_thinking"), bool):
            safe["enable_thinking"] = kwargs["enable_thinking"]
        if safe:
            result["extra_body"] = {"chat_template_kwargs": safe}
    return result


def _public_capabilities(config: dict[str, Any]) -> dict[str, Any]:
    """Preflight errors can contain echoed credentials, URLs or request bodies."""
    result = {key: config[key] for key in ("overall", "mode_kind", "request_format", "truncation_observed")
              if key in config and isinstance(config[key], (bool, str))}
    checks = config.get("checks")
    if isinstance(checks, dict):
        result["checks"] = {}
        for name in ("single_image_vision", "text_only_tool", "single_tool_image",
                     "two_same_name_tool_images_ordered", "two_same_name_tool_images_reversed"):
            check = checks.get(name)
            if not isinstance(check, dict):
                continue
            safe = {k: check[k] for k in ("ok", "http_status", "attempts")
                    if k in check and (check[k] is None or isinstance(check[k], int))}
            if check.get("error_class") in ("unsupported", "order_restricted", "request_error"):
                safe["error_class"] = check["error_class"]
            if check.get("finish_reason") in ("stop", "length", "max_tokens", "tool_calls", "content_filter"):
                safe["finish_reason"] = check["finish_reason"]
            result["checks"][name] = safe
    return result


def export_hf_dataset(
    out_dir: Path,
    *,
    run_dirs: list[Path] | None = None,
    source_digest: str | None = None,
) -> dict[str, Any]:
    """Export static Parquet HF dataset candidate, Dataset Card, checksums, and loader example."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "export_hf_dataset requires pyarrow. Install with `pip install 'tool-image-order[hf]'`."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data" / "cases").mkdir(parents=True, exist_ok=True)
    (out_dir / "data" / "assets").mkdir(parents=True, exist_ok=True)

    structural_cases = generate_structural_cases()
    behavior_cases = generate_behavior_cases(preset="full")
    all_cases = structural_cases + behavior_cases
    valid_case_ids = {c.case_id for c in all_cases}
    assert len(valid_case_ids) == len(all_cases), "Duplicate case_ids detected across tracks!"

    dataset_digest = compute_dataset_digest(all_cases)

    case_schema = pa.schema(
        [
            ("suite_version", pa.string()),
            ("case_id", pa.string()),
            ("track", pa.string()),
            ("mode", pa.string()),
            ("k", pa.int32()),
            ("b", pa.list_(pa.int32())),
            ("p", pa.list_(pa.int32())),
            ("v", pa.list_(pa.int32())),
            ("r", pa.int32()),
            ("t", pa.int32()),
            ("target_arrival", pa.int32()),
            ("target_moved", pa.bool_()),
            ("stratum", pa.string()),
            ("tool_name", pa.string()),
            ("filenames", pa.list_(pa.string())),
            ("call_ids", pa.list_(pa.string())),
            ("asset_ids_by_call", pa.list_(pa.string())),
            ("asset_ids_by_arrival", pa.list_(pa.string())),
            ("expected_colors_by_call", pa.list_(pa.string())),
            ("expected_color", pa.string()),
            ("position_prediction", pa.string()),
            ("question", pa.string()),
            ("presets", pa.list_(pa.string())),
            ("pair_key", pa.string()),
            ("execution_order", pa.int32()),
            ("variant", pa.string()),
        ]
    )

    structural_rows = [c.to_dict() for c in structural_cases]
    behavior_rows = [c.to_dict() for c in behavior_cases]

    pq.write_table(
        pa.Table.from_pylist(structural_rows, schema=case_schema),
        out_dir / "data" / "cases" / "structural.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(behavior_rows, schema=case_schema),
        out_dir / "data" / "cases" / "behavior.parquet",
    )

    asset_schema = pa.schema(
        [
            ("asset_id", pa.string()),
            ("color_index", pa.int32()),
            ("color", pa.string()),
            ("rgb", pa.list_(pa.int32())),
            ("width", pa.int32()),
            ("height", pa.int32()),
            ("png_bytes", pa.binary()),
            ("raw_sha256", pa.string()),
            ("rgb_sha256", pa.string()),
        ]
    )
    asset_rows = [
        {
            "asset_id": a.asset_id,
            "color_index": a.color_index,
            "color": a.color,
            "rgb": list(a.rgb),
            "width": a.width,
            "height": a.height,
            "png_bytes": a.png_bytes,
            "raw_sha256": a.raw_sha256,
            "rgb_sha256": a.rgb_sha256,
        }
        for a in generate_assets()
    ]
    pq.write_table(
        pa.Table.from_pylist(asset_rows, schema=asset_schema),
        out_dir / "data" / "assets" / "test.parquet",
    )

    logical_checksums: dict[str, str] = {
        "cases/structural": _logical_rows_sha256(structural_rows, sort_key="case_id"),
        "cases/behavior": _logical_rows_sha256(behavior_rows, sort_key="case_id"),
        "assets/test": _logical_rows_sha256(asset_rows, sort_key="asset_id"),
    }

    sanitized_runs: list[dict[str, Any]] = []
    sanitized_results: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()

    for rdir in run_dirs or []:
        manifest, rows = load_run_dir(rdir)
        rid = manifest["run_id"]
        if rid in seen_run_ids:
            raise ValueError(f"Duplicate run_id during HF export: {rid!r}")
        seen_run_ids.add(rid)
        if manifest["suite_version"] != SUITE_VERSION:
            raise ValueError(
                f"Run {rid!r} suite_version={manifest['suite_version']!r} != {SUITE_VERSION!r}"
            )
        sanitized_runs.append(
            {
                "run_id": rid,
                "source_digest": manifest.get("source_digest"),
                "source_kind": manifest.get("source_kind") or (
                    "declared" if manifest.get("source_digest") else "unverified"
                ),
                "runner_digest": manifest.get("runner_digest"),
                "suite_version": manifest["suite_version"],
                "dataset_digest": manifest["dataset_digest"],
                "suite": manifest["suite"],
                "track": manifest["track"],
                "adapter": manifest["adapter"],
                "evidence_level": manifest["evidence_level"],
                "model": manifest.get("model"),
                "model_revision": manifest.get("model_revision"),
                "quantization": manifest.get("quantization"),
                "tokenizer_digest": manifest.get("tokenizer_digest"),
                "template_digest": manifest.get("template_digest"),
                "engine_version": manifest.get("engine_version"),
                "frontend": manifest.get("frontend"),
                "request_format": manifest.get("request_format"),
                "decoding_json": json.dumps(_public_decoding(manifest.get("decoding", {})), sort_keys=True),
                "capabilities_json": json.dumps(_public_capabilities(manifest.get("capabilities", {})), sort_keys=True),
                "created_at": manifest["created_at"],
                "parser_version": manifest["parser_version"],
            }
        )
        for row in rows:
            if row["case_id"] not in valid_case_ids:
                raise ValueError(f"Orphan case_id={row['case_id']!r} in run {rid!r}")
            pred = row["prediction"]
            exp = row["expected"]
            sanitized_results.append(
                {
                    "run_id": rid,
                    "case_id": row["case_id"],
                    "track": row["track"],
                    "mode": row["mode"],
                    "k": int(row["k"]),
                    "stratum": row.get("stratum"),
                    "pair_key": row.get("pair_key"),
                    "status": row["status"],
                    "prediction": json.dumps(pred) if isinstance(pred, list) else pred,
                    "expected": json.dumps(exp) if isinstance(exp, list) else exp,
                    "target_moved": row.get("target_moved"),
                    "position_prediction": row.get("position_prediction"),
                    "matched_position_error": row.get("matched_position_error"),
                    "finish_reason": row.get("finish_reason"),
                    "attempt": int(row["attempt"]),
                }
            )

    include_results = bool(sanitized_runs)
    if include_results:
        (out_dir / "data" / "runs").mkdir(parents=True, exist_ok=True)
        (out_dir / "data" / "results").mkdir(parents=True, exist_ok=True)

        run_schema = pa.schema([(k, pa.string()) for k in ALLOWED_PUBLIC_RUN_FIELDS])
        result_schema = pa.schema(
            [
                ("run_id", pa.string()),
                ("case_id", pa.string()),
                ("track", pa.string()),
                ("mode", pa.string()),
                ("k", pa.int32()),
                ("stratum", pa.string()),
                ("pair_key", pa.string()),
                ("status", pa.string()),
                ("prediction", pa.string()),
                ("expected", pa.string()),
                ("target_moved", pa.bool_()),
                ("position_prediction", pa.string()),
                ("matched_position_error", pa.bool_()),
                ("finish_reason", pa.string()),
                ("attempt", pa.int32()),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(sanitized_runs, schema=run_schema),
            out_dir / "data" / "runs" / "test.parquet",
        )
        pq.write_table(
            pa.Table.from_pylist(sanitized_results, schema=result_schema),
            out_dir / "data" / "results" / "test.parquet",
        )
        logical_checksums["runs/test"] = _logical_rows_sha256(sanitized_runs, sort_key="run_id")
        # Sort results by composite key run_id::case_id
        for r in sanitized_results:
            r["_sort_key"] = f"{r['run_id']}::{r['case_id']}"
        logical_checksums["results/test"] = _logical_rows_sha256(
            [{k: v for k, v in r.items() if k != "_sort_key"} for r in sorted(sanitized_results, key=lambda x: x["_sort_key"])],
            sort_key="case_id",
        )

    card_text = _build_dataset_card(
        dataset_digest=dataset_digest,
        include_results=include_results,
        run_count=len(sanitized_runs),
        result_count=len(sanitized_results),
        source_digest=source_digest,
    )
    (out_dir / "README.md").write_text(card_text, encoding="utf-8")
    (out_dir / "load_example.py").write_text(STANDALONE_LOAD_EXAMPLE, encoding="utf-8")

    # File checksums excluding checksums.json itself to avoid self-reference
    file_checksums: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.json":
            rel = p.relative_to(out_dir).as_posix()
            file_checksums[rel] = _sha256_file(p)

    checksums_payload = {
        "suite_version": SUITE_VERSION,
        "dataset_digest": dataset_digest,
        "source_digest": source_digest,
        "counts": {
            "cases_structural": len(structural_rows),
            "cases_behavior": len(behavior_rows),
            "unique_case_ids": len(valid_case_ids),
            "assets": len(asset_rows),
            "runs": len(sanitized_runs),
            "results": len(sanitized_results),
        },
        "logical_sha256": logical_checksums,
        "file_sha256": file_checksums,
    }
    (out_dir / "checksums.json").write_text(
        json.dumps(checksums_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return checksums_payload

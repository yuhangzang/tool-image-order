"""Tests for HF Dataset Parquet export, local load_dataset round-trip, and logical checksum stability."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tool_image_order.assets import verify_asset_rgb
from tool_image_order.cases import generate_behavior_cases, generate_structural_cases
from tool_image_order.hf_export import export_hf_dataset


def test_hf_export_roundtrip_and_idempotent_logical_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    datasets = pytest.importorskip("datasets")

    dir_a = tmp_path / "hf_a"
    dir_b = tmp_path / "hf_b"

    chk_a = export_hf_dataset(dir_a, source_digest="test-digest-001")
    chk_b = export_hf_dataset(dir_b, source_digest="test-digest-001")

    # Logical checksums MUST match identically across two independent generations
    assert chk_a["logical_sha256"] == chk_b["logical_sha256"]
    assert chk_a["counts"] == {
        "cases_structural": 1232,
        "cases_behavior": 892,
        "unique_case_ids": 2124,
        "assets": 4,
        "runs": 0,
        "results": 0,
    }
    assert "checksums.json" not in chk_a["file_sha256"]

    # Round-trip via datasets.load_dataset on local candidate dir (strictly offline)
    dc = datasets.DownloadConfig(local_files_only=True)
    ds_str = datasets.load_dataset(str(dir_a), "cases", split="structural", download_config=dc)
    ds_beh = datasets.load_dataset(str(dir_a), "cases", split="behavior", download_config=dc)
    ds_assets = datasets.load_dataset(str(dir_a), "assets", split="test", download_config=dc)

    assert len(ds_str) == 1232
    assert len(ds_beh) == 892
    assert len(ds_assets) == 4

    # Cross-check every case_id and expected field against source generator
    src_str = {c.case_id: c for c in generate_structural_cases()}
    src_beh = {c.case_id: c for c in generate_behavior_cases(preset="full")}
    assert {r["case_id"] for r in ds_str} == set(src_str)
    assert {r["case_id"] for r in ds_beh} == set(src_beh)
    assert len({r["case_id"] for r in ds_str} | {r["case_id"] for r in ds_beh}) == 2124

    for row in ds_beh:
        c = src_beh[row["case_id"]]
        assert tuple(row["b"]) == c.b
        assert tuple(row["p"]) == c.p
        assert tuple(row["v"]) == c.v
        assert row["expected_color"] == c.expected_color
        assert row["question"] == c.question

    # Reconstruct assets from Parquet bytes and verify zero orphan asset_id references
    asset_ids = set()
    for arow in ds_assets:
        asset_ids.add(arow["asset_id"])
        color, rgb_sha = verify_asset_rgb(arow["png_bytes"])
        assert color == arow["color"]
        assert rgb_sha == arow["rgb_sha256"]
    for row in ds_beh:
        assert set(row["asset_ids_by_arrival"]).issubset(asset_ids)

    # Standalone load_example.py must execute cleanly
    proc = subprocess.run(
        [sys.executable, str(dir_a / "load_example.py"), str(dir_a)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "beh_k2_pure_r0_t0_p01" in proc.stdout
    assert "beh_k2_pure_r0_t0_p10" in proc.stdout


def test_public_metadata_excludes_server_details_and_extra_request_fields() -> None:
    from tool_image_order.hf_export import _public_capabilities, _public_decoding

    decoding = _public_decoding({"extra_body": {"private": "secret", "chat_template_kwargs": {
        "enable_thinking": False, "reasoning_effort": "low", "system_prompt": "secret"}}})
    assert decoding == {"extra_body": {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}}}
    caps = _public_capabilities({"checks": {"single_tool_image": {
        "http_status": 400, "error_detail": "secret", "finish_reason": "secret", "headers": "secret"}}})
    assert caps == {"checks": {"single_tool_image": {"http_status": 400}}}

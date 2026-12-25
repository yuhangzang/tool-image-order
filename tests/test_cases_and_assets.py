"""Tests for asset generation, case counts, nesting, fixtures, color balance, and leak freedom."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tool_image_order import (
    PALETTE,
    build_neutral_messages,
    compute_oracle_truth,
    generate_assets,
    generate_behavior_cases,
    generate_cases,
    generate_structural_cases,
    get_assets_by_id,
    get_two_image_regression_cases,
    verify_asset_rgb,
)
from tool_image_order.schemas import validate_record


def test_assets_deterministic_and_clean() -> None:
    assets_a = generate_assets()
    assets_b = generate_assets()
    assert len(assets_a) == 4
    assert [a.color for a in assets_a] == list(PALETTE)
    assert [a.raw_sha256 for a in assets_a] == [b.raw_sha256 for b in assets_b]
    assert len({a.rgb_sha256 for a in assets_a}) == 4
    for a in assets_a:
        assert a.width == 224 and a.height == 224
        detected_color, rgb_sha = verify_asset_rgb(a.png_bytes)
        assert detected_color == a.color
        assert rgb_sha == a.rgb_sha256
        # Ensure zero leak of color names inside asset_id
        for color in PALETTE:
            assert color not in a.asset_id


def test_structural_and_behavior_counts_and_nesting() -> None:
    s_cases = generate_structural_cases()
    b_full = generate_behavior_cases(preset="full")
    b_smoke = generate_behavior_cases(preset="smoke")
    b_quick = generate_behavior_cases(preset="quick")

    assert len(s_cases) == 1232
    assert Counter(c.k for c in s_cases) == {2: 8, 3: 72, 4: 1152}

    assert len(b_full) == 892
    assert Counter(c.k for c in b_full) == {2: 16, 3: 108, 4: 768}
    assert Counter(c.stratum for c in b_full) == {
        "ordered": 58,
        "moved": 656,
        "unordered_fixed": 178,
    }

    assert len(b_smoke) == 32
    assert Counter(c.stratum for c in b_smoke) == {
        "ordered": 16,
        "moved": 12,
        "unordered_fixed": 4,
    }

    assert len(b_quick) == 8
    assert Counter(c.stratum for c in b_quick) == {
        "ordered": 4,
        "moved": 4,
    }

    # Exact nesting: quick ⊂ smoke ⊂ full
    q_ids = {c.case_id for c in b_quick}
    s_ids = {c.case_id for c in b_smoke}
    f_ids = {c.case_id for c in b_full}
    str_ids = {c.case_id for c in s_cases}
    assert q_ids < s_ids < f_ids
    assert len(str_ids | f_ids) == 2124
    assert len(str_ids & f_ids) == 0

    # Fixed-b and fixed-v group counts
    fixed_b = {(c.mode, c.k, c.b) for c in s_cases}
    fixed_v = {(c.mode, c.k, c.v) for c in s_cases}
    assert len(fixed_b) == 64
    assert len(fixed_v) == 64


def test_canonical_hand_verified_fixtures() -> None:
    b_full = generate_behavior_cases(preset="full")
    lookup = {
        (c.b, c.p, c.t): c
        for c in b_full
        if c.mode == "pure"
    }

    # (b, p, t) -> (v, target_arrival, truth, position_prediction, stratum)
    expected_fixtures = [
        ((0, 1), (0, 1), 0, (0, 1), 0, "red", "red", "ordered"),
        ((0, 1), (1, 0), 0, (1, 0), 1, "red", "blue", "moved"),
        ((1, 0), (1, 0), 0, (0, 1), 1, "blue", "red", "moved"),
        ((1, 2, 0), (2, 0, 1), 1, (0, 1, 2), 2, "green", "blue", "moved"),
        ((0, 1, 2, 3), (3, 1, 2, 0), 2, (3, 1, 2, 0), 2, "green", "green", "unordered_fixed"),
        ((0, 1, 2, 3), (3, 1, 2, 0), 3, (3, 1, 2, 0), 0, "yellow", "red", "moved"),
    ]
    for b, p, t, v, arr, truth, pos_pred, stratum in expected_fixtures:
        c = lookup[(b, p, t)]
        assert c.v == v
        assert c.target_arrival == arr
        assert c.expected_color == truth
        assert c.position_prediction == pos_pred
        assert c.stratum == stratum

        # Independent oracle from raw neutral messages agrees 100%
        msgs = build_neutral_messages(c)
        oracle = compute_oracle_truth(msgs)
        assert oracle.target_call_index == t
        assert oracle.target_color == truth
        assert oracle.arrival_call_indices == p


def test_color_balance_and_no_prompt_leakage() -> None:
    b_full = generate_behavior_cases(preset="full")
    for k in (2, 3, 4):
        for mode in ("pure", "named"):
            sub = [c for c in b_full if c.k == k and c.mode == mode]
            for t in range(k):
                colors = Counter(c.expected_color for c in sub if c.t == t)
                assert len(colors) == k
                assert len(set(colors.values())) == 1  # Perfectly uniform across colors

    # Verify zero leakage of case_id, color names, or hashes in prompts/arguments/tool text
    assets = get_assets_by_id()
    for c in generate_cases("smoke") + get_two_image_regression_cases("pure"):
        validate_record("case", c.to_dict())
        msgs = build_neutral_messages(c, assets)
        user_text = msgs[0]["content"].lower()
        assert c.case_id.lower() not in user_text
        for color in PALETTE:
            assert color not in user_text
        for tc in msgs[1]["tool_calls"]:
            path = tc["function"]["arguments"]["path"].lower()
            cid = tc["id"].lower()
            for color in PALETTE:
                assert color not in path
                assert color not in cid


def test_rename_control_and_non_lexicographic_ids() -> None:
    s_def = generate_structural_cases(variant="default", ks=(2, 3, 4))
    s_ren = generate_structural_cases(variant="renamed", ks=(2, 3, 4))
    assert len(s_def) == len(s_ren) == 1232
    assert s_def[0].call_ids != s_ren[0].call_ids
    assert s_def[0].filenames != s_ren[0].filenames

    # Default k=2..4 call_ids are NOT lexicographically sorted
    c4 = [c for c in s_def if c.k == 4][0]
    assert list(c4.call_ids) != sorted(c4.call_ids)
    assert list(c4.call_ids) != sorted(c4.call_ids, reverse=True)
    assert list(c4.filenames) != sorted(c4.filenames)
    assert list(c4.filenames) != sorted(c4.filenames, reverse=True)


def test_deterministic_regeneration_and_schema_sync() -> None:
    a = [c.to_dict() for c in generate_behavior_cases(preset="full")]
    b = [c.to_dict() for c in generate_behavior_cases(preset="full")]
    assert a == b

    # Top-level schemas/ must stay byte-identical to bundled package schemas
    repo_root = Path(__file__).resolve().parents[1]
    top_dir = repo_root / "schemas"
    pkg_dir = repo_root / "src" / "tool_image_order" / "schemas"
    if top_dir.exists():
        for p in sorted(pkg_dir.glob("*.json")):
            assert (top_dir / p.name).read_text(encoding="utf-8") == p.read_text(encoding="utf-8")

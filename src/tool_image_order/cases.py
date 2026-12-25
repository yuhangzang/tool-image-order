"""Deterministic case generation for structural (1,232) and behavior (892) suites."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Literal

from .assets import Asset, get_assets_by_id
from .constants import (
    ASSET_IDS,
    EXECUTION_ORDER_SEED,
    K_VALUES,
    MODES,
    PALETTE,
    SUITE_VERSION,
    TOOL_NAME,
    VARIANT_IDENTIFIERS,
)

Track = Literal["structural", "behavior"]
Mode = Literal["pure", "named"]
Preset = Literal["structural", "quick", "smoke", "full"]


@dataclass(frozen=True)
class Case:
    """Uniform case representation shared by structural and behavior tracks."""

    suite_version: str
    case_id: str
    track: Track
    mode: Mode
    k: int
    b: tuple[int, ...]
    p: tuple[int, ...]
    v: tuple[int, ...]
    r: int | None
    t: int | None
    target_arrival: int | None
    target_moved: bool | None
    stratum: str | None
    tool_name: str
    filenames: tuple[str, ...]
    call_ids: tuple[str, ...]
    asset_ids_by_call: tuple[str, ...]
    asset_ids_by_arrival: tuple[str, ...]
    expected_colors_by_call: tuple[str, ...]
    expected_color: str | None
    position_prediction: str | None
    question: str
    presets: tuple[str, ...]
    pair_key: str | None
    execution_order: int
    variant: str = "default"

    def to_dict(self) -> dict:
        return {
            "suite_version": self.suite_version,
            "case_id": self.case_id,
            "track": self.track,
            "mode": self.mode,
            "k": self.k,
            "b": list(self.b),
            "p": list(self.p),
            "v": list(self.v),
            "r": self.r,
            "t": self.t,
            "target_arrival": self.target_arrival,
            "target_moved": self.target_moved,
            "stratum": self.stratum,
            "tool_name": self.tool_name,
            "filenames": list(self.filenames),
            "call_ids": list(self.call_ids),
            "asset_ids_by_call": list(self.asset_ids_by_call),
            "asset_ids_by_arrival": list(self.asset_ids_by_arrival),
            "expected_colors_by_call": list(self.expected_colors_by_call),
            "expected_color": self.expected_color,
            "position_prediction": self.position_prediction,
            "question": self.question,
            "presets": list(self.presets),
            "pair_key": self.pair_key,
            "execution_order": self.execution_order,
            "variant": self.variant,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Case":
        return cls(
            suite_version=str(data["suite_version"]),
            case_id=str(data["case_id"]),
            track=data["track"],
            mode=data["mode"],
            k=int(data["k"]),
            b=tuple(int(x) for x in data["b"]),
            p=tuple(int(x) for x in data["p"]),
            v=tuple(int(x) for x in data["v"]),
            r=None if data["r"] is None else int(data["r"]),
            t=None if data["t"] is None else int(data["t"]),
            target_arrival=(
                None if data["target_arrival"] is None else int(data["target_arrival"])
            ),
            target_moved=(
                None if data["target_moved"] is None else bool(data["target_moved"])
            ),
            stratum=data["stratum"],
            tool_name=str(data["tool_name"]),
            filenames=tuple(str(x) for x in data["filenames"]),
            call_ids=tuple(str(x) for x in data["call_ids"]),
            asset_ids_by_call=tuple(str(x) for x in data["asset_ids_by_call"]),
            asset_ids_by_arrival=tuple(str(x) for x in data["asset_ids_by_arrival"]),
            expected_colors_by_call=tuple(str(x) for x in data["expected_colors_by_call"]),
            expected_color=data["expected_color"],
            position_prediction=data["position_prediction"],
            question=str(data["question"]),
            presets=tuple(str(x) for x in data["presets"]),
            pair_key=data["pair_key"],
            execution_order=int(data["execution_order"]),
            variant=str(data.get("variant", "default")),
        )


def _perm_tag(seq: tuple[int, ...]) -> str:
    return "".join(str(x) for x in seq)


def _compute_stratum(k: int, p: tuple[int, ...], t: int) -> tuple[str, bool, int]:
    identity = tuple(range(k))
    target_arrival = p.index(t)
    target_moved = p[t] != t
    if p == identity:
        return "ordered", False, target_arrival
    if not target_moved:
        return "unordered_fixed", False, target_arrival
    return "moved", True, target_arrival


def _assign_shuffled_order(cases: list[Case], seed: int) -> list[Case]:
    n = len(cases)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    order_for_pos = [0] * n
    for exec_idx, pos in enumerate(indices):
        order_for_pos[pos] = exec_idx
    result: list[Case] = []
    for pos, c in enumerate(cases):
        d = c.to_dict()
        d["execution_order"] = order_for_pos[pos]
        result.append(Case.from_dict(d))
    return result


def generate_structural_cases(
    *,
    variant: str = "default",
    modes: tuple[Mode, ...] = MODES,
    ks: tuple[int, ...] = K_VALUES,
) -> list[Case]:
    """Generate all structural cases: 2 * sum((k!)^2) = 1,232 for k in {2,3,4}."""
    if variant not in VARIANT_IDENTIFIERS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_IDENTIFIERS)}")
    ids = VARIANT_IDENTIFIERS[variant]
    suffix = "" if variant == "default" else f"_{variant}"
    question = (
        "Report the color of the image returned for each requested file, "
        "in the original tool call order."
    )

    raw_cases: list[Case] = []
    for k in ks:
        filenames = ids["filenames"][:k]
        call_ids = ids["call_ids"][:k]
        all_perms = list(itertools.permutations(range(k)))
        for mode in modes:
            for b in all_perms:
                for p in all_perms:
                    v = tuple(b[p[j]] for j in range(k))
                    case_id = f"str_k{k}_{mode}_b{_perm_tag(b)}_p{_perm_tag(p)}{suffix}"
                    raw_cases.append(
                        Case(
                            suite_version=SUITE_VERSION,
                            case_id=case_id,
                            track="structural",
                            mode=mode,
                            k=k,
                            b=b,
                            p=p,
                            v=v,
                            r=None,
                            t=None,
                            target_arrival=None,
                            target_moved=None,
                            stratum=None,
                            tool_name=TOOL_NAME,
                            filenames=filenames,
                            call_ids=call_ids,
                            asset_ids_by_call=tuple(ASSET_IDS[idx] for idx in b),
                            asset_ids_by_arrival=tuple(ASSET_IDS[idx] for idx in v),
                            expected_colors_by_call=tuple(PALETTE[idx] for idx in b),
                            expected_color=None,
                            position_prediction=None,
                            question=question,
                            presets=("structural",),
                            pair_key=None,
                            execution_order=0,
                            variant=variant,
                        )
                    )
    return _assign_shuffled_order(raw_cases, seed=EXECUTION_ORDER_SEED)


def generate_behavior_cases(
    *,
    preset: Literal["quick", "smoke", "full"] = "full",
    variant: str = "default",
    modes: tuple[Mode, ...] = MODES,
    ks: tuple[int, ...] = K_VALUES,
) -> list[Case]:
    """Generate behavior cases: full=892, smoke=32, quick=8 with quick ⊂ smoke ⊂ full."""
    if variant not in VARIANT_IDENTIFIERS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANT_IDENTIFIERS)}")
    if preset not in ("quick", "smoke", "full"):
        raise ValueError(f"Unknown behavior preset {preset!r}")

    ids = VARIANT_IDENTIFIERS[variant]
    suffix = "" if variant == "default" else f"_{variant}"

    all_full: list[Case] = []
    for k in K_VALUES:
        filenames = ids["filenames"][:k]
        call_ids = ids["call_ids"][:k]
        all_perms = list(itertools.permutations(range(k)))
        for mode in MODES:
            for r in range(k):
                b = tuple((i + r) % k for i in range(k))
                for t in range(k):
                    question = (
                        f"What color is the image returned for {filenames[t]}? "
                        "Answer with exactly one color word."
                    )
                    pair_key = f"k{k}_{mode}_r{r}_t{t}"
                    for p in all_perms:
                        v = tuple(b[p[j]] for j in range(k))
                        stratum, target_moved, target_arrival = _compute_stratum(k, p, t)
                        presets_list: list[str] = ["full"]
                        in_quick = k == 2 and r == 0
                        in_smoke = (k == 2) or (
                            k == 4 and r == 0 and p in ((0, 1, 2, 3), (3, 1, 2, 0))
                        )
                        if in_smoke:
                            presets_list.insert(0, "smoke")
                        if in_quick:
                            presets_list.insert(0, "quick")

                        case_id = f"beh_k{k}_{mode}_r{r}_t{t}_p{_perm_tag(p)}{suffix}"
                        all_full.append(
                            Case(
                                suite_version=SUITE_VERSION,
                                case_id=case_id,
                                track="behavior",
                                mode=mode,
                                k=k,
                                b=b,
                                p=p,
                                v=v,
                                r=r,
                                t=t,
                                target_arrival=target_arrival,
                                target_moved=target_moved,
                                stratum=stratum,
                                tool_name=TOOL_NAME,
                                filenames=filenames,
                                call_ids=call_ids,
                                asset_ids_by_call=tuple(ASSET_IDS[idx] for idx in b),
                                asset_ids_by_arrival=tuple(ASSET_IDS[idx] for idx in v),
                                expected_colors_by_call=tuple(PALETTE[idx] for idx in b),
                                expected_color=PALETTE[b[t]],
                                position_prediction=PALETTE[v[t]],
                                question=question,
                                presets=tuple(presets_list),
                                pair_key=pair_key,
                                execution_order=0,
                                variant=variant,
                            )
                        )

    ordered_full = _assign_shuffled_order(all_full, seed=EXECUTION_ORDER_SEED + 1)
    filtered = [
        c
        for c in ordered_full
        if preset in c.presets and c.mode in modes and c.k in ks
    ]
    return filtered


def generate_cases(
    suite: Preset,
    *,
    variant: str = "default",
    modes: tuple[Mode, ...] = MODES,
    ks: tuple[int, ...] = K_VALUES,
    sort_by_execution_order: bool = False,
) -> list[Case]:
    """Generate cases for any named suite ('structural', 'quick', 'smoke', 'full')."""
    if suite == "structural":
        cases = generate_structural_cases(variant=variant, modes=modes, ks=ks)
    elif suite in ("quick", "smoke", "full"):
        cases = generate_behavior_cases(preset=suite, variant=variant, modes=modes, ks=ks)
    else:
        raise ValueError(f"Unknown suite {suite!r}")
    if sort_by_execution_order:
        cases = sorted(cases, key=lambda c: c.execution_order)
    return cases


def build_neutral_messages(
    case: Case,
    assets_by_id: dict[str, Asset] | None = None,
) -> list[dict]:
    """Build neutral canonical messages from a Case without leaking labels or metadata.

    Returns:
      [user_message, assistant_tool_calls_message, tool_result_0, ..., tool_result_{k-1}]
    where tool_result_j corresponds to arrival index j (call index p[j]) and carries
    image asset v[j] = b[p[j]].
    """
    assets = assets_by_id if assets_by_id is not None else get_assets_by_id()
    tool_calls = [
        {
            "id": case.call_ids[i],
            "type": "function",
            "function": {
                "name": case.tool_name,
                "arguments": {"path": case.filenames[i]},
            },
        }
        for i in range(case.k)
    ]

    messages: list[dict] = [
        {"role": "user", "content": case.question},
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
    ]

    for j in range(case.k):
        call_idx = case.p[j]
        asset_id = case.asset_ids_by_arrival[j]
        asset = assets[asset_id]
        content_blocks: list[dict] = []
        if case.mode == "named":
            content_blocks.append({"type": "text", "text": f"File: {case.filenames[call_idx]}"})
        content_blocks.append(
            {
                "type": "image",
                "asset_id": asset.asset_id,
                "png_bytes": asset.png_bytes,
                "rgb_sha256": asset.rgb_sha256,
                "raw_sha256": asset.raw_sha256,
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": case.call_ids[call_idx],
                "name": case.tool_name,
                "content": content_blocks,
            }
        )
    return messages


def get_two_image_regression_cases(mode: Mode = "pure", variant: str = "default") -> list[Case]:
    """Return the three canonical two-image red/blue contrast cases (ordered, swapped-order, swapped-owner)."""
    all_str = generate_structural_cases(variant=variant, modes=(mode,), ks=(2,))
    by_bp = {(c.b, c.p): c for c in all_str}
    return [
        by_bp[((0, 1), (0, 1))],  # A->red, B->blue; arrival A, B
        by_bp[((0, 1), (1, 0))],  # A->red, B->blue; arrival B, A (fixed b)
        by_bp[((1, 0), (1, 0))],  # A->blue, B->red; arrival B, A (fixed v=[0,1])
    ]

"""Versioned constants for tool-image-order."""

from __future__ import annotations

SUITE_VERSION = "0.1.0"
SCHEMA_VERSION = "0.1.0"
PARSER_VERSION = "0.1.0"
EXECUTION_ORDER_SEED = 20261225

TOOL_NAME = "read_image"
IMAGE_WIDTH = 224
IMAGE_HEIGHT = 224

# Fixed 0-indexed color palette (k uses the first k colors).
PALETTE: tuple[str, str, str, str] = ("red", "blue", "green", "yellow")

PALETTE_RGB: dict[str, tuple[int, int, int]] = {
    "red": (220, 38, 38),
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "yellow": (234, 179, 8),
}

ASSET_IDS: tuple[str, str, str, str] = (
    "asset_0",
    "asset_1",
    "asset_2",
    "asset_3",
)

# Neutral filenames and non-lexicographic call IDs fixed within a test group.
# Neither ascending nor descending lexicographic order matches call order (0..k-1)
# for k in {2, 3, 4} across default + renamed variants.
VARIANT_IDENTIFIERS: dict[str, dict[str, tuple[str, str, str, str]]] = {
    "default": {
        "filenames": ("item_m4.png", "item_b9.png", "item_q2.png", "item_f7.png"),
        "call_ids": ("call_m4v9", "call_b9k2", "call_q2x7", "call_f7n3"),
    },
    "renamed": {
        "filenames": ("doc_a7.png", "doc_w5.png", "doc_d1.png", "doc_k3.png"),
        "call_ids": ("call_a7p1", "call_w5t4", "call_d1r6", "call_k3j8"),
    },
}

K_VALUES: tuple[int, int, int] = (2, 3, 4)
MODES: tuple[str, str] = ("pure", "named")

# Mutually exclusive primary statuses for behavior & structural evaluation.
PRIMARY_STATUSES: tuple[str, ...] = (
    "correct",
    "wrong",
    "invalid_format",
    "empty",
    "truncated",
    "unsupported",
    "order_restricted",
    "request_error",
    "not_run",
)

EVIDENCE_LEVELS: tuple[str, ...] = (
    "complete",
    "processor",
    "template_only",
    "http_only",
    "simulated",
)

LENGTH_FINISH_REASONS: frozenset[str] = frozenset(
    {"length", "max_tokens", "max_new_tokens", "model_length"}
)

# Exit codes (precedence: 2 > 1 > 3 > 0)
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_INCOMPLETE = 2
EXIT_UNSUPPORTED = 3

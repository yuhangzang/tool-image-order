"""tool-image-order: Regression suite for out-of-order multimodal parallel tool results."""

from .assets import Asset, generate_assets, get_assets_by_id, verify_asset_rgb
from .cases import (
    Case,
    build_neutral_messages,
    generate_behavior_cases,
    generate_cases,
    generate_structural_cases,
    get_two_image_regression_cases,
)
from .constants import (
    PALETTE,
    PALETTE_RGB,
    PARSER_VERSION,
    SCHEMA_VERSION,
    SUITE_VERSION,
    TOOL_NAME,
)
from .oracle import OracleTruth, compute_oracle_truth
from .trace import Trace, compute_visible_fingerprint
from .adapters.callback import CallbackAdapter, assert_tool_image_order

__version__ = SUITE_VERSION

__all__ = [
    "Asset",
    "CallbackAdapter",
    "Case",
    "OracleTruth",
    "PALETTE",
    "PALETTE_RGB",
    "PARSER_VERSION",
    "SCHEMA_VERSION",
    "SUITE_VERSION",
    "TOOL_NAME",
    "Trace",
    "__version__",
    "assert_tool_image_order",
    "build_neutral_messages",
    "compute_oracle_truth",
    "compute_visible_fingerprint",
    "generate_assets",
    "generate_behavior_cases",
    "generate_cases",
    "generate_structural_cases",
    "get_assets_by_id",
    "get_two_image_regression_cases",
    "verify_asset_rgb",
]

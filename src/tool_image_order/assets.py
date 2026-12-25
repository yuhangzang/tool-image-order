"""Deterministic solid-color RGB PNG asset generation and pixel verification."""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, PngImagePlugin

from .constants import ASSET_IDS, IMAGE_HEIGHT, IMAGE_WIDTH, PALETTE, PALETTE_RGB


@dataclass(frozen=True)
class Asset:
    """A deterministic solid-color synthetic RGB PNG asset."""

    asset_id: str
    color_index: int
    color: str
    rgb: tuple[int, int, int]
    width: int
    height: int
    png_bytes: bytes
    raw_sha256: str
    rgb_sha256: str

    @property
    def data_url(self) -> str:
        b64 = base64.b64encode(self.png_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def to_metadata_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "color_index": self.color_index,
            "color": self.color,
            "rgb": list(self.rgb),
            "width": self.width,
            "height": self.height,
            "raw_sha256": self.raw_sha256,
            "rgb_sha256": self.rgb_sha256,
            "byte_length": len(self.png_bytes),
        }


def encode_solid_rgb_png(
    rgb: tuple[int, int, int],
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> bytes:
    """Encode a clean solid RGB PNG with zero metadata chunks (no EXIF/tEXt/pHYs)."""
    img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    img.save(buf, format="PNG", pnginfo=pnginfo, compress_level=9, optimize=False)
    return buf.getvalue()


def decoded_rgb_sha256(png_bytes: bytes) -> tuple[str, tuple[int, int], tuple[int, int, int]]:
    """Decode image bytes to RGB, return (rgb_sha256, (w, h), top_left_rgb)."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb_img = img.convert("RGB")
        raw_rgb = rgb_img.tobytes()
        digest = hashlib.sha256(raw_rgb).hexdigest()
        top_left = rgb_img.getpixel((0, 0))
        return digest, rgb_img.size, (int(top_left[0]), int(top_left[1]), int(top_left[2]))


def verify_asset_rgb(png_bytes: bytes) -> tuple[str, str]:
    """Verify a PNG is a uniform solid image from PALETTE and return (color_name, rgb_sha256)."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        if img.format != "PNG":
            raise ValueError(f"Expected PNG image, got {img.format!r}")
        if img.info:
            # Disallow any text/EXIF metadata chunks that could leak labels.
            forbidden = {k for k in img.info if k.lower() not in {"interlace"}}
            if forbidden:
                raise ValueError(f"Unexpected PNG metadata chunks: {sorted(forbidden)}")
        rgb_img = img.convert("RGB")
        extrema = rgb_img.getextrema()
        if any(lo != hi for lo, hi in extrema):
            raise ValueError(f"Image is not uniform solid color: extrema={extrema}")
        rgb = tuple(lo for lo, _ in extrema)
        raw_rgb = rgb_img.tobytes()
        rgb_digest = hashlib.sha256(raw_rgb).hexdigest()
        for color_name, expected_rgb in PALETTE_RGB.items():
            if rgb == expected_rgb:
                return color_name, rgb_digest
        raise ValueError(f"RGB {rgb} does not match any palette color")


@lru_cache(maxsize=64)
def classify_image_bytes(png_bytes: bytes) -> tuple[str, str]:
    """Classify decoded RGB image bytes into a PALETTE color and rgb_sha256.

    Accepts any container encoding of the same RGB pixels (not restricted to exact raw bytes).
    """
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb_img = img.convert("RGB")
        extrema = rgb_img.getextrema()
        if any(lo != hi for lo, hi in extrema):
            raise ValueError(f"Non-uniform image pixels: extrema={extrema}")
        rgb = tuple(lo for lo, _ in extrema)
        rgb_digest = hashlib.sha256(rgb_img.tobytes()).hexdigest()
        for color_name, expected_rgb in PALETTE_RGB.items():
            if rgb == expected_rgb:
                return color_name, rgb_digest
        raise ValueError(f"Unknown RGB color {rgb}")


@lru_cache(maxsize=1)
def generate_assets() -> tuple[Asset, ...]:
    """Generate the 4 canonical synthetic solid-color PNG assets."""
    assets: list[Asset] = []
    for idx, color in enumerate(PALETTE):
        rgb = PALETTE_RGB[color]
        png_bytes = encode_solid_rgb_png(rgb, IMAGE_WIDTH, IMAGE_HEIGHT)
        detected_color, rgb_digest = verify_asset_rgb(png_bytes)
        assert detected_color == color
        raw_digest = hashlib.sha256(png_bytes).hexdigest()
        assets.append(
            Asset(
                asset_id=ASSET_IDS[idx],
                color_index=idx,
                color=color,
                rgb=rgb,
                width=IMAGE_WIDTH,
                height=IMAGE_HEIGHT,
                png_bytes=png_bytes,
                raw_sha256=raw_digest,
                rgb_sha256=rgb_digest,
            )
        )
    return tuple(assets)


def get_assets_by_id() -> dict[str, Asset]:
    """Return mapping asset_id -> Asset."""
    return {a.asset_id: a for a in generate_assets()}


def get_assets_by_rgb_sha256() -> dict[str, Asset]:
    """Return mapping rgb_sha256 -> Asset."""
    return {a.rgb_sha256: a for a in generate_assets()}

"""Bounded, safe image decoding utilities mitigating CVE-2026-137940 and decompression bombs."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

DEFAULT_MAX_IMAGE_BYTES: int = 20 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS: int = 16_777_216
SAFE_IMAGE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP", "BMP", "GIF"})


def _validate_and_load(
    img: Image.Image,
    *,
    max_pixels: int,
    allow_tiff: bool,
    convert_mode: str | None,
) -> Image.Image:
    fmt = (img.format or "").upper()
    if fmt == "TIFF" and not allow_tiff:
        raise ValueError(
            "Untrusted TIFF image rejected (CVE-2026-137940 mitigation; pass allow_tiff=True only for trusted sources)"
        )
    if fmt and fmt not in SAFE_IMAGE_FORMATS and not (allow_tiff and fmt == "TIFF"):
        raise ValueError(f"Unsupported or disallowed image format: {fmt}")
    if img.mode == "I" and not allow_tiff:
        raise ValueError(
            "Untrusted signed-integer mode 'I' image rejected (CVE-2026-137940 mitigation)"
        )
    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if width * height > max_pixels:
        raise ValueError(
            f"Image pixel count {width * height} exceeds max_pixels limit {max_pixels}"
        )
    img.load()
    if convert_mode is not None:
        return img.convert(convert_mode)
    return img.copy()


def safe_open_image_bytes(
    data: bytes,
    *,
    convert_mode: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    allow_tiff: bool = False,
) -> Image.Image:
    """Decode image bytes with strict size, pixel, format, and mode-'I' bounds."""
    if not data:
        raise ValueError("Image payload is empty")
    if len(data) > max_bytes:
        raise ValueError(f"Image payload {len(data)} bytes exceeds max_bytes limit {max_bytes}")
    prev_limit = Image.MAX_IMAGE_PIXELS
    eff_limit = (
        min(int(prev_limit), int(max_pixels)) if isinstance(prev_limit, int) else int(max_pixels)
    )
    Image.MAX_IMAGE_PIXELS = eff_limit
    try:
        with Image.open(io.BytesIO(data)) as img:
            return _validate_and_load(
                img,
                max_pixels=max_pixels,
                allow_tiff=allow_tiff,
                convert_mode=convert_mode,
            )
    except Image.DecompressionBombError as exc:
        raise ValueError(f"Image exceeds max_pixels limit {max_pixels}: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def safe_open_image_path(
    path: str | Path,
    *,
    convert_mode: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    allow_tiff: bool = False,
) -> Image.Image:
    """Read and decode an image file with strict byte, pixel, format, and mode-'I' bounds."""
    p = Path(path)
    stat_size = p.stat().st_size
    if stat_size > max_bytes:
        raise ValueError(f"Image file {stat_size} bytes exceeds max_bytes limit {max_bytes}")
    return safe_open_image_bytes(
        p.read_bytes(),
        convert_mode=convert_mode,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        allow_tiff=allow_tiff,
    )

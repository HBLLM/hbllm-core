"""Bounded, safe image decoding utilities mitigating CVE-2026-137940 and decompression bombs."""

from __future__ import annotations

import io
import os
import stat
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_MAX_IMAGE_BYTES: int = 20 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS: int = 16_777_216
DEFAULT_MAX_FRAMES: int = 1
SAFE_IMAGE_FORMATS: tuple[str, ...] = ("PNG", "JPEG", "WEBP", "BMP", "GIF")
_DECODE_LOCK = threading.RLock()


def _validate_and_load(
    img: Image.Image,
    *,
    max_pixels: int,
    max_frames: int,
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
    n_frames = int(getattr(img, "n_frames", 1) or 1)
    if n_frames > max_frames:
        raise ValueError(f"Image frame count {n_frames} exceeds max_frames limit {max_frames}")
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
    max_frames: int = DEFAULT_MAX_FRAMES,
    allow_tiff: bool = False,
) -> Image.Image:
    """Decode image bytes with serialized global pixel limits, decoder format allowlist & frame cap."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image decoding; install optional extra 'hbllm[vision]'."
        ) from exc
    if not data:
        raise ValueError("Image payload is empty")
    if len(data) > max_bytes:
        raise ValueError(f"Image payload {len(data)} bytes exceeds max_bytes limit {max_bytes}")
    allowed_formats = SAFE_IMAGE_FORMATS + (("TIFF",) if allow_tiff else ())
    with _DECODE_LOCK:
        prev_limit = Image.MAX_IMAGE_PIXELS
        eff_limit = (
            min(int(prev_limit), int(max_pixels))
            if isinstance(prev_limit, int)
            else int(max_pixels)
        )
        Image.MAX_IMAGE_PIXELS = eff_limit
        try:
            with Image.open(io.BytesIO(data), formats=list(allowed_formats)) as img:
                return _validate_and_load(
                    img,
                    max_pixels=max_pixels,
                    max_frames=max_frames,
                    allow_tiff=allow_tiff,
                    convert_mode=convert_mode,
                )
        except Image.DecompressionBombError as exc:
            raise ValueError(f"Image exceeds max_pixels limit {max_pixels}: {exc}") from exc
        except Image.UnidentifiedImageError as exc:
            raise ValueError(
                "Unsupported or disallowed image format rejected (TIFF/non-allowlisted decoder blocked)"
            ) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = prev_limit


def safe_open_image_path(
    path: str | Path,
    *,
    convert_mode: str | None = None,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    allow_tiff: bool = False,
) -> Image.Image:
    """Read a regular non-symlink image file using bounded streaming read (no TOCTOU)."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing to open symlink image path: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        raise ValueError(f"Refusing to open image path '{p}': {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to open non-regular image path: {p}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"Image file exceeds max_bytes limit {max_bytes}")
    return safe_open_image_bytes(
        data,
        convert_mode=convert_mode,
        max_bytes=max_bytes,
        max_pixels=max_pixels,
        max_frames=max_frames,
        allow_tiff=allow_tiff,
    )

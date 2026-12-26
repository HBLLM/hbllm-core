"""Domain-agnostic real-world OCR adapter backed by system Tesseract."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.perception.safe_image import safe_open_image_bytes


def extract_ocr_regions_tesseract(
    image_bytes: bytes,
    *,
    min_confidence: float = 0.45,
    lang: str = "eng",
    psm: int = 11,
) -> list[OcrTextRegion]:
    """Extract spatially localized ``OcrTextRegion`` spans from raw image bytes using Tesseract TSV."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        raise RuntimeError(
            "tesseract binary not found on PATH; install tesseract or pass ocr_regions explicitly."
        )

    img = safe_open_image_bytes(image_bytes, convert_mode="RGB")
    w, h = img.size
    scale = 2.0 if min(w, h) < 400 else 1.0
    if scale > 1.0:
        from PIL import Image

        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BICUBIC,
        )

    with tempfile.TemporaryDirectory(prefix="hbllm_ocr_") as tmpdir:
        img_path = Path(tmpdir) / "input.png"
        img.save(img_path, format="PNG")
        proc = subprocess.run(
            [
                tesseract_bin,
                str(img_path),
                "stdout",
                "--psm",
                str(int(psm)),
                "-l",
                lang,
                "tsv",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract OCR failed ({proc.returncode}): {proc.stderr.strip()}")

    regions: list[OcrTextRegion] = []
    lines = proc.stdout.splitlines()
    if len(lines) <= 1:
        return regions

    min_conf_pct = max(0.0, min(100.0, float(min_confidence) * 100.0))
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            conf_pct = float(cols[10])
            left = float(cols[6]) / scale
            top = float(cols[7]) / scale
            bw = float(cols[8]) / scale
            bh = float(cols[9]) / scale
        except ValueError:
            continue
        if conf_pct < min_conf_pct or bw <= 0.0 or bh <= 0.0:
            continue
        regions.append(
            OcrTextRegion(
                text=text,
                bbox=(left, top, bw, bh),
                confidence=max(0.0, min(1.0, conf_pct / 100.0)),
                lang=lang,
            )
        )
    return regions


__all__ = ["extract_ocr_regions_tesseract"]

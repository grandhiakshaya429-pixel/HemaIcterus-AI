"""Clinically grounded computer-vision feature extraction for eye images (Anemia & Jaundice).

Extracts:
1. Global & 3x3 spatial color moments in RGB, CIELAB (L*, a*, b*), HSV, and YCrCb.
2. Conjunctival pallor / vascular indices (Erythema Index, a* quantiles, Redness ratios)
   computed globally and over an automatically localized lower-lid/vascular ROI.
3. Scleral icterus / bilirubin yellowing indices (b* yellow-blue axis, Yellow Index,
   G/B & R/B ratios, yellow-band hue density) over an automatically localized sclera ROI.
4. Compact 2D CIELAB (a*, b*) chromaticity & HSV (H, S) histograms + edge/texture stats.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


TARGET_SIZE = (224, 224)


def load_eye_image_rgb(source: str | Path | bytes) -> np.ndarray:
    """Load an eye image (path or bytes), apply EXIF orientation, and return uint8 RGB array."""
    if isinstance(source, (bytes, bytearray)):
        img = Image.open(BytesIO(source))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _safe_stats(values: np.ndarray) -> list[float]:
    if values.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.percentile(values, 25)),
        float(np.percentile(values, 50)),
        float(np.percentile(values, 75)),
    ]


def _extract_conjunctiva_roi_mask(rgb: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Estimate lower-eyelid / vascular conjunctiva pixels without requiring manual cropping."""
    h, w, _ = rgb.shape
    l_ch = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)  # >128 = redder

    # Valid non-glare, non-pitch-black pixels
    valid = (l_ch > 25) & (l_ch < 245)

    # Prefer vascular pixels (above median redness) especially in central/lower region
    if np.any(valid):
        thresh = max(130.0, float(np.percentile(a_ch[valid], 55)))
    else:
        thresh = 130.0
    roi = valid & (a_ch >= thresh)
    if np.sum(roi) < 0.03 * h * w:
        # Fallback to central-lower band
        band = np.zeros((h, w), dtype=bool)
        band[int(h * 0.25) : int(h * 0.90), int(w * 0.15) : int(w * 0.85)] = True
        roi = valid & band
    if not np.any(roi):
        roi = np.ones((h, w), dtype=bool)
    return roi


def _extract_sclera_roi_mask(rgb: np.ndarray, lab: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Estimate bright scleral (white/yellow-white of the eye) pixels excluding iris/skin/glare."""
    h, w, _ = rgb.shape
    l_ch = lab[:, :, 0].astype(np.float32)
    a_ch = lab[:, :, 1].astype(np.float32)
    v_ch = hsv[:, :, 2].astype(np.float32)

    # Sclera is bright, not intensely red/pink skin/conjunctiva, and not pure specular blowout
    bright_floor = float(np.percentile(v_ch, 55)) if v_ch.size else 110.0
    bright_floor = max(95.0, min(bright_floor, 185.0))
    sclera = (v_ch >= bright_floor) & (l_ch < 252) & (a_ch < 142)

    # Bias toward middle horizontal band (where eye fissure / sclera sits)
    mid_band = np.zeros((h, w), dtype=bool)
    mid_band[int(h * 0.15) : int(h * 0.85), int(w * 0.08) : int(w * 0.92)] = True
    sclera_mid = sclera & mid_band
    if np.sum(sclera_mid) >= 0.02 * h * w:
        return sclera_mid
    if np.sum(sclera) >= 0.01 * h * w:
        return sclera
    return (l_ch > 40) & (l_ch < 250)


def extract_eye_feature_vector_and_diagnostics(
    source: str | Path | bytes,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (feature_vector, human_readable_color_diagnostics) for an eye image."""
    rgb_raw = load_eye_image_rgb(source)
    rgb = cv2.resize(rgb_raw, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # Gray-world illumination normalization copy for illumination-invariant cues
    rgb_f = rgb.astype(np.float32)
    channel_means = np.maximum(rgb_f.mean(axis=(0, 1)), 1.0)
    gray_scale = channel_means.mean() / channel_means
    rgb_gw = np.clip(rgb_f * gray_scale, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)

    lab_gw = cv2.cvtColor(rgb_gw, cv2.COLOR_RGB2LAB)

    feats: list[float] = []

    # 1. Global channel statistics across RGB, Lab, HSV, YCrCb (12 channels * 5 stats = 60)
    for space in (rgb, lab, hsv, ycrcb):
        for c in range(3):
            feats.extend(_safe_stats(space[:, :, c].astype(np.float32)))

    # 2. 3x3 spatial grid means & stds for Lab + HSV (9 * 6 * 2 = 108)
    h, w, _ = rgb.shape
    ys = np.linspace(0, h, 4, dtype=int)
    xs = np.linspace(0, w, 4, dtype=int)
    for r in range(3):
        for c in range(3):
            patch_lab = lab[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            patch_hsv = hsv[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            for ch in range(3):
                feats.append(float(patch_lab[:, :, ch].mean()))
                feats.append(float(patch_lab[:, :, ch].std()))
                feats.append(float(patch_hsv[:, :, ch].mean()))
                feats.append(float(patch_hsv[:, :, ch].std()))

    # 3. Clinical Conjunctiva / Pallor ROI Features
    conj_mask = _extract_conjunctiva_roi_mask(rgb, lab)
    r_c = rgb[:, :, 0][conj_mask].astype(np.float32) + 1.0
    g_c = rgb[:, :, 1][conj_mask].astype(np.float32) + 1.0
    b_c = rgb[:, :, 2][conj_mask].astype(np.float32) + 1.0
    sum_c = r_c + g_c + b_c

    red_ratio_c = r_c / sum_c
    erythema_c = np.log(r_c) - np.log(g_c)
    rg_norm_c = (r_c - g_c) / (r_c + g_c)
    a_conj = lab[:, :, 1][conj_mask].astype(np.float32) - 128.0
    a_conj_gw = lab_gw[:, :, 1][conj_mask].astype(np.float32) - 128.0
    cr_conj = ycrcb[:, :, 1][conj_mask].astype(np.float32)

    for arr in (red_ratio_c, erythema_c, rg_norm_c, a_conj, a_conj_gw, cr_conj):
        feats.extend(_safe_stats(arr))
    feats.append(float(np.percentile(a_conj, 90)))
    feats.append(float(np.percentile(erythema_c, 90)))

    # 4. Clinical Sclera / Jaundice ROI Features
    sclera_mask = _extract_sclera_roi_mask(rgb, lab, hsv)
    r_s = rgb[:, :, 0][sclera_mask].astype(np.float32) + 1.0
    g_s = rgb[:, :, 1][sclera_mask].astype(np.float32) + 1.0
    b_s = rgb[:, :, 2][sclera_mask].astype(np.float32) + 1.0
    sum_s = r_s + g_s + b_s

    b_star_s = lab[:, :, 2][sclera_mask].astype(np.float32) - 128.0
    b_star_s_gw = lab_gw[:, :, 2][sclera_mask].astype(np.float32) - 128.0
    yellow_idx_s = (r_s + g_s - 2.0 * b_s) / sum_s
    gb_ratio_s = g_s / b_s
    rb_ratio_s = r_s / b_s
    sat_s = hsv[:, :, 1][sclera_mask].astype(np.float32)
    hue_s = hsv[:, :, 0][sclera_mask].astype(np.float32)

    for arr in (b_star_s, b_star_s_gw, yellow_idx_s, gb_ratio_s, rb_ratio_s, sat_s):
        feats.extend(_safe_stats(arr))

    # Fraction of sclera pixels falling in yellow hue range (OpenCV H in [12, 42] with S > 30)
    yellow_px_frac = float(np.mean((hue_s >= 12) & (hue_s <= 42) & (sat_s >= 30))) if hue_s.size else 0.0
    strong_yellow_px_frac = float(np.mean(b_star_s > 12.0)) if b_star_s.size else 0.0
    feats.extend([yellow_px_frac, strong_yellow_px_frac, float(np.percentile(b_star_s, 90))])

    # 5. 2D CIELAB (a*, b*) chromaticity histogram (8x8 = 64)
    hist_ab = cv2.calcHist([lab], [1, 2], None, [8, 8], [64, 192, 64, 192]).flatten()
    hist_ab = hist_ab / (hist_ab.sum() + 1e-6)
    feats.extend(hist_ab.astype(np.float32).tolist())

    # 6. 2D HSV (H, S) histogram (8x4 = 32)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    hist_hs = hist_hs / (hist_hs.sum() + 1e-6)
    feats.extend(hist_hs.astype(np.float32).tolist())

    # 7. Edge / sharpness / vessel texture cues
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    feats.extend(_safe_stats(grad_mag))

    diagnostics = {
        "conjunctiva_redness_a_star": round(float(np.mean(a_conj)), 2),
        "conjunctiva_erythema_index": round(float(np.mean(erythema_c)), 3),
        "conjunctiva_red_ratio": round(float(np.mean(red_ratio_c)), 3),
        "sclera_yellowness_b_star": round(float(np.mean(b_star_s)), 2),
        "sclera_b_star_p90": round(float(np.percentile(b_star_s, 90)), 2),
        "sclera_yellow_index": round(float(np.mean(yellow_idx_s)), 3),
        "sclera_yellow_pixel_pct": round(yellow_px_frac * 100.0, 1),
        "sclera_roi_coverage_pct": round(float(np.mean(sclera_mask)) * 100.0, 1),
        "conjunctiva_roi_coverage_pct": round(float(np.mean(conj_mask)) * 100.0, 1),
    }

    return np.asarray(feats, dtype=np.float32), diagnostics

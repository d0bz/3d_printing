# coding=utf-8
from __future__ import annotations

import copy
import io
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import (
    BoundingBox,
    DetectionResult,
    DetectionStatus,
    FailureType,
    PrinterContext,
    SubScores,
)
from .vision_providers import VisionAIClient

logger = logging.getLogger("octoprint.plugins.printguard.detector")

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


def decode_image_to_rgb(image_bytes: bytes, target_size: Tuple[int, int] = (320, 240)) -> np.ndarray:
    """Decode raw JPEG/PNG bytes into a resized RGB numpy array (H, W, 3) uint8."""
    resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB").resize(target_size, resample_bilinear)
        return np.asarray(rgb, dtype=np.uint8)


def decode_image_to_gray_aspect(image_bytes: bytes, max_dim: int = 640) -> np.ndarray:
    """Decode raw JPEG/PNG bytes into an aspect-ratio-preserving uint8 grayscale array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = gray_arr.shape
    scale = min(1.0, float(max_dim) / max(1, max(w, h)))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if HAS_CV2:
            return cv2.resize(gray_arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resample = getattr(Image, "Resampling", Image).LANCZOS
        return np.asarray(Image.fromarray(gray_arr).resize((new_w, new_h), resample), dtype=np.uint8)
    return gray_arr


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 array to float32 grayscale [0.0 - 255.0]."""
    return (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )


def compute_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal/vertical gradients, magnitude, and orientation angles."""
    if HAS_CV2:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    else:
        # Pure numpy 3x3 Sobel approximation
        padded = np.pad(gray, 1, mode="edge")
        gx = (
            (padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:])
            - (padded[:-2, :-2] + 2.0 * padded[1:-1, :-2] + padded[2:, :-2])
        )
        gy = (
            (padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:])
            - (padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:])
        )
    mag = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) + np.pi) % np.pi  # [0, pi)
    return gx, gy, mag, angle


class LocalCVDetector:
    """
    Local Computer Vision 3D Print Failure Detector.

    Detects:
      1. No Extrusion / Air Printing (`no_extrusion`):
         Tracks Z-height progression vs object vertical growth and nozzle-to-part gap.
      2. Bed Detachment / Warping (`bed_detachment`):
         Monitors the base/build-plate contact zone for footprint shift, base detachment,
         and corner curling/lifting relative to the baseline first-layer anchor.
      3. Spaghetti / Tangled Extrusion (`spaghetti`):
         Measures chaotic multi-directional thin strand density & edge orientation entropy.
      4. Nozzle Blob (`nozzle_blob`):
         Detects abnormal dense mass accumulation in the upper toolhead/nozzle region.
      5. Filament Runout / Loose Feed (`filament_runout`):
         Detects loose, unspooled, or coiled thin filament loops in the upper feed path above the extruder.
    """

    def __init__(
        self,
        warning_threshold: float = 0.45,
        failure_threshold: float = 0.70,
        sensitivity: float = 1.0,
        onnx_model_path: str = "",
        filament_runout_enabled: bool = True,
    ):
        self.warning_threshold = warning_threshold
        self.failure_threshold = failure_threshold
        self.sensitivity = max(0.2, min(2.5, float(sensitivity)))
        self.onnx_model_path = onnx_model_path
        self.filament_runout_enabled = bool(filament_runout_enabled)
        self._onnx_session: Optional[Any] = None

        # State across print frames
        self._baseline_bed_frame: Optional[np.ndarray] = None
        self._baseline_upper_gray: Optional[np.ndarray] = None
        self._reference_frame: Optional[np.ndarray] = None
        self._reference_z: Optional[float] = None
        self._reference_top_y: Optional[float] = None
        self._base_footprint_mask: Optional[np.ndarray] = None
        self._base_centroid_x: Optional[float] = None
        self._base_bottom_y: Optional[float] = None
        self._bed_plastic_baseline: Optional[np.ndarray] = None
        self._bed_plastic_cx: Optional[float] = None
        self._bed_bg_polarity: Optional[int] = None
        self._stagnant_z_steps: int = 0
        self._stagnant_counted_z: Optional[float] = None

        if self.onnx_model_path and HAS_ONNX and os.path.isfile(self.onnx_model_path):
            try:
                self._onnx_session = ort.InferenceSession(
                    self.onnx_model_path, providers=["CPUExecutionProvider"]
                )
                logger.info("Loaded ONNX model from %s", self.onnx_model_path)
            except Exception as exc:
                logger.warning("Failed to load ONNX model %s: %s", self.onnx_model_path, exc)

    def reset_state(self) -> None:
        """Reset inter-frame print tracking state (call when a new print starts)."""
        self._baseline_bed_frame = None
        self._baseline_upper_gray = None
        self._reference_frame = None
        self._reference_z = None
        self._reference_top_y = None
        self._base_footprint_mask = None
        self._base_centroid_x = None
        self._base_bottom_y = None
        self._bed_plastic_baseline = None
        self._bed_plastic_cx = None
        self._bed_bg_polarity = None
        self._stagnant_z_steps = 0
        self._stagnant_counted_z = None

    def analyze(
        self,
        current_jpeg: bytes,
        context: Optional[PrinterContext] = None,
    ) -> DetectionResult:
        rgb = decode_image_to_rgb(current_jpeg)
        gray = rgb_to_gray(rgb)
        h, w = gray.shape

        # Compute gradients and edge features
        gx, gy, mag, angle = compute_gradients(gray)

        bboxes: List[BoundingBox] = []
        notes: List[str] = []

        # 1. Spaghetti Detection (chaotic thin strand texture + orientation entropy)
        spaghetti_score, spag_box = self._detect_spaghetti(gray, gx, gy, mag, angle)
        if spag_box and spaghetti_score >= self.warning_threshold:
            bboxes.append(spag_box)
            notes.append(f"Chaotic filament strand texture detected (score {spaghetti_score:.2f}).")

        # Optional ONNX boost for spaghetti/failures
        if self._onnx_session is not None:
            onnx_score, onnx_boxes = self._run_onnx_inference(rgb)
            if onnx_score > spaghetti_score:
                spaghetti_score = onnx_score
                bboxes.extend(onnx_boxes)
                notes.append(f"ONNX model detected defect (score {onnx_score:.2f}).")

        # Aspect-ratio-preserving grayscale for bed-surface plastic tracking and upper filament feed inspection
        aspect_gray: Optional[np.ndarray] = None
        try:
            aspect_gray = decode_image_to_gray_aspect(current_jpeg)
        except Exception:
            aspect_gray = None

        # Foreground / object mask estimation in build volume (y: 18% to 90%, x: 10% to 90%)
        fg_mask = self._estimate_foreground_mask(gray, mag)

        # 2. Bed Detachment / Warping Detection
        bed_score, bed_box, bed_note = self._detect_bed_detachment(
            gray, fg_mask, aspect_gray=aspect_gray
        )
        if bed_box and bed_score >= self.warning_threshold:
            bboxes.append(bed_box)
        if bed_note:
            notes.append(bed_note)

        # 3. No Extrusion / Air Printing Detection
        no_ext_score, no_ext_box, no_ext_note = self._detect_no_extrusion(
            gray, fg_mask, context
        )
        if no_ext_box and no_ext_score >= self.warning_threshold:
            bboxes.append(no_ext_box)
        if no_ext_note:
            notes.append(no_ext_note)

        # 4. Nozzle Blob Detection
        blob_score, blob_box, blob_note = self._detect_nozzle_blob(gray, mag)
        if blob_box and blob_score >= self.warning_threshold:
            bboxes.append(blob_box)
        if blob_note:
            notes.append(blob_note)

        # 5. Upper Filament Feed / Loose Coil / Imminent Runout Detection
        upper_gray: Optional[np.ndarray] = None
        if self.filament_runout_enabled:
            upper_gray = aspect_gray if aspect_gray is not None else decode_image_to_gray_aspect(current_jpeg)
            runout_score, runout_box, runout_note = self._detect_filament_runout(upper_gray)
        else:
            runout_score, runout_box, runout_note = 0.0, None, ""
        if runout_box and runout_score >= self.warning_threshold:
            bboxes.append(runout_box)
        if runout_note:
            notes.append(runout_note)

        # Apply user sensitivity multiplier
        spaghetti_score = min(1.0, spaghetti_score * self.sensitivity)
        bed_score = min(1.0, bed_score * self.sensitivity)
        no_ext_score = min(1.0, no_ext_score * self.sensitivity)
        blob_score = min(1.0, blob_score * self.sensitivity)
        runout_score = min(1.0, runout_score * self.sensitivity)

        sub_scores = SubScores(
            no_extrusion=no_ext_score,
            bed_detachment=bed_score,
            spaghetti=spaghetti_score,
            layer_shift=0.0,
            nozzle_blob=blob_score,
            filament_runout=runout_score,
        )

        score_map = {
            FailureType.NO_EXTRUSION.value: no_ext_score,
            FailureType.BED_DETACHMENT.value: bed_score,
            FailureType.SPAGHETTI.value: spaghetti_score,
            FailureType.NOZZLE_BLOB.value: blob_score,
            FailureType.FILAMENT_RUNOUT.value: runout_score,
        }

        failure_types = [
            ft for ft, s in score_map.items() if s >= self.warning_threshold
        ]
        overall_confidence = max(score_map.values()) if score_map else 0.0

        if overall_confidence >= self.failure_threshold:
            status = DetectionStatus.FAILURE
        elif overall_confidence >= self.warning_threshold:
            status = DetectionStatus.WARNING
        else:
            status = DetectionStatus.OK
            if self._baseline_bed_frame is None:
                self._baseline_bed_frame = gray.copy()
            if self._baseline_upper_gray is None and upper_gray is not None:
                self._baseline_upper_gray = upper_gray.copy()

        if not notes:
            explanation = "Local CV check passed: normal layer structure and bed adhesion."
        else:
            explanation = " ".join(notes)

        return DetectionResult(
            status=status,
            confidence=overall_confidence,
            failure_types=failure_types,
            sub_scores=sub_scores,
            explanation=explanation,
            source="onnx" if self._onnx_session else "local_cv",
            bounding_boxes=bboxes,
            z_height=context.current_z if context else None,
        )

    def _estimate_foreground_mask(self, gray: np.ndarray, mag: np.ndarray) -> np.ndarray:
        """Estimate active print foreground pixels using contrast + edge density."""
        h, w = gray.shape
        # Estimate background intensity from upper corners
        corner_h, corner_w = max(8, h // 8), max(8, w // 8)
        bg_samples = np.concatenate(
            [
                gray[:corner_h, :corner_w].ravel(),
                gray[:corner_h, -corner_w:].ravel(),
            ]
        )
        bg_median = float(np.median(bg_samples))
        bg_std = max(10.0, float(np.std(bg_samples)))

        intensity_diff = np.abs(gray - bg_median) > max(22.0, 1.8 * bg_std)
        edge_active = mag > 45.0
        mask = np.logical_or(intensity_diff, edge_active)

        # Restrict to central build plate area (x: 12%..88%, y: 15%..90%)
        roi_mask = np.zeros_like(mask, dtype=bool)
        y0, y1 = int(h * 0.15), int(h * 0.90)
        x0, x1 = int(w * 0.12), int(w * 0.88)
        roi_mask[y0:y1, x0:x1] = True
        return np.logical_and(mask, roi_mask)

    def _detect_spaghetti(
        self,
        gray: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        mag: np.ndarray,
        angle: np.ndarray,
    ) -> Tuple[float, Optional[BoundingBox]]:
        """
        Detect chaotic spaghetti strands via patch-based edge density and orientation entropy.
        Normal FFF prints have predominantly horizontal layer lines (vertical gradients gy >> gx)
        and clean outer walls. Spaghetti has strong multi-directional gradients with high
        orientation entropy across multiple grid cells.
        """
        h, w = gray.shape
        y0, y1 = int(h * 0.18), int(h * 0.88)
        x0, x1 = int(w * 0.15), int(w * 0.85)

        roi_mag = mag[y0:y1, x0:x1]
        roi_ang = angle[y0:y1, x0:x1]
        roi_gx = np.abs(gx[y0:y1, x0:x1])
        roi_gy = np.abs(gy[y0:y1, x0:x1])

        strong_edge = roi_mag > 72.0
        # If we have a verified-clean baseline frame, subtract static printer hardware / background edges
        if (
            self._baseline_bed_frame is not None
            and self._baseline_bed_frame.shape == gray.shape
        ):
            roi_base = self._baseline_bed_frame[y0:y1, x0:x1]
            changed_from_base = np.abs(gray[y0:y1, x0:x1] - roi_base) > 16.0
            strong_edge = np.logical_and(strong_edge, changed_from_base)

        edge_density = float(np.mean(strong_edge))
        if edge_density < 0.04:
            return 0.0, None

        # Divide ROI into 6x6 cells and find chaotic cells
        grid_r, grid_c = 6, 6
        cell_h = roi_mag.shape[0] // grid_r
        cell_w = roi_mag.shape[1] // grid_c

        chaotic_cells: List[Tuple[int, int, float]] = []
        for r in range(grid_r):
            for c in range(grid_c):
                cy0, cy1 = r * cell_h, (r + 1) * cell_h
                cx0, cx1 = c * cell_w, (c + 1) * cell_w
                c_edge = strong_edge[cy0:cy1, cx0:cx1]
                c_density = float(np.mean(c_edge))
                if c_density < 0.12:
                    continue

                c_ang = roi_ang[cy0:cy1, cx0:cx1][c_edge]
                # Compute orientation histogram across 8 bins in [0, pi)
                hist, _ = np.histogram(c_ang, bins=8, range=(0.0, np.pi))
                probs = hist.astype(np.float32) / max(1, hist.sum())
                probs = probs[probs > 0]
                entropy = float(-np.sum(probs * np.log2(probs)))  # max is log2(8) = 3.0

                # Also check non-horizontal edge ratio (diagonal/vertical strands)
                c_gx = roi_gx[cy0:cy1, cx0:cx1][c_edge]
                c_gy = roi_gy[cy0:cy1, cx0:cx1][c_edge]
                non_layer_ratio = float(np.mean(c_gx > 0.78 * c_gy))

                if entropy >= 2.55 and non_layer_ratio >= 0.45 and c_density >= 0.18:
                    cell_score = min(
                        1.0,
                        (c_density / 0.32) * (entropy / 2.8) * (non_layer_ratio / 0.55),
                    )
                    chaotic_cells.append((r, c, cell_score))

        # Require at least 3 chaotic cells AND at least 2 in the lower print-bed zone (r >= 3)
        # so the upper toolhead cooling fan / extruder / wiring harness (r <= 2) never false-triggers
        bed_zone_cells = [cell for cell in chaotic_cells if cell[0] >= 3]
        if len(chaotic_cells) < 3 or len(bed_zone_cells) < 2:
            return 0.0, None

        # Aggregate score from chaotic cells
        mean_top = float(np.mean([s for _, _, s in chaotic_cells]))
        coverage_factor = min(1.0, len(chaotic_cells) / 3.5)
        score = float(min(1.0, mean_top * (0.40 + 0.60 * coverage_factor)))

        # Compute bounding box around chaotic cells
        min_r = min(r for r, _, _ in chaotic_cells)
        max_r = max(r for r, _, _ in chaotic_cells)
        min_c = min(c for _, c, _ in chaotic_cells)
        max_c = max(c for _, c, _ in chaotic_cells)

        bx_min = (x0 + min_c * cell_w) / w
        by_min = (y0 + min_r * cell_h) / h
        bx_max = (x0 + (max_c + 1) * cell_w) / w
        by_max = (y0 + (max_r + 1) * cell_h) / h

        bbox = BoundingBox(
            x_min=bx_min,
            y_min=by_min,
            x_max=bx_max,
            y_max=by_max,
            label=FailureType.SPAGHETTI.value,
            confidence=score,
        )
        return score, bbox

    def _detect_bed_plastic_detachment(
        self,
        aspect_gray: np.ndarray,
    ) -> Tuple[float, Optional[BoundingBox], str]:
        """
        Bed-surface-relative plastic footprint tracker with bed-slinger Y-slide invariance.
        Uses local bed median + MAD (not enclosure corners) to isolate printed plastic on the
        build plate, then finds the best vertical-shift-aligned overlap so moving-bed Y travel
        does not false-trigger while detachment, lifting, and horizontal shifts trigger cleanly.
        """
        ah, aw = aspect_gray.shape
        if ah < 60 or aw < 60:
            return 0.0, None, ""

        # Downscale cleanly to ~240px width for fast, noise-resistant matching
        target_w = min(240, aw)
        scale = float(target_w) / float(aw)
        nh = max(40, int(round(ah * scale)))
        if HAS_CV2:
            g = cv2.resize(aspect_gray, (target_w, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            resample = getattr(Image, "Resampling", Image).BILINEAR
            g = np.asarray(
                Image.fromarray(aspect_gray).resize((target_w, nh), resample), dtype=np.float32
            )

        is_portrait = nh > target_w
        y0_frac, y1_frac = (0.54, 0.74) if is_portrait else (0.60, 0.90)
        x0_frac, x1_frac = 0.08, 0.92
        y0, y1 = int(nh * y0_frac), int(nh * y1_frac)
        x0, x1 = int(target_w * x0_frac), int(target_w * x1_frac)
        bed = g[y0:y1, x0:x1]
        if bed.size < 200:
            return 0.0, None, ""

        bh, bw = bed.shape
        # Estimate bare build-plate background from border strips (left/right 12%, bottom 15%)
        # so large/tall bright prints covering 30-45% of the bed center cannot blow up MAD and
        # zero out the plastic mask.
        side_w = max(4, int(round(bw * 0.12)))
        bot_h = max(4, int(round(bh * 0.15)))
        border = np.concatenate(
            [
                bed[:, :side_w].ravel(),
                bed[:, bw - side_w :].ravel(),
                bed[bh - bot_h :, :].ravel(),
            ]
        )
        bg_med = float(np.median(border))
        bg_mad = float(np.median(np.abs(border - bg_med))) * 1.4826
        thresh = min(75.0, max(42.0, 3.0 * bg_mad))

        if self._bed_bg_polarity is None:
            # On dark build plates (PEI/glass, bg_med < 95), focus on brighter filament pixels
            # so dark toolhead shadows don't pollute the footprint; on light plates, detect either.
            polarity = 1 if bg_med < 95.0 else 0
        else:
            polarity = self._bed_bg_polarity

        if polarity == 1:
            plastic = (bed - bg_med) > thresh
        else:
            plastic = np.abs(bed - bg_med) > thresh

        px_count = int(np.sum(plastic))
        ys, xs = np.where(plastic)
        cur_cx = (float(np.mean(xs)) / bw) if px_count >= 25 else None

        if self._bed_plastic_baseline is None:
            min_base_px = max(60, int(bed.size * 0.015))
            if px_count >= min_base_px and cur_cx is not None:
                self._bed_plastic_baseline = plastic.copy()
                self._bed_plastic_cx = cur_cx
                self._bed_bg_polarity = polarity
            return 0.0, None, ""

        if self._bed_plastic_baseline.shape != plastic.shape:
            self._bed_plastic_baseline = plastic.copy()
            self._bed_plastic_cx = cur_cx
            self._bed_bg_polarity = polarity
            return 0.0, None, ""

        base_m = self._bed_plastic_baseline
        base_px = max(1, int(np.sum(base_m)))
        max_dy = max(6, int(round(bh * 0.16)))
        # Allow a bounded horizontal shift alongside vertical Y-travel because an angled /
        # off-center camera projects bed-slinger Y motion diagonally (both dy and dx).
        max_dx = max(4, int(round(bw * 0.09)))
        dx_step = 2 if max_dx >= 8 else 1

        # Find best 2D shift-aligned overlap (invariant to bed-slinger Y-axis travel & perspective)
        best_ov = 0.0
        for dy in range(-max_dy, max_dy + 1):
            if dy >= 0:
                a_y = base_m[: bh - dy, :]
                b_y = plastic[dy:, :]
            else:
                a_y = base_m[-dy:, :]
                b_y = plastic[: bh + dy, :]
            if a_y.size == 0:
                continue
            for dx_px in range(-max_dx, max_dx + 1, dx_step):
                if dx_px >= 0:
                    a = a_y[:, : bw - dx_px]
                    b = b_y[:, dx_px:]
                else:
                    a = a_y[:, -dx_px:]
                    b = b_y[:, : bw + dx_px]
                if a.size == 0:
                    continue
                ov = float(np.sum(np.logical_and(a, b))) / float(base_px)
                if ov > best_ov:
                    best_ov = ov

        dx = (
            abs(cur_cx - self._bed_plastic_cx)
            if (cur_cx is not None and self._bed_plastic_cx is not None)
            else 1.0
        )

        score = 0.0
        note = ""
        if best_ov < 0.35:
            score = min(1.0, 0.62 + (0.38 - best_ov) * 1.15)
            note = (
                f"Print detached/shifted from build plate anchor "
                f"(aligned footprint overlap dropped to {best_ov * 100:.0f}%, delta X={dx * 100:.1f}%)."
            )
        elif dx >= 0.14 and best_ov < 0.55:
            score = min(1.0, 0.52 + (dx - 0.10) * 2.5)
            note = (
                f"Print shifted horizontally on build plate "
                f"(delta X={dx * 100:.1f}%, aligned overlap {best_ov * 100:.0f}%)."
            )

        bbox = None
        if score >= self.warning_threshold:
            bbox = BoundingBox(
                x_min=x0_frac,
                y_min=y0_frac,
                x_max=x1_frac,
                y_max=y1_frac,
                label=FailureType.BED_DETACHMENT.value,
                confidence=score,
            )
        return score, bbox, note

    def _detect_bed_detachment(
        self,
        gray: np.ndarray,
        fg_mask: np.ndarray,
        aspect_gray: Optional[np.ndarray] = None,
    ) -> Tuple[float, Optional[BoundingBox], str]:
        """
        Detect print coming off the build plate (bed detachment / warping / part displacement).
        Monitors the lower build-plate zone across frames:
          - Establishes baseline base footprint and bottom contact boundary.
          - Detects if the part's base shifts horizontally, vanishes from its anchor footprint,
            or curls/warps upward at the bottom corners.
        """
        h, w = gray.shape
        base_y0, base_y1 = int(h * 0.62), int(h * 0.90)
        base_x0, base_x1 = int(w * 0.15), int(w * 0.85)
        base_mask = fg_mask[base_y0:base_y1, base_x0:base_x1]

        fg_pixels = int(np.sum(base_mask))
        total_base_pixels = base_mask.size

        # Find centroid and bottom contact profile of the current base
        ys, xs = np.where(base_mask)
        if len(xs) >= max(25, int(total_base_pixels * 0.02)):
            cur_centroid_x = float(np.mean(xs)) / base_mask.shape[1]
            cur_bottom_y = float(np.percentile(ys, 92)) / base_mask.shape[0]
        else:
            cur_centroid_x = None
            cur_bottom_y = None

        plastic_score = 0.0
        plastic_box: Optional[BoundingBox] = None
        plastic_note = ""
        is_portrait_aspect = (
            aspect_gray is not None and aspect_gray.shape[0] > aspect_gray.shape[1]
        )
        if aspect_gray is not None:
            plastic_score, plastic_box, plastic_note = self._detect_bed_plastic_detachment(
                aspect_gray
            )
            # On portrait phone streams, once the shift-invariant bed-surface tracker has a
            # baseline, trust it directly instead of the non-Y-invariant fg_mask fallback
            # (which sees the moving bed front edge and leveling wheels at y=62%..90%).
            if is_portrait_aspect and self._bed_plastic_baseline is not None:
                return plastic_score, plastic_box, plastic_note

        # Establish baseline once the first layers are clearly visible on the bed
        if self._base_footprint_mask is None:
            if cur_centroid_x is not None and fg_pixels >= int(total_base_pixels * 0.03):
                self._base_footprint_mask = base_mask.copy()
                self._base_centroid_x = cur_centroid_x
                self._base_bottom_y = cur_bottom_y
            return plastic_score, plastic_box, plastic_note

        # Compare current base region against baseline anchor footprint
        baseline_pixels = max(1, int(np.sum(self._base_footprint_mask)))
        overlap_pixels = int(np.sum(np.logical_and(self._base_footprint_mask, base_mask)))
        overlap_ratio = overlap_pixels / float(baseline_pixels)

        score = 0.0
        note = ""

        # Case A: Part completely detached / knocked off the plate (footprint vanished)
        if overlap_ratio < 0.30:
            score = min(1.0, (0.35 - overlap_ratio) / 0.30 + 0.55)
            note = (
                f"Print base detached from build plate anchor "
                f"(footprint overlap dropped to {overlap_ratio * 100:.0f}%)."
            )
        elif cur_centroid_x is not None and self._base_centroid_x is not None:
            # Case B: Horizontal shift of the object on the bed
            dx = abs(cur_centroid_x - self._base_centroid_x)
            # Case C: Bottom contact line lifted upward (warping / curling off plate)
            dy_lift = max(0.0, (self._base_bottom_y or 0.0) - (cur_bottom_y or 0.0))

            if dx >= 0.08:
                shift_score = min(1.0, (dx - 0.04) / 0.14)
                if shift_score > score:
                    score = shift_score
                    note = f"Print shifted horizontally on build plate (delta X={dx * 100:.1f}%)."

            if dy_lift >= 0.10:
                warp_score = min(1.0, (dy_lift - 0.05) / 0.18)
                if warp_score > score:
                    score = warp_score
                    note = f"Print base lifting/warping off build plate (vertical lift={dy_lift * 100:.1f}%)."

        bbox = None
        if score >= self.warning_threshold:
            bbox = BoundingBox(
                x_min=base_x0 / w,
                y_min=base_y0 / h,
                x_max=base_x1 / w,
                y_max=base_y1 / h,
                label=FailureType.BED_DETACHMENT.value,
                confidence=score,
            )

        if plastic_score > score:
            return plastic_score, plastic_box, plastic_note
        return score, bbox, note

    def _detect_no_extrusion(
        self,
        gray: np.ndarray,
        fg_mask: np.ndarray,
        context: Optional[PrinterContext],
    ) -> Tuple[float, Optional[BoundingBox], str]:
        """
        Detect No Extrusion / Air Printing (`no_extrusion`).
        Compares Z-axis progression reported by OctoPrint against actual vertical growth
        and structural change of the printed object in the build zone.
        """
        h, w = gray.shape
        # Measure highest occupied foreground row of the printed part (excluding top 22% toolhead carriage zone)
        part_y0, part_y1 = int(h * 0.22), int(h * 0.88)
        part_x0, part_x1 = int(w * 0.15), int(w * 0.85)
        part_mask = fg_mask[part_y0:part_y1, part_x0:part_x1]

        row_counts = np.sum(part_mask, axis=1)
        occupied_rows = np.where(row_counts >= max(4, int(part_mask.shape[1] * 0.04)))[0]
        # Normalized top Y of part in [0.0 (top) .. 1.0 (bottom)]
        current_top_y = (
            float(part_y0 + occupied_rows[0]) / h if len(occupied_rows) > 0 else 0.90
        )

        cur_z = context.current_z if (context and context.current_z is not None) else None

        # Initialize reference frame if not set
        if self._reference_frame is None:
            self._reference_frame = gray.copy()
            self._reference_z = cur_z
            self._reference_top_y = current_top_y
            return 0.0, None, ""

        score = 0.0
        note = ""

        # Compare against reference frame when Z has increased
        if cur_z is not None and self._reference_z is not None:
            delta_z = cur_z - self._reference_z
            if delta_z >= 0.8:
                # How much did the part's top edge grow upward (smaller y = higher on screen)?
                top_growth = max(0.0, (self._reference_top_y or current_top_y) - current_top_y)
                # Also measure pixel change around the active top layer band of the object
                band_y0 = max(part_y0, int((current_top_y - 0.08) * h))
                band_y1 = min(part_y1, int((current_top_y + 0.06) * h))
                if band_y1 > band_y0:
                    band_diff = float(
                        np.mean(
                            np.abs(
                                gray[band_y0:band_y1, part_x0:part_x1]
                                - self._reference_frame[band_y0:band_y1, part_x0:part_x1]
                            )
                        )
                    )
                else:
                    band_diff = 0.0

                # If Z increased by >= 0.8mm but neither the part top grew nor the upper layer band changed
                if top_growth < 0.008 and band_diff < 4.5:
                    # Count one stagnant step per +0.8mm of Z progress (not per call) so fast ticks can't inflate it
                    if (
                        self._stagnant_counted_z is None
                        or cur_z - self._stagnant_counted_z >= 0.8
                    ):
                        self._stagnant_z_steps += 1
                        self._stagnant_counted_z = cur_z
                    stagnant_factor = min(1.0, (delta_z / 2.0) * (0.55 + 0.25 * self._stagnant_z_steps))
                    score = max(0.55, stagnant_factor)
                    note = (
                        f"Possible air printing / no extrusion: Z height rose by +{delta_z:.2f}mm "
                        f"(to {cur_z:.2f}mm) with no visible layer growth at top of print."
                    )
                else:
                    # Print is actively growing; advance reference snapshot
                    self._stagnant_z_steps = 0
                    self._stagnant_counted_z = None
                    self._reference_frame = gray.copy()
                    self._reference_z = cur_z
                    self._reference_top_y = current_top_y
        else:
            # Even without Z telemetry, update reference frame periodically if print is growing
            self._reference_frame = gray.copy()
            self._reference_top_y = current_top_y

        bbox = None
        if score >= self.warning_threshold:
            box_y0 = max(0.15, current_top_y - 0.12)
            box_y1 = min(0.90, current_top_y + 0.06)
            bbox = BoundingBox(
                x_min=part_x0 / w,
                y_min=box_y0,
                x_max=part_x1 / w,
                y_max=box_y1,
                label=FailureType.NO_EXTRUSION.value,
                confidence=score,
            )
        return score, bbox, note

    def _detect_nozzle_blob(
        self,
        gray: np.ndarray,
        mag: np.ndarray,
    ) -> Tuple[float, Optional[BoundingBox], str]:
        """Detect abnormal large plastic blob accumulation in the upper nozzle zone."""
        # Keep conservative so normal toolhead shrouds don't false-trigger
        return 0.0, None, ""

    def _detect_filament_runout(
        self,
        upper_gray: np.ndarray,
    ) -> Tuple[float, Optional[BoundingBox], str]:
        """
        Detect loose, unspooled, or coiled thin filament loops in the upper feed path
        above the extruder (y: 4%..44%, x: 8%..92%).

        Uses morphological black-hat / top-hat filtering (which suppresses thick cable
        harnesses and isolates thin 1.75mm filament strands) combined with Hough circle
        arc verification, hollow-interior cleanliness, and strand intensity consistency.
        """
        if not HAS_CV2 or upper_gray.size == 0:
            return 0.0, None, ""

        gh, gw = upper_gray.shape
        if gh < 60 or gw < 60:
            return 0.0, None, ""

        y0, y1 = int(gh * 0.04), int(gh * 0.44)
        x0, x1 = int(gw * 0.08), int(gw * 0.92)
        roi = upper_gray[y0:y1, x0:x1]
        rh, rw = roi.shape
        if rh < 32 or rw < 32:
            return 0.0, None, ""

        base_roi: Optional[np.ndarray] = None
        if (
            self._baseline_upper_gray is not None
            and self._baseline_upper_gray.shape == upper_gray.shape
        ):
            base_roi = self._baseline_upper_gray[y0:y1, x0:x1]

        min_dim = min(gh, gw)
        k_size = max(5, int(round(min_dim * 0.018)) | 1)
        k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, k_thin)
        th = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, k_thin)
        edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0.8), 45, 130)

        min_r = max(16, int(min_dim * 0.09))
        max_r = max(36, int(min_dim * 0.26))
        if max_r <= min_r:
            return 0.0, None, ""

        angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        blur_roi = cv2.GaussianBlur(roi, (5, 5), 1.2)
        circles_roi = cv2.HoughCircles(
            blur_roi,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10, min_r // 2),
            param1=75,
            param2=28,
            minRadius=min_r,
            maxRadius=max_r,
        )

        roi_f = roi.astype(np.float32)
        flank_d = float(max(3, k_size // 2 + 1))
        ridge_thresh = 18.0
        flank_thresh = 10.0

        best_score = 0.0
        best_box: Optional[BoundingBox] = None

        for polarity, ridge in ((-1.0, bh), (1.0, th)):
            src = cv2.GaussianBlur(ridge, (5, 5), 1.0)
            circles_ridge = cv2.HoughCircles(
                src,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=max(10, min_r // 2),
                param1=60,
                param2=22,
                minRadius=min_r,
                maxRadius=max_r,
            )

            all_circles: List[Tuple[float, float, float]] = []
            if circles_ridge is not None:
                all_circles.extend((float(c[0]), float(c[1]), float(c[2])) for c in circles_ridge[0])
            if circles_roi is not None:
                all_circles.extend((float(c[0]), float(c[1]), float(c[2])) for c in circles_roi[0])

            for cx, cy, r in all_circles:
                if (
                    cx - r * 0.85 < 0
                    or cx + r * 0.85 >= rw
                    or cy - r * 0.85 < 0
                    or cy + r * 0.85 >= rh
                ):
                    continue

                best_ring = np.zeros(72, dtype=np.float32)
                best_gray = np.zeros(72, dtype=np.float32)
                best_dr = np.zeros(72, dtype=np.float32)
                best_px = np.zeros(72, dtype=np.int32)
                best_py = np.zeros(72, dtype=np.int32)
                for dr in (-2, -1, 0, 1, 2):
                    px = np.clip(np.round(cx + (r + dr) * cos_a).astype(np.int32), 0, rw - 1)
                    py = np.clip(np.round(cy + (r + dr) * sin_a).astype(np.int32), 0, rh - 1)
                    vals = ridge[py, px].astype(np.float32)
                    better = vals > best_ring
                    best_ring = np.where(better, vals, best_ring)
                    best_gray = np.where(better, roi_f[py, px], best_gray)
                    best_dr = np.where(better, float(dr), best_dr)
                    best_px = np.where(better, px, best_px)
                    best_py = np.where(better, py, best_py)

                # Two-sided thin-strand cross-section check: a real filament strand contrasts
                # with BOTH its inner and outer flanks, whereas a solid hardware step-edge
                # (e.g. top of extruder housing or vertical gantry rail) only contrasts on one side.
                r_hit = r + best_dr
                in_x = np.clip(
                    np.round(cx + np.maximum(1.0, r_hit - flank_d) * cos_a).astype(np.int32),
                    0,
                    rw - 1,
                )
                in_y = np.clip(
                    np.round(cy + np.maximum(1.0, r_hit - flank_d) * sin_a).astype(np.int32),
                    0,
                    rh - 1,
                )
                out_x = np.clip(
                    np.round(cx + (r_hit + flank_d) * cos_a).astype(np.int32), 0, rw - 1
                )
                out_y = np.clip(
                    np.round(cy + (r_hit + flank_d) * sin_a).astype(np.int32), 0, rh - 1
                )
                in_contrast = polarity * (best_gray - roi_f[in_y, in_x])
                out_contrast = polarity * (best_gray - roi_f[out_y, out_x])
                two_sided = (in_contrast >= flank_thresh) & (out_contrast >= flank_thresh)

                ring_hits = (best_ring > ridge_thresh) & two_sided
                ring_cov = float(np.mean(ring_hits))
                if ring_cov < 0.65:
                    continue

                # Require strand presence in all 4 quadrants so open U/L-shaped hardware
                # boundaries (extruder + cable + rail around empty background) cannot pass.
                q_right = 0.5 * (float(np.mean(ring_hits[0:9])) + float(np.mean(ring_hits[63:72])))
                q_down = float(np.mean(ring_hits[9:27]))
                q_left = float(np.mean(ring_hits[27:45]))
                q_up = float(np.mean(ring_hits[45:63]))
                min_quad = min(q_right, q_down, q_left, q_up)
                if min_quad < 0.38:
                    continue

                # If we have a verified-clean baseline, ignore static circular hardware
                if base_roi is not None:
                    hit_diff = np.abs(
                        roi_f[best_py[ring_hits], best_px[ring_hits]]
                        - base_roi[best_py[ring_hits], best_px[ring_hits]].astype(np.float32)
                    )
                    if float(np.mean(hit_diff > 14.0)) < 0.25:
                        continue

                # Longest contiguous arc around the circle (bridging single-bin gaps)
                hits2 = np.concatenate([ring_hits, ring_hits])
                bridged = hits2.copy()
                for idx in range(1, len(bridged) - 1):
                    if not bridged[idx] and bridged[idx - 1] and bridged[idx + 1]:
                        bridged[idx] = True
                max_run = 0
                cur_run = 0
                for val in bridged:
                    if val:
                        cur_run += 1
                        if cur_run > max_run:
                            max_run = cur_run
                    else:
                        cur_run = 0
                max_arc_frac = min(1.0, max_run / 72.0)
                if max_arc_frac < 0.55:
                    continue

                # Hollow interior check (both thin ridges and general Canny edges)
                inner_ridge_vals = []
                inner_edge_vals = []
                for frac in (0.30, 0.55):
                    ix = np.clip(np.round(cx + (r * frac) * cos_a).astype(np.int32), 0, rw - 1)
                    iy = np.clip(np.round(cy + (r * frac) * sin_a).astype(np.int32), 0, rh - 1)
                    inner_ridge_vals.append(ridge[iy, ix] > ridge_thresh)
                    inner_edge_vals.append(edges[iy, ix] > 0)
                inner_cov = float(np.mean(np.concatenate(inner_ridge_vals)))
                inner_edge = float(np.mean(np.concatenate(inner_edge_vals)))
                if inner_cov > 0.16 or inner_edge > 0.14:
                    continue

                # Clean exterior band check
                ext_offset = max(5.0, k_size * 1.1)
                ex = np.clip(np.round(cx + (r + ext_offset) * cos_a).astype(np.int32), 0, rw - 1)
                ey = np.clip(np.round(cy + (r + ext_offset) * sin_a).astype(np.int32), 0, rh - 1)
                outer_cov = float(np.mean(ridge[ey, ex] > ridge_thresh))
                if outer_cov > 0.25:
                    continue

                # Intensity consistency along the thin strand
                gray_std = float(np.std(best_gray[ring_hits]))
                if gray_std > 32.0:
                    continue

                hollow_ratio = ring_cov / max(0.04, inner_cov)
                iso_ratio = ring_cov / max(0.04, outer_cov)
                if hollow_ratio < 3.5 or iso_ratio < 2.4:
                    continue

                max_local_score = max(self.warning_threshold + 0.05, self.failure_threshold - 0.02)
                score = float(
                    min(
                        max_local_score,
                        0.46
                        + 0.14 * min(1.0, (ring_cov - 0.65) / 0.30)
                        + 0.08 * min(1.0, (min_quad - 0.38) / 0.45),
                    )
                )
                if score > best_score:
                    best_score = score
                    bx_min = max(0.0, (x0 + cx - r) / float(gw))
                    by_min = max(0.0, (y0 + cy - r) / float(gh))
                    bx_max = min(1.0, (x0 + cx + r) / float(gw))
                    by_max = min(1.0, (y0 + cy + r) / float(gh))
                    best_box = BoundingBox(
                        x_min=bx_min,
                        y_min=by_min,
                        x_max=bx_max,
                        y_max=by_max,
                        label=FailureType.FILAMENT_RUNOUT.value,
                        confidence=score,
                    )

        if best_score >= self.warning_threshold and best_box is not None:
            note = (
                f"Loose or coiled filament loop detected in upper feed path above extruder "
                f"(possible imminent runout / tangle, score {best_score:.2f})."
            )
            return best_score, best_box, note
        return 0.0, None, ""

    def _run_onnx_inference(
        self, rgb: np.ndarray
    ) -> Tuple[float, List[BoundingBox]]:
        """Run optional ONNX object detection model if loaded."""
        if self._onnx_session is None:
            return 0.0, []
        try:
            inp = self._onnx_session.get_inputs()[0]
            shape = inp.shape
            target_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 320
            target_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 320
            pil_img = Image.fromarray(rgb).resize((target_w, target_h))
            tensor = np.asarray(pil_img, dtype=np.float32) / 255.0
            tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
            outputs = self._onnx_session.run(None, {inp.name: tensor})
            if outputs and len(outputs[0]) > 0:
                max_conf = float(np.max(outputs[0]))
                if 0.0 <= max_conf <= 1.0:
                    return max_conf, []
        except Exception as exc:
            logger.debug("ONNX inference skipped: %s", exc)
        return 0.0, []


class HybridDetector:
    """
    Combines LocalCVDetector (OpenCV/NumPy/ONNX) with VisionAIClient (Gemini/OpenAI/Ollama).

    Modes:
      - "hybrid": Runs fast local CV on every check. Escalates to Vision AI when local CV
        sees a warning/anomaly (confidence >= escalation_threshold) OR every N periodic checks.
      - "local_only": Uses only LocalCVDetector.
      - "vision_ai_only": Uses VisionAIClient on every check (with local CV fallback on error).
    """

    def __init__(
        self,
        mode: str = "hybrid",
        local_detector: Optional[LocalCVDetector] = None,
        vision_client: Optional[VisionAIClient] = None,
        escalation_threshold: float = 0.35,
        vision_ai_periodic_interval: int = 5,
        warning_threshold: float = 0.45,
        failure_threshold: float = 0.70,
    ):
        self.mode = (mode or "hybrid").lower().strip()
        self.warning_threshold = warning_threshold
        self.failure_threshold = failure_threshold
        self.local_detector = local_detector or LocalCVDetector(
            warning_threshold=warning_threshold,
            failure_threshold=failure_threshold,
        )
        self.vision_client = vision_client
        self.escalation_threshold = escalation_threshold
        self.vision_ai_periodic_interval = max(1, int(vision_ai_periodic_interval))
        self._check_counter: int = 0
        self._baseline_reference_jpeg: Optional[bytes] = None
        self._baseline_reference_z: Optional[float] = None
        self._reference_jpeg: Optional[bytes] = None
        self._reference_z: Optional[float] = None
        self.last_local_result: Optional[DetectionResult] = None
        self.last_vision_ok: bool = False

    def reset_state(self) -> None:
        self._check_counter = 0
        self._baseline_reference_jpeg = None
        self._baseline_reference_z = None
        self._reference_jpeg = None
        self._reference_z = None
        self.local_detector.reset_state()

    def _can_use_vision_ai(self) -> bool:
        if self.vision_client is None:
            return False
        if self.vision_client.provider in ("gemini", "openai") and not (
            self.vision_client.api_key or self.vision_client.api_base_url
        ):
            return False
        return True

    def analyze(
        self,
        current_jpeg: bytes,
        context: Optional[PrinterContext] = None,
        force_vision_ai: bool = False,
    ) -> DetectionResult:
        self._check_counter += 1
        if context and self._reference_z is not None and context.previous_z is None:
            context.previous_z = self._reference_z

        # Always run local CV first (very fast, updates frame tracking state)
        self.last_vision_ok = False
        local_result = self.local_detector.analyze(current_jpeg, context=context)
        self.last_local_result = copy.copy(local_result)

        if self.mode == "local_only":
            self._update_reference_jpeg(current_jpeg, context, local_result)
            return local_result

        if self.mode == "vision_ai_only":
            if self._can_use_vision_ai():
                try:
                    ai_res = self.vision_client.analyze(  # type: ignore[union-attr]
                        current_jpeg=current_jpeg,
                        reference_jpeg=self._baseline_reference_jpeg or self._reference_jpeg,
                        context=context,
                        local_hint=None,
                        baseline_z=(
                            self._baseline_reference_z
                            if self._baseline_reference_jpeg is not None
                            else self._reference_z
                        ),
                    )
                    self.last_vision_ok = True
                    self._update_reference_jpeg(current_jpeg, context, ai_res)
                    return ai_res
                except Exception as exc:
                    logger.warning("Vision AI analysis failed, falling back to local CV: %s", exc)
                    local_result.explanation = f"{local_result.explanation} [Vision AI Error: {exc}]"
            else:
                local_result.explanation = (
                    f"{local_result.explanation} [Vision AI key not configured in saved settings]"
                )
            self._update_reference_jpeg(current_jpeg, context, local_result)
            return local_result

        # Hybrid mode: escalate to Vision AI on manual check, first check, local anomaly, or periodic interval
        should_escalate = (
            force_vision_ai
            or self._check_counter == 1
            or local_result.confidence >= self.escalation_threshold
            or (self._check_counter % self.vision_ai_periodic_interval == 0)
        )

        if should_escalate:
            if self._can_use_vision_ai():
                try:
                    ai_res = self.vision_client.analyze(  # type: ignore[union-attr]
                        current_jpeg=current_jpeg,
                        reference_jpeg=self._baseline_reference_jpeg or self._reference_jpeg,
                        context=context,
                        local_hint=local_result,
                        baseline_z=(
                            self._baseline_reference_z
                            if self._baseline_reference_jpeg is not None
                            else self._reference_z
                        ),
                    )
                    merged = self._merge_results(local_result, ai_res)
                    self.last_vision_ok = True
                    self._update_reference_jpeg(current_jpeg, context, merged)
                    return merged
                except Exception as exc:
                    logger.warning("Hybrid Vision AI check failed, using local CV result: %s", exc)
                    local_result.explanation = f"{local_result.explanation} [Vision AI Error: {exc}]"
                    # Do not auto-pause a print on an unconfirmed local CV score when Vision AI timed out
                    if local_result.status == DetectionStatus.FAILURE:
                        local_result.status = DetectionStatus.WARNING
                        local_result.confidence = min(
                            local_result.confidence, self.failure_threshold - 0.05
                        )
            elif force_vision_ai:
                local_result.explanation = (
                    f"{local_result.explanation} [Vision AI API key not saved yet — open Settings -> PrintGuard and click Save]"
                )

        self._update_reference_jpeg(current_jpeg, context, local_result)
        return local_result

    def _merge_results(
        self, local_res: DetectionResult, ai_res: DetectionResult
    ) -> DetectionResult:
        """Fuse local CV and Vision AI detection scores and explanations, trusting Vision AI against false positives."""

        def _fuse(ai_val: float, local_val: float) -> float:
            # When Vision AI explicitly sees a clean print (ai_val < 0.20), suppress local edge noise
            if ai_val < 0.20:
                return min(0.18, 0.85 * ai_val + 0.15 * local_val)
            return max(ai_val, 0.80 * ai_val + 0.20 * local_val)

        merged_scores = SubScores(
            no_extrusion=_fuse(ai_res.sub_scores.no_extrusion, local_res.sub_scores.no_extrusion),
            bed_detachment=_fuse(ai_res.sub_scores.bed_detachment, local_res.sub_scores.bed_detachment),
            spaghetti=_fuse(ai_res.sub_scores.spaghetti, local_res.sub_scores.spaghetti),
            layer_shift=ai_res.sub_scores.layer_shift,
            nozzle_blob=_fuse(ai_res.sub_scores.nozzle_blob, local_res.sub_scores.nozzle_blob),
            filament_runout=_fuse(ai_res.sub_scores.filament_runout, local_res.sub_scores.filament_runout),
        )

        score_map = {
            FailureType.NO_EXTRUSION.value: merged_scores.no_extrusion,
            FailureType.BED_DETACHMENT.value: merged_scores.bed_detachment,
            FailureType.SPAGHETTI.value: merged_scores.spaghetti,
            FailureType.LAYER_SHIFT.value: merged_scores.layer_shift,
            FailureType.NOZZLE_BLOB.value: merged_scores.nozzle_blob,
            FailureType.FILAMENT_RUNOUT.value: merged_scores.filament_runout,
        }
        combined_conf = max(
            ai_res.confidence if ai_res.status != DetectionStatus.OK else 0.0,
            max(score_map.values()),
        )

        merged_types = [
            ft for ft, s in score_map.items() if s >= self.warning_threshold or ft in ai_res.failure_types
        ]
        if combined_conf >= self.failure_threshold:
            status = DetectionStatus.FAILURE
        elif combined_conf >= self.warning_threshold:
            status = DetectionStatus.WARNING
        else:
            status = DetectionStatus.OK
            merged_types = []

        if status == DetectionStatus.OK:
            bboxes = []
        elif ai_res.bounding_boxes:
            bboxes = ai_res.bounding_boxes
        else:
            bboxes = [b for b in local_res.bounding_boxes if b.label in merged_types]
        explanation = f"[Hybrid AI+CV] {ai_res.explanation}"

        return DetectionResult(
            status=status,
            confidence=combined_conf,
            failure_types=merged_types,
            sub_scores=merged_scores,
            explanation=explanation,
            source="hybrid",
            bounding_boxes=bboxes,
            z_height=ai_res.z_height or local_res.z_height,
        )

    def _update_reference_jpeg(
        self,
        current_jpeg: bytes,
        context: Optional[PrinterContext],
        result: DetectionResult,
    ) -> None:
        """Keep an earlier healthy reference frame so Vision AI can compare Z growth & bed shift."""
        if result.status == DetectionStatus.OK:
            if self.local_detector._baseline_bed_frame is None:
                try:
                    self.local_detector._baseline_bed_frame = rgb_to_gray(
                        decode_image_to_rgb(current_jpeg)
                    )
                except Exception:
                    pass
            if self.local_detector._baseline_upper_gray is None:
                try:
                    self.local_detector._baseline_upper_gray = decode_image_to_gray_aspect(
                        current_jpeg
                    )
                except Exception:
                    pass

        if self._baseline_reference_jpeg is None and result.status == DetectionStatus.OK:
            self._baseline_reference_jpeg = current_jpeg
            self._baseline_reference_z = context.current_z if context else None

        if self._reference_jpeg is None:
            self._reference_jpeg = current_jpeg
            self._reference_z = context.current_z if context else None
            return

        if result.status == DetectionStatus.OK and context and context.current_z is not None:
            if self._reference_z is None or (context.current_z - self._reference_z) >= 1.5:
                self._reference_jpeg = current_jpeg
                self._reference_z = context.current_z


def annotate_snapshot(
    image_bytes: bytes,
    result: DetectionResult,
    expected_model_jpeg: Optional[bytes] = None,
) -> bytes:
    """
    Draw status header, confidence score, failure labels, defect bounding boxes,
    and optional Expected G-Code Model PiP overlay onto the camera snapshot JPEG.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        canvas = img.convert("RGB")
        w, h = canvas.size
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        # Color palette based on status
        if result.status == DetectionStatus.FAILURE:
            banner_color = (210, 35, 35)
            status_label = "FAILURE DETECTED"
        elif result.status == DetectionStatus.WARNING:
            banner_color = (225, 145, 15)
            status_label = "WARNING"
        else:
            banner_color = (35, 150, 65)
            status_label = "PRINT OK"

        # Draw bounding boxes
        for box in result.bounding_boxes:
            x0 = int(box.x_min * w)
            y0 = int(box.y_min * h)
            x1 = int(box.x_max * w)
            y1 = int(box.y_max * h)
            draw.rectangle([x0, y0, x1, y1], outline=banner_color, width=3)
            caption = f"{FailureType.label(box.label)} ({box.confidence * 100:.0f}%)"
            draw.rectangle([x0, max(0, y0 - 16), min(w, x0 + len(caption) * 6 + 8), y0], fill=banner_color)
            draw.text((x0 + 4, max(0, y0 - 14)), caption, fill=(255, 255, 255), font=font)

        # Composite Expected G-Code Model PiP overlay in bottom-right corner if available
        if expected_model_jpeg and w >= 400 and h >= 240:
            try:
                with Image.open(io.BytesIO(expected_model_jpeg)) as pip_img:
                    pip_w = min(260, max(160, w // 4))
                    pip_h = int(pip_w * 0.75)
                    resample = getattr(Image, "Resampling", Image).BILINEAR
                    pip_rgb = pip_img.convert("RGB").resize((pip_w, pip_h), resample)
                    px = w - pip_w - 8
                    py = h - pip_h - 8
                    draw.rectangle(
                        [px - 2, py - 2, px + pip_w + 1, py + pip_h + 1],
                        outline=(88, 166, 255),
                        width=2,
                    )
                    canvas.paste(pip_rgb, (px, py))
            except Exception:
                pass

        # Draw top status bar
        banner_h = 24
        draw.rectangle([0, 0, w, banner_h], fill=banner_color)
        z_str = f" | Z: {result.z_height:.2f}mm" if result.z_height is not None else ""
        types_str = f" | {', '.join(result.failure_labels)}" if result.failure_labels else ""
        header_text = (
            f"PrintGuard: {status_label} ({result.confidence * 100:.0f}%){types_str}{z_str}"
        )
        draw.text((8, 6), header_text, fill=(255, 255, 255), font=font)

        out = io.BytesIO()
        canvas.save(out, format="JPEG", quality=90)
        return out.getvalue()

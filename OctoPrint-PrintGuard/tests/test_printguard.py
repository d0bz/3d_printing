# coding=utf-8
from __future__ import annotations

import io
import json
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageDraw
import pytest

from octoprint_printguard import PrintGuardPlugin
from octoprint_printguard.detector import (
    HybridDetector,
    LocalCVDetector,
    annotate_snapshot,
)
from octoprint_printguard.gcode_model import GCodeModelAnalyzer
from octoprint_printguard.models import (
    DetectionResult,
    DetectionStatus,
    FailureType,
    PrinterContext,
    SubScores,
)
from octoprint_printguard.notifier import NotificationManager
from octoprint_printguard.vision_providers import VisionAIClient, parse_vision_json


def _make_clean_print_jpeg(
    top_y: int = 130,
    base_x0: int = 100,
    base_x1: int = 220,
    base_y1: int = 205,
) -> bytes:
    """Create a synthetic image of a clean 3D printed block with horizontal layer lines."""
    img = Image.new("RGB", (320, 240), color=(25, 28, 32))
    draw = ImageDraw.Draw(img)
    # Draw build plate line
    draw.line([(30, 206), (290, 206)], fill=(80, 85, 95), width=2)
    # Draw clean object with horizontal layer lines
    draw.rectangle([base_x0, top_y, base_x1, base_y1], fill=(180, 185, 195))
    for y in range(top_y + 3, base_y1, 4):
        draw.line([(base_x0, y), (base_x1, y)], fill=(150, 155, 165), width=1)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_spaghetti_jpeg() -> bytes:
    """Create a synthetic image with dense chaotic multi-directional spaghetti strands."""
    rng = np.random.default_rng(42)
    img = Image.new("RGB", (320, 240), color=(25, 28, 32))
    draw = ImageDraw.Draw(img)
    for _ in range(180):
        x0 = int(rng.integers(60, 260))
        y0 = int(rng.integers(55, 195))
        angle = float(rng.uniform(0, 2 * np.pi))
        length = float(rng.uniform(18, 55))
        x1 = int(np.clip(x0 + length * np.cos(angle), 50, 270))
        y1 = int(np.clip(y0 + length * np.sin(angle), 45, 205))
        draw.line([(x0, y0), (x1, y1)], fill=(235, 200, 90), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_local_cv_clean_print_ok():
    detector = LocalCVDetector()
    frame1 = _make_clean_print_jpeg(top_y=150)
    res1 = detector.analyze(frame1, PrinterContext(is_printing=True, current_z=2.0))
    assert res1.status == DetectionStatus.OK
    assert res1.failure_types == []


def test_local_cv_detects_spaghetti():
    detector = LocalCVDetector(warning_threshold=0.40, failure_threshold=0.65)
    spag_frame = _make_spaghetti_jpeg()
    res = detector.analyze(spag_frame, PrinterContext(is_printing=True, current_z=8.5))
    assert res.sub_scores.spaghetti >= 0.45
    assert FailureType.SPAGHETTI.value in res.failure_types
    assert len(res.bounding_boxes) >= 1


def test_local_cv_detects_bed_detachment():
    detector = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    # Frame 1: normal print anchored at x=[100..220]
    frame1 = _make_clean_print_jpeg(top_y=140, base_x0=100, base_x1=220, base_y1=205)
    res1 = detector.analyze(frame1, PrinterContext(is_printing=True, current_z=3.0))
    assert res1.status == DetectionStatus.OK

    # Frame 2: print knocked loose / detached from bed footprint
    img_empty_bed = Image.new("RGB", (320, 240), color=(25, 28, 32))
    buf = io.BytesIO()
    img_empty_bed.save(buf, format="JPEG")
    res2 = detector.analyze(buf.getvalue(), PrinterContext(is_printing=True, current_z=3.4))

    assert res2.sub_scores.bed_detachment >= 0.70
    assert FailureType.BED_DETACHMENT.value in res2.failure_types
    assert res2.status == DetectionStatus.FAILURE


def test_local_cv_detects_no_extrusion_air_printing():
    detector = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    # Frame 1 at Z = 4.0mm, part top at y=150
    frame_z4 = _make_clean_print_jpeg(top_y=150)
    res1 = detector.analyze(frame_z4, PrinterContext(is_printing=True, current_z=4.0))
    assert res1.status == DetectionStatus.OK

    # Frame 2 at Z = 5.2mm, but part top is still stuck at y=150 (no filament extruding!)
    res2 = detector.analyze(frame_z4, PrinterContext(is_printing=True, current_z=5.2))
    assert res2.sub_scores.no_extrusion >= 0.55
    assert FailureType.NO_EXTRUSION.value in res2.failure_types

    # Frame 3 at Z = 6.5mm, still no growth -> high confidence failure
    res3 = detector.analyze(frame_z4, PrinterContext(is_printing=True, current_z=6.5))
    assert res3.sub_scores.no_extrusion >= 0.70
    assert res3.status == DetectionStatus.FAILURE


def test_parse_vision_json_with_fences():
    raw = """```json
    {
      "status": "failure",
      "confidence": 0.91,
      "failure_types": ["no_extrusion", "bed_detachment"],
      "sub_scores": {
        "no_extrusion": 0.91,
        "bed_detachment": 0.74,
        "spaghetti": 0.05,
        "layer_shift": 0.0,
        "nozzle_blob": 0.0
      },
      "explanation": "Nozzle is printing in mid-air 4mm above the model and right corner warped.",
      "bounding_boxes": [
        {"x_min": 0.2, "y_min": 0.3, "x_max": 0.8, "y_max": 0.7, "label": "no_extrusion", "confidence": 0.91}
      ]
    }
    ```"""
    res = parse_vision_json(raw)
    assert res.status == DetectionStatus.FAILURE
    assert res.confidence == pytest.approx(0.91)
    assert FailureType.NO_EXTRUSION.value in res.failure_types
    assert FailureType.BED_DETACHMENT.value in res.failure_types
    assert len(res.bounding_boxes) == 1


@patch("octoprint_printguard.vision_providers.requests.post")
def test_hybrid_detector_escalation_to_gemini(mock_post):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "failure",
                                    "confidence": 0.88,
                                    "failure_types": ["spaghetti"],
                                    "sub_scores": {"spaghetti": 0.88},
                                    "explanation": "Severe spaghetti tangles confirmed by Gemini.",
                                    "bounding_boxes": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post.return_value = mock_resp

    vision_client = VisionAIClient(
        provider="gemini", api_key="test-key", model="gemini-2.5-flash"
    )
    hybrid = HybridDetector(
        mode="hybrid",
        vision_client=vision_client,
        escalation_threshold=0.35,
    )

    spag_jpeg = _make_spaghetti_jpeg()
    res = hybrid.analyze(spag_jpeg, PrinterContext(is_printing=True, current_z=10.2))
    assert res.status == DetectionStatus.FAILURE
    assert res.source == "hybrid"
    assert "spaghetti" in res.failure_types
    assert mock_post.called


@patch("octoprint_printguard.notifier.requests.post")
def test_notification_manager_channels(mock_post):
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_post.return_value = mock_resp

    settings = {
        "discord_enabled": True,
        "discord_webhook_url": "https://discord.example/webhook",
        "telegram_enabled": True,
        "telegram_bot_token": "123:ABC",
        "telegram_chat_id": "999",
        "webhook_enabled": True,
        "webhook_url": "https://ha.example/api/webhook/printguard",
        "webhook_secret": "sec123",
    }
    notifier = NotificationManager(settings_getter=settings)
    res = DetectionResult(
        status=DetectionStatus.FAILURE,
        confidence=0.95,
        failure_types=[FailureType.BED_DETACHMENT.value],
        explanation="Part detached from bed.",
        action_taken="Print Paused",
    )
    snap = annotate_snapshot(_make_clean_print_jpeg(), res)
    outcomes = notifier.notify(
        result=res,
        snapshot_jpeg=snap,
        context=PrinterContext(is_printing=True, current_z=5.5, filename="benchy.gcode"),
    )
    assert outcomes == {"discord": True, "telegram": True, "webhook": True}
    assert mock_post.call_count == 3


def test_plugin_auto_pause_after_consecutive_failures():
    plugin = PrintGuardPlugin()
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    plugin._printer.get_current_data.return_value = {
        "progress": {"completion": 42.0},
        "job": {"file": {"name": "gear.gcode"}},
    }
    plugin._printer.get_current_temperatures.return_value = {
        "tool0": {"actual": 210.0, "target": 210.0},
        "bed": {"actual": 60.0, "target": 60.0},
    }

    # Start print and set start time past initial grace period
    plugin.on_event("PrintStarted", {})
    plugin.stop_monitoring()  # Control checks manually in test
    plugin._print_start_time = 100.0  # Well in the past so grace period has elapsed
    plugin.on_event("ZChange", {"old": 0.2, "new": 4.0})

    spag_jpeg = _make_spaghetti_jpeg()

    # Check 1: 1st failure (threshold is 2 -> should NOT pause yet)
    res1 = plugin.run_single_check(snapshot_bytes=spag_jpeg)
    assert res1.is_failure
    assert res1.consecutive_failures == 1
    assert not plugin._printer.pause_print.called

    # Check 2: 2nd consecutive failure (reaches threshold=2 -> auto-pauses print!)
    res2 = plugin.run_single_check(snapshot_bytes=spag_jpeg)
    assert res2.is_failure
    assert res2.consecutive_failures == 2
    assert plugin._printer.pause_print.called
    assert res2.action_taken == "Print Paused"


def test_dual_camera_stitching_and_selection():
    plugin = PrintGuardPlugin()
    frame1 = _make_clean_print_jpeg(top_y=140)
    frame2 = _make_clean_print_jpeg(top_y=130)
    stitched = plugin._stitch_snapshots(frame1, frame2)
    with Image.open(io.BytesIO(stitched)) as img:
        assert img.size == (1280, 480)
    assert plugin._resolve_snapshot_url("camera1") == "http://127.0.0.1:8080/?action=snapshot"
    assert plugin._resolve_snapshot_url("camera2") == "http://127.0.0.1:8081/?action=snapshot"


def test_gcode_model_analyzer_parses_and_renders_expected_model_at_z(tmp_path):
    gcode_content = """
;Generated with Cura_SteamEngine 4.9.1
;Layer height: 0.2
M82
G1 X10.1 Y20.0 Z0.28 F5000.0
G1 X10.1 Y200.0 Z0.28 F1500.0 E15 ; prime line (must be ignored)
G92 E0
;LAYER_COUNT:3
;LAYER:0
@Object calibration_cube.stl
G0 X90.0 Y90.0 Z0.2
;TYPE:WALL-OUTER
G1 X130.0 Y90.0 E1.2
G1 X130.0 Y130.0 E2.4
G1 X90.0 Y130.0 E3.6
G1 X90.0 Y90.0 E4.8
;LAYER:1
G0 X90.0 Y90.0 Z0.4
;TYPE:WALL-OUTER
G1 X130.0 Y90.0 E6.0
G1 X130.0 Y130.0 E7.2
G1 X90.0 Y130.0 E8.4
G1 X90.0 Y90.0 E9.6
;LAYER:2
G0 X95.0 Y95.0 Z0.6
;TYPE:WALL-OUTER
G1 X125.0 Y95.0 E10.5
G1 X125.0 Y125.0 E11.4
G1 X95.0 Y125.0 E12.3
G1 X95.0 Y95.0 E13.2
"""
    gcode_file = tmp_path / "cube.gcode"
    gcode_file.write_text(gcode_content.strip(), encoding="utf-8")

    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    state = analyzer.get_expected_state("cube.gcode", current_z=0.4)
    assert state is not None
    assert state.object_name == "calibration_cube.stl"
    assert state.total_layers == 3
    assert state.completed_layers == 2
    assert state.width_mm == pytest.approx(40.0)
    assert state.depth_mm == pytest.approx(40.0)
    assert "40.0mm wide" in state.summary_text
    with Image.open(io.BytesIO(state.reference_jpeg)) as ref_img:
        assert ref_img.size == (640, 480)

    # Verify PiP composite on annotated snapshot
    annotated = annotate_snapshot(
        _make_clean_print_jpeg(),
        DetectionResult(status=DetectionStatus.OK, confidence=0.05, explanation="Clean print"),
        expected_model_jpeg=state.reference_jpeg,
    )
    with Image.open(io.BytesIO(annotated)) as ann_img:
        assert ann_img.size == (320, 240)


@patch("octoprint_printguard.vision_providers.requests.post")
def test_hybrid_suppresses_false_spaghetti_when_vision_ai_confirms_ok(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "ok",
                                    "confidence": 0.04,
                                    "failure_types": [],
                                    "sub_scores": {
                                        "no_extrusion": 0.0,
                                        "bed_detachment": 0.0,
                                        "spaghetti": 0.04,
                                        "layer_shift": 0.0,
                                        "nozzle_blob": 0.0,
                                    },
                                    "explanation": "Print on bed matches expected G-code model at current Z; background cables ignored.",
                                    "bounding_boxes": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post.return_value = mock_resp

    vision_client = VisionAIClient(
        provider="gemini", api_key="test-key", model="gemini-2.5-flash"
    )
    hybrid = HybridDetector(
        mode="hybrid",
        vision_client=vision_client,
        escalation_threshold=0.35,
    )

    # Feed a noisy frame that triggers local CV spaghetti heuristics, but Gemini confirms OK
    spag_jpeg = _make_spaghetti_jpeg()
    res = hybrid.analyze(spag_jpeg, PrinterContext(is_printing=True, current_z=4.2))
    assert res.status == DetectionStatus.OK
    assert res.sub_scores.spaghetti <= 0.18
    assert res.failure_types == []
    assert res.bounding_boxes == []


def test_fast_failure_recheck_and_zchange_live_model_refresh(tmp_path):
    gcode_content = """
;LAYER_COUNT:3
;LAYER:0
@Object test_part.stl
G0 X80.0 Y80.0 Z0.2
;TYPE:WALL-OUTER
G1 X120.0 Y80.0 E1.0
G1 X120.0 Y120.0 E2.0
;LAYER:1
G0 X80.0 Y80.0 Z1.0
;TYPE:WALL-OUTER
G1 X120.0 Y80.0 E3.0
G1 X120.0 Y120.0 E4.0
;LAYER:2
G0 X80.0 Y80.0 Z2.0
;TYPE:WALL-OUTER
G1 X120.0 Y80.0 E5.0
G1 X120.0 Y120.0 E6.0
"""
    (tmp_path / "part.gcode").write_text(gcode_content.strip(), encoding="utf-8")

    plugin = PrintGuardPlugin()
    plugin._gcode_analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    plugin._printer.get_current_data.return_value = {
        "progress": {"completion": 10.0},
        "job": {"file": {"name": "part.gcode", "path": "part.gcode"}},
    }
    plugin._printer.get_current_temperatures.return_value = {}

    plugin.on_event("PrintStarted", {})
    plugin.stop_monitoring()
    plugin._print_start_time = 100.0

    # Verify ZChange re-renders expected_model_summary in the background without waiting for a camera check
    plugin.on_event("ZChange", {"old": 0.2, "new": 1.0})
    import time as _time

    for _ in range(50):
        if plugin._latest_expected_model_summary and "Layer 2/3" in plugin._latest_expected_model_summary:
            break
        _time.sleep(0.1)
    assert plugin._latest_expected_model_summary is not None
    assert "Layer 2/3" in plugin._latest_expected_model_summary

    # Verify 1st failure sets "Re-checking in 30s (1/2)" and 2nd failure pauses print
    spag_jpeg = _make_spaghetti_jpeg()
    res1 = plugin.run_single_check(snapshot_bytes=spag_jpeg)
    assert res1.is_failure
    assert res1.action_taken == "Re-checking in 30s (1/2)"
    assert not plugin._printer.pause_print.called

    res2 = plugin.run_single_check(snapshot_bytes=spag_jpeg)
    assert res2.is_failure
    assert res2.action_taken == "Print Paused"
    assert plugin._printer.pause_print.called





def test_gcode_model_analyzer_tracks_multiple_objects_on_plate(tmp_path):
    """Every @Object on the plate must be tracked, even if the first object has thousands of moves."""
    lines = [";Generated with Cura_SteamEngine 4.9.1", ";LAYER_COUNT:3"]
    e = 0.0

    def square(x0, y0, size, steps=400):
        nonlocal e
        out = [f"G0 X{x0:.2f} Y{y0:.2f}", ";TYPE:WALL-OUTER"]
        # Many tiny moves along the perimeter (like arcs) so a naive first-N cap would be exhausted
        pts = []
        for i in range(steps):
            pts.append((x0 + size * i / steps, y0))
        for i in range(steps):
            pts.append((x0 + size, y0 + size * i / steps))
        for i in range(steps):
            pts.append((x0 + size - size * i / steps, y0 + size))
        for i in range(steps):
            pts.append((x0, y0 + size - size * i / steps))
        pts.append((x0, y0))
        for x, y in pts:
            e += 0.01
            out.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.3f}")
        return out

    for layer, z in enumerate((0.2, 0.4, 0.6)):
        lines.append(f";LAYER:{layer}")
        lines.append(f"G0 Z{z}")
        lines.append("@Object Big_Part.stl")
        lines += square(30.0, 30.0, 60.0)
        if layer < 2:  # second object is shorter
            lines.append("@Object Small_Part.stl")
            lines += square(150.0, 150.0, 20.0)
    (tmp_path / "plate.gcode").write_text("\n".join(lines), encoding="utf-8")

    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    state = analyzer.get_expected_state("plate.gcode", current_z=0.4, is_printing=True)
    assert state is not None
    names = [o["name"] for o in state.objects_status]
    assert names == ["Big_Part.stl", "Small_Part.stl"]
    by_name = {o["name"]: o for o in state.objects_status}
    assert by_name["Small_Part.stl"]["status"] == "complete"
    assert by_name["Big_Part.stl"]["status"] == "printing"
    assert "2 separate objects" in state.summary_text
    # Footprint covers BOTH objects (X 30..170), not just the first
    assert state.footprint_x_max == pytest.approx(170.0, abs=0.5)

    model = analyzer._cached_model
    top = model.layers[-1]
    first = model.layers[0]
    # Second object keeps its own outline segments even though the first object had 1600 moves
    assert len(first.obj_segments["Small_Part.stl"]) >= 20
    assert len(first.obj_segments["Big_Part.stl"]) >= 20
    assert "Small_Part.stl" not in top.obj_segments

    with Image.open(io.BytesIO(state.reference_jpeg)) as ref_img:
        assert ref_img.size == (640, 480)


# ---------------------------------------------------------------------------
# Smart capture, fast Local CV ticks, false-alarm pause, Local CV switch
# ---------------------------------------------------------------------------
from octoprint_printguard.smart_capture import (  # noqa: E402
    NozzleTracker,
    capture_window,
    hidden_fraction,
)


class _FakeSettings:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, path):
        return self.values.get(path[0])

    def set(self, path, value):
        self.values[path[0]] = value

    def save(self):
        pass

    def global_get(self, path):
        return None


def test_nozzle_tracker_parses_absolute_relative_and_homing():
    t = NozzleTracker()
    assert t.position() is None
    t.on_sent("G28")
    assert t.position() == (0.0, 0.0)
    t.on_sent("N12 G1 X120.5 Y80.25 E1.2 F1800*45")
    assert t.position() == (120.5, 80.25)
    t.on_sent("G1 Z0.4")  # no X/Y: unchanged
    assert t.position() == (120.5, 80.25)
    t.on_sent("G91")
    t.on_sent("G1 X-10 Y5")
    assert t.position() == (110.5, 85.25)
    t.on_sent("G90")
    t.on_sent("G92 X0 Y0")
    assert t.position() == (0.0, 0.0)
    t.on_sent("M104 S200")  # ignored
    assert t.position() == (0.0, 0.0)


def test_hidden_fraction_camera_at_low_corner():
    camera = (50.0, 0.0)
    # Layer outline: a ring of points around (150, 150), radius 20mm
    import math as _m

    pts = [(150 + 20 * _m.cos(a / 10.0), 150 + 20 * _m.sin(a / 10.0)) for a in range(63)]
    # Nozzle far behind the part (farther from the camera than every point): nothing hidden
    assert hidden_fraction(camera, (260.0, 260.0), pts, 60.0) == pytest.approx(0.0)
    # Nozzle right in front of the part on the line camera -> part: hides a large share
    front = hidden_fraction(camera, (110.0, 110.0), pts, 60.0)
    assert front > 0.5
    # Nozzle far off to the side of the line of sight: nothing hidden
    assert hidden_fraction(camera, (280.0, 40.0), pts, 60.0) == pytest.approx(0.0)
    # Gate: open when little is hidden, closed when the toolhead shadows the layer
    assert capture_window(camera, (260.0, 260.0), pts, 60.0, 0.10)["open"] is True
    assert capture_window(camera, (110.0, 110.0), pts, 60.0, 0.10)["open"] is False
    # Unknown position never blocks capture
    assert capture_window(camera, None, pts, 60.0, 0.10)["open"] is True


def test_local_cv_stagnation_counts_per_z_progress_not_per_call():
    detector = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    frame = _make_clean_print_jpeg(top_y=150)
    detector.analyze(frame, PrinterContext(is_printing=True, current_z=4.0))
    for _ in range(6):  # six fast ticks at the same Z height must count as ONE stagnant step
        detector.analyze(frame, PrinterContext(is_printing=True, current_z=5.2))
    assert detector._stagnant_z_steps == 1


def test_local_cv_off_switches_detector_to_vision_only():
    plugin = PrintGuardPlugin()
    plugin._settings = _FakeSettings({"local_cv_enabled": False, "detection_mode": "hybrid"})
    plugin._rebuild_components()
    assert plugin._detector.mode == "vision_ai_only"
    plugin._settings.set(["local_cv_enabled"], True)
    plugin._rebuild_components()
    assert plugin._detector.mode == "hybrid"
    # Fast ticks only run while Local CV is on
    plugin._settings.set(["local_cv_enabled"], False)
    assert plugin._local_cv_active() is False


def _make_plugin_with_fake_detector(local_conf: float):
    plugin = PrintGuardPlugin()
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    plugin._printer.get_current_data.return_value = {
        "progress": {"completion": 30.0},
        "job": {"file": {"name": "x.gcode"}},
    }
    plugin._printer.get_current_temperatures.return_value = {}
    plugin._rebuild_components()
    plugin._print_start_time = 100.0  # grace period long over
    det = MagicMock()
    det.mode = "hybrid"
    det.last_local_result = DetectionResult(
        status=DetectionStatus.WARNING,
        confidence=local_conf,
        sub_scores=SubScores(spaghetti=local_conf),
    )
    det.last_vision_ok = True
    det.analyze.return_value = DetectionResult(
        status=DetectionStatus.OK, confidence=0.05, explanation="Vision AI: all good", source="hybrid"
    )
    plugin._detector = det
    return plugin


def test_five_dismissed_local_cv_alarms_pause_print_and_alert():
    plugin = _make_plugin_with_fake_detector(local_conf=0.62)
    plugin._notifier = MagicMock()
    frame = _make_clean_print_jpeg()
    for i in range(4):
        res = plugin.run_single_check(snapshot_bytes=frame)
        assert res.status == DetectionStatus.OK
        assert plugin._false_alarm_count == i + 1
        assert not plugin._printer.pause_print.called
    plugin.run_single_check(snapshot_bytes=frame)  # 5th dismissed alarm
    assert plugin._printer.pause_print.called
    assert plugin._notifier.notify.called
    alert = plugin._notifier.notify.call_args.kwargs["result"]
    assert alert.source == "cv_disagreement"
    assert "5 times" in alert.explanation
    assert "Local CV: OFF" in alert.explanation
    assert plugin._false_alarm_count == 0  # reset after the alert
    assert plugin._history[0]["source"] == "cv_disagreement"


def test_confirmed_failure_resets_false_alarm_counter_and_low_scores_do_not_count():
    plugin = _make_plugin_with_fake_detector(local_conf=0.62)
    frame = _make_clean_print_jpeg()
    plugin.run_single_check(snapshot_bytes=frame)
    plugin.run_single_check(snapshot_bytes=frame)
    assert plugin._false_alarm_count == 2
    # Vision AI now confirms a real problem: counter resets (normal failure path takes over)
    plugin._detector.analyze.return_value = DetectionResult(
        status=DetectionStatus.WARNING, confidence=0.55, explanation="Vision AI: something off", source="hybrid"
    )
    plugin.run_single_check(snapshot_bytes=frame)
    assert plugin._false_alarm_count == 0
    # A quiet Local CV score (below the escalation threshold) is not a false alarm
    plugin._detector.last_local_result.confidence = 0.10
    plugin._detector.analyze.return_value = DetectionResult(
        status=DetectionStatus.OK, confidence=0.02, explanation="ok", source="hybrid"
    )
    plugin.run_single_check(snapshot_bytes=frame)
    assert plugin._false_alarm_count == 0
    # Vision AI unreachable (no answer): never counted
    plugin._detector.last_local_result.confidence = 0.80
    plugin._detector.last_vision_ok = False
    plugin.run_single_check(snapshot_bytes=frame)
    assert plugin._false_alarm_count == 0


def test_fast_local_tick_escalates_after_consecutive_anomalies_with_backoff():
    plugin = _make_plugin_with_fake_detector(local_conf=0.62)
    plugin.fetch_snapshot = lambda cheap=False: _make_clean_print_jpeg()  # type: ignore[assignment]
    plugin._detector.local_detector.analyze.return_value = DetectionResult(
        status=DetectionStatus.WARNING, confidence=0.60
    )
    assert plugin._run_local_tick() is False  # 1st anomalous tick
    assert plugin._run_local_tick() is True  # 2nd consecutive -> escalate
    assert len(plugin._cv_ticks) == 2
    # After a dismissed alarm the back-off blocks immediate re-escalation
    plugin._escalation_block_until = __import__("time").time() + 60
    assert plugin._run_local_tick() is False
    assert plugin._run_local_tick() is False
    # Clean ticks reset the streak and, after enough of them, the false-alarm counter
    plugin._false_alarm_count = 3
    plugin._detector.local_detector.analyze.return_value = DetectionResult(
        status=DetectionStatus.OK, confidence=0.05
    )
    for _ in range(10):
        plugin._run_local_tick()
    assert plugin._false_alarm_count == 0


def test_smart_gate_waits_for_clear_view_and_bypasses_when_unknown():
    plugin = PrintGuardPlugin()
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    import math as _m

    plugin._gate_layer_points = [
        (150 + 20 * _m.cos(a / 10.0), 150 + 20 * _m.sin(a / 10.0)) for a in range(63)
    ]
    # No nozzle position yet: capture immediately
    assert plugin._smart_gate()["open"] is True
    # Bed slides in Y, camera 400mm in front of the nozzle row. Nozzle in front of the part (lower Y,
    # same X): the part is behind the toolhead, so it is hidden
    plugin.on_gcode_sent(None, None, "G1 X150 Y110 E1", None, "G1")
    gate = plugin._smart_gate()
    assert gate["open"] is False and gate["hidden"] > 0.3
    # Nozzle behind the part (higher Y): everything printed is in front of it -> clear
    plugin.on_gcode_sent(None, None, "G1 X150 Y260 E2", None, "G1")
    assert plugin._smart_gate()["open"] is True
    # Nozzle off to the side in X, level with the part: clear
    plugin.on_gcode_sent(None, None, "G1 X280 Y150 E3", None, "G1")
    assert plugin._smart_gate()["open"] is True
    # Not printing: never gate
    plugin._printer.is_printing.return_value = False
    plugin.on_gcode_sent(None, None, "G1 X150 Y110", None, "G1")
    assert plugin._smart_gate()["open"] is True


def test_local_tick_is_recorded_in_log_and_updates_live_image():
    plugin = _make_plugin_with_fake_detector(local_conf=0.10)
    big = Image.new("RGB", (1280, 720), (60, 70, 80))
    buf = io.BytesIO()
    big.save(buf, format="JPEG")
    frame = buf.getvalue()
    plugin.fetch_snapshot = lambda cheap=False: frame  # type: ignore[assignment]
    plugin._detector.local_detector.analyze.return_value = DetectionResult(
        status=DetectionStatus.OK, confidence=0.10, explanation="Local CV check passed."
    )
    plugin._gate_state = {"open": True, "hidden": 0.08, "reason": "ok"}
    plugin._run_local_tick()
    entry = plugin._history[0]
    assert entry["kind"] == "tick"
    assert "Local CV tick" in entry["explanation"]
    assert "8%" in entry["explanation"]
    # Live image refreshed with the tick frame; the log thumbnail is downscaled
    assert plugin._latest_annotated_jpeg is not None
    with Image.open(io.BytesIO(plugin._history_snapshots[entry["snap_id"]])) as thumb:
        assert thumb.width <= 480
    with Image.open(io.BytesIO(plugin._latest_annotated_jpeg)) as live:
        assert live.width == 1280


def test_local_tick_cadence_is_fixed_start_to_start():
    nxt = PrintGuardPlugin._next_local_time
    # On time capture taking 4s: next is exactly one interval after the scheduled start (not after the end)
    assert nxt(1000.0, 1004.0, 30.0) == pytest.approx(1030.0)
    # Capture delayed 25s by the smart-capture wait: next is not squeezed against it (half interval minimum)
    assert nxt(1000.0, 1025.0, 30.0) == pytest.approx(1040.0)


def test_gate_payload_reports_countdowns():
    import time as _time

    plugin = PrintGuardPlugin()
    now = _time.time()
    plugin._schedule = {"local_due": now + 12.0, "hybrid_due": now + 600.0}
    payload = plugin._gate_payload()
    assert 10.0 <= payload["next_local_in"] <= 12.0
    assert 590.0 <= payload["next_hybrid_in"] <= 600.0


def test_no_checks_during_print_start_delay():
    import time as _time

    nxt = PrintGuardPlugin._initial_schedule
    now = 1000.0
    # Print just started with a 300s delay: first Hybrid at +300s, first Local CV one interval later
    assert nxt(now, now + 300.0, 30.0) == (1300.0, 1330.0)
    # Resume / manual start (delay already over): check immediately
    assert nxt(now, now - 50.0, 30.0) == (1000.0, 1030.0)

    plugin = PrintGuardPlugin()
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    plugin._printer.get_current_data.return_value = {"progress": {"completion": 0.0}, "job": {"file": {}}}
    plugin._printer.get_current_temperatures.return_value = {}
    plugin._settings = _FakeSettings({"start_delay_seconds": 300, "enabled": False})
    before = _time.time()
    plugin.on_event("PrintStarted", {})
    plugin.stop_monitoring()
    assert plugin._start_delay_until >= before + 299.0
    plugin._settings.set(["start_delay_seconds"], 0)
    plugin.on_event("PrintStarted", {})
    plugin.stop_monitoring()
    assert plugin._start_delay_until <= _time.time() + 0.5


# ---------------------------------------------------------------------------
# No-pause aimed capture (look-ahead, 2 shots, tolerance ladder)
# ---------------------------------------------------------------------------
import math as _math  # noqa: E402
import time as _time_mod  # noqa: E402

from octoprint_printguard.smart_capture import (  # noqa: E402
    choose_best_shot,
    find_windows,
    hidden_fraction_moving_bed,
    lookahead_moves,
    shadow_polygon,
    tolerance_for,
)

_RING = [(150 + 20 * _math.cos(a / 10.0), 150 + 20 * _math.sin(a / 10.0)) for a in range(63)]


def test_moving_bed_geometry_hidden_strip_behind_the_nozzle():
    h = lambda nxy: hidden_fraction_moving_bed(nxy, _RING, 50.0, 0.0, 400.0, 60.0)  # noqa: E731
    assert h((150.0, 110.0)) > 0.4  # part is behind the nozzle in the camera's line of sight
    assert h((150.0, 260.0)) == pytest.approx(0.0)  # nozzle behind the part: nothing hidden
    assert h((280.0, 150.0)) == pytest.approx(0.0)  # nozzle far to the side
    # The shadow strip widens slowly with distance (D=400): ~+0.075mm per mm behind the nozzle
    poly = shadow_polygon((50.0, -290.0), (150.0, 110.0), 60.0, 100.0)
    near_w = _math.dist(poly[0], poly[1])
    far_w = _math.dist(poly[2], poly[3])
    assert near_w == pytest.approx(60.0, abs=0.5)
    assert far_w == pytest.approx(60.0 * (1.0 + 100.0 / _math.hypot(100.0, 400.0)), rel=0.02)


def test_nozzle_history_position_at_and_recent():
    t = NozzleTracker()
    t.on_sent("G1 X10 Y10")
    _time_mod.sleep(0.05)
    mid = _time_mod.time()
    _time_mod.sleep(0.05)
    t.on_sent("G1 X20 Y30")
    assert t.position_at(mid) == (10.0, 10.0)  # position when the earlier move was current
    assert t.position_at(_time_mod.time()) == (20.0, 30.0)
    assert len(t.recent(mid)) == 1


def test_lookahead_predicts_clear_window_from_gcode(tmp_path):
    # Nozzle sweeps along Y at X=150 from 100 to 300 mm at 100 mm/s (G1 F6000): ~2.2 s with the speed factor
    lines = [";LAYER:0", "G1 X150 Y100 F6000"]
    for y in range(100, 301, 5):
        lines.append(f"G1 X150 Y{y} F6000")
    f = tmp_path / "sweep.gcode"
    f.write_text("\n".join(lines) + "\n")
    moves = lookahead_moves(str(f), 0, (150.0, 100.0), 6000.0, horizon_s=60.0, min_step_s=0.05)
    assert moves and moves[-1][2] == pytest.approx(300.0)
    now = 1000.0
    clear = lambda xy: hidden_fraction_moving_bed(xy, _RING, 50.0, 0.0, 400.0, 60.0) <= 0.15  # noqa: E731
    timeline = [(now + 1.5 + t_rel, x, y) for t_rel, x, y in moves]
    windows = find_windows(timeline, clear, min_len=0.1)
    assert windows, "the sweep ends behind the part so there must be a clear window"
    start, end = windows[-1]
    assert end == pytest.approx(timeline[-1][0])  # still clear when the sweep ends
    # The window opens only once the nozzle is behind (beyond) the ring: Y >= about 150
    first_clear = next(y for (t_abs, x, y) in timeline if t_abs >= start)
    assert first_clear >= 150.0


def test_tolerance_ladder_and_best_shot_choice():
    ladder = [(0.0, 0.15), (30.0, 0.25), (60.0, 0.35)]
    assert tolerance_for(0.0, ladder) == 0.15
    assert tolerance_for(29.9, ladder) == 0.15
    assert tolerance_for(45.0, ladder) == 0.25
    assert tolerance_for(300.0, ladder) == 0.35
    a = {"frame": b"a", "hidden": 0.20}
    b = {"frame": b"b", "hidden": 0.04}
    c = {"frame": b"c", "hidden": 0.04}
    assert choose_best_shot([a, b])["frame"] == b"b"
    assert choose_best_shot([b, c])["frame"] == b"b"  # tie: earlier (autofocused) shot
    assert choose_best_shot([{"frame": b"x", "hidden": None}, a])["frame"] == b"a"
    assert choose_best_shot([]) is None


def _aim_plugin(nozzle_cmd, max_wait=1):
    plugin = PrintGuardPlugin()
    plugin._settings = _FakeSettings(
        {"smart_capture_max_wait_seconds": max_wait, "burst_gap_seconds": 0.05, "planner_lead_s": 0.0}
    )
    plugin._printer = MagicMock()
    plugin._printer.is_printing.return_value = True
    plugin._printer.get_current_data.return_value = {"progress": {"completion": 5.0}, "job": {"file": {}}}
    plugin._printer.get_current_temperatures.return_value = {}
    plugin._gate_layer_points = list(_RING)
    plugin._build_printer_context = lambda: PrinterContext(is_printing=True, current_z=2.0)  # type: ignore
    calls = []

    def fake_fetch(cheap=False):
        calls.append(cheap)
        return _make_clean_print_jpeg()

    plugin.fetch_snapshot = fake_fetch  # type: ignore[assignment]
    plugin.on_gcode_sent(None, None, nozzle_cmd, None, "G1")
    return plugin, calls


def test_aimed_capture_takes_two_shots_when_view_is_clear_and_does_not_pause():
    plugin, calls = _aim_plugin("G1 X150 Y260 E1")  # nozzle behind the part: clear view
    frame, meta = plugin._aim_capture()
    assert frame
    assert calls == [False, True]  # shot A: autofocus capture, shot B: plain snapshot only
    assert meta["hidden"] == pytest.approx(0.0)
    assert meta["flagged"] is False
    assert "2 shot" in meta["summary"]
    assert not plugin._printer.pause_print.called  # never pauses the print
    assert not plugin._printer.commands.called  # never sends G-code


def test_aimed_capture_falls_back_to_flagged_best_effort_when_no_window():
    plugin, calls = _aim_plugin("G1 X150 Y110 E1")  # nozzle in front of the part for the whole wait
    frame, meta = plugin._aim_capture()
    assert frame
    assert meta["flagged"] is True and meta["hidden"] > 0.3
    assert "partially hidden" in meta["summary"]
    assert "unknown" in (meta["note"] or "")
    assert not plugin._printer.pause_print.called


def test_vision_prompt_carries_the_hidden_share_note():
    from octoprint_printguard.vision_providers import build_user_prompt

    ctx = PrinterContext(is_printing=True, current_z=3.0, capture_note="the toolhead hid about 22% of the layer")
    assert "Camera Frame Note: the toolhead hid about 22% of the layer" in build_user_prompt(ctx)


def test_overlay_with_moving_bed_shadow_renders(tmp_path):
    (tmp_path / "p.gcode").write_text(
        "\n".join([";LAYER:0", "@Object a.stl", "G0 X80 Y80 Z0.2", ";TYPE:WALL-OUTER",
                   "G1 X120 Y80 E1", "G1 X120 Y120 E2", "G1 X80 Y120 E3", "G1 X80 Y80 E4"])
    )
    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    overlay = {
        "nozzle": (100.0, 90.0),
        "shadow_from": (50.0, -310.0),
        "camera": None,
        "toolhead_width": 60.0,
        "label": "toolhead hides 40% of layer - waiting",
    }
    st = analyzer.get_expected_state("p.gcode", current_z=0.2, is_printing=True, overlay=overlay)
    with Image.open(io.BytesIO(st.reference_jpeg)) as img:
        assert img.size == (640, 480)


def _make_loose_filament_loop_jpeg(with_loop: bool = True) -> bytes:
    """Create a synthetic portrait printer snapshot with an optional loose filament coil above the extruder."""
    img = Image.new("RGB", (480, 853), color=(155, 160, 165))
    draw = ImageDraw.Draw(img)
    # Print bed and clean printed part in the lower half
    draw.rectangle([40, 440, 440, 560], fill=(70, 72, 75))
    draw.rectangle([165, 420, 315, 480], fill=(35, 38, 42))
    # Extruder carriage block in the upper-right
    draw.rectangle([250, 210, 360, 290], fill=(210, 110, 60))
    if with_loop:
        # Thin dark loose filament coil looping above/left of the extruder
        draw.ellipse([135, 140, 275, 280], outline=(25, 25, 28), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_local_cv_detects_loose_filament_loop():
    detector = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    clean_frame = _make_loose_filament_loop_jpeg(with_loop=False)
    res_clean = detector.analyze(clean_frame, PrinterContext(is_printing=True, current_z=20.0))
    assert res_clean.status == DetectionStatus.OK
    assert res_clean.sub_scores.filament_runout == 0.0

    loop_frame = _make_loose_filament_loop_jpeg(with_loop=True)
    res_loop = detector.analyze(loop_frame, PrinterContext(is_printing=True, current_z=20.0))
    assert res_loop.sub_scores.filament_runout >= 0.45
    assert res_loop.sub_scores.filament_runout < detector.failure_threshold
    assert FailureType.FILAMENT_RUNOUT.value in res_loop.failure_types
    assert res_loop.status == DetectionStatus.WARNING
    assert any(b.label == FailureType.FILAMENT_RUNOUT.value for b in res_loop.bounding_boxes)


def test_local_cv_rejects_hardware_u_shape_false_positive():
    """Extruder top edge + vertical cable + right rail framing empty acrylic must not trigger filament_runout."""
    img = Image.new("RGB", (480, 853), color=(175, 178, 180))
    draw = ImageDraw.Draw(img)
    # Print bed and printed part in lower half
    draw.rectangle([40, 440, 440, 560], fill=(70, 72, 75))
    draw.rectangle([220, 430, 340, 480], fill=(230, 232, 235))
    # Dual-extruder block, vertical cable/filament, and right vertical rail forming a U-shape
    draw.rectangle([220, 235, 420, 320], fill=(215, 110, 55))
    draw.line([(265, 20), (285, 235)], fill=(245, 245, 245), width=4)
    draw.line([(255, 20), (275, 235)], fill=(40, 42, 45), width=8)
    draw.rectangle([405, 50, 425, 240], fill=(35, 35, 38))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)

    detector = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    res = detector.analyze(buf.getvalue(), PrinterContext(is_printing=True, current_z=5.2))
    assert res.sub_scores.filament_runout == 0.0
    assert FailureType.FILAMENT_RUNOUT.value not in res.failure_types
    assert res.status == DetectionStatus.OK


def test_local_cv_detects_bright_and_partially_occluded_filament_loops():
    # Bright white filament coil on dark background (top-hat polarity)
    img_dark = Image.new("RGB", (480, 853), color=(45, 48, 52))
    draw_dark = ImageDraw.Draw(img_dark)
    draw_dark.ellipse([150, 130, 290, 270], outline=(235, 235, 240), width=3)
    buf_dark = io.BytesIO()
    img_dark.save(buf_dark, format="JPEG", quality=90)

    det1 = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    res_white = det1.analyze(buf_dark.getvalue(), PrinterContext(is_printing=True, current_z=15.0))
    assert res_white.sub_scores.filament_runout >= 0.45
    assert FailureType.FILAMENT_RUNOUT.value in res_white.failure_types

    # Dark filament coil partially occluded (~20%) by the orange extruder block
    img_occ = Image.new("RGB", (480, 853), color=(155, 160, 165))
    draw_occ = ImageDraw.Draw(img_occ)
    draw_occ.ellipse([135, 140, 275, 280], outline=(25, 25, 28), width=3)
    draw_occ.rectangle([225, 215, 360, 295], fill=(210, 110, 60))
    buf_occ = io.BytesIO()
    img_occ.save(buf_occ, format="JPEG", quality=90)

    det2 = LocalCVDetector(warning_threshold=0.45, failure_threshold=0.70)
    res_occ = det2.analyze(buf_occ.getvalue(), PrinterContext(is_printing=True, current_z=15.0))
    assert res_occ.sub_scores.filament_runout >= 0.45
    assert FailureType.FILAMENT_RUNOUT.value in res_occ.failure_types


def test_parse_vision_json_and_prompt_for_filament_runout():
    from octoprint_printguard.vision_providers import SYSTEM_PROMPT, build_user_prompt

    assert "cropped out of the camera frame" in SYSTEM_PROMPT
    assert "dual-extruder" in SYSTEM_PROMPT

    raw_json = json.dumps(
        {
            "status": "failure",
            "confidence": 0.86,
            "failure_types": ["filament_runout"],
            "sub_scores": {
                "no_extrusion": 0.0,
                "bed_detachment": 0.0,
                "spaghetti": 0.0,
                "layer_shift": 0.0,
                "nozzle_blob": 0.0,
                "filament_runout": 0.86,
            },
            "explanation": "Loose coiled filament strand above the extruder indicates imminent filament runout.",
            "bounding_boxes": [
                {
                    "x_min": 0.29,
                    "y_min": 0.16,
                    "x_max": 0.59,
                    "y_max": 0.33,
                    "label": "filament_runout",
                    "confidence": 0.86,
                }
            ],
        }
    )
    res = parse_vision_json(raw_json)
    assert res.status == DetectionStatus.FAILURE
    assert FailureType.FILAMENT_RUNOUT.value in res.failure_types
    assert res.sub_scores.filament_runout == 0.86
    assert FailureType.label(FailureType.FILAMENT_RUNOUT.value) == "Filament Runout / Loose Feed"

    hint = DetectionResult(
        status=DetectionStatus.FAILURE,
        confidence=0.73,
        failure_types=[FailureType.FILAMENT_RUNOUT.value],
        sub_scores=SubScores(filament_runout=0.73),
        explanation="Loose or coiled filament loop detected in upper feed path above extruder.",
    )
    prompt = build_user_prompt(PrinterContext(is_printing=True, current_z=27.6), local_hint=hint)
    assert "filament_runout=0.73" in prompt
    assert "upper filament feed path" in prompt


@patch("octoprint_printguard.vision_providers.requests.post")
def test_hybrid_escalates_and_merges_filament_runout(mock_post):
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "failure",
                                    "confidence": 0.88,
                                    "failure_types": ["filament_runout"],
                                    "sub_scores": {"filament_runout": 0.88},
                                    "explanation": "Loose filament loop above the extruder is about to run out.",
                                    "bounding_boxes": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post.return_value = mock_resp

    vision_client = VisionAIClient(provider="gemini", api_key="test-key")
    hybrid = HybridDetector(
        mode="hybrid",
        vision_client=vision_client,
        escalation_threshold=0.35,
        vision_ai_periodic_interval=10,
    )
    # Prime check counter past check #1 with a clean frame
    hybrid._check_counter = 2
    loop_jpeg = _make_loose_filament_loop_jpeg(with_loop=True)
    res = hybrid.analyze(loop_jpeg, PrinterContext(is_printing=True, current_z=27.6))

    assert mock_post.called
    assert res.source == "hybrid"
    assert res.status == DetectionStatus.FAILURE
    assert FailureType.FILAMENT_RUNOUT.value in res.failure_types
    assert res.sub_scores.filament_runout >= 0.85


def test_filament_runout_cv_can_be_toggled_off_live():
    plugin = PrintGuardPlugin()
    plugin._settings = _FakeSettings({"local_cv_enabled": True, "filament_runout_cv_enabled": True})
    plugin._rebuild_components()
    detector_before = plugin._detector
    loop_jpeg = _make_loose_filament_loop_jpeg(with_loop=True)

    # Enabled by default: detects loose filament loop
    res_on = plugin._detector.local_detector.analyze(
        loop_jpeg, PrinterContext(is_printing=True, current_z=20.0)
    )
    assert res_on.sub_scores.filament_runout >= 0.45

    # Simulate pending false-alarm counters and switch off live via API command
    plugin._local_cv_streak = 2
    plugin._false_alarm_count = 3
    resp = plugin.on_api_command("set_filament_runout_cv", {"enabled": False})
    assert resp["ok"] is True
    assert resp["filament_runout_cv_enabled"] is False
    assert resp["state"]["filament_runout_cv_enabled"] is False
    assert plugin._settings.get(["filament_runout_cv_enabled"]) is False
    assert plugin._detector is detector_before  # Preserves active print tracking state
    assert plugin._local_cv_streak == 0
    assert plugin._false_alarm_count == 0

    # Immediately disabled on next frame
    res_off = plugin._detector.local_detector.analyze(
        loop_jpeg, PrinterContext(is_printing=True, current_z=20.4)
    )
    assert res_off.sub_scores.filament_runout == 0.0
    assert FailureType.FILAMENT_RUNOUT.value not in res_off.failure_types

    # Can be switched back ON live
    resp2 = plugin.on_api_command("set_filament_runout_cv", {"enabled": True})
    assert resp2["ok"] is True
    assert resp2["filament_runout_cv_enabled"] is True
    res_back_on = plugin._detector.local_detector.analyze(
        loop_jpeg, PrinterContext(is_printing=True, current_z=20.8)
    )
    assert res_back_on.sub_scores.filament_runout >= 0.45


def test_gcode_model_includes_cura_supports_in_segments_render_and_summary(tmp_path):
    """Cura ;MESH:NONMESH + ;TYPE:SUPPORT / SUPPORT-INTERFACE must be captured and drawn in 3D, profile, and top-down."""
    lines = [";Generated with Cura_SteamEngine 5.6.0", ";Layer height: 0.2", "M82"]
    e = 0.0
    for layer, z in enumerate((0.2, 0.4, 0.6, 0.8)):
        lines.append(f";LAYER:{layer}")
        lines.append(f"G0 Z{z}")
        if layer == 0:
            # Skirt under NONMESH must still be ignored
            lines.append(";MESH:NONMESH")
            lines.append(";TYPE:SKIRT")
            lines.append("G0 X20.0 Y20.0")
            e += 1.0
            lines.append(f"G1 X200.0 Y20.0 E{e:.2f}")
        if layer < 3:
            lines.append(";MESH:NONMESH")
            lines.append(";TYPE:SUPPORT" if layer < 2 else ";TYPE:SUPPORT-INTERFACE")
            lines.append("G0 X60.0 Y80.0")
            for sx in (60.0, 64.0, 68.0, 72.0):
                e += 0.5
                lines.append(f"G1 X{sx:.1f} Y140.0 E{e:.2f}")
                e += 0.2
                lines.append(f"G1 X{sx + 2.0:.1f} Y140.0 E{e:.2f}")
                e += 0.5
                lines.append(f"G1 X{sx + 2.0:.1f} Y80.0 E{e:.2f}")
        lines.append(";MESH:figurine.stl")
        lines.append(";TYPE:WALL-OUTER")
        lines.append("G0 X90.0 Y90.0")
        for x, y in ((130.0, 90.0), (130.0, 130.0), (90.0, 130.0), (90.0, 90.0)):
            e += 0.5
            lines.append(f"G1 X{x:.1f} Y{y:.1f} E{e:.2f}")
    (tmp_path / "supported.gcode").write_text("\n".join(lines), encoding="utf-8")

    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    state = analyzer.get_expected_state("supported.gcode", current_z=0.6, is_printing=True)
    assert state is not None
    assert "Support/other" in state.summary_text
    assert "shown in pink" in state.summary_text
    # Skirt (X=20..200) must NOT pollute footprint; footprint spans support (60) to model (130)
    assert state.footprint_x_min == pytest.approx(60.0, abs=0.5)
    assert state.footprint_x_max == pytest.approx(130.0, abs=0.5)

    model = analyzer._cached_model
    assert model is not None
    # Every support layer has non-empty NONMESH segments
    for idx in range(3):
        assert len(model.layers[idx].obj_segments.get("NONMESH", [])) > 0
        assert len(model.layers[idx].obj_segments.get("figurine.stl", [])) > 0

    # Rendered JPEG contains pink support pixels in ALL three panels (3D left, Front Profile top-right, Top-Down bottom-right)
    with Image.open(io.BytesIO(state.reference_jpeg)) as img:
        arr = np.asarray(img.convert("RGB"))
    # Pink support pixels have high R, low-mid G, high B (R > 110, B > 85, R - G > 40)
    pink_mask = (arr[:, :, 0].astype(int) > 110) & (arr[:, :, 2].astype(int) > 85) & (
        (arr[:, :, 0].astype(int) - arr[:, :, 1].astype(int)) > 40
    )
    assert int(np.sum(pink_mask[80:430, 18:330])) > 20, "3D panel should draw pink supports"
    assert int(np.sum(pink_mask[60:230, 355:625])) > 10, "Front profile should draw pink supports"
    assert int(np.sum(pink_mask[265:440, 355:625])) > 20, "Top-down panel should draw pink supports"


def test_gcode_model_separates_prusaslicer_and_orca_supports_without_mesh_marker(tmp_path):
    """PrusaSlicer/OrcaSlicer ;TYPE:Support material / ;TYPE:Outer wall without ;MESH:NONMESH must separate supports."""
    lines = [
        ";Generated with OrcaSlicer 2.1.0",
        ";LAYER_CHANGE",
        "G0 Z0.2",
        ";TYPE:Outer wall",
        "G0 X100.0 Y100.0",
        "G1 X140.0 Y100.0 E1.0",
        "G1 X140.0 Y140.0 E2.0",
        "G1 X100.0 Y140.0 E3.0",
        "G1 X100.0 Y100.0 E4.0",
        ";TYPE:Support material",
        "G0 X70.0 Y100.0",
        "G1 X70.0 Y140.0 E5.0",
        "G1 X80.0 Y140.0 E5.5",
        "G1 X80.0 Y100.0 E6.5",
        ";LAYER_CHANGE",
        "G0 Z0.4",
        ";TYPE:Outer wall",
        "G0 X100.0 Y100.0",
        "G1 X140.0 Y100.0 E7.5",
        "G1 X140.0 Y140.0 E8.5",
        "G1 X100.0 Y140.0 E9.5",
        "G1 X100.0 Y100.0 E10.5",
        ";TYPE:Tree support",
        "G0 X72.0 Y110.0",
        "G1 X78.0 Y110.0 E11.0",
        "G1 X78.0 Y120.0 E11.5",
        "G1 X72.0 Y120.0 E12.0",
    ]
    (tmp_path / "orca_part.gcode").write_text("\n".join(lines), encoding="utf-8")

    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    state = analyzer.get_expected_state("orca_part.gcode", current_z=0.4, is_printing=True)
    assert state is not None
    by_name = {o["name"]: o for o in state.objects_status}
    assert "orca_part" in by_name
    assert "NONMESH" in by_name
    assert by_name["NONMESH"]["label"] == "Support/other"
    assert by_name["NONMESH"]["layers_total"] == 2
    model = analyzer._cached_model
    assert model is not None
    assert len(model.layers[0].obj_segments["NONMESH"]) > 0
    assert len(model.layers[1].obj_segments["NONMESH"]) > 0
    assert len(model.layers[0].obj_segments["orca_part"]) > 0


def test_gcode_model_dense_support_layer_decimates_evenly_across_full_span(tmp_path):
    """A dense support layer (>250 strokes) must stay bounded while still covering the full X span."""
    lines = [";Generated with Cura_SteamEngine 5.6.0", ";LAYER:0", "G0 Z0.2", ";MESH:NONMESH", ";TYPE:SUPPORT"]
    e = 0.0
    # 400 vertical strokes spanning X=40..200 (step 0.4mm) -> 800 moves > 250 cap
    lines.append("G0 X40.0 Y60.0")
    for i in range(400):
        x = 40.0 + i * 0.4
        y_end = 140.0 if (i % 2 == 0) else 60.0
        e += 0.2
        lines.append(f"G1 X{x:.2f} Y{y_end:.2f} E{e:.2f}")
        e += 0.05
        lines.append(f"G1 X{x + 0.4:.2f} Y{y_end:.2f} E{e:.2f}")
    (tmp_path / "dense_sup.gcode").write_text("\n".join(lines), encoding="utf-8")

    analyzer = GCodeModelAnalyzer(uploads_dir=str(tmp_path))
    state = analyzer.get_expected_state("dense_sup.gcode", current_z=0.2, is_printing=True)
    assert state is not None
    segs = analyzer._cached_model.layers[0].obj_segments["NONMESH"]
    assert 40 <= len(segs) <= 250
    xs = [s[0] for s in segs] + [s[2] for s in segs]
    assert min(xs) <= 45.0
    assert max(xs) >= 190.0


def test_vision_prompt_accounts_for_slicer_supports():
    from octoprint_printguard.vision_providers import SYSTEM_PROMPT

    assert "Support/other" in SYSTEM_PROMPT
    assert "support" in SYSTEM_PROMPT.lower()


def test_local_cv_portrait_dark_bed_detachment_and_y_slide_invariance():
    """Verify dark-bed portrait plastic tracking ignores bed-slinger Y-slide but catches detachment."""
    def make_portrait_bed_frame(part_cx: int, part_cy: int, tilted: bool = False) -> bytes:
        img = Image.new("RGB", (360, 640), (140, 140, 145))  # bright enclosure background
        draw = ImageDraw.Draw(img)
        # Dark PEI build plate band across y=52%..76%
        draw.rectangle([15, 330, 345, 490], fill=(32, 32, 36))
        if not tilted:
            # Clean centered white circular footprint on dark bed
            draw.ellipse([part_cx - 48, part_cy - 18, part_cx + 48, part_cy + 18], outline=(235, 235, 235), width=7)
        else:
            # Detached / shifted ribbon off to the left
            draw.line([part_cx - 85, part_cy + 10, part_cx - 20, part_cy - 12, part_cx + 10, part_cy + 8], fill=(235, 235, 235), width=6)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    det = LocalCVDetector(filament_runout_enabled=False)
    base = make_portrait_bed_frame(180, 405, tilted=False)
    res0 = det.analyze(base, context=PrinterContext(is_printing=True, current_z=0.3))
    assert res0.status == DetectionStatus.OK

    # Bed-slinger Y-slide (+18px vertical shift in image, same X=180) must stay OK
    y_slid = make_portrait_bed_frame(180, 423, tilted=False)
    res1 = det.analyze(y_slid, context=PrinterContext(is_printing=True, current_z=0.9))
    assert res1.sub_scores.bed_detachment < 0.45

    # Detached / shifted plastic must trigger bed_detachment failure
    detached = make_portrait_bed_frame(120, 405, tilted=True)
    res2 = det.analyze(detached, context=PrinterContext(is_printing=True, current_z=1.8))
    assert res2.sub_scores.bed_detachment >= 0.65
    assert FailureType.BED_DETACHMENT.value in res2.failure_types


@patch("octoprint_printguard.vision_providers.requests.post")
def test_vision_ai_sends_expected_model_baseline_and_bed_crop(mock_post):
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "failure",
                                    "confidence": 0.92,
                                    "failure_types": ["bed_detachment"],
                                    "sub_scores": {
                                        "no_extrusion": 0.0,
                                        "bed_detachment": 0.92,
                                        "spaghetti": 0.1,
                                        "layer_shift": 0.0,
                                        "nozzle_blob": 0.0,
                                        "filament_runout": 0.0,
                                    },
                                    "explanation": "Part detached from baseline position.",
                                    "bounding_boxes": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post.return_value = mock_resp

    def _jpg(w: int, h: int, color=(50, 50, 50)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (w, h), color).save(buf, format="JPEG")
        return buf.getvalue()

    client = VisionAIClient(provider="gemini", api_key="test-key")
    assert client.model == "gemini-3-flash-preview"
    ctx = PrinterContext(is_printing=True, current_z=1.8, expected_model_jpeg=_jpg(400, 300, (10, 20, 40)))
    res = client.analyze(
        current_jpeg=_jpg(360, 640, (30, 30, 30)),
        reference_jpeg=_jpg(360, 640, (40, 40, 40)),
        context=ctx,
    )
    assert res.status == DetectionStatus.FAILURE
    sent_payload = mock_post.call_args.kwargs["json"]
    parts = sent_payload["contents"][0]["parts"]
    inline_images = [p for p in parts if "inline_data" in p]
    # Expected model + clean baseline photo + current full snapshot + zoomed bed crop = 4 images!
    assert len(inline_images) == 4


def test_local_cv_portrait_large_bright_print_and_diagonal_bed_slinger_shift():
    """Large bright prints covering >35% of bed + diagonal angled-camera Y travel must stay OK; real detachment must still fail."""
    def make_frame(cx: int, cy: int, tall_filled: bool = False, empty: bool = False) -> bytes:
        img = Image.new("RGB", (360, 640), (140, 140, 145))
        draw = ImageDraw.Draw(img)
        # Dark glass/PEI build plate band with some grey glue smudges on the right
        draw.rectangle([10, 330, 350, 495], fill=(55, 58, 60))
        draw.ellipse([245, 395, 315, 445], fill=(85, 88, 82))
        if not empty:
            if not tall_filled:
                # Early thin white first-layer ring
                draw.ellipse([cx - 72, cy - 22, cx + 72, cy + 22], outline=(240, 240, 240), width=7)
            else:
                # Tall wide bright white cylinder covering >35% of bed ROI
                draw.rectangle([cx - 75, cy - 42, cx + 75, cy + 22], fill=(242, 242, 242))
                draw.ellipse([cx - 75, cy - 52, cx + 75, cy - 22], fill=(245, 245, 245))
                draw.ellipse([cx - 75, cy + 8, cx + 75, cy + 32], fill=(238, 238, 238))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    det = LocalCVDetector(filament_runout_enabled=False)
    base = make_frame(175, 415, tall_filled=False)
    res0 = det.analyze(base, context=PrinterContext(is_printing=True, current_z=0.3))
    assert res0.status == DetectionStatus.OK

    # Tall filled white part + diagonal bed-slinger shift (up-left -16px X, -14px Y from angled camera)
    grown_and_slid = make_frame(159, 401, tall_filled=True)
    res1 = det.analyze(grown_and_slid, context=PrinterContext(is_printing=True, current_z=13.8))
    assert res1.sub_scores.bed_detachment < 0.45
    assert FailureType.BED_DETACHMENT.value not in res1.failure_types

    # Completely knocked off bed must still trigger bed_detachment failure
    knocked_off = make_frame(175, 415, empty=True)
    res2 = det.analyze(knocked_off, context=PrinterContext(is_printing=True, current_z=14.4))
    assert res2.sub_scores.bed_detachment >= 0.70
    assert FailureType.BED_DETACHMENT.value in res2.failure_types


@patch("octoprint_printguard.vision_providers.requests.post")
def test_vision_ai_prompt_handles_angled_bed_slinger_baseline_z_and_advisory_local_hint(mock_post):
    from octoprint_printguard.vision_providers import SYSTEM_PROMPT, build_user_prompt

    # Prompt must account for angled bed-slinger diagonal motion, bed landmarks, glue smudges, and advisory local hints
    lower = SYSTEM_PROMPT.lower()
    assert "off-center or angled camera" in lower
    assert "diagonally" in lower
    assert "glue-stick" in lower
    assert "unverified local pixel heuristic hint" in lower

    # Local hint must be advisory and must not inject raw false-narrative explanation text
    hint = DetectionResult(
        status=DetectionStatus.FAILURE,
        confidence=0.95,
        failure_types=[FailureType.BED_DETACHMENT.value],
        sub_scores=SubScores(bed_detachment=0.95),
        explanation="Print detached/shifted from build plate anchor (overlap dropped to 0%, delta X=100.0%).",
    )
    prompt_txt = build_user_prompt(
        context=PrinterContext(is_printing=True, current_z=13.8),
        local_hint=hint,
    )
    assert "Unverified Local Pixel Heuristic Hint" in prompt_txt
    assert "overlap dropped to 0%" not in prompt_txt

    # HybridDetector must keep baseline Z frozen at the baseline photo's Z and include it in the baseline caption
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "ok",
                                    "confidence": 0.05,
                                    "failure_types": [],
                                    "sub_scores": {"bed_detachment": 0.05},
                                    "explanation": "Firmly adhered to the build plate.",
                                    "bounding_boxes": [],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    mock_post.return_value = mock_resp

    def _jpg(color=(50, 50, 50)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (360, 640), color).save(buf, format="JPEG")
        return buf.getvalue()

    client = VisionAIClient(provider="gemini", api_key="test-key")
    hybrid = HybridDetector(
        mode="hybrid",
        vision_client=client,
        vision_ai_periodic_interval=1,
    )
    # Check 1 at Z=0.60mm establishes baseline photo and baseline Z
    hybrid.analyze(_jpg((40, 40, 40)), PrinterContext(is_printing=True, current_z=0.6))
    # Check 2 at Z=4.00mm advances _reference_z, while _baseline_reference_z stays at 0.60mm
    hybrid.analyze(_jpg((45, 45, 45)), PrinterContext(is_printing=True, current_z=4.0))
    # Check 3 at Z=13.80mm sends the baseline photo captioned with Z=0.60mm
    hybrid.analyze(_jpg((50, 50, 50)), PrinterContext(is_printing=True, current_z=13.8))

    sent_parts = mock_post.call_args.kwargs["json"]["contents"][0]["parts"]
    text_parts = "\n".join(p.get("text", "") for p in sent_parts if "text" in p)
    assert "at Z=0.60mm" in text_parts
    assert "different Y position" in text_parts

    # In vision_ai_only mode (Local CV OFF), local_hint must not be forwarded to Vision AI
    vision_only = HybridDetector(mode="vision_ai_only", vision_client=client)
    vision_only.local_detector.analyze = MagicMock(return_value=hint)  # type: ignore[method-assign]
    vision_only.analyze(_jpg((50, 50, 50)), PrinterContext(is_printing=True, current_z=18.0))
    vo_parts = mock_post.call_args.kwargs["json"]["contents"][0]["parts"]
    vo_text = "\n".join(p.get("text", "") for p in vo_parts if "text" in p)
    assert "bed_detachment=0.95" not in vo_text

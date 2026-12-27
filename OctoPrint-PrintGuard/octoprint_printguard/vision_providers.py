# coding=utf-8
from __future__ import annotations

import base64
import io
import json
import logging
import re
import socket
import struct
from typing import Any, Dict, List, Optional
from PIL import Image
import requests

from .models import (
    BoundingBox,
    DetectionResult,
    DetectionStatus,
    FailureType,
    PrinterContext,
    SubScores,
)

logger = logging.getLogger("octoprint.plugins.printguard.vision")

_ORIG_GETADDRINFO = socket.getaddrinfo
_DNS_CACHE: Dict[str, str] = {}


def _resolve_via_public_dns(hostname: str) -> Optional[str]:
    """Resolve an A record via direct UDP query to 8.8.8.8 / 1.1.1.1 if local /etc/resolv.conf fails."""
    if hostname in _DNS_CACHE:
        return _DNS_CACHE[hostname]
    labels = hostname.strip(".").split(".")
    qname = b"".join(bytes([len(lbl)]) + lbl.encode("ascii") for lbl in labels) + b"\x00"
    query = struct.pack(">HHHHHH", 0x4A2B, 0x0100, 1, 0, 0, 0) + qname + struct.pack(">HH", 1, 1)
    for ns in ("8.8.8.8", "1.1.1.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(2.0)
                s.sendto(query, (ns, 53))
                resp, _ = s.recvfrom(512)
            if len(resp) < 12:
                continue
            ancount = struct.unpack(">H", resp[6:8])[0]
            idx = 12 + len(qname) + 4
            for _ in range(ancount):
                if idx + 12 > len(resp):
                    break
                if (resp[idx] & 0xC0) == 0xC0:
                    idx += 2
                else:
                    while idx < len(resp) and resp[idx] != 0:
                        idx += 1 + resp[idx]
                    idx += 1
                rtype, _rclass, _ttl, rdlen = struct.unpack(">HHIH", resp[idx : idx + 10])
                idx += 10
                if rtype == 1 and rdlen == 4 and idx + 4 <= len(resp):
                    ip = socket.inet_ntoa(resp[idx : idx + 4])
                    _DNS_CACHE[hostname] = ip
                    return ip
                idx += rdlen
        except Exception:
            continue
    if hostname == "generativelanguage.googleapis.com":
        return "142.250.74.106"
    return None


def _resilient_getaddrinfo(
    host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0
) -> Any:
    try:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except socket.gaierror:
        if isinstance(host, str) and host and not host[0].isdigit():
            ip = _resolve_via_public_dns(host)
            if ip:
                return _ORIG_GETADDRINFO(ip, port, family, type, proto, flags)
        raise


if getattr(socket.getaddrinfo, "__name__", "") != "_resilient_getaddrinfo":
    socket.getaddrinfo = _resilient_getaddrinfo  # type: ignore[assignment]

SYSTEM_PROMPT = """You are an expert 3D printing quality control and failure detection vision system.
Analyze the provided 3D printer camera snapshot(s), the Expected G-Code Model at Current Z (if provided), and printer telemetry to detect any active print failures.
When multiple images are provided:
- If an "Expected G-Code Model" diagram (3D isometric + front profile + top-down footprint at current Z) is included, compare the physical object on the print bed against the expected model shape, footprint dimensions, and current Z height progression. Slicer support structures (if present in the G-code) are rendered in pink as "Support/other" around/under the model.
- If a "Clean Baseline Camera Photo" from an earlier healthy layer is included, compare the printed part RELATIVE TO THE BUILD PLATE SURFACE ITSELF (its front/side edges, corners, printed bed text/logo such as "CREALITY", bed clips, and surface markings) — NEVER relative to the camera frame borders. Note that on a moving-bed (bed-slinger) printer viewed from an off-center or angled camera, normal Y-axis bed travel shifts the ENTIRE build plate AND the printed part TOGETHER diagonally (both vertically up/down AND horizontally left/right) and changes apparent scale/foreshortening between frames, and a centered part can naturally appear off-center (left or right) in both the full camera frame and the zoomed crop even though the top-down Expected G-Code diagram draws the bed centered. Only flag "bed_detachment" (score bed_detachment >= 0.85, status="failure") when there is clear physical evidence relative to the build plate itself: the part moved relative to bed landmarks (edges/logo/clips/skirt/brim) leaving a torn brim or freshly vacated outline, bottom edges/corners visibly lifted or curled upward with an air gap or shadow underneath, the part tilted/toppled crooked or deformed into loose ribbons/strands, or the nozzle is visibly misaligned (printing in mid-air beside the part or colliding into its wall).
- If a "Zoomed Build-Plate Crop" is included, use it to inspect fine layer adhesion, bottom-edge flatness/curling, and loose plastic on the bed surface closely — do NOT judge horizontal centering from the crop margins.
- The live camera snapshot(s) show the current physical state of the print bed.

CRITICAL ANTI-FALSE-POSITIVE RULES:
- Do NOT confuse 3D printer hardware (frame rails, belts, thick sleeved/bundled wire looms, corrugated cable harnesses, PTFE Bowden tubes, build plate text/grid, or the left-edge prime/purge line) with "spaghetti" or "filament_runout".
- Do NOT mistake bed-slinger Y-axis travel from an angled/off-center camera, camera framing asymmetry, or old glue-stick smudges/hazy adhesive residue/bed logos next to the part for "bed_detachment". If the printed part sits flat and flush on the build plate with clean intact walls matching the Expected G-Code Model shape, no visible base lift/gap/tilt, and the nozzle aligned over the active layer (with the build plate edges/logo moving together with the part), it is firmly adhered — score "bed_detachment" <= 0.10 and return status="ok".
- Treat any "Unverified Local Pixel Heuristic Hint" strictly as a low-trust cue to inspect carefully — simple pixel heuristics frequently false-trigger on bed-slinger motion, normal print growth, or lighting changes; ALWAYS trust your own visual inspection of the photos over the local heuristic.
- Do NOT confuse normal geometric infill (grid/gyroid/lines) or clean layer walls with "spaghetti".
- Do NOT confuse intentional slicer support structures (vertical support columns/pillars, zigzag/grid support walls, tree/organic supports, rafts, or prime/wipe towers — shown in pink as "Support/other" in the Expected G-Code Model) with "spaghetti", "nozzle_blob", "layer_shift", or shape mismatch, even when dense supports surround or obscure the inner model silhouette. Only flag supports as a failure if they have actually detached, toppled, collapsed into chaotic unattached strands, or been knocked loose on the bed.
- Only score "spaghetti" > 0.25 if you clearly see chaotic, unattached, tangled loops/strands of extruded plastic piling up randomly or hanging in mid-air.
- DO carefully distinguish a thin single loose/coiled/curling filament strand or free filament tail above/beside the extruder from thick bundled cable harnesses — a thin loose loop or dangling filament end above the extruder IS a real "filament_runout" hazard even when the printed part on the bed still looks clean!
- Do NOT flag "filament_runout" when the extruder inlet or upper filament feed path is cropped out of the camera frame, obscured, or too high in Z to see clearly — if filament is simply out of view (e.g. tall prints at high Z), score "filament_runout" = 0.0 and evaluate the print via "no_extrusion" and bed inspection instead.
- On dual-extruder / multi-extruder toolheads, an empty unused second extruder inlet is completely normal during single-filament prints — do NOT flag "filament_runout" just because one of the inlets has no filament when another inlet is loaded or the print is extruding normally.
- If the printer is not currently printing or both the bed and visible filament feed path look normal for the current Z height, return status="ok" and sub_scores near 0.0.

Specifically inspect for these failure modes:
1. "no_extrusion": Filament is not coming out of the nozzle (air printing, clogged nozzle, or part height on the bed is much shorter than the Expected G-Code Model at Current Z). Look for a visible gap between the nozzle tip and the top of the printed part.
2. "bed_detachment": The print is coming off the build plate, corners/edges are warping or curling upward, or the object has detached/shifted from its expected footprint on the bed.
3. "spaghetti": Extruded filament is forming chaotic, tangled, unattached spaghetti strands in mid-air or around the model instead of structured layers matching the G-code model.
4. "layer_shift": The upper layers of the print are horizontally offset/shifted relative to the lower layers compared to the Expected G-Code Model.
5. "nozzle_blob": A large molten blob/mass of plastic is accumulating around the hotend/nozzle block.
6. "filament_runout": Only when the upper feed path / extruder inlet IS clearly visible in frame, inspect ABOVE and entering the active extruder/toolhead. Look for loose, unspooled, coiled/looping, slack, kinked, or detached thin filament strands curling above or beside the extruder, a visible free/cut tail end of filament about to run out, or ALL extruder inlets clearly visible and completely empty while actively printing. Never guess "filament_runout" if the extruder/feed path has risen out of the camera frame at high Z (score 0.0 instead). Even if the printed part on the bed currently looks clean, flag a clearly visible loose/coiled/slack feed or detached filament tail as "filament_runout" (score >= 0.70 and status="failure" when a loose coil/loop or free tail end indicates imminent runout or tangle; score 0.50-0.69 and status="warning" for minor slack).

Respond ONLY with a valid JSON object matching this exact schema:
{
  "status": "ok" | "warning" | "failure",
  "confidence": <float between 0.0 and 1.0 indicating confidence in failure/warning, or 0.0 if ok>,
  "failure_types": [<list of detected failure type strings from: "no_extrusion", "bed_detachment", "spaghetti", "layer_shift", "nozzle_blob", "filament_runout">],
  "sub_scores": {
    "no_extrusion": <float 0.0 to 1.0>,
    "bed_detachment": <float 0.0 to 1.0>,
    "spaghetti": <float 0.0 to 1.0>,
    "layer_shift": <float 0.0 to 1.0>,
    "nozzle_blob": <float 0.0 to 1.0>,
    "filament_runout": <float 0.0 to 1.0>
  },
  "explanation": "<concise 1-2 sentence explanation comparing the print bed against the expected G-code model AND noting any loose/coiled/empty filament feed above the extruder>",
  "bounding_boxes": [
    {
      "x_min": <float 0.0 to 1.0>,
      "y_min": <float 0.0 to 1.0>,
      "x_max": <float 0.0 to 1.0>,
      "y_max": <float 0.0 to 1.0>,
      "label": "<failure_type>",
      "confidence": <float 0.0 to 1.0>
    }
  ]
}"""


def build_user_prompt(context: Optional[PrinterContext] = None, local_hint: Optional[DetectionResult] = None) -> str:
    lines = [
        "Inspect the 3D printer camera frame(s): compare the print bed against the expected G-code model state AND inspect the upper filament feed path entering the extruder for loose, coiled, or running-out filament."
    ]
    if context:
        telemetry = [f"Printing active: {'YES' if context.is_printing else 'NO (Idle/Standby)'}"]
        if context.filename:
            telemetry.append(f"G-code file: {context.filename}")
        if context.current_z is not None:
            telemetry.append(f"Current Z height: {context.current_z:.2f} mm")
        if context.previous_z is not None:
            telemetry.append(f"Reference frame Z height: {context.previous_z:.2f} mm")
        if context.z_change_count:
            telemetry.append(f"Layer/Z changes observed: {context.z_change_count}")
        if context.tool0_actual is not None:
            telemetry.append(
                f"Nozzle temp: {context.tool0_actual:.1f}C (target {context.tool0_target or 0:.1f}C)"
            )
        if context.bed_actual is not None:
            telemetry.append(
                f"Bed temp: {context.bed_actual:.1f}C (target {context.bed_target or 0:.1f}C)"
            )
        if context.progress_completion:
            telemetry.append(f"Print progress: {context.progress_completion:.1f}%")
        if telemetry:
            lines.append("Printer Telemetry: " + " | ".join(telemetry))
        if context.expected_model_summary:
            lines.append("Expected G-Code Model Geometry at Current Z: " + context.expected_model_summary)
        if context.capture_note:
            lines.append("Camera Frame Note: " + context.capture_note)

    if local_hint and (
        local_hint.sub_scores.no_extrusion >= 0.45
        or local_hint.sub_scores.bed_detachment >= 0.45
        or local_hint.sub_scores.filament_runout >= 0.35
    ):
        lines.append(
            "Unverified Local Pixel Heuristic Hint (advisory only — may false-trigger on bed-slinger motion, "
            "normal print growth, or lighting; verify independently from the photos and return status='ok' "
            "if the print visually looks intact and firmly seated): "
            f"no_extrusion={local_hint.sub_scores.no_extrusion:.2f}, "
            f"bed_detachment={local_hint.sub_scores.bed_detachment:.2f}, "
            f"filament_runout={local_hint.sub_scores.filament_runout:.2f}"
        )
    return "\n".join(lines)


def parse_vision_json(raw_text: str) -> DetectionResult:
    """Parse JSON response from any Vision LLM into a DetectionResult."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]

    data = json.loads(cleaned)
    status_str = str(data.get("status", "ok")).lower()
    if status_str not in ("ok", "warning", "failure"):
        status_str = "ok"
    status = DetectionStatus(status_str)

    valid_types = {ft.value for ft in FailureType}
    failure_types = [
        str(ft) for ft in data.get("failure_types", []) if str(ft) in valid_types
    ]

    raw_scores = data.get("sub_scores") or {}
    sub_scores = SubScores(
        no_extrusion=float(raw_scores.get("no_extrusion", 0.0)),
        bed_detachment=float(raw_scores.get("bed_detachment", 0.0)),
        spaghetti=float(raw_scores.get("spaghetti", 0.0)),
        layer_shift=float(raw_scores.get("layer_shift", 0.0)),
        nozzle_blob=float(raw_scores.get("nozzle_blob", 0.0)),
        filament_runout=float(raw_scores.get("filament_runout", 0.0)),
    )

    confidence = float(data.get("confidence", 0.0))
    if confidence == 0.0 and failure_types:
        confidence = max(
            sub_scores.no_extrusion,
            sub_scores.bed_detachment,
            sub_scores.spaghetti,
            sub_scores.layer_shift,
            sub_scores.nozzle_blob,
            sub_scores.filament_runout,
        )

    bboxes: List[BoundingBox] = []
    for box in data.get("bounding_boxes") or []:
        try:
            bboxes.append(
                BoundingBox(
                    x_min=max(0.0, min(1.0, float(box.get("x_min", 0.0)))),
                    y_min=max(0.0, min(1.0, float(box.get("y_min", 0.0)))),
                    x_max=max(0.0, min(1.0, float(box.get("x_max", 1.0)))),
                    y_max=max(0.0, min(1.0, float(box.get("y_max", 1.0)))),
                    label=str(box.get("label", "defect")),
                    confidence=float(box.get("confidence", confidence)),
                )
            )
        except (TypeError, ValueError):
            continue

    explanation = str(data.get("explanation", "Evaluated by Vision AI."))
    return DetectionResult(
        status=status,
        confidence=max(0.0, min(1.0, confidence)),
        failure_types=failure_types,
        sub_scores=sub_scores,
        explanation=explanation,
        source="vision_ai",
        bounding_boxes=bboxes,
    )


class VisionAIClient:
    """Unified Vision AI client supporting Gemini, OpenAI-compatible, and Ollama."""

    def __init__(
        self,
        provider: str = "gemini",
        api_key: str = "",
        model: str = "",
        api_base_url: str = "",
        timeout: int = 20,
    ):
        self.provider = (provider or "gemini").lower().strip()
        self.api_key = api_key or ""
        self.model = (model or "").strip() or self._default_model(self.provider)
        self.api_base_url = (api_base_url or "").rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _default_model(provider: str) -> str:
        if provider == "gemini":
            return "gemini-3-flash-preview"
        if provider == "openai":
            return "gpt-4o-mini"
        if provider == "ollama":
            return "llava"
        return "gemini-3-flash-preview"

    @staticmethod
    def _compress_for_api(jpeg_bytes: bytes, max_width: int = 800) -> bytes:
        """Downscale large snapshots before base64 encoding so Vision API calls stay fast and never time out."""
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                w, h = img.size
                if w > max_width:
                    new_h = max(1, int(h * (max_width / float(w))))
                    resample = getattr(Image, "Resampling", Image).BILINEAR
                    img = img.convert("RGB").resize((max_width, new_h), resample)
                    out = io.BytesIO()
                    img.save(out, format="JPEG", quality=82)
                    return out.getvalue()
        except Exception:
            pass
        return jpeg_bytes

    @staticmethod
    def _crop_bed_region(jpeg_bytes: bytes) -> Optional[bytes]:
        """For portrait phone streams (h > w), return a zoomed closeup of the build-plate band."""
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                w, h = img.size
                if h <= w or h < 320 or w < 200:
                    return None
                crop = img.convert("RGB").crop(
                    (int(w * 0.03), int(h * 0.48), int(w * 0.97), int(h * 0.78))
                )
                out = io.BytesIO()
                crop.save(out, format="JPEG", quality=88)
                return out.getvalue()
        except Exception:
            return None

    def analyze(
        self,
        current_jpeg: bytes,
        reference_jpeg: Optional[bytes] = None,
        context: Optional[PrinterContext] = None,
        local_hint: Optional[DetectionResult] = None,
        baseline_z: Optional[float] = None,
    ) -> DetectionResult:
        """Analyze current snapshot alongside expected G-code model, clean baseline photo, and zoomed bed crop."""
        user_prompt = build_user_prompt(context=context, local_hint=local_hint)
        expected_jpeg = context.expected_model_jpeg if (context and context.expected_model_jpeg) else None

        labeled_images: List[tuple] = []
        if expected_jpeg:
            labeled_images.append(
                (
                    "Expected G-Code Model diagram at current Z:",
                    self._compress_for_api(expected_jpeg, max_width=640),
                )
            )
        if reference_jpeg:
            base_z_txt = f" at Z={baseline_z:.2f}mm" if baseline_z is not None else ""
            labeled_images.append(
                (
                    f"Clean Baseline Camera Photo (earlier healthy layer{base_z_txt} firmly adhered to the bed; "
                    "note the moving build plate may be at a different Y position in this frame):",
                    self._compress_for_api(reference_jpeg, max_width=800),
                )
            )
        compact_cur = self._compress_for_api(current_jpeg, max_width=800)
        labeled_images.append(("Current Full Camera Snapshot:", compact_cur))
        bed_crop = self._crop_bed_region(current_jpeg)
        if bed_crop:
            labeled_images.append(
                (
                    "Zoomed Build-Plate Closeup of Current Snapshot (inspect base flatness, bottom-edge lifting/curling, "
                    "and layer quality — do NOT judge horizontal centering from crop margins on an angled camera):",
                    self._compress_for_api(bed_crop, max_width=800),
                )
            )

        compact_ref = labeled_images[0][1] if len(labeled_images) > 1 else None

        try:
            if self.provider == "gemini":
                raw_text = self._call_gemini(
                    compact_cur, compact_ref, user_prompt, labeled_images=labeled_images
                )
            elif self.provider == "openai":
                raw_text = self._call_openai(
                    compact_cur, compact_ref, user_prompt, labeled_images=labeled_images
                )
            elif self.provider == "ollama":
                raw_text = self._call_ollama(
                    compact_cur, compact_ref, user_prompt, labeled_images=labeled_images
                )
            else:
                raise ValueError(f"Unsupported Vision AI provider: {self.provider}")
        except Exception as exc:
            msg = str(exc)
            if self.api_key and self.api_key.strip() in msg:
                msg = msg.replace(self.api_key.strip(), "***")
            raise RuntimeError(msg) from None

        result = parse_vision_json(raw_text)
        if context and context.current_z is not None:
            result.z_height = context.current_z
        return result

    def _call_gemini(
        self,
        current_jpeg: bytes,
        reference_jpeg: Optional[bytes],
        user_prompt: str,
        labeled_images: Optional[List[tuple]] = None,
    ) -> str:
        if not self.api_key:
            raise ValueError("Gemini API key is required for Vision AI provider 'gemini'.")

        base_url = (
            self.api_base_url
            or "https://generativelanguage.googleapis.com/v1beta"
        )
        model_id = self.model.strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/") :]
        url = f"{base_url}/models/{model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key.strip(),
        }

        parts: List[Dict[str, Any]] = [{"text": SYSTEM_PROMPT + "\n\n" + user_prompt}]
        if labeled_images:
            for label, img_bytes in labeled_images:
                parts.append({"text": label})
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(img_bytes).decode("ascii"),
                        }
                    }
                )
        else:
            if reference_jpeg:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(reference_jpeg).decode("ascii"),
                        }
                    }
                )
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(current_jpeg).decode("ascii"),
                    }
                }
            )

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req_timeout = max(25, int(self.timeout))
        resp = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
        if resp.status_code == 404:
            for candidate in (
                "gemini-3-flash-preview",
                "gemini-flash-latest",
                "gemini-3.8-flash",
                "gemini-3.1-flash-lite",
            ):
                if candidate == model_id:
                    continue
                logger.warning(
                    "Gemini model '%s' returned 404; retrying with '%s'",
                    model_id,
                    candidate,
                )
                fallback_url = f"{base_url}/models/{candidate}:generateContent"
                resp = requests.post(
                    fallback_url, headers=headers, json=payload, timeout=req_timeout
                )
                if resp.status_code != 404:
                    self.model = candidate
                    model_id = candidate
                    break
        if not resp.ok:
            raise RuntimeError(
                f"Gemini API HTTP {resp.status_code} ({model_id}): {resp.text[:250]}"
            )
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini response contained no candidates.")
        content_parts = candidates[0].get("content", {}).get("parts", [])
        non_thought_parts = [
            part.get("text", "")
            for part in content_parts
            if not part.get("thought") and part.get("text")
        ]
        if non_thought_parts:
            return "".join(non_thought_parts)
        return "".join(part.get("text", "") for part in content_parts)

    def _call_openai(
        self,
        current_jpeg: bytes,
        reference_jpeg: Optional[bytes],
        user_prompt: str,
        labeled_images: Optional[List[tuple]] = None,
    ) -> str:
        if not self.api_key and not self.api_base_url:
            raise ValueError("OpenAI API key is required.")

        base_url = self.api_base_url or "https://api.openai.com/v1"
        url = f"{base_url}/chat/completions"

        user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if labeled_images:
            for label, img_bytes in labeled_images:
                user_content.append({"type": "text", "text": label})
                b64_img = base64.b64encode(img_bytes).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    }
                )
        else:
            if reference_jpeg:
                b64_ref = base64.b64encode(reference_jpeg).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_ref}"},
                    }
                )
            b64_cur = base64.b64encode(current_jpeg).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_cur}"},
                }
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _call_ollama(
        self,
        current_jpeg: bytes,
        reference_jpeg: Optional[bytes],
        user_prompt: str,
        labeled_images: Optional[List[tuple]] = None,
    ) -> str:
        base_url = self.api_base_url or "http://localhost:11434"
        url = f"{base_url}/api/generate"

        images = []
        if labeled_images:
            for _, img_bytes in labeled_images:
                images.append(base64.b64encode(img_bytes).decode("ascii"))
        else:
            if reference_jpeg:
                images.append(base64.b64encode(reference_jpeg).decode("ascii"))
            images.append(base64.b64encode(current_jpeg).decode("ascii"))

        payload = {
            "model": self.model,
            "prompt": SYSTEM_PROMPT + "\n\n" + user_prompt,
            "images": images,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "{}")

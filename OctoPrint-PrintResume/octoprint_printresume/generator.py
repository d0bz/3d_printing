# coding=utf-8
"""Safe recovery G-code generator for interrupted / halted 3D prints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .state import PrintCheckpoint, strip_gcode_line

_AXIS_RE = re.compile(r"\b([XYZEFxyzef])([-+]?\d*\.?\d+)")
_S_PARAM_RE = re.compile(r"\bS([-+]?\d*\.?\d+)", re.IGNORECASE)
_T_PARAM_RE = re.compile(r"\bT(\d+)", re.IGNORECASE)
_LAYER_RE = re.compile(r"^;\s*LAYER\s*:\s*(-?\d+)", re.IGNORECASE)
_LAYER_CHANGE_RE = re.compile(r"^;\s*LAYER_CHANGE", re.IGNORECASE)
_TYPE_RE = re.compile(r"^;\s*TYPE\s*:\s*(.+)$", re.IGNORECASE)
_MESH_RE = re.compile(r"^;\s*MESH\s*:\s*(.+)$", re.IGNORECASE)

VALID_MODES = ("planner_backed_feature", "exact_line", "current_layer", "next_layer")


@dataclass
class RecoveryOptions:
    mode: str = "planner_backed_feature"
    backoff_lines: Optional[int] = None  # None -> auto from planner buffer
    manual_z_lift_mm: float = 0.0  # If user already lifted Z manually after halt
    z_offset_adjust_mm: float = 0.0  # Positive = print slightly higher, negative = closer
    z_clearance_mm: float = 10.0  # Safe lift above current Z before XY homing
    prime_mm: float = 0.0  # Optional off-part purge before travel
    prime_retract_mm: float = 1.5
    bed_temp_override: Optional[float] = None
    tool_temp_override: Optional[float] = None
    fan_speed_override: Optional[int] = None
    restore_abl: Optional[bool] = None  # None -> match original G-code (M420 S1 if original used G29/M420)
    custom_line: Optional[int] = None  # Explicit 1-based line override
    custom_z: Optional[float] = None  # Explicit Z height override (mm)
    output_prefix: str = "RESUME"


@dataclass
class ModalState:
    line_index: int  # 1-based line where resume starts
    total_lines: int
    layer: Optional[int]
    layer_start_line: Optional[int]
    next_layer_line: Optional[int]
    feature_type: Optional[str]
    mesh_name: Optional[str]
    x: float
    y: float
    z: float
    e: float
    f: float
    pos_mode: str
    e_mode: str
    active_tool: str
    fan_speed: int
    bed_temp: float
    tool_temp: float
    feedrate_pct: int
    flowrate_pct: int
    bed_leveling_active: bool
    setup_commands: Dict[str, str]
    travel_x: float
    travel_y: float


@dataclass
class RecoveryResult:
    source_file: str
    output_filename: str
    matched_line: int
    resume_line: int
    total_lines: int
    remaining_lines: int
    percent_remaining: float
    mode: str
    backoff_used: int
    layer: Optional[int]
    resume_z: float
    assumed_physical_z: float
    clearance_z: float
    resume_x: float
    resume_y: float
    resume_e: float
    e_mode: str
    bed_temp: float
    tool_temp: float
    fan_speed: int
    feature_type: Optional[str]
    header_gcode: str
    preview_resumed_lines: List[str]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _match_recent_commands(
    lines: Sequence[str],
    recent_cmds: Sequence[str],
    filepos: Optional[int] = None,
) -> Optional[int]:
    """Return 1-based line number of the last matched command in `recent_cmds`."""
    cleaned_targets = [strip_gcode_line(c) for c in recent_cmds if strip_gcode_line(c)]
    if not cleaned_targets:
        return None

    # Compute approximate 0-based line index from byte offset if available
    approx_idx: Optional[int] = None
    if filepos is not None and filepos > 0:
        acc = 0
        for idx, raw in enumerate(lines):
            acc += len(raw.encode("utf-8", errors="replace"))
            if acc >= filepos:
                approx_idx = idx
                break

    def search_range(start_idx: int, end_idx: int) -> Optional[int]:
        # Try matching longest suffix first (up to 6 consecutive G-code commands)
        max_k = min(6, len(cleaned_targets))
        for k in range(max_k, 0, -1):
            suffix = cleaned_targets[-k:]
            last_target = suffix[-1]
            matches: List[int] = []
            for idx in range(start_idx, end_idx):
                if strip_gcode_line(lines[idx]) != last_target:
                    continue
                if k == 1:
                    matches.append(idx)
                    continue
                # Walk backwards skipping blank/comment lines
                ti = k - 2
                j = idx - 1
                ok = True
                while ti >= 0:
                    while j >= 0 and not strip_gcode_line(lines[j]):
                        j -= 1
                    if j < 0 or strip_gcode_line(lines[j]) != suffix[ti]:
                        ok = False
                        break
                    ti -= 1
                    j -= 1
                if ok:
                    matches.append(idx)
            if matches:
                if approx_idx is not None:
                    best = min(matches, key=lambda m: abs(m - approx_idx))
                else:
                    # Prefer latest occurrence (or unique occurrence)
                    best = matches[-1]
                return best + 1  # 1-based
        return None

    # Fast local window search around approx_idx first
    if approx_idx is not None:
        win_start = max(0, approx_idx - 2500)
        win_end = min(len(lines), approx_idx + 2500)
        found = search_range(win_start, win_end)
        if found is not None:
            return found

    return search_range(0, len(lines))


def _line_from_filepos(lines: Sequence[str], filepos: int) -> int:
    acc = 0
    for idx, raw in enumerate(lines, 1):
        acc += len(raw.encode("utf-8", errors="replace"))
        if acc >= filepos:
            return idx
    return len(lines)


def _line_from_custom_z(lines: Sequence[str], target_z: float) -> int:
    """Find first printing move at Z >= target_z - 0.01mm."""
    cur_z: Optional[float] = None
    pos_mode = "G90"
    for idx, raw in enumerate(lines, 1):
        clean = strip_gcode_line(raw)
        if not clean:
            continue
        tok = clean.split()[0].upper()
        if tok == "G90":
            pos_mode = "G90"
        elif tok == "G91":
            pos_mode = "G91"
        elif tok in ("G0", "G1"):
            params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
            if "Z" in params:
                cur_z = params["Z"] if pos_mode == "G90" else (cur_z or 0.0) + params["Z"]
            if cur_z is not None and cur_z >= (target_z - 0.01) and ("E" in params and params["E"] != 0):
                # Step back to the layer comment or Z move just before this extrusion
                for back in range(idx - 1, max(0, idx - 25), -1):
                    s = lines[back - 1].strip()
                    if _LAYER_RE.match(s) or _LAYER_CHANGE_RE.match(s):
                        return back
                return idx
    raise ValueError(f"Could not find any extrusion layer at or above Z={target_z:.2f} mm")


def _scan_modal_state(lines: Sequence[str], up_to_line: int) -> ModalState:
    """Scan lines 1..up_to_line-1 to compute exact modal printer state right before `up_to_line`."""
    total = len(lines)
    stop = max(1, min(up_to_line, total))

    x = 0.0
    y = 0.0
    z = 0.0
    last_extrude_z: Optional[float] = None
    e = 0.0
    f = 2400.0
    pos_mode = "G90"
    e_mode = "M82"
    active_tool = "T0"
    fan_speed = 0
    bed_temp = 0.0
    tool_temps: Dict[str, float] = {}
    feedrate_pct = 100
    flowrate_pct = 100
    bed_leveling_active = False
    setup_commands: Dict[str, str] = {}

    layer: Optional[int] = None
    layer_start_line: Optional[int] = None
    feature_type: Optional[str] = None
    mesh_name: Optional[str] = None

    for idx in range(1, stop):
        raw = lines[idx - 1]
        s = raw.strip()
        if s.startswith(";"):
            ml = _LAYER_RE.match(s)
            if ml:
                layer = int(ml.group(1))
                layer_start_line = idx
            elif _LAYER_CHANGE_RE.match(s):
                layer = (layer + 1) if layer is not None else 0
                layer_start_line = idx
            else:
                mt = _TYPE_RE.match(s)
                if mt:
                    feature_type = mt.group(1).strip()
                else:
                    mm = _MESH_RE.match(s)
                    if mm:
                        mesh_name = mm.group(1).strip()
            continue

        clean = strip_gcode_line(s)
        if not clean:
            continue
        tok = clean.split()[0].upper()

        if tok in ("G0", "G1"):
            params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
            if "X" in params:
                x = params["X"] if pos_mode == "G90" else x + params["X"]
            if "Y" in params:
                y = params["Y"] if pos_mode == "G90" else y + params["Y"]
            if "Z" in params:
                z = params["Z"] if pos_mode == "G90" else z + params["Z"]
            if "E" in params:
                prev_e = e
                e = params["E"] if e_mode == "M82" else e + params["E"]
                if e > prev_e and ("X" in params or "Y" in params):
                    last_extrude_z = z
            if "F" in params:
                f = params["F"]
        elif tok == "G90":
            pos_mode = "G90"
        elif tok == "G91":
            pos_mode = "G91"
        elif tok == "M82":
            e_mode = "M82"
        elif tok == "M83":
            e_mode = "M83"
        elif tok == "G92":
            params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
            if "X" in params:
                x = params["X"]
            if "Y" in params:
                y = params["Y"]
            if "Z" in params:
                z = params["Z"]
            if "E" in params:
                e = params["E"]
        elif tok in ("T0", "T1", "T2", "T3"):
            active_tool = tok
        elif tok == "M106":
            ms = _S_PARAM_RE.search(clean)
            fan_speed = int(round(float(ms.group(1)))) if ms else 255
        elif tok == "M107":
            fan_speed = 0
        elif tok in ("M104", "M109"):
            ms = _S_PARAM_RE.search(clean)
            if ms:
                mt = _T_PARAM_RE.search(clean)
                tkey = f"T{mt.group(1)}" if mt else active_tool
                tool_temps[tkey] = float(ms.group(1))
        elif tok in ("M140", "M190"):
            ms = _S_PARAM_RE.search(clean)
            if ms:
                bed_temp = float(ms.group(1))
        elif tok == "M220":
            ms = _S_PARAM_RE.search(clean)
            if ms:
                feedrate_pct = int(round(float(ms.group(1))))
        elif tok == "M221":
            ms = _S_PARAM_RE.search(clean)
            if ms:
                flowrate_pct = int(round(float(ms.group(1))))
        elif tok in ("M201", "M203", "M204", "M205"):
            setup_commands[tok] = clean
        elif tok == "G29":
            bed_leveling_active = True
        elif tok == "M420":
            ms = _S_PARAM_RE.search(clean)
            if ms:
                bed_leveling_active = float(ms.group(1)) > 0

    # Find next layer line after `stop`
    next_layer_line: Optional[int] = None
    for idx in range(stop, total + 1):
        s = lines[idx - 1].strip()
        if _LAYER_RE.match(s) or _LAYER_CHANGE_RE.match(s):
            next_layer_line = idx
            break

    # Scan up to `stop` (exclusive) for modal state before `resume_line`.
    # If `resume_line` itself is a `;LAYER:N` comment (or the Z-move right before it),
    # peek ahead slightly to report the accurate target layer label and Z height.
    effective_layer = layer
    for idx in range(stop, min(total + 1, stop + 6)):
        s_peek = lines[idx - 1].strip()
        ml_peek = _LAYER_RE.match(s_peek)
        if ml_peek:
            effective_layer = int(ml_peek.group(1))
            break
        if _LAYER_CHANGE_RE.match(s_peek):
            effective_layer = (layer + 1) if layer is not None else 0
            break
        if not s_peek.startswith(";") and "Z" not in strip_gcode_line(s_peek).upper():
            break

    # Look ahead at `stop` to find the first XY target (and any layer-transition Z) to travel cleanly above
    travel_x, travel_y = x, y
    target_z_override: Optional[float] = None
    for idx in range(stop, min(total + 1, stop + 40)):
        clean = strip_gcode_line(lines[idx - 1])
        if not clean:
            continue
        tok = clean.split()[0].upper()
        if tok in ("G0", "G1"):
            params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
            if idx == stop and "Z" in params and pos_mode == "G90":
                target_z_override = params["Z"]
            if "X" in params or "Y" in params:
                travel_x = params.get("X", x) if pos_mode == "G90" else x + params.get("X", 0.0)
                travel_y = params.get("Y", y) if pos_mode == "G90" else y + params.get("Y", 0.0)
                break

    # If currently Z-hopped on a travel move, still keep actual current z for G92/clearance,
    # unless z is 0 (fallback to last_extrude_z)
    effective_z = target_z_override if target_z_override is not None else (z if z > 0 else (last_extrude_z or 0.0))
    active_tool_temp = float(tool_temps.get(active_tool, tool_temps.get("T0", 0.0)))

    return ModalState(
        line_index=stop,
        total_lines=total,
        layer=effective_layer,
        layer_start_line=layer_start_line,
        next_layer_line=next_layer_line,
        feature_type=feature_type,
        mesh_name=mesh_name,
        x=x,
        y=y,
        z=effective_z,
        e=e,
        f=f,
        pos_mode=pos_mode,
        e_mode=e_mode,
        active_tool=active_tool,
        fan_speed=fan_speed,
        bed_temp=bed_temp,
        tool_temp=active_tool_temp,
        feedrate_pct=feedrate_pct,
        flowrate_pct=flowrate_pct,
        bed_leveling_active=bed_leveling_active,
        setup_commands=setup_commands,
        travel_x=travel_x,
        travel_y=travel_y,
    )


def _find_clean_feature_start(lines: Sequence[str], candidate_line: int, layer_start_line: Optional[int]) -> int:
    """Look back up to 25 lines (without crossing a layer or Z change) for a G0 travel or ;TYPE: boundary."""
    floor_line = max(1, (layer_start_line or 1), candidate_line - 25)
    for idx in range(candidate_line, floor_line - 1, -1):
        s = lines[idx - 1].strip()
        if _TYPE_RE.match(s):
            # If the line immediately before ;TYPE: is a G0 travel positioning move, start at that G0!
            if idx - 1 >= floor_line:
                prev_clean = strip_gcode_line(lines[idx - 2])
                if prev_clean.upper().startswith("G0 ") and "Z" not in prev_clean.upper():
                    return idx - 1
            return idx
        clean = strip_gcode_line(s)
        if clean.upper().startswith("G0 ") and "Z" in clean.upper():
            # Don't cross backwards over a Z change
            break
    return candidate_line


def _find_layer_z_move(lines: Sequence[str], layer_line: int) -> int:
    """For Cura/PrusaSlicer, the Z lift to layer N often sits 1-10 lines BEFORE `;LAYER:N`."""
    for idx in range(layer_line - 1, max(0, layer_line - 15), -1):
        clean = strip_gcode_line(lines[idx - 1])
        if clean.upper().startswith(("G0 ", "G1 ")) and "Z" in clean.upper():
            return idx
    return layer_line


def build_recovery(
    source_path: str,
    checkpoint: Optional[PrintCheckpoint] = None,
    options: Optional[RecoveryOptions] = None,
    write_output_path: Optional[str] = None,
    write_output_dir: Optional[str] = None,
) -> RecoveryResult:
    """Analyze `source_path`, build safe recovery G-code, and optionally write it to `write_output_path`."""
    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"Source G-code not found: {source_path}")

    opts = options or RecoveryOptions()
    if opts.mode not in VALID_MODES:
        raise ValueError(f"Unsupported resume mode '{opts.mode}'. Expected one of {VALID_MODES}")

    with open(source_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    if not lines:
        raise ValueError("Source G-code file is empty")

    warnings: List[str] = []

    # 1. Resolve matched halt line in source G-code
    matched_line: Optional[int] = None
    if opts.custom_line is not None:
        matched_line = max(1, min(len(lines), int(opts.custom_line)))
    elif opts.custom_z is not None:
        matched_line = _line_from_custom_z(lines, float(opts.custom_z))
    elif checkpoint is not None:
        recent_strs = [
            rc["cmd"] if isinstance(rc, dict) else str(rc)
            for rc in (checkpoint.recent_commands or [])
        ]
        matched_line = _match_recent_commands(lines, recent_strs, filepos=checkpoint.filepos)
        if matched_line is None and checkpoint.filepos:
            matched_line = _line_from_filepos(lines, int(checkpoint.filepos))
            warnings.append("Matched resume line from byte offset (recent command fingerprint not found).")
        elif matched_line is None and checkpoint.z is not None:
            matched_line = _line_from_custom_z(lines, float(checkpoint.z))
            warnings.append("Matched resume line from Z height (exact line fingerprint not found).")

    if matched_line is None:
        raise ValueError("Cannot determine halt line: provide checkpoint, custom_line, or custom_z.")

    # 2. Compute backoff & final resume line according to selected mode
    if opts.backoff_lines is not None:
        backoff = max(0, int(opts.backoff_lines))
    elif opts.custom_line is not None or opts.custom_z is not None:
        backoff = 0
    elif checkpoint is not None and checkpoint.estimated_buffered_moves > 0:
        backoff = min(20, max(0, int(checkpoint.estimated_buffered_moves)))
    else:
        backoff = 8  # Conservative default for Marlin planner buffer

    pre_state = _scan_modal_state(lines, matched_line)
    # Never let automatic planner backoff cross backwards into a previous layer / lower Z!
    layer_floor = pre_state.layer_start_line or 1

    if opts.mode == "exact_line":
        resume_line = max(layer_floor, matched_line - backoff)
        backoff = max(0, matched_line - resume_line)
    elif opts.mode == "planner_backed_feature":
        candidate = max(layer_floor, matched_line - backoff)
        resume_line = _find_clean_feature_start(lines, candidate, pre_state.layer_start_line)
        backoff = max(0, matched_line - resume_line)
    elif opts.mode == "current_layer":
        if pre_state.layer_start_line is not None:
            resume_line = pre_state.layer_start_line
        else:
            resume_line = max(1, matched_line - backoff)
            warnings.append("No ;LAYER comment found; fell back to backed-off line.")
        backoff = max(0, matched_line - resume_line)
    elif opts.mode == "next_layer":
        if pre_state.next_layer_line is not None:
            resume_line = _find_layer_z_move(lines, pre_state.next_layer_line)
        else:
            raise ValueError("No next layer found after the halt point (already on final layer).")
        backoff = 0
    else:
        resume_line = matched_line

    # 3. Compute ground-truth modal state RIGHT BEFORE `resume_line`
    state = _scan_modal_state(lines, resume_line)

    if state.z <= 0.0:
        warnings.append("Detected Z=0.00mm; verify the halt point is past the start G-code.")

    # Resolve temperatures, fan, ABL
    bed_temp = (
        float(opts.bed_temp_override)
        if opts.bed_temp_override is not None
        else (state.bed_temp if state.bed_temp > 0 else (checkpoint.bed_temp if checkpoint else 0.0))
    )
    tool_temp = (
        float(opts.tool_temp_override)
        if opts.tool_temp_override is not None
        else (state.tool_temp if state.tool_temp > 0 else (checkpoint.active_tool_temp if checkpoint else 0.0))
    )
    fan_speed = (
        int(opts.fan_speed_override)
        if opts.fan_speed_override is not None
        else state.fan_speed
    )
    restore_abl = state.bed_leveling_active if opts.restore_abl is None else bool(opts.restore_abl)

    # 4. Safe Z math:
    # Physical nozzle is currently at: resume_z + manual_z_lift_mm.
    # If user wants a micro offset adjustment `z_offset_adjust_mm` (e.g. +0.1mm higher or -0.1mm closer):
    # Setting G92 Z(resume_z + manual_z_lift_mm - z_offset_adjust_mm) makes subsequent `G1 Z{resume_z}`
    # land physically at `resume_z + z_offset_adjust_mm`!
    resume_z = round(state.z, 3)
    assumed_physical_z = round(resume_z + float(opts.manual_z_lift_mm) - float(opts.z_offset_adjust_mm), 3)
    z_clearance = max(2.0, float(opts.z_clearance_mm))
    clearance_z = round(max(resume_z, assumed_physical_z) + z_clearance, 3)

    if opts.mode == "next_layer":
        # Note: for next_layer, the physical nozzle is still at the HALT layer Z (`pre_state.z`)!
        halt_z = round(pre_state.z, 3)
        assumed_physical_z = round(halt_z + float(opts.manual_z_lift_mm) - float(opts.z_offset_adjust_mm), 3)
        clearance_z = round(max(resume_z, assumed_physical_z) + z_clearance, 3)

    # 5. Build recovery G-code header
    src_name = os.path.basename(source_path)
    layer_tag = f"L{state.layer}" if state.layer is not None else "L?"
    prefix = re.sub(r"[^A-Za-z0-9_-]", "", opts.output_prefix or "RESUME") or "RESUME"
    output_filename = f"{prefix}_{layer_tag}_Z{resume_z:.2f}_{src_name}"

    header_lines: List[str] = [
        "; ============================================================",
        "; OCTOPRINT-PRINTRESUME RECOVERY G-CODE",
        f"; Original file: {src_name}",
        f"; Halt line:     {matched_line} / {len(lines)}",
        f"; Resume line:   {resume_line} (mode={opts.mode}, backoff={backoff})",
        f"; Layer / Z:     {layer_tag}, Z={resume_z:.3f}mm (feature={state.feature_type or 'n/a'})",
        f"; Manual Z lift: {opts.manual_z_lift_mm:+.2f}mm | Z offset adj: {opts.z_offset_adjust_mm:+.2f}mm",
        "; SAFETY:        Homes X and Y ONLY (NEVER G28 Z).",
        "; ============================================================",
        state.active_tool,
    ]

    if bed_temp > 0:
        header_lines.append(f"M140 S{bed_temp:g} ; Set bed temperature")
    if tool_temp > 0:
        header_lines.append(f"M104 S{tool_temp:g} ; Set hotend temperature")
    if bed_temp > 0:
        header_lines.append(f"M190 S{bed_temp:g} ; Wait for bed temperature")
    if tool_temp > 0:
        header_lines.append(f"M109 S{tool_temp:g} ; Wait for hotend temperature")

    header_lines.extend([
        f"{state.e_mode} ; Restore extrusion mode ({'absolute' if state.e_mode == 'M82' else 'relative'})",
        "G90 ; Absolute positioning",
    ])

    for cmd_key in ("M201", "M203", "M204", "M205"):
        if cmd_key in state.setup_commands:
            header_lines.append(state.setup_commands[cmd_key])

    header_lines.extend([
        f"M220 S{state.feedrate_pct} ; Restore feedrate %",
        f"M221 S{state.flowrate_pct} ; Restore flowrate %",
        "",
        "; --- SAFE Z CLEARANCE & XY-ONLY HOMING ---",
        f"G92 Z{assumed_physical_z:.3f} ; Sync Marlin Z to current physical nozzle height",
        f"G1 Z{clearance_z:.3f} F600 ; Lift nozzle safely above print before XY travel",
        "G28 X Y ; Home X and Y ONLY (never home Z!)",
    ])

    if restore_abl:
        header_lines.append("M420 S1 ; Re-enable saved bed leveling mesh")

    prime_mm = max(0.0, float(opts.prime_mm))
    prime_retract = max(0.0, float(opts.prime_retract_mm)) if prime_mm > 0 else 0.0

    if prime_mm > 0:
        header_lines.extend([
            "",
            "; --- OFF-PART NOZZLE PRIME ---",
            "G0 F6000 X5.000 Y5.000 ; Move off-part to prime corner",
            "M83 ; Relative extrusion for prime",
            f"G1 E{prime_mm:.2f} F300 ; Prime nozzle",
            f"G1 E-{prime_retract:.2f} F1800 ; Slight retract before travel",
            f"{state.e_mode} ; Restore original extrusion mode",
        ])

    if state.e_mode == "M82":
        sync_e = state.e - prime_retract
        header_lines.append(f"G92 E{sync_e:.5f} ; Sync extruder counter to resume point")
    else:
        header_lines.append("G92 E0 ; Reset relative extruder counter")

    if fan_speed > 0:
        header_lines.append(f"M106 S{fan_speed} ; Restore part cooling fan")
    else:
        header_lines.append("M107 ; Ensure part cooling fan is off")

    header_lines.extend([
        "",
        "; --- TRAVEL TO RESUME POINT & LOWER ---",
        f"G0 F7200 X{state.travel_x:.3f} Y{state.travel_y:.3f} ; Travel above resume point at Z={clearance_z:.3f}",
        f"G1 Z{resume_z:.3f} F600 ; Lower nozzle to resume layer height",
    ])

    if prime_retract > 0:
        if state.e_mode == "M82":
            header_lines.append(f"G1 E{state.e:.5f} F1800 ; Un-retract after travel")
        else:
            header_lines.append(f"G1 E{prime_retract:.2f} F1800 ; Un-retract after travel")

    header_lines.extend([
        f"G1 F{state.f:.0f} ; Restore active feedrate",
        f"{state.pos_mode} ; Ensure original positioning mode",
        "",
        f"; --- RESUMED ORIGINAL G-CODE (FROM LINE {resume_line}) ---",
    ])

    header_text = "\n".join(header_lines) + "\n"
    remaining_slice = lines[resume_line - 1 :]

    final_out_path = write_output_path
    if not final_out_path and write_output_dir:
        final_out_path = os.path.join(write_output_dir, output_filename)

    if final_out_path:
        parent = os.path.dirname(final_out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{final_out_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as out_fh:
            out_fh.write(header_text)
            out_fh.writelines(remaining_slice)
        os.replace(tmp, final_out_path)

    remaining_count = len(remaining_slice)
    pct_remaining = round((remaining_count / len(lines)) * 100.0, 1)

    return RecoveryResult(
        source_file=src_name,
        output_filename=output_filename,
        matched_line=matched_line,
        resume_line=resume_line,
        total_lines=len(lines),
        remaining_lines=remaining_count,
        percent_remaining=pct_remaining,
        mode=opts.mode,
        backoff_used=backoff,
        layer=state.layer,
        resume_z=resume_z,
        assumed_physical_z=assumed_physical_z,
        clearance_z=clearance_z,
        resume_x=round(state.travel_x, 3),
        resume_y=round(state.travel_y, 3),
        resume_e=round(state.e, 5),
        e_mode=state.e_mode,
        bed_temp=bed_temp,
        tool_temp=tool_temp,
        fan_speed=fan_speed,
        feature_type=state.feature_type,
        header_gcode=header_text,
        preview_resumed_lines=[ln.rstrip("\r\n") for ln in remaining_slice[:15]],
        warnings=warnings,
    )

# coding=utf-8
"""Live G-code execution state tracker and atomic checkpoint store."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import os
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional

_AXIS_RE = re.compile(r"\b([XYZEFxyzef])([-+]?\d*\.?\d+)")
_S_PARAM_RE = re.compile(r"\bS([-+]?\d*\.?\d+)", re.IGNORECASE)
_T_PARAM_RE = re.compile(r"\bT(\d+)", re.IGNORECASE)
_OK_PLANNER_RE = re.compile(r"\bok\b(?:.*\bN(\d+))?.*\bP(\d+)\s+B(\d+)", re.IGNORECASE)
_TEMP_REPORT_RE = re.compile(
    r"\bT(?:0)?:\s*([-+]?\d*\.?\d+)\s*/\s*([-+]?\d*\.?\d+)"
)
_BED_REPORT_RE = re.compile(
    r"\bB:\s*([-+]?\d*\.?\d+)\s*/\s*([-+]?\d*\.?\d+)"
)


@dataclass
class RecentCommand:
    cmd: str
    filepos: Optional[int] = None
    z: Optional[float] = None
    e: Optional[float] = None
    line_num: Optional[int] = None


@dataclass
class PrintCheckpoint:
    status: str = "idle"  # idle, printing, failed, cancelled, disconnected, completed
    file_path: Optional[str] = None
    file_origin: str = "local"
    started_at: Optional[float] = None
    updated_at: Optional[float] = None
    ended_at: Optional[float] = None
    end_reason: Optional[str] = None
    last_error: Optional[str] = None

    filepos: Optional[int] = None
    commands_sent: int = 0
    last_line_number: Optional[int] = None

    # Modal printer state
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    e: float = 0.0
    f: Optional[float] = None
    pos_mode: str = "G90"  # G90 absolute / G91 relative
    e_mode: str = "M82"  # M82 absolute / M83 relative
    active_tool: str = "T0"
    fan_speed: int = 0
    bed_temp: float = 0.0
    tool_temps: Dict[str, float] = field(default_factory=dict)
    feedrate_pct: int = 100
    flowrate_pct: int = 100
    bed_leveling_active: bool = False
    setup_commands: Dict[str, str] = field(default_factory=dict)

    # Marlin planner buffer telemetry (from `ok N... P<free> B<buf>`)
    last_planner_free: Optional[int] = None
    max_planner_free: int = 0
    estimated_buffered_moves: int = 0

    # Last N sent motion/extrusion commands for exact file line matching
    recent_commands: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PrintCheckpoint":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @property
    def is_recoverable(self) -> bool:
        return (
            self.status in ("failed", "cancelled", "disconnected")
            and bool(self.file_path)
            and self.file_origin == "local"
            and (self.z is not None or self.filepos is not None or bool(self.recent_commands))
        )

    @property
    def active_tool_temp(self) -> float:
        return float(self.tool_temps.get(self.active_tool, self.tool_temps.get("T0", 0.0)))


def strip_gcode_line(raw: str) -> str:
    """Remove comments, line numbers (`N123`), and checksums (`*45`)."""
    s = raw.split(";", 1)[0].strip()
    if not s:
        return ""
    if "*" in s:
        s = s.split("*", 1)[0].strip()
    if s.startswith(("N", "n")):
        parts = s.split(None, 1)
        if len(parts) > 1 and parts[0][1:].isdigit():
            s = parts[1].strip()
    return s


class PrintStateTracker:
    """Thread-safe live tracker for G-code commands and firmware responses."""

    def __init__(self, checkpoint_path: Optional[str] = None, max_recent: int = 40) -> None:
        self._lock = threading.RLock()
        self._checkpoint_path = checkpoint_path
        self._max_recent = max_recent
        self._recent: Deque[RecentCommand] = deque(maxlen=max_recent)
        self._state = PrintCheckpoint()
        self._last_saved_ts: float = 0.0

        if checkpoint_path and os.path.isfile(checkpoint_path):
            self.load()

    def get_checkpoint(self) -> PrintCheckpoint:
        with self._lock:
            snap = PrintCheckpoint.from_dict(self._state.to_dict())
            snap.recent_commands = [asdict(rc) for rc in self._recent]
            return snap

    def start_print(self, file_path: str, file_origin: str = "local") -> None:
        with self._lock:
            now = time.time()
            self._recent.clear()
            self._state = PrintCheckpoint(
                status="printing",
                file_path=file_path,
                file_origin=file_origin,
                started_at=now,
                updated_at=now,
            )
            self._save_locked(force=True)

    def end_print(
        self,
        status: str,
        reason: Optional[str] = None,
        error_text: Optional[str] = None,
    ) -> None:
        with self._lock:
            if self._state.status != "printing" and status != "completed":
                # Preserve existing failed checkpoint if a follow-up Disconnect event fires
                if error_text and not self._state.last_error:
                    self._state.last_error = error_text
                    self._save_locked(force=True)
                return
            now = time.time()
            self._state.status = status
            self._state.ended_at = now
            self._state.updated_at = now
            if reason:
                self._state.end_reason = reason
            if error_text:
                self._state.last_error = error_text
            self._save_locked(force=True)

    def dismiss(self) -> None:
        with self._lock:
            self._recent.clear()
            self._state = PrintCheckpoint(status="idle")
            self._save_locked(force=True)

    def on_gcode_sent(
        self,
        cmd: str,
        filepos: Optional[int] = None,
        line_num: Optional[int] = None,
        save_interval_s: float = 5.0,
    ) -> None:
        clean = strip_gcode_line(cmd)
        if not clean:
            return

        with self._lock:
            if self._state.status != "printing":
                return

            st = self._state
            now = time.time()
            st.updated_at = now
            st.commands_sent += 1
            if filepos is not None:
                st.filepos = int(filepos)
            if line_num is not None:
                st.last_line_number = int(line_num)

            parts = clean.split()
            code = parts[0].upper()

            if code in ("G0", "G1"):
                params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
                if "X" in params:
                    st.x = params["X"] if st.pos_mode == "G90" else (st.x or 0.0) + params["X"]
                if "Y" in params:
                    st.y = params["Y"] if st.pos_mode == "G90" else (st.y or 0.0) + params["Y"]
                if "Z" in params:
                    st.z = params["Z"] if st.pos_mode == "G90" else (st.z or 0.0) + params["Z"]
                if "E" in params:
                    st.e = params["E"] if st.e_mode == "M82" else st.e + params["E"]
                if "F" in params:
                    st.f = params["F"]
                self._recent.append(
                    RecentCommand(
                        cmd=clean,
                        filepos=st.filepos,
                        z=st.z,
                        e=st.e,
                        line_num=st.last_line_number,
                    )
                )
            elif code == "G90":
                st.pos_mode = "G90"
            elif code == "G91":
                st.pos_mode = "G91"
            elif code == "M82":
                st.e_mode = "M82"
            elif code == "M83":
                st.e_mode = "M83"
            elif code == "G92":
                params = {m.group(1).upper(): float(m.group(2)) for m in _AXIS_RE.finditer(clean)}
                if "X" in params:
                    st.x = params["X"]
                if "Y" in params:
                    st.y = params["Y"]
                if "Z" in params:
                    st.z = params["Z"]
                if "E" in params:
                    st.e = params["E"]
                if not params:
                    st.x = 0.0
                    st.y = 0.0
                    st.z = 0.0
                    st.e = 0.0
            elif code in ("T0", "T1", "T2", "T3"):
                st.active_tool = code
            elif code == "M106":
                m = _S_PARAM_RE.search(clean)
                st.fan_speed = int(round(float(m.group(1)))) if m else 255
            elif code == "M107":
                st.fan_speed = 0
            elif code in ("M104", "M109"):
                ms = _S_PARAM_RE.search(clean)
                if ms:
                    mt = _T_PARAM_RE.search(clean)
                    tool = f"T{mt.group(1)}" if mt else st.active_tool
                    st.tool_temps[tool] = float(ms.group(1))
            elif code in ("M140", "M190"):
                ms = _S_PARAM_RE.search(clean)
                if ms:
                    st.bed_temp = float(ms.group(1))
            elif code == "M220":
                ms = _S_PARAM_RE.search(clean)
                if ms:
                    st.feedrate_pct = int(round(float(ms.group(1))))
            elif code == "M221":
                ms = _S_PARAM_RE.search(clean)
                if ms:
                    st.flowrate_pct = int(round(float(ms.group(1))))
            elif code in ("M201", "M203", "M204", "M205"):
                st.setup_commands[code] = clean
            elif code == "G29":
                st.bed_leveling_active = True
            elif code == "M420":
                ms = _S_PARAM_RE.search(clean)
                if ms:
                    st.bed_leveling_active = float(ms.group(1)) > 0

            if now - self._last_saved_ts >= save_interval_s:
                self._save_locked(force=False)

    def on_gcode_received(self, line: str) -> None:
        if not line:
            return
        with self._lock:
            if self._state.status != "printing":
                return
            st = self._state

            m_ok = _OK_PLANNER_RE.search(line)
            if m_ok:
                if m_ok.group(1):
                    st.last_line_number = int(m_ok.group(1))
                p_free = int(m_ok.group(2))
                st.last_planner_free = p_free
                if p_free > st.max_planner_free:
                    st.max_planner_free = p_free
                # Marlin typical planner buffer is max_planner_free + 1 (at least 16 when P<=15)
                planner_cap = max(16, st.max_planner_free + 1)
                st.estimated_buffered_moves = max(0, planner_cap - p_free)
                return

            lower = line.lower()
            if lower.startswith("error:") or "thermal runaway" in lower or "heating failed" in lower or "kill() called" in lower:
                msg = line.strip()
                if st.last_error:
                    if msg not in st.last_error:
                        st.last_error = f"{st.last_error} | {msg}"
                else:
                    st.last_error = msg
                self._save_locked(force=True)

    def save(self, force: bool = True) -> None:
        with self._lock:
            self._save_locked(force=force)

    def _save_locked(self, force: bool = False) -> None:
        if not self._checkpoint_path:
            return
        now = time.time()
        if not force and (now - self._last_saved_ts) < 1.0:
            return
        parent = os.path.dirname(self._checkpoint_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = self._state.to_dict()
        payload["recent_commands"] = [asdict(rc) for rc in self._recent]
        tmp_path = f"{self._checkpoint_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, self._checkpoint_path)
        self._last_saved_ts = now

    def load(self) -> bool:
        if not self._checkpoint_path or not os.path.isfile(self._checkpoint_path):
            return False
        try:
            with open(self._checkpoint_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            with self._lock:
                cp = PrintCheckpoint.from_dict(data)
                # If OctoPrint died mid-print (power loss / crash), treat as recoverable disconnect
                if cp.status == "printing":
                    cp.status = "disconnected"
                    cp.end_reason = cp.end_reason or "OctoPrint restarted mid-print"
                self._state = cp
                self._recent.clear()
                for item in cp.recent_commands[-self._max_recent :]:
                    if isinstance(item, dict) and "cmd" in item:
                        self._recent.append(
                            RecentCommand(
                                cmd=item["cmd"],
                                filepos=item.get("filepos"),
                                z=item.get("z"),
                                e=item.get("e"),
                                line_num=item.get("line_num"),
                            )
                        )
            return True
        except Exception:
            return False

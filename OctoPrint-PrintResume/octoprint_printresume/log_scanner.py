# coding=utf-8
"""Fallback scanner for OctoPrint's octoprint.log to recover prints halted before checkpointing."""

from __future__ import annotations

import os
import re
import time
from typing import List, Optional

from .state import PrintCheckpoint, strip_gcode_line

_JOB_START_RE = re.compile(
    r"Print job started - origin:\s*(\w+),\s*path:\s*([^,\n]+)"
)
_FW_ERROR_RE = re.compile(
    r"Received an error from the printer's firmware:\s*(.+)$"
)
_TERM_SEND_RE = re.compile(r"^\|\s*Send:\s*(.+)$")
_TERM_RECV_OK_RE = re.compile(r"^\|\s*Recv:\s*ok\b.*\bP(\d+)\s+B(\d+)", re.IGNORECASE)


def scan_octoprint_log(log_path: str) -> Optional[PrintCheckpoint]:
    """Parse `octoprint.log` for the latest firmware error during a local print job.

    Returns a recoverable `PrintCheckpoint` containing the file path, error text,
    estimated Marlin planner buffer moves, and the terminal `Send:` command fingerprint.
    """
    if not log_path or not os.path.isfile(log_path):
        return None

    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    last_file_path: Optional[str] = None
    last_file_origin: str = "local"
    best_cp: Optional[PrintCheckpoint] = None

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip("\r\n")

        m_start = _JOB_START_RE.search(line)
        if m_start:
            last_file_origin = m_start.group(1).strip()
            last_file_path = m_start.group(2).strip()
            i += 1
            continue

        m_err = _FW_ERROR_RE.search(line)
        if m_err and last_file_path and last_file_origin == "local":
            err_text = m_err.group(1).strip()
            sent_cmds: List[str] = []
            last_p_free: Optional[int] = None
            max_p_free = 0

            j = i + 1
            while j < n and lines[j].startswith("|"):
                tline = lines[j].rstrip("\r\n")
                m_send = _TERM_SEND_RE.match(tline)
                if m_send:
                    cleaned = strip_gcode_line(m_send.group(1))
                    if cleaned:
                        sent_cmds.append(cleaned)
                else:
                    m_ok = _TERM_RECV_OK_RE.match(tline)
                    if m_ok:
                        p_free = int(m_ok.group(1))
                        last_p_free = p_free
                        if p_free > max_p_free:
                            max_p_free = p_free
                j += 1

            if sent_cmds:
                est_buf = 0
                if last_p_free is not None:
                    est_buf = max(0, max(16, max_p_free + 1) - last_p_free)
                now = time.time()
                best_cp = PrintCheckpoint(
                    status="failed",
                    file_path=last_file_path,
                    file_origin=last_file_origin,
                    updated_at=now,
                    ended_at=now,
                    end_reason="Recovered from octoprint.log",
                    last_error=err_text,
                    last_planner_free=last_p_free,
                    max_planner_free=max_p_free,
                    estimated_buffered_moves=est_buf,
                    recent_commands=[{"cmd": c} for c in sent_cmds],
                )
            i = j
            continue

        i += 1

    return best_cp

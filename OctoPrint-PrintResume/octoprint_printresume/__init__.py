# coding=utf-8
"""OctoPrint-PrintResume: Crash & Thermal Runaway Print Recovery Plugin."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

try:
    import flask
    import octoprint.filemanager
    import octoprint.filemanager.util
    import octoprint.plugin

    HAS_OCTOPRINT = True
    _StartupPlugin = octoprint.plugin.StartupPlugin
    _SettingsPlugin = octoprint.plugin.SettingsPlugin
    _AssetPlugin = octoprint.plugin.AssetPlugin
    _TemplatePlugin = octoprint.plugin.TemplatePlugin
    _EventHandlerPlugin = octoprint.plugin.EventHandlerPlugin
    _SimpleApiPlugin = octoprint.plugin.SimpleApiPlugin
except ImportError:
    HAS_OCTOPRINT = False
    flask = None  # type: ignore

    class _StartupPlugin:
        pass

    class _SettingsPlugin:
        pass

    class _AssetPlugin:
        pass

    class _TemplatePlugin:
        pass

    class _EventHandlerPlugin:
        pass

    class _SimpleApiPlugin:
        pass

from .generator import RecoveryOptions, build_recovery
from .log_scanner import scan_octoprint_log
from .state import PrintCheckpoint, PrintStateTracker


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _to_int_or_none(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


def _to_bool_or_none(val: Any) -> Optional[bool]:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    return None


class PrintResumePlugin(
    _StartupPlugin,
    _SettingsPlugin,
    _AssetPlugin,
    _TemplatePlugin,
    _EventHandlerPlugin,
    _SimpleApiPlugin,
):
    """Tracks live print execution and generates safe XY-only recovery G-code on halt."""

    def __init__(self) -> None:
        self._logger = logging.getLogger("octoprint.plugins.printresume")
        self._identifier = "printresume"
        self._settings: Any = None
        self._printer: Any = None
        self._file_manager: Any = None
        self._plugin_manager: Any = None
        self._tracker: Optional[PrintStateTracker] = None
        self._last_ui_push_ts: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle & Settings
    # ------------------------------------------------------------------
    def _ensure_tracker(self) -> PrintStateTracker:
        if self._tracker is None:
            data_dir = self.get_plugin_data_folder() if hasattr(self, "get_plugin_data_folder") else "."
            cp_path = os.path.join(data_dir, "checkpoint.json")
            self._tracker = PrintStateTracker(checkpoint_path=cp_path)
        return self._tracker

    def on_after_startup(self) -> None:
        tracker = self._ensure_tracker()
        cp = tracker.get_checkpoint()
        self._logger.info(
            "OctoPrint-PrintResume started (checkpoint status=%s, file=%s, Z=%s)",
            cp.status,
            cp.file_path,
            cp.z,
        )

    def get_settings_defaults(self) -> Dict[str, Any]:
        return {
            "checkpoint_interval_s": 5.0,
            "default_mode": "planner_backed_feature",
            "default_z_clearance_mm": 10.0,
            "default_prime_mm": 0.0,
            "auto_keep_bed_warm": True,
            "keep_warm_max_age_min": 30,
            "output_prefix": "RESUME",
        }

    def get_assets(self) -> Dict[str, List[str]]:
        return {
            "js": ["js/printresume.js"],
            "css": ["css/printresume.css"],
        }

    def get_template_configs(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "tab",
                "name": "PrintResume",
                "template": "printresume_tab.jinja2",
                "custom_bindings": True,
            },
            {
                "type": "settings",
                "name": "PrintResume",
                "template": "printresume_settings.jinja2",
                "custom_bindings": False,
            },
        ]

    # ------------------------------------------------------------------
    # G-code Protocol Hooks (Fast, Non-Blocking)
    # ------------------------------------------------------------------
    def on_gcode_sent(
        self,
        comm_instance: Any,
        phase: str,
        cmd: str,
        cmd_type: Any,
        gcode: Optional[str],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if not cmd:
            return
        tracker = self._ensure_tracker()

        filepos: Optional[int] = None
        try:
            cur_file = getattr(comm_instance, "_currentFile", None)
            if cur_file is not None and hasattr(cur_file, "getFilepos"):
                filepos = cur_file.getFilepos()
        except Exception:
            filepos = None

        interval = 5.0
        if self._settings is not None:
            try:
                interval = max(1.0, float(self._settings.get(["checkpoint_interval_s"]) or 5.0))
            except Exception:
                interval = 5.0

        tracker.on_gcode_sent(cmd=cmd, filepos=filepos, save_interval_s=interval)

        now = time.time()
        if now - self._last_ui_push_ts >= 3.0:
            self._last_ui_push_ts = now
            self._push_status()

    def on_gcode_received(
        self,
        comm_instance: Any,
        line: str,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        if line:
            try:
                self._ensure_tracker().on_gcode_received(line)
            except Exception:
                pass
        return line

    # ------------------------------------------------------------------
    # Event Handler
    # ------------------------------------------------------------------
    def on_event(self, event: str, payload: Dict[str, Any]) -> None:
        tracker = self._ensure_tracker()
        payload = payload or {}

        if event == "PrintStarted":
            path = payload.get("path") or payload.get("name")
            origin = payload.get("origin", "local")
            if path:
                tracker.start_print(file_path=path, file_origin=origin)
                self._logger.info("PrintResume tracking started: %s (%s)", path, origin)
                self._push_status()

        elif event == "PrintDone":
            tracker.end_print(status="completed", reason="Print finished normally")
            self._push_status()

        elif event == "PrintFailed":
            reason = payload.get("reason") or "Print failed"
            err = payload.get("error")
            tracker.end_print(status="failed", reason=str(reason), error_text=err)
            cp = tracker.get_checkpoint()
            self._logger.warning(
                "PrintResume saved crash checkpoint: file=%s Z=%s E=%s buf=%s err=%s",
                cp.file_path,
                cp.z,
                cp.e,
                cp.estimated_buffered_moves,
                cp.last_error,
            )
            self._push_status()

        elif event == "PrintCancelled":
            tracker.end_print(status="cancelled", reason="Print cancelled")
            self._push_status()

        elif event == "Error":
            err = payload.get("error") or payload.get("reason") or "Firmware error"
            tracker.end_print(status="failed", reason="Firmware error", error_text=str(err))
            self._push_status()

        elif event == "Disconnected":
            cp = tracker.get_checkpoint()
            if cp.status == "printing":
                tracker.end_print(status="disconnected", reason="Printer disconnected mid-print")
                self._push_status()

        elif event == "Connected":
            self._maybe_auto_keep_bed_warm()
            self._push_status()

    def _maybe_auto_keep_bed_warm(self) -> None:
        if self._printer is None or self._settings is None:
            return
        try:
            if not self._settings.get_boolean(["auto_keep_bed_warm"]):
                return
            if self._printer.is_printing():
                return
            cp = self._ensure_tracker().get_checkpoint()
            if not cp.is_recoverable or cp.bed_temp <= 0:
                return
            max_age_min = float(self._settings.get(["keep_warm_max_age_min"]) or 30)
            age_s = time.time() - (cp.ended_at or cp.updated_at or 0)
            if age_s > max_age_min * 60.0:
                return
            self._printer.commands([f"M140 S{cp.bed_temp:g}"])
            self._logger.info(
                "PrintResume auto-keep-bed-warm: sent M140 S%g after reconnect", cp.bed_temp
            )
        except Exception as exc:
            self._logger.debug("Auto keep bed warm skipped: %s", exc)

    def _push_status(self) -> None:
        if self._plugin_manager is None:
            return
        try:
            self._plugin_manager.send_plugin_message(self._identifier, self._build_status_payload())
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve_local_file_path(self, rel_path: str) -> Optional[str]:
        if not rel_path:
            return None
        if self._file_manager is not None:
            try:
                disk_path = self._file_manager.path_on_disk("local", rel_path)
                if disk_path and os.path.isfile(disk_path):
                    return disk_path
            except Exception:
                pass
        # Fallback for standalone / test environments
        if os.path.isfile(rel_path):
            return rel_path
        return None

    def _list_local_gcode_files(self) -> List[str]:
        if self._file_manager is None:
            return []
        try:
            tree = self._file_manager.list_files(locations=["local"], recursive=True)
            out: List[str] = []

            def walk(entries: Dict[str, Any]) -> None:
                for item in entries.values():
                    if not isinstance(item, dict):
                        continue
                    item_type = item.get("type")
                    if item_type == "folder" and item.get("children"):
                        walk(item["children"])
                    else:
                        path = item.get("path") or item.get("name")
                        if path and (
                            item_type == "machinecode"
                            or str(path).lower().endswith((".gcode", ".gco", ".g"))
                        ):
                            out.append(path)

            walk(tree.get("local", {}))
            out.sort()
            return out
        except Exception:
            return []

    def _get_octoprint_log_path(self) -> Optional[str]:
        if self._settings is not None:
            try:
                log_dir = self._settings.getBaseFolder("logs")
                candidate = os.path.join(log_dir, "octoprint.log")
                if os.path.isfile(candidate):
                    return candidate
            except Exception:
                pass
        default_log = os.path.expanduser("~/.octoprint/logs/octoprint.log")
        return default_log if os.path.isfile(default_log) else None

    def _build_status_payload(self) -> Dict[str, Any]:
        cp = self._ensure_tracker().get_checkpoint()
        printer_state = "Unknown"
        is_printing = False
        is_operational = False
        if self._printer is not None:
            try:
                printer_state = self._printer.get_state_string()
                is_printing = bool(self._printer.is_printing())
                is_operational = bool(self._printer.is_operational())
            except Exception:
                pass

        return {
            "checkpoint": cp.to_dict(),
            "is_recoverable": cp.is_recoverable,
            "printer_state": printer_state,
            "is_printing": is_printing,
            "is_operational": is_operational,
            "local_files": self._list_local_gcode_files(),
        }

    def _parse_options(self, data: Dict[str, Any]) -> RecoveryOptions:
        defaults = self.get_settings_defaults()
        def _cfg(key: str) -> Any:
            if self._settings is not None:
                try:
                    v = self._settings.get([key])
                    if v is not None:
                        return v
                except Exception:
                    pass
            return defaults[key]

        return RecoveryOptions(
            mode=str(data.get("mode") or _cfg("default_mode")),
            backoff_lines=_to_int_or_none(data.get("backoff_lines")),
            manual_z_lift_mm=float(data.get("manual_z_lift_mm") or 0.0),
            z_offset_adjust_mm=float(data.get("z_offset_adjust_mm") or 0.0),
            z_clearance_mm=float(
                data["z_clearance_mm"]
                if data.get("z_clearance_mm") not in (None, "")
                else _cfg("default_z_clearance_mm")
            ),
            prime_mm=float(
                data["prime_mm"]
                if data.get("prime_mm") not in (None, "")
                else _cfg("default_prime_mm")
            ),
            prime_retract_mm=float(data.get("prime_retract_mm") or 1.5),
            bed_temp_override=_to_float_or_none(data.get("bed_temp_override")),
            tool_temp_override=_to_float_or_none(data.get("tool_temp_override")),
            fan_speed_override=_to_int_or_none(data.get("fan_speed_override")),
            restore_abl=_to_bool_or_none(data.get("restore_abl")),
            custom_line=_to_int_or_none(data.get("custom_line")),
            custom_z=_to_float_or_none(data.get("custom_z")),
            output_prefix=str(data.get("output_prefix") or _cfg("output_prefix")),
        )

    def _json_response(self, payload: Dict[str, Any], status_code: int = 200) -> Any:
        if flask is not None:
            return flask.make_response(flask.jsonify(payload), status_code)
        return payload

    # ------------------------------------------------------------------
    # SimpleApiPlugin
    # ------------------------------------------------------------------
    def get_api_commands(self) -> Dict[str, List[str]]:
        return {
            "status": [],
            "scan_log": [],
            "preview": [],
            "generate": [],
            "keep_warm": [],
            "dismiss": [],
        }

    def on_api_get(self, request: Any) -> Any:
        return self._json_response(self._build_status_payload())

    def on_api_command(self, command: str, data: Dict[str, Any]) -> Any:
        data = data or {}
        tracker = self._ensure_tracker()

        if command == "status":
            return self._json_response(self._build_status_payload())

        if command == "dismiss":
            tracker.dismiss()
            self._push_status()
            return self._json_response({"ok": True, **self._build_status_payload()})

        if command == "scan_log":
            log_path = self._get_octoprint_log_path()
            if not log_path:
                return self._json_response({"ok": False, "error": "octoprint.log not found"}, 404)
            scanned = scan_octoprint_log(log_path)
            if scanned is None:
                return self._json_response(
                    {"ok": False, "error": "No recent firmware halt found in octoprint.log"}, 404
                )
            # Load scanned checkpoint into tracker so preview/generate can use it immediately
            with tracker._lock:
                tracker._state = scanned
                tracker._recent.clear()
                from .state import RecentCommand

                for rc in scanned.recent_commands:
                    tracker._recent.append(RecentCommand(cmd=rc["cmd"]))
                tracker._save_locked(force=True)
            self._push_status()
            return self._json_response({"ok": True, **self._build_status_payload()})

        if command == "keep_warm":
            if self._printer is None or not self._printer.is_operational():
                return self._json_response({"ok": False, "error": "Printer is not connected/operational"}, 400)
            cp = tracker.get_checkpoint()
            bed_t = _to_float_or_none(data.get("bed_temp"))
            if bed_t is None:
                bed_t = cp.bed_temp if cp.bed_temp > 0 else 60.0
            tool_t = _to_float_or_none(data.get("tool_temp"))
            cmds = []
            if bed_t and bed_t > 0:
                cmds.append(f"M140 S{bed_t:g}")
            if tool_t and tool_t > 0:
                cmds.append(f"M104 S{tool_t:g}")
            if cmds:
                self._printer.commands(cmds)
            return self._json_response({"ok": True, "commands": cmds})

        if command in ("preview", "generate"):
            cp = tracker.get_checkpoint()
            rel_path = str(data.get("file_path") or cp.file_path or "").strip()
            if not rel_path:
                return self._json_response({"ok": False, "error": "No source G-code file specified"}, 400)

            disk_path = self._resolve_local_file_path(rel_path)
            if not disk_path:
                return self._json_response(
                    {"ok": False, "error": f"Source file not found on disk: {rel_path}"}, 404
                )

            try:
                opts = self._parse_options(data)
                use_cp = cp if (cp.file_path == rel_path and (cp.recent_commands or cp.filepos or cp.z)) else None
                if command == "preview":
                    res = build_recovery(source_path=disk_path, checkpoint=use_cp, options=opts)
                    return self._json_response({"ok": True, "result": res.to_dict()})

                # Generate & save into OctoPrint uploads in a single pass
                parent_dir = os.path.dirname(rel_path)
                if self._file_manager is not None and HAS_OCTOPRINT:
                    tmp_dir = self.get_plugin_data_folder()
                    res = build_recovery(
                        source_path=disk_path,
                        checkpoint=use_cp,
                        options=opts,
                        write_output_dir=tmp_dir,
                    )
                    out_name = res.output_filename
                    out_rel_path = os.path.join(parent_dir, out_name) if parent_dir else out_name
                    tmp_file = os.path.join(tmp_dir, out_name)
                    wrapper = octoprint.filemanager.util.DiskFileWrapper(out_name, tmp_file, move=True)
                    self._file_manager.add_file(
                        octoprint.filemanager.FileDestinations.LOCAL,
                        out_rel_path,
                        wrapper,
                        allow_overwrite=True,
                    )
                else:
                    res = build_recovery(
                        source_path=disk_path,
                        checkpoint=use_cp,
                        options=opts,
                        write_output_dir=os.path.dirname(disk_path),
                    )
                    out_name = res.output_filename
                    out_rel_path = os.path.join(parent_dir, out_name) if parent_dir else out_name

                auto_select = bool(data.get("auto_select", True))
                auto_start = bool(data.get("auto_start", False))
                started = False
                if self._printer is not None and (auto_select or auto_start):
                    if auto_start and self._printer.is_printing():
                        return self._json_response(
                            {"ok": False, "error": "Printer is already printing; generated file without starting."},
                            409,
                        )
                    target_disk = self._resolve_local_file_path(out_rel_path)
                    if target_disk:
                        self._printer.select_file(
                            target_disk,
                            sd=False,
                            printAfterSelect=auto_start,
                        )
                        started = auto_start

                self._logger.info(
                    "PrintResume generated %s (layer=%s, Z=%.3f, line=%d, auto_start=%s)",
                    out_rel_path,
                    res.layer,
                    res.resume_z,
                    res.resume_line,
                    started,
                )
                return self._json_response(
                    {
                        "ok": True,
                        "output_path": out_rel_path,
                        "started": started,
                        "result": res.to_dict(),
                    }
                )
            except Exception as exc:
                self._logger.exception("PrintResume %s failed: %s", command, exc)
                return self._json_response({"ok": False, "error": str(exc)}, 400)

        return self._json_response({"ok": False, "error": f"Unknown command: {command}"}, 400)


__plugin_name__ = "PrintResume"
__plugin_pythoncompat__ = ">=3.8,<4"


def __plugin_load__() -> None:
    global __plugin_implementation__, __plugin_hooks__
    plugin = PrintResumePlugin()
    __plugin_implementation__ = plugin
    __plugin_hooks__ = {
        "octoprint.comm.protocol.gcode.sent": plugin.on_gcode_sent,
        "octoprint.comm.protocol.gcode.received": plugin.on_gcode_received,
    }

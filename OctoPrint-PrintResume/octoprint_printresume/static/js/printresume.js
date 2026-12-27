$(function () {
    function PrintResumeViewModel(parameters) {
        var self = this;
        self.settingsViewModel = parameters[0];

        self.isBusy = ko.observable(false);
        self.isRecoverable = ko.observable(false);
        self.isPrinting = ko.observable(false);
        self.isOperational = ko.observable(false);
        self.printerState = ko.observable("Unknown");

        self.checkpointStatus = ko.observable("idle");
        self.checkpointFile = ko.observable("");
        self.checkpointZ = ko.observable(null);
        self.checkpointE = ko.observable(0);
        self.checkpointFan = ko.observable(0);
        self.checkpointBedTemp = ko.observable(0);
        self.checkpointToolTemp = ko.observable(0);
        self.checkpointBuf = ko.observable(0);
        self.checkpointError = ko.observable("");
        self.commandsSent = ko.observable(0);

        self.localFiles = ko.observableArray([]);
        self.selectedFile = ko.observable("");

        self.modeOptions = ko.observableArray([
            { id: "planner_backed_feature", label: "Smart — Planner Buffer Backoff + Feature Start (Recommended)" },
            { id: "exact_line", label: "Exact Line (with Buffer Backoff)" },
            { id: "current_layer", label: "Restart Interrupted Layer" },
            { id: "next_layer", label: "Skip to Next Layer" }
        ]);
        self.resumeMode = ko.observable("planner_backed_feature");
        self.manualZLiftMm = ko.observable(0.0);
        self.zOffsetAdjustMm = ko.observable(0.0);
        self.zClearanceMm = ko.observable(10.0);
        self.backoffLines = ko.observable("");
        self.primeMm = ko.observable(0.0);
        self.bedTempOverride = ko.observable("");
        self.toolTempOverride = ko.observable("");
        self.fanSpeedOverride = ko.observable("");
        self.customLine = ko.observable("");
        self.customZ = ko.observable("");
        self.forceRestoreAbl = ko.observable(false);

        self.previewResult = ko.observable(null);
        self.lastFeedback = ko.observable("");
        self.lastFeedbackType = ko.observable("info");

        self.lastFeedbackClass = ko.pureComputed(function () {
            var t = self.lastFeedbackType();
            if (t === "error") return "alert-error";
            if (t === "success") return "alert-success";
            if (t === "warning") return "alert-warning";
            return "alert-info";
        });

        self.statusBadgeClass = ko.pureComputed(function () {
            var s = self.checkpointStatus();
            if (s === "printing") return "label-info";
            if (s === "failed" || s === "disconnected") return "label-important";
            if (s === "cancelled") return "label-warning";
            if (s === "completed") return "label-success";
            return "";
        });

        self.statusBadgeText = ko.pureComputed(function () {
            var s = self.checkpointStatus();
            if (s === "printing") return "TRACKING";
            if (s === "failed") return "HALTED — RECOVERABLE";
            if (s === "disconnected") return "DISCONNECTED — RECOVERABLE";
            if (s === "cancelled") return "CANCELLED — RECOVERABLE";
            if (s === "completed") return "COMPLETED";
            return "IDLE";
        });

        self.checkpointZText = ko.pureComputed(function () {
            var z = self.checkpointZ();
            return z !== null && z !== undefined ? Number(z).toFixed(2) + " mm" : "n/a";
        });

        self.checkpointEText = ko.pureComputed(function () {
            var e = self.checkpointE();
            return e !== null && e !== undefined ? Number(e).toFixed(3) : "0";
        });

        self.checkpointFanText = ko.pureComputed(function () {
            return Math.round((Number(self.checkpointFan() || 0) / 255) * 100) + "%";
        });

        self.checkpointTempsText = ko.pureComputed(function () {
            return (self.checkpointBedTemp() || 0) + "°C / " + (self.checkpointToolTemp() || 0) + "°C";
        });

        self.checkpointBufText = ko.pureComputed(function () {
            return (self.checkpointBuf() || 0) + " moves";
        });

        self.previewCodeText = ko.pureComputed(function () {
            var res = self.previewResult();
            if (!res) return "";
            var text = res.header_gcode || "";
            if (res.preview_resumed_lines && res.preview_resumed_lines.length) {
                text += res.preview_resumed_lines.join("\n") + "\n...";
            }
            return text;
        });

        self.applyPayload = function (data) {
            if (!data) return;
            self.isRecoverable(Boolean(data.is_recoverable));
            self.isPrinting(Boolean(data.is_printing));
            self.isOperational(Boolean(data.is_operational));
            self.printerState(data.printer_state || "Unknown");

            if (Array.isArray(data.local_files)) {
                self.localFiles(data.local_files);
            }

            var cp = data.checkpoint || {};
            self.checkpointStatus(cp.status || "idle");
            self.checkpointFile(cp.file_path || "");
            self.checkpointZ(cp.z !== undefined ? cp.z : null);
            self.checkpointE(cp.e || 0);
            self.checkpointFan(cp.fan_speed || 0);
            self.checkpointBedTemp(cp.bed_temp || 0);
            var tt = cp.tool_temps || {};
            self.checkpointToolTemp(tt[cp.active_tool] || tt.T0 || 0);
            self.checkpointBuf(cp.estimated_buffered_moves || 0);
            self.checkpointError(cp.last_error || cp.end_reason || "");
            self.commandsSent(cp.commands_sent || 0);

            if (cp.file_path && (!self.selectedFile() || self.isRecoverable())) {
                self.selectedFile(cp.file_path);
            }
        };

        self.buildRequestData = function (extra) {
            var payload = {
                file_path: self.selectedFile(),
                mode: self.resumeMode(),
                manual_z_lift_mm: Number(self.manualZLiftMm() || 0),
                z_offset_adjust_mm: Number(self.zOffsetAdjustMm() || 0),
                z_clearance_mm: Number(self.zClearanceMm() || 10),
                backoff_lines: self.backoffLines() === "" ? null : Number(self.backoffLines()),
                prime_mm: Number(self.primeMm() || 0),
                bed_temp_override: self.bedTempOverride() === "" ? null : Number(self.bedTempOverride()),
                tool_temp_override: self.toolTempOverride() === "" ? null : Number(self.toolTempOverride()),
                fan_speed_override: self.fanSpeedOverride() === "" ? null : Number(self.fanSpeedOverride()),
                custom_line: self.customLine() === "" ? null : Number(self.customLine()),
                custom_z: self.customZ() === "" ? null : Number(self.customZ()),
                restore_abl: self.forceRestoreAbl() ? true : null
            };
            if (extra) {
                $.extend(payload, extra);
            }
            return payload;
        };

        self.callApi = function (command, data, onSuccess) {
            self.isBusy(true);
            OctoPrint.simpleApiCommand("printresume", command, data || {})
                .done(function (resp) {
                    if (resp && resp.ok === false) {
                        self.lastFeedbackType("error");
                        self.lastFeedback(resp.error || "Operation failed");
                    } else if (onSuccess) {
                        onSuccess(resp);
                    }
                })
                .fail(function (xhr) {
                    var msg = "Request failed";
                    if (xhr && xhr.responseJSON && xhr.responseJSON.error) {
                        msg = xhr.responseJSON.error;
                    }
                    self.lastFeedbackType("error");
                    self.lastFeedback(msg);
                })
                .always(function () {
                    self.isBusy(false);
                });
        };

        self.refreshStatus = function () {
            self.isBusy(true);
            OctoPrint.simpleApiGet("printresume")
                .done(function (resp) {
                    self.applyPayload(resp);
                })
                .always(function () {
                    self.isBusy(false);
                });
        };

        self.scanLog = function () {
            self.callApi("scan_log", {}, function (resp) {
                self.applyPayload(resp);
                self.lastFeedbackType("success");
                self.lastFeedback("Found halted print in octoprint.log: " + (resp.checkpoint && resp.checkpoint.file_path));
                self.previewRecovery();
            });
        };

        self.keepWarm = function () {
            self.callApi("keep_warm", {
                bed_temp: self.bedTempOverride() === "" ? null : Number(self.bedTempOverride()),
                tool_temp: self.toolTempOverride() === "" ? (self.checkpointToolTemp() || null) : Number(self.toolTempOverride())
            }, function (resp) {
                self.lastFeedbackType("success");
                self.lastFeedback("Sent heater hold commands: " + (resp.commands || []).join(", "));
            });
        };

        self.dismissCheckpoint = function () {
            self.callApi("dismiss", {}, function (resp) {
                self.applyPayload(resp);
                self.previewResult(null);
                self.lastFeedback("");
            });
        };

        self.previewRecovery = function () {
            self.callApi("preview", self.buildRequestData(), function (resp) {
                self.previewResult(resp.result);
                self.lastFeedbackType("info");
                self.lastFeedback(
                    "Preview ready: Layer " + (resp.result.layer !== null ? resp.result.layer : "?") +
                    ", Z=" + resp.result.resume_z + "mm, line " + resp.result.resume_line +
                    " (" + resp.result.percent_remaining + "% remaining)."
                );
            });
        };

        self.generateRecovery = function (autoStart) {
            if (autoStart) {
                var ok = window.confirm(
                    "Start recovery print immediately?\n\n" +
                    "Confirm:\n" +
                    "1. Do NOT home Z manually (this file runs G28 X Y only).\n" +
                    "2. Manual Z Lift (" + self.manualZLiftMm() + " mm) matches any manual Z jog.\n" +
                    "3. Nozzle tip is clean of oozed blobs."
                );
                if (!ok) return;
            }
            self.callApi("generate", self.buildRequestData({ auto_select: true, auto_start: autoStart }), function (resp) {
                self.previewResult(resp.result);
                self.lastFeedbackType("success");
                self.lastFeedback(
                    (resp.started ? "Recovery print STARTED: " : "Recovery G-code saved & selected: ") +
                    resp.output_path
                );
                self.refreshStatus();
            });
        };

        self.onStartupComplete = function () {
            var s = self.settingsViewModel.settings.plugins.printresume;
            if (s) {
                if (s.default_mode) self.resumeMode(s.default_mode());
                if (s.default_z_clearance_mm) self.zClearanceMm(s.default_z_clearance_mm());
                if (s.default_prime_mm) self.primeMm(s.default_prime_mm());
            }
            self.refreshStatus();
        };

        self.onDataUpdaterPluginMessage = function (plugin, data) {
            if (plugin !== "printresume") return;
            var wasRecoverable = self.isRecoverable();
            self.applyPayload(data);
            if (!wasRecoverable && data && data.is_recoverable && typeof PNotify !== "undefined") {
                var cp = data.checkpoint || {};
                new PNotify({
                    title: "PrintResume: Crash Checkpoint Saved",
                    text: "Print halted at Z=" + (cp.z !== null ? Number(cp.z).toFixed(2) + "mm" : "?") +
                        ". Open the PrintResume tab to generate recovery G-code.",
                    type: "error",
                    hide: false
                });
            }
        };
    }

    OCTOPRINT_VIEWMODELS.push({
        construct: PrintResumeViewModel,
        dependencies: ["settingsViewModel"],
        elements: ["#tab_plugin_printresume"]
    });
});

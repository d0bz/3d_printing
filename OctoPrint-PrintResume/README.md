# OctoPrint-PrintResume

Crash, Power-Loss, and Thermal Runaway Print Recovery plugin for **OctoPrint**.

Continuously tracks live G-code execution (exact file position, `X/Y/Z/E/F`, extrusion mode `M82`/`M83`, fan speed, temperatures, `M201..M205` setup, and Marlin planner buffer `P#`) and generates a safe **XY-only-homing (`G28 X Y`)** recovery `.gcode` file in one click.

## Features

- **Real-time Checkpointing**: Tracks every sent G-code move and Marlin `ok N... P# B#` planner buffer response, flushing atomically to disk periodically and immediately on `Error`, `PrintFailed`, `PrintCancelled`, or `Disconnected`.
- **Safe XY-Only Recovery Header**:
  - Restores tool, bed/nozzle temps (`M140`/`M190`, `M104`/`M109`), extrusion mode (`M82`/`M83`), and accel/jerk settings.
  - Syncs `G92 Z<height>` (accounting for any manual Z lift or micro Z offset tweak), lifts safely above the part (`+10 mm` default), runs **`G28 X Y` only (NEVER `G28 Z`)**, restores `E` and fan speed (`M106`/`M107`), travels above the resume point, lowers back down, and continues verbatim.
- **4 Resume Modes**:
  1. **Smart (Planner Buffer Backoff + Feature Start)** *(default)* — backs up by the unexecuted moves still in Marlin's planner buffer and aligns cleanly to the nearest `;TYPE:` / travel boundary.
  2. **Exact Line** — resumes at the exact line minus optional backoff.
  3. **Restart Interrupted Layer** — resumes from `;LAYER:N`.
  4. **Skip to Next Layer** — resumes cleanly at `;LAYER:N+1`.
- **Auto Keep Bed Warm on Reconnect**: Automatically sends `M140 S<bed_temp>` when the printer reconnects after a recent crash so the part stays stuck to the bed while you intervene.
- **Fallback `octoprint.log` Scanner**: Can scan `~/.octoprint/logs/octoprint.log` to recover a print that halted even before the plugin was installed.

## Installation on OctoPi

```bash
~/oprint/bin/pip install -e ~/3d_printing/OctoPrint-PrintResume
sudo systemctl restart octoprint
```

*(Note: Wait until any active print finishes before restarting the `octoprint` service.)*

## Running Tests

```bash
cd OctoPrint-PrintResume
pytest -v
```

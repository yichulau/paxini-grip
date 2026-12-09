# Press-rig serial protocol (firmware 0.1.0)

USB serial at **115200 baud, 8N1**. Each command is one line ending in `\n` (a `\r` is ignored). Commands are case-insensitive, and arguments can be separated by spaces or commas.

## Coordinates
* `0 mm` = home, at the top of travel. **Positive mm = the probe moves down** into the sample.
* `PRESS`, `TPA` and `POKE` depths are **relative to the position when the command is sent**. `MOVE` is absolute.
* Soft limits are `0 … max_travel` (80 mm by default) once the rig is homed. Motion is refused until `HOME` (or `ZERO`) unless you send `SET require_home 0`.

## Commands
| Command | Effect | Reply |
|---|---|---|
| `HOME` | Fast seek up to the switch, back off 2 mm, slow re-seek, set 0, then park at 0.5 mm | `OK HOME` … `DONE HOME` |
| `MOVE <mm> [mm_s=5]` | Absolute move | `OK MOVE` … `DONE MOVE` |
| `PRESS <depth_mm> [mm_s=1] [hold_s=0]` | Down by `depth`, hold, back up to the start | `OK PRESS` … `DONE PRESS` |
| `TPA <depth_mm> <mm_s> [pause_s=5]` | Two press cycles (down, up, pause, down, up) | `OK TPA` … `DONE TPA` |
| `POKE [depth=10] [mm_s=5] [hold_s=2]` | Dough poke: down, hold, then a **slow 0.5 mm/s retract** | `OK POKE` … `DONE POKE` |
| `STICK [depth=2] [mm_s=0.5] [hold_s=0.1]` | Stickiness pull-off: press, hold, slow 4 mm retract | `OK STICK` … `DONE STICK` |
| `AACC [depth_mm=6.25] [pre_mm=2]` | Final-design firmness preset: from a park `pre` mm above the touched-off surface, travel pre + depth + 1 mm at **1.7 mm/s**, return. Host reads F at 25 % of the *measured* thickness (fitted contact) | `OK AACC` … `DONE AACC` |
| `GRIP <width_mm \| A<deg>> [force_limit_N]` | Servo gripper: ramp the jaws (≈30 °/s) toward a width or a raw angle. The limit is stored/echoed; the **host** enforces it from the board-2 fingertips | `OK GRIP angle=… limit_n=…` then `EV,…,GRIP_DONE` |
| `GHOLD` | Freeze the jaws at the current angle (host sends this at the force limit) | `OK GHOLD` |
| `RELEASE` | Open the jaws fully (also done automatically on E-stop) | `OK RELEASE` |
| `GRIP?` | Gripper state | `GRIP angle=… width_mm=… limit_n=…` |
| `POS?` | Position query | `POS <t_ms> <pos_mm> <phase> homed=<0/1>` |
| `STOP` | Immediate stop, which clears the sequence (always accepted) | `OK STOP` + `EV,…,STOPPED` |
| `SET <key> <value>` | Change a setting (only when idle) | `OK SET` + `CFG …` |
| `GET` | Print the settings | `CFG microsteps=… steps_per_mm=… …` |
| `ZERO` | Declare the current position 0 and homed (for a rig with no switch) | `OK ZERO` |
| `ENABLE` / `DISABLE` | Energise or release the motor | `OK …` |
| `VER?`, `HELP` | Info | `VER …`, `CMDS …` |

Motion commands are rejected with `ERR busy` while another sequence runs. Send `STOP` first.

### SET keys
`microsteps` (rescales steps/mm and keeps the physical position) · `steps_per_mm` · `accel` (mm/s², default 200) · `max_speed` (mm/s, default 20) · `max_travel` (mm, default 80) · `stream_hz` (1–500, default 100) · `invert_dir` (0/1) · `require_home` (0/1) · `stream_idle` (0/1: stream while idle too)

## Streaming output
While a sequence or homing is active, the firmware prints at `stream_hz`:

```
P,<t_ms>,<pos_mm>,<phase>,<seg>
P,123456,12.3450,D,0
```
* `t_ms`: `millis()` since boot. The host maps it to its own clock with a minimum-latency offset (`SerialRig._host_time`).
* `pos_mm`: commanded stepper position in mm, to 4 decimals. This is open-loop, so it's only valid as long as no steps are lost.
* `phase`: `I` idle · `H` homing · `M` move · `D` down · `U` up · `W` wait/hold · `E` E-stop.
* `seg`: segment index within the command. For `TPA`: `0 D`, `1 U`, `2 W`, `3 D`, `4 U`. For `PRESS` with a hold: `0 D`, `1 W`, `2 U`.

An extra `P` line is always sent at the exact end of each segment, so TPA turning points are captured. Events look like `EV,<t_ms>,<name>[,<info>]`, e.g. `EV,…,START,TPA`, `EV,…,SEG,3`, `EV,…,ESTOP`, `EV,…,LIMIT`.

Errors look like `ERR <message>`. On boot the firmware prints `READY paxini-grip-rig 0.1.0`, then a `CFG` line.

## Example
```
> HOME
OK HOME
EV,1532,START,HOME
P,1542,-0.0800,H,-1
...
DONE HOME
> MOVE 38 10
...
> TPA 12 1.7 5
OK TPA
EV,9001,START,TPA
EV,9001,SEG,0
P,9011,38.0170,D,0
...
DONE TPA
```

## Safety behaviour
* **E-stop** (GPIO33 opens): hard stop, driver disabled, `homed=0`, LED fast blink. Release the button, then `HOME`.
* **Home switch hit while moving up outside homing:** stop, `ERR limit switch hit, re-HOME`.
* Homing fails safe with `ERR HOME switch not found` after 100 mm of seeking.

## Build
```
pip install platformio
cd firmware
pio run                 # esp32dev (default)
pio run -e uno          # Arduino Uno
pio run -e esp32dev -t upload && pio device monitor -b 115200
```


## Gripper notes
* Servo signal: ESP32 GPIO13 (`-D PIN_SERVO`), Uno D11. `PIN_SERVO=-1` disables the gripper (`ERR no gripper`).
* Gripper commands run independently of the Z axis and are accepted while the press is idle or moving.
* Calibrate `GRIP_OPEN_DEG`, `GRIP_CLOSED_DEG`, `GRIP_MAX_WIDTH_MM` in `include/gripper.h` for your jaw kit.

## No-switch workflow (final design)
The final design can run without a home switch:
1. Jog the probe until the fingertips just clear the empty platform, then send `ZERO`. Position 0 is now "tips at platform height + clearance".
2. Better: `paxini-grip calibrate-platform` steps down until the tips touch the bare platform (≥ 0.1 N), stores that position as `platform_mm` (in `data/platform.json`) and backs off. Every sample's thickness is then `platform_mm − surface_mm` from the touch-off, which is used for 25 % strain.
3. Fit the home switch (¥3) anyway if you can: it lets the rig re-reference after a power cycle without re-calibrating.

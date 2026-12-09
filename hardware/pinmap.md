# Pin map

> GEN4 change: **none on the rig side.** Pins below drive the stepper only.
> Paxini GEN4 boards talk to the PC over USB (or UART→USB); they are **not** wired to the ESP32.
> See [img/wiring_gen4.png](img/wiring_gen4.png) and [shopping_list.md](shopping_list.md).

Pins are set per environment in `firmware/platformio.ini` (`-D PIN_...`). Change them there if you rewire.

## ESP32 DevKit V1 (default env `esp32dev`)

| Function | ESP32 pin | Connects to | Notes |
|---|---|---|---|
| STEP | GPIO25 | Driver STEP | 3.3 V logic is fine for TMC2209 and A4988 |
| DIR | GPIO26 | Driver DIR | `SET invert_dir 1` if the probe moves the wrong way |
| EN | GPIO27 | Driver EN | Active LOW (LOW = motor energised) |
| HOME limit | GPIO32 | Microswitch NO → GND | `INPUT_PULLUP`; pressed = LOW. Mount at the **top** of travel |
| E-stop sense | GPIO33 | E-stop 2nd NC contact → GND | `INPUT_PULLUP`; open circuit (pressed) = HIGH = stop. Set `-D PIN_ESTOP=-1` if you have no E-stop |
| Status LED | GPIO2 | LED + 330 Ω → GND | Onboard LED on most DevKits. Solid = homed and idle, slow blink = moving, fast blink = E-stop |
| Gripper servo | GPIO13 | Servo signal (orange) | Servo V+ from a **separate 6 V buck** (MG996R stalls ≈ 2.5 A); servo GND to common GND |
| Driver logic | 3V3 | Driver VIO | |
| Power | USB (from PC) **or** VIN 5 V from buck | | Don't feed VIN and USB at the same time unless your board has the USB diode |
| GND | GND | PSU GND, driver GND | **Common ground is mandatory** |

Avoid GPIO 0/2/12/15 for switches (boot straps); GPIO 34–39 have no internal pull-ups.

## Arduino Uno (env `uno`, CNC Shield V3 X-axis slot)

| Function | Uno pin | CNC shield label |
|---|---|---|
| STEP | D2 | X.STEP |
| DIR | D5 | X.DIR |
| EN | D8 | EN (shared by all axes) |
| HOME limit | D9 | X- / X+ endstop |
| E-stop sense | D10 | Y endstop (repurposed) |
| LED | D13 | onboard LED |
| Gripper servo | D11 | Z+ endstop pin (repurposed) |

The Uno defaults to 1/8 microstepping (200 steps/mm), because AVR AccelStepper tops out around 4 kHz step rate. Use `SET stream_hz 50` if you see stutter.

## Driver settings

| | TMC2209 (standalone STEP/DIR) | A4988 |
|---|---|---|
| Microstepping 1/16 | MS1 = HIGH, MS2 = HIGH (to VIO) | MS1 = MS2 = MS3 = HIGH |
| Microstepping 1/8 | MS1 = LOW, MS2 = LOW | MS1 = MS2 = HIGH, MS3 = LOW |
| Current | ≈ 0.8 A RMS for a 1.5 A NEMA17. On BTT V1.3 modules, Vref ≈ I_rms × 1.41. **Check your module's datasheet** | Vref = I_max × 8 × R_sense (Pololu R_s = 0.068 Ω → Vref ≈ 0.54 × I) |
| Motor supply | 4.75–29 V | 8–35 V |

If you change the jumpers, tell the firmware: `SET microsteps 8` (keeps the physical position).

Steps per mm = 200 full steps × microsteps ÷ 8 mm per rev. At 1/16 that's **400 steps/mm** (2.5 µm per microstep). At 1.7 mm/s that's 680 steps/s, which is easy.

## Paxini side (not wired to the microcontroller)

| Item | Connects to | Notes |
|---|---|---|
| 3 × DP-S2015-Elite fingertips | Module ports on the **PXSR-STDOTO4B** High-Speed Communication Board | Use the vendor cables. Note which board slot each fingertip lands in. It appears as a module name such as `Thumb-Tip` or `Index-Tip`. Pass `--modules` in left/centre/right order |
| PXSR-STDOTO4B | PC USB (CH340 USB-UART, 921600 baud) | **ASSUMPTION**: powered over USB. Confirm with Paxini whether it needs an external 5 V supply |

Run `paxini-grip list` to see both serial ports (rig and Paxini board).

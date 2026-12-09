// Press-rig configuration defaults. Pins are normally set per-env in
// platformio.ini; these #ifndef fallbacks keep the sketch buildable anywhere.
#pragma once

#ifndef PIN_STEP
#define PIN_STEP 25
#endif
#ifndef PIN_DIR
#define PIN_DIR 26
#endif
#ifndef PIN_EN
#define PIN_EN 27
#endif
#ifndef PIN_HOME
#define PIN_HOME 32          // limit switch, NO contact to GND, internal pull-up
#endif
#ifndef PIN_ESTOP
#define PIN_ESTOP -1         // -1 = no E-stop input. NC contact to GND; open = STOP
#endif
#ifndef PIN_LED
#define PIN_LED -1           // -1 = no status LED
#endif

// ---- Mechanics -------------------------------------------------------------
// Unchanged for GEN4: Paxini boards are USB-side only; this MCU only drives Z.
// Quick-kit default: NEMA17 + T8x8 slide module -> 400 steps/mm at 1/16.
// If your module is T8x4 (4 mm/rev), SET steps_per_mm 800 at runtime.
// Measure carriage hole pattern (20 vs 30 mm) before printing sensor_mount.scad.
// NEMA17 1.8 deg = 200 full steps/rev. T8 lead screw: 8 mm/rev (4-start, 2 mm pitch).
#define FULL_STEPS_PER_REV 200
#define LEAD_MM_PER_REV    8.0f
#ifndef DEFAULT_MICROSTEPS
#define DEFAULT_MICROSTEPS 16
#endif

// ---- Motion defaults (all runtime-adjustable via SET) -------------------------
#define DEFAULT_MAX_TRAVEL_MM   80.0f   // soft limit below home
#define DEFAULT_ACCEL_MM_S2     200.0f  // high accel -> near-constant test speed
#define DEFAULT_MAX_SPEED_MM_S  20.0f
#define HOME_FAST_MM_S          8.0f
#define HOME_SLOW_MM_S          1.0f
#define HOME_BACKOFF_MM         2.0f
#define HOME_MAX_SEEK_MM        (DEFAULT_MAX_TRAVEL_MM + 20.0f)

// POKE defaults: digital "baker's finger poke" on dough
#define POKE_DEPTH_MM   10.0f
#define POKE_SPEED_MM_S 5.0f
#define POKE_HOLD_S     2.0f
#define POKE_RETRACT_MM_S 0.5f  // slow retract: fingertip follows the dough spring-back

// Chen-Hoseney-style dough stickiness (position-controlled approximation).
// Published: contact force 0.4 N, trigger 0.05 N, contact 0.1 s, speed 0.5 mm/s, retract 4 mm.
// We approximate with a shallow press + short hold + fixed retract; host scores peak pull-off Fz.
#define STICK_DEPTH_MM      2.0f
#define STICK_SPEED_MM_S    0.5f
#define STICK_HOLD_S        0.1f
#define STICK_RETRACT_MM    4.0f
#define STICK_RETRACT_MM_S  0.5f

// AACC 74-09 firmness preset (final design, see docs/final_design.md):
// host parks the tip AACC_PRE_MM above the touched-off surface, then AACC travels
// pre + 25 % strain (6.25 mm on a 25 mm slice) + margin at 1.7 mm/s and returns.
#define AACC_PRE_MM       2.0f
#define AACC_DEPTH_MM     6.25f
#define AACC_MARGIN_MM    1.0f
#define AACC_SPEED_MM_S   1.7f

#define DEFAULT_STREAM_HZ 100   // position stream rate while active
#define SERIAL_BAUD 115200
#define FW_VERSION "paxini-grip-rig 0.1.0"

// Direction convention: +mm = probe moves DOWN into the sample, 0 = home (top).
// If your motor runs the wrong way, SET invert_dir 1 (or swap one coil pair).

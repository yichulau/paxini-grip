// Paxini-Grip press-rig firmware.
//
// Drives a NEMA17 + T8 lead screw (TMC2209 / A4988, STEP/DIR) that pushes a
// Paxini fingertip sensor into bread at a controlled depth and speed. The
// Paxini sensors are read by the PC directly; this firmware only supplies the
// DEPTH axis and streams timestamped positions so the host can sync force to
// depth.
//
// Protocol (115200 baud, '\n'-terminated, case-insensitive) — see
// firmware/PROTOCOL.md for the full spec:
//   HOME | MOVE <mm> <mm_s> | PRESS <depth> <mm_s> <hold_s>
//   TPA <depth> <mm_s> <pause_s> | POKE [depth mm_s hold_s]
//   STICK [depth mm_s hold_s] | AACC [depth_mm=6.25] [pre_mm=2] | POS? | STOP
//   GRIP <width_mm|Aangle> [force_limit_N] | GHOLD | RELEASE | GRIP?   (servo gripper)
//   SET <key> <value> | GET | ZERO | ENABLE | DISABLE | VER? | HELP
// Output lines:
//   P,<t_ms>,<pos_mm>,<phase>,<seg>   position stream while active
//   OK <cmd> | DONE <cmd> | ERR <msg> | EV,<t_ms>,<event>,...
//   POS <t_ms> <pos_mm> <phase> homed=<0|1>

#include <Arduino.h>
#include <AccelStepper.h>
#include "config.h"
#include "gripper.h"

Gripper gripper;

AccelStepper stepper(AccelStepper::DRIVER, PIN_STEP, PIN_DIR);

// ---- Runtime settings -------------------------------------------------------
struct Settings {
  int   microsteps   = DEFAULT_MICROSTEPS;
  float stepsPerMm   = FULL_STEPS_PER_REV * DEFAULT_MICROSTEPS / LEAD_MM_PER_REV;
  float accelMmS2    = DEFAULT_ACCEL_MM_S2;
  float maxSpeedMmS  = DEFAULT_MAX_SPEED_MM_S;
  float maxTravelMm  = DEFAULT_MAX_TRAVEL_MM;
  int   streamHz     = DEFAULT_STREAM_HZ;
  bool  invertDir    = false;
  bool  requireHome  = true;
  bool  streamIdle   = false;
} cfg;

// ---- Motion sequence: list of segments (move or dwell) ---------------------
enum SegType : uint8_t { SEG_MOVE, SEG_DWELL };
struct Segment {
  SegType type;
  float targetMm;
  float speedMmS;
  uint32_t dwellMs;
  char phase;  // D=down U=up W=wait/hold M=move
};

const uint8_t MAX_SEGS = 6;
Segment segs[MAX_SEGS];
uint8_t nSegs = 0, curSeg = 0;
bool seqActive = false;
uint32_t dwellStart = 0;
char seqName[8] = "";

enum HomeState : uint8_t { HOME_NONE, HOME_CLEAR, HOME_SEEK, HOME_BACKOFF, HOME_FINE };
HomeState homeState = HOME_NONE;
bool homed = false;
bool estopLatched = false;
uint32_t lastStreamMs = 0;

char lineBuf[96];
uint8_t lineLen = 0;

// ---- Helpers ---------------------------------------------------------------
long mmToSteps(float mm) { return lround(mm * cfg.stepsPerMm); }
float posMm() { return stepper.currentPosition() / cfg.stepsPerMm; }

bool homeSwitchPressed() { return digitalRead(PIN_HOME) == LOW; }

bool estopActive() {
#if PIN_ESTOP >= 0
  return digitalRead(PIN_ESTOP) == HIGH;  // NC to GND: open circuit = stop
#else
  return false;
#endif
}

void setLed(bool on) {
#if PIN_LED >= 0
  digitalWrite(PIN_LED, on ? HIGH : LOW);
#endif
}

void driverEnable(bool en) { digitalWrite(PIN_EN, en ? LOW : HIGH); }  // EN active-low

char currentPhase() {
  if (estopLatched) return 'E';
  if (homeState != HOME_NONE) return 'H';
  if (seqActive && curSeg < nSegs) return segs[curSeg].phase;
  return 'I';
}

void printPos(Print &out) { out.print(posMm(), 4); }

void streamLine() {
  Serial.print(F("P,"));
  Serial.print(millis());
  Serial.print(',');
  printPos(Serial);
  Serial.print(',');
  Serial.print(currentPhase());
  Serial.print(',');
  Serial.println(seqActive ? curSeg : -1);
}

void event(const char *name, const char *extra = nullptr) {
  Serial.print(F("EV,"));
  Serial.print(millis());
  Serial.print(',');
  Serial.print(name);
  if (extra) { Serial.print(','); Serial.print(extra); }
  Serial.println();
}

void hardStop() {
  stepper.setSpeed(0);
  stepper.moveTo(stepper.currentPosition());
  seqActive = false;
  nSegs = curSeg = 0;
  homeState = HOME_NONE;
}

void applyKinematics(float speedMmS) {
  if (speedMmS > cfg.maxSpeedMmS) speedMmS = cfg.maxSpeedMmS;
  stepper.setMaxSpeed(speedMmS * cfg.stepsPerMm);
  stepper.setAcceleration(cfg.accelMmS2 * cfg.stepsPerMm);
}

void startSegment(uint8_t i) {
  curSeg = i;
  Segment &s = segs[i];
  if (s.type == SEG_MOVE) {
    applyKinematics(s.speedMmS);
    stepper.moveTo(mmToSteps(s.targetMm));
  } else {
    dwellStart = millis();
  }
  char buf[8];
  snprintf(buf, sizeof(buf), "%u", i);
  event("SEG", buf);
}

bool targetOk(float mm, const char *&why) {
  if (estopLatched) { why = "estop latched (release + HOME)"; return false; }
  if (cfg.requireHome && !homed) { why = "not homed (send HOME or SET require_home 0)"; return false; }
  if (homed && (mm < -0.001f || mm > cfg.maxTravelMm + 0.001f)) { why = "target outside 0..max_travel"; return false; }
  return true;
}

void startSequence(const char *name) {
  strncpy(seqName, name, sizeof(seqName) - 1);
  seqName[sizeof(seqName) - 1] = 0;
  seqActive = true;
  driverEnable(true);
  event("START", seqName);
  startSegment(0);
}

void addMove(float target, float speed, char phase) {
  if (nSegs < MAX_SEGS) segs[nSegs++] = {SEG_MOVE, target, speed, 0, phase};
}
void addDwell(float seconds, char phase) {
  if (nSegs < MAX_SEGS) segs[nSegs++] = {SEG_DWELL, 0, 0, (uint32_t)(seconds * 1000.0f), phase};
}

// ---- Homing (non-blocking state machine) ------------------------------------
void startHoming() {
  hardStop();
  driverEnable(true);
  homed = false;
  applyKinematics(HOME_FAST_MM_S);
  event("START", "HOME");
  if (homeSwitchPressed()) {
    homeState = HOME_CLEAR;  // already on the switch: back off first
    stepper.move(mmToSteps(HOME_BACKOFF_MM * 2));
  } else {
    homeState = HOME_SEEK;
    stepper.setSpeed(-HOME_FAST_MM_S * cfg.stepsPerMm);
  }
}

void serviceHoming() {
  switch (homeState) {
    case HOME_CLEAR:
      stepper.run();
      if (stepper.distanceToGo() == 0) {
        if (homeSwitchPressed()) { hardStop(); Serial.println(F("ERR HOME switch stuck closed")); return; }
        homeState = HOME_SEEK;
        stepper.setSpeed(-HOME_FAST_MM_S * cfg.stepsPerMm);
      }
      break;
    case HOME_SEEK:
      if (homeSwitchPressed()) {
        stepper.setCurrentPosition(0);
        applyKinematics(HOME_FAST_MM_S);
        stepper.moveTo(mmToSteps(HOME_BACKOFF_MM));
        homeState = HOME_BACKOFF;
      } else if (-posMm() > HOME_MAX_SEEK_MM) {
        hardStop();
        Serial.println(F("ERR HOME switch not found"));
      } else {
        stepper.runSpeed();
      }
      break;
    case HOME_BACKOFF:
      stepper.run();
      if (stepper.distanceToGo() == 0) {
        homeState = HOME_FINE;
        stepper.setSpeed(-HOME_SLOW_MM_S * cfg.stepsPerMm);
      }
      break;
    case HOME_FINE:
      if (homeSwitchPressed()) {
        stepper.setCurrentPosition(0);
        homeState = HOME_NONE;
        homed = true;
        // Park just off the switch so it is released during tests.
        nSegs = 0;
        addMove(0.5f, HOME_FAST_MM_S, 'M');
        strcpy(seqName, "HOME");
        seqActive = true;
        startSegment(0);
      } else if (-posMm() > HOME_BACKOFF_MM * 3) {
        hardStop();
        Serial.println(F("ERR HOME fine seek failed"));
      } else {
        stepper.runSpeed();
      }
      break;
    default:
      break;
  }
}

// ---- Sequence service ------------------------------------------------------
void serviceSequence() {
  if (!seqActive) return;
  Segment &s = segs[curSeg];
  bool segDone = false;
  if (s.type == SEG_MOVE) {
    stepper.run();
    segDone = stepper.distanceToGo() == 0;
    // Safety: hitting the home switch while travelling up outside homing.
    if (!segDone && homeSwitchPressed() && stepper.distanceToGo() < 0) {
      hardStop();
      homed = false;
      event("LIMIT", "home switch hit");
      Serial.println(F("ERR limit switch hit, re-HOME"));
      return;
    }
  } else {
    segDone = (millis() - dwellStart) >= s.dwellMs;
  }
  if (segDone) {
    streamLine();  // exact end-of-segment sample (turning points matter for TPA)
    if (curSeg + 1 < nSegs) {
      startSegment(curSeg + 1);
    } else {
      seqActive = false;
      nSegs = 0;
      Serial.print(F("DONE "));
      Serial.println(seqName);
    }
  }
}

// ---- Command parsing -------------------------------------------------------
void upcase(char *s) { for (; *s; ++s) *s = toupper(*s); }

void printSettings() {
  Serial.print(F("CFG microsteps=")); Serial.print(cfg.microsteps);
  Serial.print(F(" steps_per_mm=")); Serial.print(cfg.stepsPerMm, 3);
  Serial.print(F(" accel=")); Serial.print(cfg.accelMmS2, 1);
  Serial.print(F(" max_speed=")); Serial.print(cfg.maxSpeedMmS, 1);
  Serial.print(F(" max_travel=")); Serial.print(cfg.maxTravelMm, 1);
  Serial.print(F(" stream_hz=")); Serial.print(cfg.streamHz);
  Serial.print(F(" invert_dir=")); Serial.print(cfg.invertDir);
  Serial.print(F(" require_home=")); Serial.print(cfg.requireHome);
  Serial.print(F(" stream_idle=")); Serial.println(cfg.streamIdle);
}

void printPosReply() {
  Serial.print(F("POS "));
  Serial.print(millis());
  Serial.print(' ');
  printPos(Serial);
  Serial.print(' ');
  Serial.print(currentPhase());
  Serial.print(F(" homed="));
  Serial.println(homed ? 1 : 0);
}

void handleSet(char *key, char *val) {
  if (!key || !val) { Serial.println(F("ERR SET <key> <value>")); return; }
  if (seqActive || homeState != HOME_NONE) { Serial.println(F("ERR busy")); return; }
  float v = atof(val);
  if (!strcmp(key, "MICROSTEPS")) {
    // Keep physical position: rescale current step count.
    float mm = posMm();
    cfg.microsteps = (int)v;
    cfg.stepsPerMm = FULL_STEPS_PER_REV * cfg.microsteps / LEAD_MM_PER_REV;
    stepper.setCurrentPosition(mmToSteps(mm));
  } else if (!strcmp(key, "STEPS_PER_MM")) {
    float mm = posMm();
    cfg.stepsPerMm = v;
    stepper.setCurrentPosition(mmToSteps(mm));
  } else if (!strcmp(key, "ACCEL")) cfg.accelMmS2 = v;
  else if (!strcmp(key, "MAX_SPEED")) cfg.maxSpeedMmS = v;
  else if (!strcmp(key, "MAX_TRAVEL")) cfg.maxTravelMm = v;
  else if (!strcmp(key, "STREAM_HZ")) cfg.streamHz = constrain((int)v, 1, 500);
  else if (!strcmp(key, "INVERT_DIR")) { cfg.invertDir = v != 0; stepper.setPinsInverted(cfg.invertDir, false, false); }
  else if (!strcmp(key, "REQUIRE_HOME")) cfg.requireHome = v != 0;
  else if (!strcmp(key, "STREAM_IDLE")) cfg.streamIdle = v != 0;
  else { Serial.println(F("ERR unknown key")); return; }
  Serial.println(F("OK SET"));
  printSettings();
}

void handleLine(char *line) {
  upcase(line);
  char *cmd = strtok(line, " \t,");
  if (!cmd) return;
  char *a1 = strtok(nullptr, " \t,");
  char *a2 = strtok(nullptr, " \t,");
  char *a3 = strtok(nullptr, " \t,");
  const char *why = nullptr;

  if (!strcmp(cmd, "STOP")) {
    hardStop();
    Serial.println(F("OK STOP"));
    event("STOPPED");
    return;
  }
  if (!strcmp(cmd, "POS?")) { printPosReply(); return; }
  if (!strcmp(cmd, "VER?")) { Serial.print(F("VER ")); Serial.println(FW_VERSION); return; }
  if (!strcmp(cmd, "GET")) { printSettings(); return; }
  if (!strcmp(cmd, "HELP")) {
    Serial.println(F("CMDS HOME|MOVE mm mm_s|PRESS depth mm_s hold_s|TPA depth mm_s pause_s|POKE [depth mm_s hold_s]|STICK [depth mm_s hold_s]|AACC [depth pre]|GRIP width_mm|Adeg [limit_N]|GHOLD|RELEASE|GRIP?|POS?|STOP|SET key val|GET|ZERO|ENABLE|DISABLE|VER?"));
    return;
  }
  if (!strcmp(cmd, "SET")) { handleSet(a1, a2); return; }

  // Gripper commands run independently of the Z axis (gripper sits on the platform).
  if (!strcmp(cmd, "GRIP?")) {
    Serial.print(F("GRIP angle=")); Serial.print(gripper.angle(), 1);
    Serial.print(F(" width_mm=")); Serial.print(gripper.widthMm(), 1);
    Serial.print(F(" limit_n=")); Serial.println(gripper.limit(), 2);
    return;
  }
  if (!strcmp(cmd, "GRIP") || !strcmp(cmd, "GHOLD") || !strcmp(cmd, "RELEASE")) {
    if (!gripper.fitted()) { Serial.println(F("ERR no gripper (PIN_SERVO=-1)")); return; }
    if (estopLatched) { Serial.println(F("ERR ESTOP latched")); return; }
    if (!strcmp(cmd, "GHOLD")) { gripper.hold(); Serial.println(F("OK GHOLD")); event("GRIP_HELD"); return; }
    if (!strcmp(cmd, "RELEASE")) { gripper.release(); Serial.println(F("OK RELEASE")); return; }
    if (!a1) { Serial.println(F("ERR usage: GRIP <width_mm|Aangle> [force_limit_N]")); return; }
    float deg = (a1[0] == 'A') ? constrain(atof(a1 + 1), 0.0f, 180.0f) : Gripper::widthToDeg(atof(a1));
    float lim = a2 ? atof(a2) : 0.0f;
    gripper.grip(deg, lim);
    Serial.print(F("OK GRIP angle=")); Serial.print(deg, 1);
    Serial.print(F(" limit_n=")); Serial.println(lim, 2);
    return;
  }

  if (seqActive || homeState != HOME_NONE) { Serial.println(F("ERR busy (send STOP first)")); return; }

  if (!strcmp(cmd, "HOME")) {
    if (estopActive()) { Serial.println(F("ERR estop active")); return; }
    estopLatched = false;
    Serial.println(F("OK HOME"));
    startHoming();
    return;
  }
  if (!strcmp(cmd, "ZERO")) {  // declare current position as home without a switch
    stepper.setCurrentPosition(0);
    homed = true;
    estopLatched = false;
    Serial.println(F("OK ZERO"));
    return;
  }
  if (!strcmp(cmd, "ENABLE")) { driverEnable(true); Serial.println(F("OK ENABLE")); return; }
  if (!strcmp(cmd, "DISABLE")) { driverEnable(false); Serial.println(F("OK DISABLE")); return; }

  float start = posMm();
  nSegs = 0;
  if (!strcmp(cmd, "MOVE")) {
    if (!a1) { Serial.println(F("ERR MOVE <mm> <mm_s>")); return; }
    float target = atof(a1), v = a2 ? atof(a2) : 5.0f;
    if (v <= 0 || !targetOk(target, why)) { Serial.print(F("ERR ")); Serial.println(why ? why : "bad speed"); return; }
    addMove(target, v, 'M');
  } else if (!strcmp(cmd, "PRESS") || !strcmp(cmd, "POKE") || !strcmp(cmd, "STICK") || !strcmp(cmd, "AACC")) {
    bool poke = !strcmp(cmd, "POKE");
    bool stick = !strcmp(cmd, "STICK");
    bool aacc = !strcmp(cmd, "AACC");  // AACC [depth=6.25] [pre=2] : travel pre+depth+margin at 1.7 mm/s
    float d = aacc ? (a2 ? atof(a2) : AACC_PRE_MM) + (a1 ? atof(a1) : AACC_DEPTH_MM) + AACC_MARGIN_MM
                   : a1 ? atof(a1) : (stick ? STICK_DEPTH_MM : poke ? POKE_DEPTH_MM : -1);
    if (aacc) { a2 = nullptr; a3 = nullptr; }
    float v = aacc ? AACC_SPEED_MM_S : a2 ? atof(a2) : (stick ? STICK_SPEED_MM_S : poke ? POKE_SPEED_MM_S : 1.0f);
    float hold = a3 ? atof(a3) : (stick ? STICK_HOLD_S : poke ? POKE_HOLD_S : 0.0f);
    if (d <= 0 || v <= 0 || hold < 0) {
      Serial.print(F("ERR "));
      Serial.println(stick ? "STICK [depth mm_s hold_s]" : poke ? "POKE [depth mm_s hold_s]" : "PRESS <depth_mm> <mm_s> <hold_s>");
      return;
    }
    if (!targetOk(start + d, why)) { Serial.print(F("ERR ")); Serial.println(why); return; }
    addMove(start + d, v, 'D');
    if (hold > 0) addDwell(hold, 'W');
    // STICK/POKE retract slowly so the host can score adhesion / spring-back on the upstroke.
    // STICK: after a short hold, retract at least STICK_RETRACT_MM (4 mm) toward home at 0.5 mm/s,
    // then finish to the start height (Chen-Hoseney-style pull-off window).
    float up_v = stick ? STICK_RETRACT_MM_S : poke ? POKE_RETRACT_MM_S : v;
    if (stick) {
      float mid = start + d - STICK_RETRACT_MM;
      if (mid < 0) mid = 0;
      if (mid < start + d - 0.05f) addMove(mid, up_v, 'U');
    }
    addMove(start, up_v, 'U');
  } else if (!strcmp(cmd, "TPA")) {
    if (!a1 || !a2) { Serial.println(F("ERR TPA <depth_mm> <mm_s> <pause_s>")); return; }
    float d = atof(a1), v = atof(a2), pause = a3 ? atof(a3) : 5.0f;
    if (d <= 0 || v <= 0 || pause < 0) { Serial.println(F("ERR TPA bad args")); return; }
    if (!targetOk(start + d, why)) { Serial.print(F("ERR ")); Serial.println(why); return; }
    addMove(start + d, v, 'D');
    addMove(start, v, 'U');
    addDwell(pause, 'W');
    addMove(start + d, v, 'D');
    addMove(start, v, 'U');
  } else {
    Serial.println(F("ERR unknown command (HELP)"));
    return;
  }
  Serial.print(F("OK "));
  Serial.println(cmd);
  startSequence(cmd);
}

void serviceSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = 0;
      if (lineLen) handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
}

void serviceLed() {
  uint32_t t = millis();
  if (estopLatched) setLed((t / 100) % 2);
  else if (seqActive || homeState != HOME_NONE) setLed((t / 250) % 2);
  else setLed(homed);
}

// ---- Arduino entry points ----------------------------------------------------
void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(PIN_EN, OUTPUT);
  pinMode(PIN_HOME, INPUT_PULLUP);
#if PIN_ESTOP >= 0
  pinMode(PIN_ESTOP, INPUT_PULLUP);
#endif
#if PIN_LED >= 0
  pinMode(PIN_LED, OUTPUT);
#endif
  driverEnable(true);
  stepper.setMinPulseWidth(3);  // TMC2209/A4988 need >=1-2 us
  applyKinematics(5.0f);
  gripper.begin();
  delay(50);
  Serial.print(F("READY "));
  Serial.println(FW_VERSION);
  printSettings();
}

void loop() {
  if (estopActive() && !estopLatched) {
    hardStop();
    gripper.release();  // E-stop opens the jaws
    driverEnable(false);
    estopLatched = true;
    homed = false;
    event("ESTOP");
    Serial.println(F("ERR ESTOP pressed: motion halted, driver disabled"));
  }

  serviceSerial();
  if (homeState != HOME_NONE) serviceHoming();
  else serviceSequence();

  uint32_t now = millis();
  bool active = seqActive || homeState != HOME_NONE;
  if ((active || cfg.streamIdle) && now - lastStreamMs >= (uint32_t)(1000 / cfg.streamHz)) {
    lastStreamMs = now;
    streamLine();
  }
  if (gripper.update()) event("GRIP_DONE");
  serviceLed();
}

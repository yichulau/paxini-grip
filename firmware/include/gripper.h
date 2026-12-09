// Servo pinch gripper (board 2 fingertips). Hobby servo (MG996R / SG90) on a
// parallel-jaw kit (Taobao 舵机夹爪 / 平行夹爪).
//
// Commands (see firmware/PROTOCOL.md):
//   GRIP <width_mm | Aangle> [force_limit_N]  close toward target, ramped
//   GHOLD                                      freeze at the current angle (host sends this
//                                              when board-2 Fz reaches force_limit_N)
//   RELEASE                                    open fully
//   GRIP?                                      report angle / width / limit
// The servo has no force feedback: the force limit is enforced by the host
// reading the two board-2 fingertips (paxini_grip/gripper.py). Firmware only
// stores it, echoes it, and ramps slowly so the host can stop in time.
#pragma once
#include <Arduino.h>

#ifndef PIN_SERVO
#define PIN_SERVO -1          // -1 = no gripper fitted
#endif
#ifndef GRIP_OPEN_DEG
#define GRIP_OPEN_DEG 20      // ASSUMPTION: servo angle with jaws fully open
#endif
#ifndef GRIP_CLOSED_DEG
#define GRIP_CLOSED_DEG 160   // ASSUMPTION: servo angle with jaws touching
#endif
#ifndef GRIP_MAX_WIDTH_MM
#define GRIP_MAX_WIDTH_MM 60.0f  // ASSUMPTION: jaw opening at GRIP_OPEN_DEG (measure the kit)
#endif
#ifndef GRIP_DEG_PER_S
#define GRIP_DEG_PER_S 30.0f  // slow ramp: ~2 mm/s jaw speed on a 60 mm kit
#endif

#if defined(RIG_BOARD_UNO)
#include <Servo.h>
#endif

class Gripper {
 public:
  void begin() {
    if (PIN_SERVO < 0) return;
#if defined(RIG_BOARD_UNO)
    servo_.attach(PIN_SERVO);
#else
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(PIN_SERVO, 50, 16);
#else
    ledcSetup(kCh, 50, 16);
    ledcAttachPin(PIN_SERVO, kCh);
#endif
#endif
    angle_ = target_ = GRIP_OPEN_DEG;
    write(angle_);
  }
  bool fitted() const { return PIN_SERVO >= 0; }
  static float widthToDeg(float mm) {
    mm = constrain(mm, 0.0f, GRIP_MAX_WIDTH_MM);
    return GRIP_CLOSED_DEG + (GRIP_OPEN_DEG - GRIP_CLOSED_DEG) * (mm / GRIP_MAX_WIDTH_MM);
  }
  float widthMm() const {
    return GRIP_MAX_WIDTH_MM * (angle_ - GRIP_CLOSED_DEG) / float(GRIP_OPEN_DEG - GRIP_CLOSED_DEG);
  }
  void grip(float deg, float limitN) { target_ = deg; limitN_ = limitN; lastMs_ = millis(); }
  void hold() { target_ = angle_; }
  void release() { target_ = GRIP_OPEN_DEG; lastMs_ = millis(); }
  bool moving() const { return fabsf(target_ - angle_) > 0.05f; }
  float angle() const { return angle_; }
  float limit() const { return limitN_; }
  // call every loop(); returns true on the tick the ramp finishes
  bool update() {
    if (!fitted() || !moving()) return false;
    uint32_t now = millis();
    float step = GRIP_DEG_PER_S * (now - lastMs_) / 1000.0f;
    lastMs_ = now;
    if (step <= 0) return false;
    float d = target_ - angle_;
    angle_ += (fabsf(d) <= step) ? d : (d > 0 ? step : -step);
    write(angle_);
    return !moving();
  }

 private:
  static const int kCh = 4;
  float angle_ = GRIP_OPEN_DEG, target_ = GRIP_OPEN_DEG, limitN_ = 0;
  uint32_t lastMs_ = 0;
#if defined(RIG_BOARD_UNO)
  Servo servo_;
#endif
  void write(float deg) {
#if defined(RIG_BOARD_UNO)
    servo_.write((int)deg);
#else
    // 500-2500 us pulse over 0-180 deg at 50 Hz, 16-bit duty
    uint32_t us = 500 + (uint32_t)(deg * 2000.0f / 180.0f);
    uint32_t duty = us * 65535UL / 20000UL;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(PIN_SERVO, duty);
#else
    ledcWrite(kCh, duty);
#endif
#endif
  }
};

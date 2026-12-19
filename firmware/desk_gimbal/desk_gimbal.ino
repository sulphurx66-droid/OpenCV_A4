#include <Servo.h>
#include <stdlib.h>
#include <string.h>

const uint8_t kYawPin = 9;
const uint8_t kPitchPin = 10;
const uint8_t kLaserPin = 6;  // IRF520 module SIG -> D6, active HIGH.
const uint16_t kWatchdogMs = 1500;
const uint8_t kPulsePeriodMs = 20;
const int kMinAngle = 450;
const int kMaxAngle = 1350;
// Motion profile in 0.1 degree units, one step per 20 ms tick:
// top speed 10 units/tick = 50 deg/s, acceleration 1.5 units/tick^2 =
// 375 deg/s^2.  The old fixed 1.2 deg/tick jump started and stopped at full
// speed (infinite jerk); easing in and out keeps large scans from jolting
// the bracket and the camera.  Keep these in sync with control.slew_time().
const float kMaxSpeed = 10.0f;
const float kAccel = 1.5f;

Servo yawServo, pitchServo;
int yaw = 900, pitch = 900, wantedYaw = 900, wantedPitch = 900;
float yawSpeed = 0.0f, pitchSpeed = 0.0f;
bool armed = false, attached = false, laserOn = false;
uint8_t laserBrightness = 255;  // D6 PWM duty (1..255), B command below
unsigned long lastRx = 0, lastPulse = 0;
char line[40];
uint8_t used = 0;
bool overflow = false;

int toPulse(int angle) {
  // Initial settings only. Confirm each servo's pulse-to-motion behaviour with no optical output.
  return 500 + (2000L * angle + 900) / 1800;
}

void applyLaser() {
  // D6 is an OC0A PWM pin on the Uno: 0/255 are constant LOW/HIGH, values
  // in between dim the laser module through the IRF520 gate (~976 Hz).
  analogWrite(kLaserPin, laserOn ? laserBrightness : 0);
}

void setLaser(bool on) {
  // Interlock: the beam may only be switched on while the servos are armed.
  // Stopping (S), a watchdog timeout or a board reset always leaves it off.
  laserOn = on && armed;
  applyLaser();
}

void hold() {
  wantedYaw = yaw;
  wantedPitch = pitch;
  yawSpeed = 0.0f;
  pitchSpeed = 0.0f;
  armed = false;
  setLaser(false);
}

// One axis of a trapezoidal/triangular velocity profile in 0.1 degree units.
// Speed ramps up at kAccel, cruises at kMaxSpeed and starts braking at the
// point from which the remaining distance can still be covered while
// decelerating at kAccel, so every move lands on the target without an
// abrupt stop.
void stepAxis(int &pos, int target, float &speed) {
  const int error = target - pos;
  if (error == 0) {
    speed = 0.0f;
    return;
  }
  const float dir = error > 0 ? 1.0f : -1.0f;
  const float dist = static_cast<float>(error > 0 ? error : -error);
  float desired = sqrtf(2.0f * kAccel * dist);
  if (desired > kMaxSpeed) desired = kMaxSpeed;
  desired *= dir;
  float dv = desired - speed;
  if (dv > kAccel) dv = kAccel;
  if (dv < -kAccel) dv = -kAccel;
  speed += dv;
  float step = speed;
  if (dir > 0.0f && step > dist) step = dist;
  if (dir < 0.0f && step < -dist) step = -dist;
  int delta = static_cast<int>(step >= 0.0f ? step + 0.5f : step - 0.5f);
  // Never move away from the target while a reversal is being braked out.
  if (dir > 0.0f) {
    if (delta < 0) delta = 0;
    if (delta > error) delta = error;
  } else {
    if (delta > 0) delta = 0;
    if (delta < error) delta = error;
  }
  pos += delta;
  if (pos == target) speed = 0.0f;
}

bool parseUnsigned(const char *word, long &output) {
  if (word == nullptr || *word == '\0' || strlen(word) > 4) return false;
  for (const char *c = word; *c; ++c) {
    if (*c < '0' || *c > '9') return false;
  }
  output = strtol(word, nullptr, 10);
  return true;
}

void processLine() {
  if (strcmp(line, "S") == 0) {
    hold();
    Serial.println(F("STOP"));
    return;
  }
  if (strcmp(line, "ARM") == 0) {
    if (!attached) {
      yawServo.writeMicroseconds(toPulse(yaw));
      pitchServo.writeMicroseconds(toPulse(pitch));
      yawServo.attach(kYawPin, 1000, 2000);
      pitchServo.attach(kPitchPin, 1000, 2000);
      attached = true;
    }
    lastRx = millis();
    armed = true;
    setLaser(false);  // Arming never turns the beam on by itself; use L 1 / L.
    Serial.println(F("READY"));
    return;
  }
  if (!armed) {
    Serial.println(F("ERR DISARMED"));
    return;
  }
  if (strcmp(line, "H") == 0) {
    lastRx = millis();
    Serial.println(F("OK"));
    return;
  }
  if (line[0] == 'L' && (line[1] == '\0' ||
      (line[1] == ' ' && (line[2] == '0' || line[2] == '1') && line[3] == '\0'))) {
    // L toggles, L 1 turns on, L 0 turns off. Armed only (checked above).
    setLaser(line[1] == '\0' ? !laserOn : line[2] == '1');
    lastRx = millis();
    Serial.println(laserOn ? F("LASER 1") : F("LASER 0"));
    return;
  }
  if (strcmp(line, "B") == 0) {
    // B queries the stored PWM brightness without changing the beam.
    lastRx = millis();
    Serial.print(F("BRIGHT "));
    Serial.println(laserBrightness);
    return;
  }
  if (line[0] == 'B' && line[1] == ' ') {
    // B <1..255> sets the PWM duty; takes effect immediately if L is on.
    long value = 0;
    if (!parseUnsigned(line + 2, value) || value < 1 || value > 255) {
      Serial.println(F("ERR RANGE"));
      return;
    }
    laserBrightness = static_cast<uint8_t>(value);
    applyLaser();
    lastRx = millis();
    Serial.print(F("BRIGHT "));
    Serial.println(laserBrightness);
    return;
  }
  char *command = strtok(line, " ");
  long id, y, p;
  if (command == nullptr || strcmp(command, "M") != 0 ||
      !parseUnsigned(strtok(nullptr, " "), id) ||
      !parseUnsigned(strtok(nullptr, " "), y) ||
      !parseUnsigned(strtok(nullptr, " "), p) || strtok(nullptr, " ") != nullptr) {
    Serial.println(F("ERR FORMAT"));
    return;
  }
  if (y < kMinAngle || y > kMaxAngle || p < kMinAngle || p > kMaxAngle) {
    Serial.println(F("ERR RANGE"));
    return;
  }
  wantedYaw = y;
  wantedPitch = p;
  lastRx = millis();
  Serial.print(F("ACK "));
  Serial.println(id);
}

void setup() {
  // Keep the IRF520 gate low before D6 becomes an output so the laser is off
  // at power-up, after a reset and whenever the sketch is not armed.
  digitalWrite(kLaserPin, LOW);
  pinMode(kLaserPin, OUTPUT);
  analogWrite(kLaserPin, 0);
  Serial.begin(115200);
}

void loop() {
  unsigned long now = millis();
  if (armed && now - lastRx > kWatchdogMs) {
    hold();
  }
  for (uint8_t count = 0; count < 48 && Serial.available(); ++count) {
    const char byte = Serial.read();
    if (byte == '\n') {
      if (overflow) {
        Serial.println(F("ERR LENGTH"));
      } else if (used) {
        line[used] = '\0';
        processLine();
      }
      used = 0;
      overflow = false;
    } else if (byte != '\r') {
      if (byte < 32 || byte > 126 || used >= sizeof(line)-1) {
        overflow = true;
      } else if (!overflow) {
        line[used++] = byte;
      }
    }
  }
  now = millis();
  if (attached && now - lastPulse >= kPulsePeriodMs) {
    lastPulse = now;
    stepAxis(yaw, wantedYaw, yawSpeed);
    stepAxis(pitch, wantedPitch, pitchSpeed);
    yawServo.writeMicroseconds(toPulse(yaw));
    pitchServo.writeMicroseconds(toPulse(pitch));
  }
}

// ChessBot Controller - 5-Bar Parallel SCARA Inverse Kinematics + Z-Axis + Gripper Servo + Endstops (ESP32)
// Serial interface: 115200 baud, newline-terminated ASCII commands.
//
// Hardware pinout (TMC2209 V2.0 standalone drivers, gripper servo & limit switches):
//   mot_L      -> DIR: G19, STEP: G18 (1/64 microstepping: MS1 open, MS2 = 3.3V | 16T->100T reduction)
//   mot_R      -> DIR: G25, STEP: G32 (1/64 microstepping: MS1 open, MS2 = 3.3V | 16T->100T reduction)
//   mot_Z      -> DIR: G17, STEP: G5  (1/8 microstepping:  MS1 & MS2 open       | T8 leadscrew)
//   servo      -> PWM: G16            (Miuzei 25 kg 270 deg, 500..2500 us @ 50 Hz, 6.0V)
//   endstop_Z  -> SIG: G34            (ESP32 input-only pin; uses external pull-up on endstop PCB)
//   endstop_XY -> SIG: G35            (ESP32 input-only pin; uses external pull-up on endstop PCB)
//   (Note: on final PCB v1.4 END_XY is routed to G34 and END_Z to G35 -> swap constants below on PCB.)
//
// Supported Serial commands:
//   - Homing & Endstops : homing (XY + Z) | homexy (G35 only) | homez (G34 only)
//                         endstop / e (live G34/G35 state) | forcehome (bench override without switches)
//   - Chessboard square : a1 .. h8 (e.g. a8, e4, h1)
//   - Special positions : home (0, 0), cemetery (176, 152.3)
//   - Direct XY coords  : x,y in mm (e.g. 0,0 or -32.5,140)
//   - Z-axis relative   : z+10 (up 10 mm), z-10 (down 10 mm)
//   - Z-axis absolute   : z0, z20 (absolute height above Z=0 in mm)
//   - Z max speed       : zf 4000 (runtime max Z step frequency in Hz, 600..15000)
//   - Gripper servo     : s135 / s 135 / servo 135 (0..270 deg) | soff (disable PWM torque)
//   - Status / Help     : pos / ? | help

#include <Arduino.h>
#include <math.h>

// ---------------- Motor, Servo & Endstop Pin Definitions ----------------
constexpr int DIR_PIN_L      = 19;
constexpr int STEP_PIN_L     = 18;
constexpr int DIR_PIN_R      = 25;
constexpr int STEP_PIN_R     = 32;
constexpr int DIR_PIN_Z      = 17;
constexpr int STEP_PIN_Z     = 5;
constexpr int SERVO_PIN      = 16;

// Limit switches (GPIO 34 & 35 on ESP32 are input-only and lack internal INPUT_PULLUP!)
constexpr int ENDSTOP_Z_PIN  = 34; // Lower Z-axis limit switch
constexpr int ENDSTOP_XY_PIN = 35; // XY home docking switch on the 2020 aluminum extrusion

// Active polarity of 3-pin endstop modules (onboard pull-up pulls SIG HIGH when open, LOW when pressed)
constexpr bool ENDSTOP_Z_ACTIVE_LOW  = true;
constexpr bool ENDSTOP_XY_ACTIVE_LOW = true;

// Homing & gentle docking parameters
constexpr long   HOME_Z_FAST_FREQ_HZ   = 1200;  // Initial downward Z homing search speed (step/s)
constexpr long   HOME_Z_SLOW_FREQ_HZ   = 400;   // Second precision touch speed on Z (step/s)
constexpr double HOME_Z_BACKOFF_MM     = 3.0;   // Lift distance between 1st and 2nd Z touch (mm)
constexpr double HOME_Z_MAX_TRAVEL_MM  = 220.0; // Safety travel limit for Z homing (mm)

constexpr long   HOME_XY_FAST_FREQ_HZ  = 1200;  // Initial XY homing approach toward 2020 rail (step/s)
constexpr long   HOME_XY_SLOW_FREQ_HZ  = 400;   // Second precision touch speed on G35 (step/s)
constexpr double HOME_XY_BACKOFF_DEG   = 2.0;   // Forward release between 1st and 2nd XY touch (arm deg)
constexpr double HOME_XY_MAX_DEG       = 60.0;  // Safety angular limit for XY homing (arm deg)
constexpr long   HOME_DOCK_FREQ_HZ     = 2800;  // Gentle straight-in docking speed from (0, 30mm) -> (0, 0)
constexpr double HOME_REZERO_CREEP_DEG = 8.0;   // Extra slow backward creep on 'home' to confirm G35 click
constexpr long   HOME_REZERO_FREQ_HZ   = 650;   // Creep speed while re-confirming G35 on return to home

// Gripper servo PWM timing (Miuzei 25 kg 270 deg: 500..2500 us pulse at 50 Hz / 20 ms period)
constexpr int    SERVO_PWM_FREQ_HZ   = 50;
constexpr int    SERVO_PWM_RES_BITS  = 16;
constexpr int    SERVO_LEDC_CHANNEL  = 0;
constexpr int    SERVO_MIN_US        = 500;
constexpr int    SERVO_MAX_US        = 2500;
constexpr double SERVO_MAX_DEG       = 270.0;

// ---------------- Stepper & Mechanical Parameters ----------------
constexpr int FULL_STEPS_PER_REV = 200; // NEMA17 17HS19: 1.8 deg per full step
constexpr int MICROSTEPPING_L    = 64;  // TMC2209 standalone: MS1 open, MS2 = 3.3V -> 1/64
constexpr int MICROSTEPPING_R    = 64;  // TMC2209 standalone: MS1 open, MS2 = 3.3V -> 1/64
constexpr int MICROSTEPPING_Z    = 8;   // TMC2209 standalone: MS1 & MS2 open -> 1/8

// Mechanical gear ratios (motor revolutions per 1 output-shaft revolution)
// L/R: nominal 16T->100T (6.25), physically calibrated over 35 measured squares = 6.51
constexpr double GEAR_RATIO_L = 6.51;
constexpr double GEAR_RATIO_R = 6.51;
// Z: 3.0 = 1:3 reduction | 1.0 = 1:1 direct | 0.5 = 2:1 overdrive (0.5 motor rev = 1 leadscrew rev)
constexpr double GEAR_RATIO_Z = 0.5;
// Leadscrew travel per full screw revolution (T8x8 4-start = 8.0 mm/rev)
constexpr double LEAD_Z_MM    = 8.0;

// Set true if a motor's physical wiring runs opposite to the positive kinematic convention
constexpr bool INVERT_DIR_L = false;
constexpr bool INVERT_DIR_R = true;
constexpr bool INVERT_DIR_Z = true; // Invert if z+10 moves downward instead of upward

// Exact conversion factors from arm degrees (L/R) and millimeters (Z) to microsteps
constexpr double STEPS_PER_DEG_L =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_L * GEAR_RATIO_L) / 360.0;
constexpr double STEPS_PER_DEG_R =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_R * GEAR_RATIO_R) / 360.0;
constexpr double STEPS_PER_MM_Z =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_Z * GEAR_RATIO_Z) / LEAD_Z_MM;

// Coordinated L/R stepper timing (trapezoidal linear acceleration/deceleration profile)
constexpr long STEP_PULSE_US = 2;     // TMC2209 minimum STEP pulse width is 0.1 us
constexpr long MIN_FREQ_HZ   = 1600;  // Start/stop ramp frequency for normal moves (high StealthChop2 torque)
constexpr long MAX_FREQ_HZ   = 11000; // Cruise frequency for L/R moves (step/s)
constexpr long RAMP_STEPS    = 2400;  // Steps spent accelerating and decelerating

// Unidirectional anti-backlash approach in joint space:
// Every XY move finishes by retracting slightly (-L, +R) so both gears always seat against the
// SAME tooth flank, eliminating gear/belt lash regardless of which direction the arm came from.
constexpr bool ENABLE_ANTI_BACKLASH        = true;
constexpr double BACKLASH_APPROACH_DEG     = 1.0;  // Compact 1.0 deg (~3 mm) overshoot to seat teeth gently
constexpr long BACKLASH_FREQ_HZ            = 2200; // Gentle seating speed to guarantee zero missed steps
constexpr long SLOW_START_FREQ_HZ          = 900;  // Low ramp start speed for slow moves (home dock & backlash)
constexpr unsigned long BACKLASH_SETTLE_MS = 60;
constexpr long BACKLASH_APPROACH_STEPS_L =
    static_cast<long>(BACKLASH_APPROACH_DEG * STEPS_PER_DEG_L + 0.5);
constexpr long BACKLASH_APPROACH_STEPS_R =
    static_cast<long>(BACKLASH_APPROACH_DEG * STEPS_PER_DEG_R + 0.5);

// Straight-line docking waypoint in front of home (0, 0):
// Because the gripper head docks inside a notch on the 2020 rail at (0, 0), leaving or entering
// home ALWAYS routes through (0, +HOME_CLEAR_Y_MM) so the head never snags sideways on the rail.
constexpr double HOME_CLEAR_X_MM = 0.0;
constexpr double HOME_CLEAR_Y_MM = 30.0;

// Z-axis stepper timing (1/8 microstepping)
constexpr long STEP_PULSE_Z_US = 2;
constexpr long MIN_FREQ_Z_HZ   = 600;
long maxFreqZHz                = 4000; // Runtime-adjustable via 'zf <Hz>'
constexpr long RAMP_STEPS_Z    = 400;

// Software Z travel limits:
// Upper ceiling (Z_SOFT_MAX_MM = 115 mm) is ALWAYS enforced to prevent top-rail collisions.
// Lower limit (Z_SOFT_MIN_MM = 0 mm) is enforced once Z=0 is homed; normal Z moves trust step
// counting and do NOT re-poll G34 mid-move, preventing a loose wire from falsely zeroing Z in mid-air.
constexpr double Z_SOFT_MIN_MM = 0.0;
constexpr double Z_SOFT_MAX_MM = 115.0;

// ---------------- 5-Bar SCARA Geometry (dimensions from ChessBot.blend) ----------------
// Left/Right shoulder motor centers in Robot Frame where origin (0, 0) = HOME docked on G35
constexpr double ORIGIN_L_X = -45.0;
constexpr double ORIGIN_L_Y = -118.12; // Measured in ChessBot.blend with redesigned head on HW_Endstop_XY
constexpr double ORIGIN_R_X =  45.0;
constexpr double ORIGIN_R_Y = -118.12;
constexpr double ARM_A      = 183.0;   // Proximal arm length (shoulder -> elbow; physically calibrated)
constexpr double ARM_B      = 230.0;   // Distal arm length (elbow -> wrist pin)

// Chessboard layout (8 squares = 254 mm -> 31.75 mm/square; rank-1 centers d1/e1 at Y = 24.29 mm from HOME)
constexpr double SQUARE_SIZE_MM = 254.0 / 8.0;
constexpr double ROW1_CENTER_Y  = 24.29;

// Optional board translation offset relative to home (0, 0) in mm (+X right, +Y forward)
constexpr double BOARD_OFFSET_X = 0.0;
constexpr double BOARD_OFFSET_Y = 0.0;

// Empirical home shoulder angle offsets from prior 35-point kinematic calibration
constexpr double HOME_ANGLE_OFFSET_L = -1.55;
constexpr double HOME_ANGLE_OFFSET_R =  0.37;

// Linear Z-droop compensation: as the 5-bar arms extend from rank 1 (a1) to rank 8 (a8),
// mechanical compliance lets the head sag by ~3.0 mm -> Z automatically lifts linearly with Y.
constexpr double Z_DROOP_MM_A1_TO_A8   = 3.0;
constexpr double Z_COMP_SLOPE_PER_MM_Y = Z_DROOP_MM_A1_TO_A8 / (7.0 * SQUARE_SIZE_MM);

constexpr double RAD_TO_DEG_VAL = 180.0 / PI;

// ---------------- Runtime State ----------------
// At boot the robot refuses XY motion until G35 confirms physical home (or 'forcehome' is issued).
bool isHomedXY = false;
bool isHomedZ  = false;

double homeAngleL    = 0.0;
double homeAngleR    = 0.0;
double currentX      = 0.0;
double currentY      = 0.0;
double currentZMm    = 0.0; // Logical Z height requested by user (excluding Y droop compensation)
double currentAngleL = 0.0;
double currentAngleR = 0.0;
long currentStepsL   = 0;   // Absolute microstep counter relative to HOME (0, 0)
long currentStepsR   = 0;
long currentStepsZ   = 0;   // Absolute physical Z microstep counter relative to Z = 0 mm
long homeClearStepsL = 0;
long homeClearStepsR = 0;
bool servoAttached   = false;
double currentServoDeg = -1.0; // -1 = PWM detached at boot for mechanical safety

// ---------------- Debounced Endstop Readers ----------------
inline bool readEndstopRaw(int pin, bool activeLow) {
  const int val = digitalRead(pin);
  return activeLow ? (val == LOW) : (val == HIGH);
}

// Fast glitch filter for tight stepping loops: 0 overhead while open; requires 8 consecutive reads (~175 us) when triggered
bool isEndstopTriggeredFast(int pin, bool activeLow) {
  if (!readEndstopRaw(pin, activeLow)) {
    return false;
  }
  for (int i = 0; i < 7; i++) {
    delayMicroseconds(25);
    if (!readEndstopRaw(pin, activeLow)) {
      return false;
    }
  }
  return true;
}

// Stronger 15 ms debounce filter used at boot, idle polling, and home confirmation
bool isEndstopDebounced(int pin, bool activeLow) {
  if (!readEndstopRaw(pin, activeLow)) {
    return false;
  }
  for (int i = 0; i < 5; i++) {
    delay(3);
    if (!readEndstopRaw(pin, activeLow)) {
      return false;
    }
  }
  return true;
}

inline bool isEndstopZFast()       { return isEndstopTriggeredFast(ENDSTOP_Z_PIN,  ENDSTOP_Z_ACTIVE_LOW); }
inline bool isEndstopXYFast()      { return isEndstopTriggeredFast(ENDSTOP_XY_PIN, ENDSTOP_XY_ACTIVE_LOW); }
inline bool isEndstopZDebounced()  { return isEndstopDebounced(ENDSTOP_Z_PIN,  ENDSTOP_Z_ACTIVE_LOW); }
inline bool isEndstopXYDebounced() { return isEndstopDebounced(ENDSTOP_XY_PIN, ENDSTOP_XY_ACTIVE_LOW); }

void setCurrentXYAsHome() {
  currentX      = 0.0;
  currentY      = 0.0;
  currentAngleL = homeAngleL;
  currentAngleR = homeAngleR;
  currentStepsL = 0;
  currentStepsR = 0;
  isHomedXY     = true;
}

void setCurrentZAsZero() {
  currentZMm    = 0.0;
  currentStepsZ = 0;
  isHomedZ      = true;
}

void printEndstopStatus() {
  const int rawZ  = digitalRead(ENDSTOP_Z_PIN);
  const int rawXY = digitalRead(ENDSTOP_XY_PIN);
  const bool trigZ  = ENDSTOP_Z_ACTIVE_LOW  ? (rawZ  == LOW) : (rawZ  == HIGH);
  const bool trigXY = ENDSTOP_XY_ACTIVE_LOW ? (rawXY == LOW) : (rawXY == HIGH);

  Serial.printf("Endstop Z  (G%d): RAW=%-4s -> %s | Homed Z:  %s\n",
                ENDSTOP_Z_PIN,  rawZ  == HIGH ? "HIGH" : "LOW", trigZ  ? "PREMUTO (TRIGGERED)" : "APERTO", isHomedZ  ? "SI" : "NO");
  Serial.printf("Endstop XY (G%d): RAW=%-4s -> %s | Homed XY: %s\n",
                ENDSTOP_XY_PIN, rawXY == HIGH ? "HIGH" : "LOW", trigXY ? "PREMUTO (TRIGGERED)" : "APERTO", isHomedXY ? "SI" : "NO");
}

// ---------------- Gripper Servo Control ----------------
void writeServoAngle(double deg) {
  if (deg < 0.0) deg = 0.0;
  if (deg > SERVO_MAX_DEG) deg = SERVO_MAX_DEG;

  if (!servoAttached) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(SERVO_PIN, SERVO_PWM_FREQ_HZ, SERVO_PWM_RES_BITS);
#else
    ledcSetup(SERVO_LEDC_CHANNEL, SERVO_PWM_FREQ_HZ, SERVO_PWM_RES_BITS);
    ledcAttachPin(SERVO_PIN, SERVO_LEDC_CHANNEL);
#endif
    servoAttached = true;
  }

  const double pulseUs = SERVO_MIN_US + (deg / SERVO_MAX_DEG) * (SERVO_MAX_US - SERVO_MIN_US);
  const uint32_t maxDuty = (1UL << SERVO_PWM_RES_BITS) - 1;
  const uint32_t duty = static_cast<uint32_t>(lround((pulseUs / 20000.0) * maxDuty));

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(SERVO_PIN, duty);
#else
  ledcWrite(SERVO_LEDC_CHANNEL, duty);
#endif

  currentServoDeg = deg;
  Serial.printf("Servo pinza (G%d) -> %.1f deg (%.0f us)\n", SERVO_PIN, currentServoDeg, pulseUs);
}

void releaseServo() {
  if (servoAttached) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(SERVO_PIN, 0);
    ledcDetach(SERVO_PIN);
#else
    ledcWrite(SERVO_LEDC_CHANNEL, 0);
    ledcDetachPin(SERVO_PIN);
#endif
    pinMode(SERVO_PIN, OUTPUT);
    digitalWrite(SERVO_PIN, LOW);
    servoAttached = false;
  }
  currentServoDeg = -1.0;
  Serial.println("Servo pinza disattivato (PWM spento).");
}

bool parseServoCommand(const String& rawCmd, bool& isOff, double& angleDeg) {
  String cmd = rawCmd;
  cmd.trim();
  cmd.toLowerCase();

  if (cmd == "soff" || cmd == "servo off") {
    isOff = true;
    return true;
  }

  String arg;
  if (cmd.startsWith("servo")) {
    arg = cmd.substring(5);
  } else if (cmd.length() >= 2 && cmd[0] == 's') {
    // Usa solo 's' / 'servo' (mai 'g' che confligge con le caselle g1..g8!)
    if (cmd[1] != ' ' && !isDigit(cmd[1]) && cmd[1] != '.') {
      return false;
    }
    arg = cmd.substring(1);
  } else {
    return false;
  }

  arg.trim();
  if (arg.length() == 0) {
    return false;
  }

  char* endPtr = nullptr;
  const double parsed = strtod(arg.c_str(), &endPtr);
  if (endPtr == arg.c_str() || *endPtr != '\0') {
    return false;
  }

  isOff = false;
  angleDeg = parsed;
  return true;
}

// ---------------- 5-Bar SCARA Inverse Kinematics (Law of Cosines) ----------------
// Computes shoulder angles (outAngleL, outAngleR) in degrees for any reachable (targetX, targetY):
//   cL, cR       = straight-line distances from left/right shoulder pivots to target wrist point
//   alphaL/R     = internal triangle angle between proximal arm ARM_A and line c (Law of Cosines)
//   betaL/R      = angle between vertical +Y axis and line c
//   outAngleL/R  = signed shoulder angles with outward elbows (negative for L, positive for R)
double zCompensationMm(double yMm) {
  return (yMm > 0.0) ? (yMm * Z_COMP_SLOPE_PER_MM_Y) : 0.0;
}

double clampUnit(double v) {
  if (v > 1.0) return 1.0;
  if (v < -1.0) return -1.0;
  return v;
}

bool computeIK(double targetX, double targetY, double& outAngleL, double& outAngleR, String& errMsg) {
  const double dxL = targetX - ORIGIN_L_X;
  const double dyL = targetY - ORIGIN_L_Y;
  const double dxR = targetX - ORIGIN_R_X;
  const double dyR = targetY - ORIGIN_R_Y;

  const double cL = sqrt(dxL * dxL + dyL * dyL);
  const double cR = sqrt(dxR * dxR + dyR * dyR);

  const double minReach = fabs(ARM_A - ARM_B);
  const double maxReach = ARM_A + ARM_B;

  if (cL < minReach || cL > maxReach) {
    errMsg = "Target fuori portata per il braccio sinistro (mot_L)";
    return false;
  }
  if (cR < minReach || cR > maxReach) {
    errMsg = "Target fuori portata per il braccio destro (mot_R)";
    return false;
  }

  const double cosAlphaL = clampUnit((ARM_A * ARM_A + cL * cL - ARM_B * ARM_B) / (2.0 * ARM_A * cL));
  const double cosAlphaR = clampUnit((ARM_A * ARM_A + cR * cR - ARM_B * ARM_B) / (2.0 * ARM_A * cR));

  const double alphaL = acos(cosAlphaL) * RAD_TO_DEG_VAL;
  const double alphaR = acos(cosAlphaR) * RAD_TO_DEG_VAL;

  const double h = -ORIGIN_L_Y + targetY;
  const double betaL = acos(clampUnit(h / cL)) * RAD_TO_DEG_VAL;
  const double betaR = acos(clampUnit(h / cR)) * RAD_TO_DEG_VAL;

  const double posRelL = targetX - ORIGIN_L_X;
  const double posRelR = targetX - ORIGIN_R_X;

  outAngleL = (posRelL > 0.0) ? -(alphaL - betaL) : -(alphaL + betaL);
  outAngleR = (posRelR > 0.0) ? (alphaR + betaR) : (alphaR - betaR);
  return true;
}

// ---------------- Coordinated L/R Stepper Motion (Bresenham + Trapezoidal Ramp) ----------------
// Drives both shoulder motors simultaneously so they start and finish together.
// Uses integer Bresenham error accumulation for exact step ratios, a symmetric linear ramp
// from startFreq -> targetMaxFreq -> startFreq, and optional immediate stop on G35 (XY endstop).
bool moveMotorsSimultaneousEx(long deltaStepsL, long deltaStepsR, long maxFreqLimitHz, bool stopOnEndstopXY) {
  const long stepsL = labs(deltaStepsL);
  const long stepsR = labs(deltaStepsR);
  const long totalTicks = max(stepsL, stepsR);

  if (totalTicks == 0) {
    return stopOnEndstopXY ? isEndstopXYFast() : false;
  }

  if (stopOnEndstopXY && isEndstopXYFast()) {
    return true;
  }

  bool dirHighL = (deltaStepsL >= 0);
  bool dirHighR = (deltaStepsR >= 0);
  if (INVERT_DIR_L) dirHighL = !dirHighL;
  if (INVERT_DIR_R) dirHighR = !dirHighR;

  digitalWrite(DIR_PIN_L, dirHighL ? HIGH : LOW);
  digitalWrite(DIR_PIN_R, dirHighR ? HIGH : LOW);
  delayMicroseconds(10); // Setup time DIR prima del fronte STEP

  const long targetMaxFreq = max(400L, min(maxFreqLimitHz, MAX_FREQ_HZ));
  const long baseMinFreq   = (targetMaxFreq <= 3500L) ? SLOW_START_FREQ_HZ : MIN_FREQ_HZ;
  const long startFreq     = min(baseMinFreq, targetMaxFreq);
  const long freqSpan      = targetMaxFreq - startFreq;
  const long rampLimit     = (targetMaxFreq <= 3500L) ? 600L : RAMP_STEPS;
  const long ramp          = min(rampLimit, totalTicks / 2);

  long errL = 0;
  long errR = 0;

  // Interpolazione coordinata a 2 assi (Bresenham) per L e R
  for (long i = 0; i < totalTicks; i++) {
    if (stopOnEndstopXY && isEndstopXYFast()) {
      return true;
    }

    long freqHz = targetMaxFreq;
    if (ramp > 0 && freqSpan > 0) {
      if (i < ramp) {
        freqHz = startFreq + (freqSpan * i) / ramp;
      } else if (i >= totalTicks - ramp) {
        const long remaining = totalTicks - 1 - i;
        freqHz = startFreq + (freqSpan * remaining) / ramp;
      }
    }

    bool stepL = false;
    bool stepR = false;

    errL += stepsL;
    if (errL >= totalTicks) {
      errL -= totalTicks;
      stepL = true;
    }

    errR += stepsR;
    if (errR >= totalTicks) {
      errR -= totalTicks;
      stepR = true;
    }

    if (stepL) digitalWrite(STEP_PIN_L, HIGH);
    if (stepR) digitalWrite(STEP_PIN_R, HIGH);
    delayMicroseconds(STEP_PULSE_US);
    if (stepL) digitalWrite(STEP_PIN_L, LOW);
    if (stepR) digitalWrite(STEP_PIN_R, LOW);

    const long stepPeriodUs = 1000000L / freqHz;
    const long lowDelayUs = stepPeriodUs - STEP_PULSE_US;
    if (lowDelayUs > 0) {
      delayMicroseconds(lowDelayUs);
    }
  }
  return false;
}

void moveMotorsSimultaneous(long deltaStepsL, long deltaStepsR) {
  moveMotorsSimultaneousEx(deltaStepsL, deltaStepsR, MAX_FREQ_HZ, false);
}

// Symmetric slow Y motion for XY homing (-Y toward home: L negative, R positive).
// Returns true if stopped by endstop G35 (or after all steps when stopOnTrigger == false).
bool moveSymmetricXYForHoming(long stepsMag, bool towardHome, long freqHz, bool stopOnTrigger, bool& aborted) {
  aborted = false;
  if (stepsMag <= 0) {
    return stopOnTrigger ? isEndstopXYFast() : true;
  }

  // Verso home (-Y): deltaL < 0, deltaR > 0 | Verso avanti (+Y): deltaL > 0, deltaR < 0
  bool dirHighL = !towardHome;
  bool dirHighR =  towardHome;
  if (INVERT_DIR_L) dirHighL = !dirHighL;
  if (INVERT_DIR_R) dirHighR = !dirHighR;

  digitalWrite(DIR_PIN_L, dirHighL ? HIGH : LOW);
  digitalWrite(DIR_PIN_R, dirHighR ? HIGH : LOW);
  delayMicroseconds(10);

  const long stepPeriodUs = 1000000L / max(freqHz, 100L);
  const long lowDelayUs   = max(stepPeriodUs - STEP_PULSE_US, 10L);

  for (long i = 0; i < stepsMag; i++) {
    if (stopOnTrigger && isEndstopXYFast()) {
      return true;
    }
    if ((i & 0x7F) == 0 && Serial.available() > 0) {
      while (Serial.available() > 0) Serial.read();
      aborted = true;
      return false;
    }

    digitalWrite(STEP_PIN_L, HIGH);
    digitalWrite(STEP_PIN_R, HIGH);
    delayMicroseconds(STEP_PULSE_US);
    digitalWrite(STEP_PIN_L, LOW);
    digitalWrite(STEP_PIN_R, LOW);
    delayMicroseconds(lowDelayUs);
  }

  return !stopOnTrigger;
}

void moveXYWithAntiBacklash(long targetStepsL, long targetStepsR) {
  const long deltaL = targetStepsL - currentStepsL;
  const long deltaR = targetStepsR - currentStepsR;
  if (deltaL == 0 && deltaR == 0) {
    return;
  }

  // Chosen unidirectional seating direction: L decreasing (-L), R increasing (+R) (retracting toward base).
  // If both joints are already moving in that direction by at least BACKLASH_APPROACH_STEPS, move directly.
  const bool alreadyAlignedL = (deltaL <= -BACKLASH_APPROACH_STEPS_L);
  const bool alreadyAlignedR = (deltaR >=  BACKLASH_APPROACH_STEPS_R);

  if (!ENABLE_ANTI_BACKLASH || (alreadyAlignedL && alreadyAlignedR)) {
    moveMotorsSimultaneous(deltaL, deltaR);
    return;
  }

  // Pre-approach point: overshoot by +1 deg on L and -1 deg on R, pause to settle,
  // then seat gently onto the target flank at BACKLASH_FREQ_HZ (zero lost steps).
  const long preStepsL = targetStepsL + BACKLASH_APPROACH_STEPS_L;
  const long preStepsR = targetStepsR - BACKLASH_APPROACH_STEPS_R;

  moveMotorsSimultaneous(preStepsL - currentStepsL, preStepsR - currentStepsR);
  delay(BACKLASH_SETTLE_MS);
  moveMotorsSimultaneousEx(targetStepsL - preStepsL, targetStepsR - preStepsR, BACKLASH_FREQ_HZ, false);
}

void moveXYToTarget(long targetStepsL, long targetStepsR, bool startingFromHome, bool goingToHome) {
  if (targetStepsL == currentStepsL && targetStepsR == currentStepsR) {
    return;
  }

  // 1) Leaving HOME: first pull straight forward to (0, +HOME_CLEAR_Y_MM) gently before turning sideways
  if (startingFromHome && !goingToHome) {
    moveMotorsSimultaneousEx(homeClearStepsL - currentStepsL, homeClearStepsR - currentStepsR, HOME_DOCK_FREQ_HZ, false);
    currentStepsL = homeClearStepsL;
    currentStepsR = homeClearStepsR;
    moveXYWithAntiBacklash(targetStepsL, targetStepsR);
    return;
  }

  // 2) Returning to HOME: first align to (0, +HOME_CLEAR_Y_MM), then dock straight into (0, 0)
  //    slowly at HOME_DOCK_FREQ_HZ and stop immediately the instant endstop G35 triggers!
  if (goingToHome && !startingFromHome) {
    moveMotorsSimultaneous(homeClearStepsL - currentStepsL, homeClearStepsR - currentStepsR);
    currentStepsL = homeClearStepsL;
    currentStepsR = homeClearStepsR;
    delay(BACKLASH_SETTLE_MS);
    moveMotorsSimultaneousEx(targetStepsL - currentStepsL, targetStepsR - currentStepsR, HOME_DOCK_FREQ_HZ, true);
    return;
  }

  // 3) Standard board-to-board XY move outside home
  moveXYWithAntiBacklash(targetStepsL, targetStepsR);
}

// ---------------- Z-Axis Motion & Homing Routines ----------------
// Returns signed microsteps actually executed; sets hitEndstop = true if stopped by G34 during homing.
long moveMotorZ(long deltaStepsZ, bool checkEndstopDown, bool& hitEndstop) {
  hitEndstop = false;
  const long stepsZ = labs(deltaStepsZ);
  if (stepsZ == 0) {
    return 0;
  }

  const bool movingDown = (deltaStepsZ < 0);
  if (movingDown && checkEndstopDown && isEndstopZFast()) {
    hitEndstop = true;
    return 0;
  }

  bool dirHighZ = (deltaStepsZ >= 0);
  if (INVERT_DIR_Z) dirHighZ = !dirHighZ;

  digitalWrite(DIR_PIN_Z, dirHighZ ? HIGH : LOW);
  delayMicroseconds(10);

  const long ramp = min(RAMP_STEPS_Z, stepsZ / 2);
  const long startFreq = min(MIN_FREQ_Z_HZ, maxFreqZHz);
  const long freqSpan = maxFreqZHz - startFreq;

  long executed = 0;
  for (long i = 0; i < stepsZ; i++) {
    if (movingDown && checkEndstopDown && isEndstopZFast()) {
      hitEndstop = true;
      break;
    }

    long freqHz = maxFreqZHz;
    if (ramp > 0 && freqSpan > 0) {
      if (i < ramp) {
        freqHz = startFreq + (freqSpan * i) / ramp;
      } else if (i >= stepsZ - ramp) {
        const long remaining = stepsZ - 1 - i;
        freqHz = startFreq + (freqSpan * remaining) / ramp;
      }
    }

    digitalWrite(STEP_PIN_Z, HIGH);
    delayMicroseconds(STEP_PULSE_Z_US);
    digitalWrite(STEP_PIN_Z, LOW);
    executed++;

    const long stepPeriodUs = 1000000L / freqHz;
    const long lowDelayUs = stepPeriodUs - STEP_PULSE_Z_US;
    if (lowDelayUs > 0) {
      delayMicroseconds(lowDelayUs);
    }
  }

  return movingDown ? -executed : executed;
}

// Movimento Z a frequenza costante per routine di homing (supporta stop su G34 e abort da Serial)
bool moveZForHoming(long stepsMag, bool movingDown, long freqHz, bool stopOnTrigger, bool& aborted) {
  aborted = false;
  if (stepsMag <= 0) {
    return stopOnTrigger ? isEndstopZFast() : true;
  }

  bool dirHighZ = !movingDown;
  if (INVERT_DIR_Z) dirHighZ = !dirHighZ;

  digitalWrite(DIR_PIN_Z, dirHighZ ? HIGH : LOW);
  delayMicroseconds(10);

  const long safeFreq     = min(freqHz, maxFreqZHz);
  const long stepPeriodUs = 1000000L / max(safeFreq, 100L);
  const long lowDelayUs   = max(stepPeriodUs - STEP_PULSE_Z_US, 10L);

  for (long i = 0; i < stepsMag; i++) {
    if (stopOnTrigger && isEndstopZFast()) {
      return true;
    }
    if ((i & 0x3F) == 0 && Serial.available() > 0) {
      while (Serial.available() > 0) Serial.read();
      aborted = true;
      return false;
    }

    digitalWrite(STEP_PIN_Z, HIGH);
    delayMicroseconds(STEP_PULSE_Z_US);
    digitalWrite(STEP_PIN_Z, LOW);
    delayMicroseconds(lowDelayUs);
  }

  return !stopOnTrigger;
}

// ---------------- Routine di Homing (XY su G35 e Z su G34) ----------------
bool runHomeZ() {
  Serial.printf("[HOMING Z] Avvio ricerca finecorsa Z (G%d)... (invia un carattere per annullare)\n", ENDSTOP_Z_PIN);

  bool aborted = false;
  const long backoffSteps   = lround(HOME_Z_BACKOFF_MM * STEPS_PER_MM_Z);
  const long maxTravelSteps = lround(HOME_Z_MAX_TRAVEL_MM * STEPS_PER_MM_Z);

  // Se l'endstop Z è già premuto, risali prima di HOME_Z_BACKOFF_MM per rilasciarlo
  if (isEndstopZDebounced()) {
    Serial.println("[HOMING Z] Endstop Z già premuto: risalgo per rilasciarlo...");
    moveZForHoming(backoffSteps, false, HOME_Z_FAST_FREQ_HZ, false, aborted);
    if (aborted) {
      Serial.println("[HOMING Z] Annullato dall'utente.");
      return false;
    }
    delay(60);
    if (isEndstopZDebounced()) {
      Serial.println("[HOMING Z] ERRORE: Endstop Z ancora premuto dopo la risalita! Controlla cablaggio/polarità.");
      return false;
    }
  } else {
    // 1° tocco (veloce)
    const bool hitFast = moveZForHoming(maxTravelSteps, true, HOME_Z_FAST_FREQ_HZ, true, aborted);
    if (aborted) {
      Serial.println("[HOMING Z] Annullato dall'utente.");
      return false;
    }
    if (!hitFast) {
      Serial.printf("[HOMING Z] ERRORE: Finecorsa Z (G%d) non trovato entro %.0f mm!\n",
                    ENDSTOP_Z_PIN, HOME_Z_MAX_TRAVEL_MM);
      return false;
    }
    delay(60);
    // Rilascio prima del tocco fine
    moveZForHoming(backoffSteps, false, HOME_Z_FAST_FREQ_HZ, false, aborted);
    if (aborted) {
      Serial.println("[HOMING Z] Annullato dall'utente.");
      return false;
    }
    delay(60);
  }

  // 2° tocco (lento di precisione)
  const bool hitSlow = moveZForHoming(backoffSteps * 2, true, HOME_Z_SLOW_FREQ_HZ, true, aborted);
  if (aborted) {
    Serial.println("[HOMING Z] Annullato dall'utente.");
    return false;
  }
  if (!hitSlow) {
    Serial.println("[HOMING Z] ERRORE: Secondo tocco finecorsa Z non riuscito.");
    return false;
  }

  setCurrentZAsZero();
  Serial.println("HOME_Z_OK -> Asse Z azzerato su endstop G34 (Z = 0.00 mm).");
  return true;
}

bool runHomeXY() {
  Serial.printf("[HOMING XY] Avvio ricerca finecorsa homing XY (G%d)... (invia un carattere per annullare)\n", ENDSTOP_XY_PIN);

  // Se il robot conosce già la sua posizione e NON è allineato in home, porta prima la testa a (0, HOME_CLEAR_Y_MM)
  if (isHomedXY && (fabs(currentX) > 2.0 || currentY > HOME_CLEAR_Y_MM + 2.0)) {
    Serial.printf("[HOMING XY] Mi allineo prima al waypoint (0, %.1f mm)...\n", HOME_CLEAR_Y_MM);
    moveMotorsSimultaneous(homeClearStepsL - currentStepsL, homeClearStepsR - currentStepsR);
    currentStepsL = homeClearStepsL;
    currentStepsR = homeClearStepsR;
    currentX = HOME_CLEAR_X_MM;
    currentY = HOME_CLEAR_Y_MM;
    delay(BACKLASH_SETTLE_MS);
  }

  bool aborted = false;
  const long backoffSteps   = lround(HOME_XY_BACKOFF_DEG * STEPS_PER_DEG_L);
  const long maxTravelSteps = lround(HOME_XY_MAX_DEG * STEPS_PER_DEG_L);

  if (isEndstopXYDebounced()) {
    Serial.println("[HOMING XY] Endstop XY già premuto: avanzo per rilasciarlo e fare il tocco di precisione...");
    moveSymmetricXYForHoming(backoffSteps, false, HOME_XY_FAST_FREQ_HZ, false, aborted);
    if (aborted) {
      Serial.println("[HOMING XY] Annullato dall'utente.");
      return false;
    }
    delay(60);
    if (isEndstopXYDebounced()) {
      Serial.println("[HOMING XY] ERRORE: Endstop XY ancora premuto dopo il rilascio! Controlla cablaggio/polarità.");
      return false;
    }
  } else {
    // 1° tocco (veloce verso il profilato 2020)
    const bool hitFast = moveSymmetricXYForHoming(maxTravelSteps, true, HOME_XY_FAST_FREQ_HZ, true, aborted);
    if (aborted) {
      Serial.println("[HOMING XY] Annullato dall'utente.");
      return false;
    }
    if (!hitFast) {
      Serial.printf("[HOMING XY] ERRORE: Endstop XY (G%d) non trovato entro %.0f deg!\n",
                    ENDSTOP_XY_PIN, HOME_XY_MAX_DEG);
      return false;
    }
    delay(60);
    // Piccolo rilascio in avanti (+Y)
    moveSymmetricXYForHoming(backoffSteps, false, HOME_XY_FAST_FREQ_HZ, false, aborted);
    if (aborted) {
      Serial.println("[HOMING XY] Annullato dall'utente.");
      return false;
    }
    delay(60);
  }

  // 2° tocco lento di precisione
  const bool hitSlow = moveSymmetricXYForHoming(backoffSteps * 2, true, HOME_XY_SLOW_FREQ_HZ, true, aborted);
  if (aborted) {
    Serial.println("[HOMING XY] Annullato dall'utente.");
    return false;
  }
  if (!hitSlow) {
    Serial.println("[HOMING XY] ERRORE: Secondo tocco endstop XY non riuscito.");
    return false;
  }

  setCurrentXYAsHome();
  Serial.println("HOME_XY_OK -> Posizione XY azzerata su endstop G35 (0.00, 0.00 mm).");
  return true;
}

// ---------------- Parsing Comandi Seriali ----------------
bool parseZCommand(const String& rawCmd, bool& isRelative, double& valueMm) {
  String cmd = rawCmd;
  cmd.trim();
  cmd.toLowerCase();

  if (cmd.length() < 2 || cmd[0] != 'z') {
    return false;
  }

  String arg = cmd.substring(1);
  arg.trim();
  if (arg.length() == 0) {
    return false;
  }

  isRelative = (arg[0] == '+' || arg[0] == '-');

  char* endPtr = nullptr;
  const double parsed = strtod(arg.c_str(), &endPtr);
  if (endPtr == arg.c_str() || *endPtr != '\0') {
    return false;
  }

  valueMm = parsed;
  return true;
}

bool parseCommandToTarget(const String& rawCmd, double& outX, double& outY, String& label) {
  String cmd = rawCmd;
  cmd.trim();
  cmd.toLowerCase();

  if (cmd == "home") {
    outX = 0.0;
    outY = 0.0;
    label = "home";
    return true;
  }

  if (cmd == "cemetery") {
    outX = 176.0 + BOARD_OFFSET_X;
    outY = 152.3 + BOARD_OFFSET_Y; // Aggiornato per il nuovo HOME (era 179.4 -> -27.1 mm)
    label = "cemetery";
    return true;
  }

  // Casella scacchiera: a1 .. h8
  if (cmd.length() == 2 && cmd[0] >= 'a' && cmd[0] <= 'h' && cmd[1] >= '1' && cmd[1] <= '8') {
    const int colIdx = cmd[0] - 'a';
    const int rowIdx = cmd[1] - '1';
    outX = (colIdx - 3.5) * SQUARE_SIZE_MM + BOARD_OFFSET_X;
    outY = (rowIdx * SQUARE_SIZE_MM) + ROW1_CENTER_Y + BOARD_OFFSET_Y;
    label = cmd;
    return true;
  }

  // Coordinate numeriche "x,y"
  const int commaIdx = cmd.indexOf(',');
  if (commaIdx > 0 && commaIdx < static_cast<int>(cmd.length()) - 1) {
    String xStr = cmd.substring(0, commaIdx);
    String yStr = cmd.substring(commaIdx + 1);
    xStr.trim();
    yStr.trim();

    char* endX = nullptr;
    char* endY = nullptr;
    const double xVal = strtod(xStr.c_str(), &endX);
    const double yVal = strtod(yStr.c_str(), &endY);
    if (endX != xStr.c_str() && *endX == '\0' && endY != yStr.c_str() && *endY == '\0') {
      outX = xVal;
      outY = yVal;
      label = "(" + String(outX, 1) + ", " + String(outY, 1) + ")";
      return true;
    }
  }

  return false;
}

void printHelp() {
  Serial.println("Comandi disponibili:");
  Serial.println("  homing / homexy / homez : homing motorizzato (G35 = XY, G34 = Z)");
  Serial.println("  endstop / e             : stato live degli endstop G34 e G35");
  Serial.println("  forcehome               : imposta posizione attuale come home (0,0) e Z=0");
  Serial.println("  a1..h8 | home | cemetery | x,y : movimento XY (richiede Home XY)");
  Serial.println("  z+10 / z-10 | z0 / z20  : movimento asse Z rel/abs (stop automatico su G34)");
  Serial.println("  zf <Hz>                 : cambia frequenza max asse Z (600..15000 Hz)");
  Serial.println("  s<deg> / servo <deg>    : muove servo pinza (0..270 deg) | soff (spegne PWM)");
  Serial.println("  ml+5 / ml-5 | mr+5 / mr-5: test singolo motore L o R in gradi (verifica versi)");
  Serial.println("  pos / ? | help          : stampa stato completo o questo elenco");
}

void printStatus() {
  const double compZ = zCompensationMm(currentY);
  Serial.printf("Posizione -> XY: (%.2f, %.2f) mm [HomeXY:%s] | Z: %.2f mm (comp %+.2f mm, %ld step) [HomeZ:%s]\n",
                currentX, currentY, isHomedXY ? "OK" : "WAIT",
                currentZMm, compZ, currentStepsZ, isHomedZ ? "OK" : "NO");
  Serial.printf("             Angoli L/R: (%.2f, %.2f) deg | Step L/R: (%ld, %ld) | Servo: ",
                currentAngleL, currentAngleR, currentStepsL, currentStepsR);
  if (currentServoDeg >= 0.0) {
    Serial.printf("%.1f deg\n", currentServoDeg);
  } else {
    Serial.println("off");
  }
}

// ---------------- Setup & Loop ----------------
void setup() {
  Serial.begin(115200);

  pinMode(DIR_PIN_L, OUTPUT);
  pinMode(STEP_PIN_L, OUTPUT);
  pinMode(DIR_PIN_R, OUTPUT);
  pinMode(STEP_PIN_R, OUTPUT);
  pinMode(DIR_PIN_Z, OUTPUT);
  pinMode(STEP_PIN_Z, OUTPUT);

  digitalWrite(DIR_PIN_L, LOW);
  digitalWrite(STEP_PIN_L, LOW);
  digitalWrite(DIR_PIN_R, LOW);
  digitalWrite(STEP_PIN_R, LOW);
  digitalWrite(DIR_PIN_Z, LOW);
  digitalWrite(STEP_PIN_Z, LOW);

  // GPIO 34 e 35 sono input-only senza pull-up interno (usano il pull-up esterno del modulo endstop)
  pinMode(ENDSTOP_Z_PIN, INPUT);
  pinMode(ENDSTOP_XY_PIN, INPUT);

  String err;
  computeIK(0.0, 0.0, homeAngleL, homeAngleR, err);
  homeAngleL += HOME_ANGLE_OFFSET_L;
  homeAngleR += HOME_ANGLE_OFFSET_R;

  double clearAngleL = 0.0;
  double clearAngleR = 0.0;
  computeIK(HOME_CLEAR_X_MM, HOME_CLEAR_Y_MM, clearAngleL, clearAngleR, err);
  homeClearStepsL = lround((clearAngleL - homeAngleL) * STEPS_PER_DEG_L);
  homeClearStepsR = lround((clearAngleR - homeAngleR) * STEPS_PER_DEG_R);

  delay(500);
  Serial.println("=== ChessBot Controller (5-Bar SCARA + Z + Servo + Endstop) ===");
  Serial.printf("Asse Z: 1/%d, gear ratio %.2f, T8 lead %.1f mm -> %.2f step/mm | Limiti Z: %.0f..%.0f mm | Comp. caduta a1->a8: +%.2f mm\n",
                MICROSTEPPING_Z, GEAR_RATIO_Z, LEAD_Z_MM, STEPS_PER_MM_Z, Z_SOFT_MIN_MM, Z_SOFT_MAX_MM, Z_DROOP_MM_A1_TO_A8);
  Serial.printf("Endstop: Z = G%d (%s) | Homing XY = G%d (%s)\n",
                ENDSTOP_Z_PIN,  ENDSTOP_Z_ACTIVE_LOW  ? "Active LOW" : "Active HIGH",
                ENDSTOP_XY_PIN, ENDSTOP_XY_ACTIVE_LOW ? "Active LOW" : "Active HIGH");
  printHelp();
  printEndstopStatus();

  // Controllo informativo endstop Z (G34): non azzera automaticamente all'avvio per evitare falsi contatti cavo!
  if (isEndstopZDebounced()) {
    Serial.println("[AVVIO] Nota: Endstop Z (G34) risulta PREMUTO all'avvio (usa 'homez' o controlla il cavo).");
  }

  // Controllo iniziale endstop Homing XY (G35): se non premuto, resta in attesa del segnale!
  if (isEndstopXYDebounced()) {
    setCurrentXYAsHome();
    Serial.println("[AVVIO] Endstop XY (G35) già premuto -> HOME_XY_OK (0.00, 0.00 mm).");
  } else {
    Serial.println("[ATTESA HOME XY] In attesa del segnale dall'endstop homing (G35)...");
    Serial.println("  -> Porta la testa sull'endstop G35, oppure digita 'homexy' / 'homing' (o 'forcehome' per bypass).");
  }

  printStatus();
}

void loop() {
  // Se Home XY non è ancora stato acquisito, resta in ascolto continuo del segnale su G35!
  if (!isHomedXY && isEndstopXYDebounced()) {
    setCurrentXYAsHome();
    Serial.println("\n[HOME] Segnale endstop XY (G35) ricevuto -> HOME_XY_OK (0.00, 0.00 mm)!");
    printStatus();
  }

  if (Serial.available() <= 0) {
    delay(2);
    return;
  }

  String input = Serial.readStringUntil('\n');
  input.trim();
  if (input.length() == 0) {
    return;
  }

  String lower = input;
  lower.toLowerCase();

  if (lower == "pos" || lower == "?") {
    printStatus();
    return;
  }

  if (lower == "help" || lower == "h") {
    printHelp();
    return;
  }

  if (lower == "endstop" || lower == "endstops" || lower == "e") {
    printEndstopStatus();
    return;
  }

  if (lower == "forcehome") {
    setCurrentXYAsHome();
    setCurrentZAsZero();
    Serial.println("HOME_FORCED -> Posizione attuale impostata manualmente come Home XY (0,0) e Z = 0 mm.");
    printStatus();
    return;
  }

  if (lower == "homez") {
    runHomeZ();
    printStatus();
    return;
  }

  if (lower == "homexy") {
    runHomeXY();
    printStatus();
    return;
  }

  if (lower == "homing") {
    // Prima XY (porta la testa al sicuro fuori dalla scacchiera sul profilato 2020), poi Z
    if (runHomeXY()) {
      runHomeZ();
    }
    printStatus();
    return;
  }

  // Test singolo motore L o R in gradi: ml+5 / ml-5 / mr+5 / mr-5 (utile per verificare pin e INVERT_DIR)
  if (lower.startsWith("ml") || lower.startsWith("mr")) {
    const bool isLeft = (lower[1] == 'l');
    String arg = lower.substring(2);
    arg.trim();
    char* endPtr = nullptr;
    const double deg = strtod(arg.c_str(), &endPtr);
    if (arg.length() > 0 && endPtr != arg.c_str() && *endPtr == '\0' && fabs(deg) <= 45.0) {
      const long steps = lround(deg * (isLeft ? STEPS_PER_DEG_L : STEPS_PER_DEG_R));
      Serial.printf("[TEST %s] PIN DIR=G%d STEP=G%d (INVERT=%s) -> %+.1f deg (%ld step)\n",
                    isLeft ? "mot_L" : "mot_R",
                    isLeft ? DIR_PIN_L : DIR_PIN_R,
                    isLeft ? STEP_PIN_L : STEP_PIN_R,
                    (isLeft ? INVERT_DIR_L : INVERT_DIR_R) ? "true" : "false",
                    deg, steps);
      if (isLeft) {
        moveMotorsSimultaneous(steps, 0);
      } else {
        moveMotorsSimultaneous(0, steps);
      }
      Serial.println("Test motore completato.");
      return;
    }
  }

  // Comandi servo pinza: s135 / s 135 / servo 135 (0..270 deg) oppure soff
  bool servoOff = false;
  double servoDeg = 0.0;
  if (parseServoCommand(input, servoOff, servoDeg)) {
    if (servoOff) {
      releaseServo();
    } else if (servoDeg < 0.0 || servoDeg > SERVO_MAX_DEG) {
      Serial.printf("Errore servo: inserisci un angolo tra 0 e %.0f gradi.\n", SERVO_MAX_DEG);
    } else {
      writeServoAngle(servoDeg);
    }
    return;
  }

  // Comando runtime frequenza massima asse Z: zf 4000 (range 600..15000 Hz)
  if (lower.startsWith("zf")) {
    String arg = lower.substring(2);
    arg.trim();
    long newFreq = arg.toInt();
    if (newFreq >= 600 && newFreq <= 15000) {
      maxFreqZHz = newFreq;
      const double rpm = (static_cast<double>(maxFreqZHz) * 60.0) / (FULL_STEPS_PER_REV * MICROSTEPPING_Z);
      const double mmPerSec = static_cast<double>(maxFreqZHz) / STEPS_PER_MM_Z;
      Serial.printf("Frequenza Z impostata a %ld Hz (%.1f RPM, %.1f mm/s)\n", maxFreqZHz, rpm, mmPerSec);
    } else {
      Serial.printf("Frequenza Z attuale: %ld Hz. Usa es. 'zf 4000' (600..15000 Hz)\n", maxFreqZHz);
    }
    return;
  }

  // Comandi asse Z: z+10 / z-10 (relativo) oppure z0 / z20 (assoluto)
  // Si fida dello zero Z calibrato (non controlla G34 durante i movimenti normali per immunità ai falsi contatti cavo)
  bool isRelativeZ = false;
  double zValMm = 0.0;
  if (parseZCommand(input, isRelativeZ, zValMm)) {
    double targetZMm = isRelativeZ ? (currentZMm + zValMm) : zValMm;
    const double compZMm = zCompensationMm(currentY);

    double physZMm = targetZMm + compZMm;
    if (isHomedZ && physZMm < Z_SOFT_MIN_MM) {
      targetZMm = Z_SOFT_MIN_MM - compZMm;
      Serial.printf("[LIMITE Z] Bloccato al minimo software (%.1f mm).\n", Z_SOFT_MIN_MM);
    } else if (physZMm > Z_SOFT_MAX_MM) {
      targetZMm = Z_SOFT_MAX_MM - compZMm;
      Serial.printf("[LIMITE Z] Bloccato al massimo software (%.1f mm).\n", Z_SOFT_MAX_MM);
    }

    const long targetStepsZ = lround((targetZMm + compZMm) * STEPS_PER_MM_Z);
    const long deltaStepsZ = targetStepsZ - currentStepsZ;

    Serial.printf("Asse Z (%s %+.2f mm) -> target Z: %.2f mm (comp %+.2f mm) | Delta step Z: %ld\n",
                  isRelativeZ ? "rel" : "abs", zValMm, targetZMm, compZMm, deltaStepsZ);

    bool hitEndstopZ = false;
    const long executedStepsZ = moveMotorZ(deltaStepsZ, false, hitEndstopZ);

    currentStepsZ += executedStepsZ;
    currentZMm = targetZMm;
    Serial.println("Arrivato Z.");
    return;
  }

  // Comandi di movimento XY (a1..h8, home, cemetery, x,y)
  double targetX = 0.0;
  double targetY = 0.0;
  String label;
  if (!parseCommandToTarget(input, targetX, targetY, label)) {
    Serial.printf("Comando non valido: '%s'. Digita 'help' per la lista comandi.\n", input.c_str());
    return;
  }

  // Sicurezza: non muovere su coordinate XY finché l'homing G35 non è stato rilevato!
  if (!isHomedXY) {
    Serial.printf("[BLOCCATO] Home XY non ancora acquisito! Porta la testa sull'endstop G%d, oppure digita 'homexy' / 'homing' (o 'forcehome').\n",
                  ENDSTOP_XY_PIN);
    return;
  }

  double targetAngleL = 0.0;
  double targetAngleR = 0.0;
  if (label == "home") {
    // Ritorno esatto agli step (0, 0) della posizione fisica di home
    targetAngleL = homeAngleL;
    targetAngleR = homeAngleR;
  } else {
    String errMsg;
    if (!computeIK(targetX, targetY, targetAngleL, targetAngleR, errMsg)) {
      Serial.printf("Errore IK per %s (%.2f, %.2f): %s\n",
                    label.c_str(), targetX, targetY, errMsg.c_str());
      return;
    }
  }

  // Absolute step targets relative to home (0, 0) to prevent cumulative rounding drift;
  // also clamp droop-compensated physical Z so rank-8 lift can never exceed Z_SOFT_MAX_MM (115 mm).
  const long targetStepsL = lround((targetAngleL - homeAngleL) * STEPS_PER_DEG_L);
  const long targetStepsR = lround((targetAngleR - homeAngleR) * STEPS_PER_DEG_R);
  const double targetCompZMm = zCompensationMm(targetY);
  double physTargetZMm = currentZMm + targetCompZMm;
  if (physTargetZMm > Z_SOFT_MAX_MM) {
    physTargetZMm = Z_SOFT_MAX_MM;
  } else if (isHomedZ && physTargetZMm < Z_SOFT_MIN_MM) {
    physTargetZMm = Z_SOFT_MIN_MM;
  }
  const long targetStepsZ = lround(physTargetZMm * STEPS_PER_MM_Z);

  const long deltaStepsL = targetStepsL - currentStepsL;
  const long deltaStepsR = targetStepsR - currentStepsR;
  const long deltaStepsZ = targetStepsZ - currentStepsZ;

  Serial.printf("Spostamento verso %s -> XY: (%.2f, %.2f) | Comp Z: %+.2f mm | Angoli L/R: (%.2f, %.2f) deg | Delta step L/R/Z: (%ld, %ld, %ld)\n",
                label.c_str(), targetX, targetY, targetCompZMm, targetAngleL, targetAngleR,
                deltaStepsL, deltaStepsR, deltaStepsZ);

  const bool startingFromHome = (currentStepsL == 0 && currentStepsR == 0);
  const bool goingToHome = (label == "home") || (fabs(targetX) < 1.0 && fabs(targetY) < 1.0);

  // Move Z and XY sequentially (never 3 steppers at once to avoid PSU current spikes):
  // lift Z BEFORE moving XY (clears pieces), lower Z AFTER reaching XY.
  // G34 is intentionally NOT checked during normal Z moves (trusts homed step counter).
  bool hitEndstopZ = false;
  long executedStepsZ = 0;
  if (deltaStepsZ > 0) {
    executedStepsZ = moveMotorZ(deltaStepsZ, false, hitEndstopZ);
    moveXYToTarget(targetStepsL, targetStepsR, startingFromHome, goingToHome);
  } else {
    moveXYToTarget(targetStepsL, targetStepsR, startingFromHome, goingToHome);
    executedStepsZ = moveMotorZ(deltaStepsZ, false, hitEndstopZ);
  }

  currentX = targetX;
  currentY = targetY;
  currentAngleL = targetAngleL;
  currentAngleR = targetAngleR;
  currentStepsL = targetStepsL;
  currentStepsR = targetStepsR;
  currentStepsZ += executedStepsZ;

  // On returning to home, verify G35 click; if slightly short, creep gently up to HOME_REZERO_CREEP_DEG.
  // If G35 still fails to click, lock XY motion (isHomedXY = false) and emit [HOME_PERSO] for safety!
  if (goingToHome) {
    if (isEndstopXYDebounced()) {
      setCurrentXYAsHome();
      Serial.println("Arrivato in Home (confermato da endstop G35).");
    } else {
      bool aborted = false;
      const long creepSteps = lround(HOME_REZERO_CREEP_DEG * STEPS_PER_DEG_L);
      const bool hitCreep = moveSymmetricXYForHoming(creepSteps, true, HOME_REZERO_FREQ_HZ, true, aborted);
      if (hitCreep) {
        setCurrentXYAsHome();
        Serial.println("Arrivato in Home (riallineato automaticamente su endstop G35).");
      } else {
        isHomedXY = false;
        Serial.printf("[HOME_PERSO] Endstop XY (G%d) NON premuto al rientro in Home! Riposiziona la testa su G%d (o 'homexy') per continuare.\n",
                      ENDSTOP_XY_PIN, ENDSTOP_XY_PIN);
      }
    }
  } else {
    Serial.println("Arrivato.");
  }
}

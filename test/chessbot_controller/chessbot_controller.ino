// ChessBot Controller - Controllo 5-Bar SCARA IK + Asse Z + Servo Pinza + Endstop (ESP32)
// Input da Serial Monitor (115200 baud)
//
// Cablaggio motori (TMC2209 V2.0 standalone), servo pinza ed endstop:
//   mot_L      -> DIR: G19, STEP: G18 (1/64: MS1 scollegato, MS2 = 3.3V | riduzione 16T->100T)
//   mot_R      -> DIR: G25, STEP: G32 (1/64: MS1 scollegato, MS2 = 3.3V | riduzione 16T->100T)
//   mot_Z      -> DIR: G17, STEP: G5  (1/8:  MS1 e MS2 scollegati       | vite T8)
//   servo      -> PWM: G16            (Miuzei 25 kg 270 deg, 500..2500 us @ 50 Hz, 6.0V)
//   endstop_Z  -> SIG: G34            (input-only, richiede pull-up esterno del modulo endstop)
//   endstop_XY -> SIG: G35            (input-only, richiede pull-up esterno del modulo endstop)
//   (Nota: sulla PCB v1.4 definitiva END_XY è su G34 e END_Z su G35 -> invertire qui al passaggio su PCB)
//
// Comandi supportati da Serial Monitor:
//   - Homing & Endstop:   homing (XY + Z) | homexy (solo G35) | homez (solo G34)
//                         endstop / e (stato live G34/G35) | forcehome (azzera a banco senza endstop)
//   - Casella scacchiera: a1 .. h8 (es. a8, e4, h1)
//   - Posizioni speciali: home (0, 0), cemetery (176, 152.3)
//   - Coordinate dirette: x,y (es. 0,0 oppure -32.5,140)
//   - Asse Z relativo:    z+10 (sale di 10 mm), z-10 (scende di 10 mm, con stop su endstop G34)
//   - Asse Z assoluto:    z0, z20 (porta Z a quota assoluta rispetto allo zero)
//   - Velocità Z runtime: zf 4000 (imposta frequenza Z in Hz, 600..15000)
//   - Servo pinza:        s135 / s 135 / servo 135 (angolo 0..270 deg) | soff (rilascia PWM)
//   - Stato / Aiuto:      pos / ? | help

#include <Arduino.h>
#include <math.h>

// ---------------- Pin motori, servo ed endstop ----------------
constexpr int DIR_PIN_L      = 19;
constexpr int STEP_PIN_L     = 18;
constexpr int DIR_PIN_R      = 25;
constexpr int STEP_PIN_R     = 32;
constexpr int DIR_PIN_Z      = 17;
constexpr int STEP_PIN_Z     = 5;
constexpr int SERVO_PIN      = 16;

// Endstop (GPIO 34 e 35 su ESP32 sono input-only e NON hanno INPUT_PULLUP interno!)
constexpr int ENDSTOP_Z_PIN  = 34; // Finecorsa inferiore asse Z
constexpr int ENDSTOP_XY_PIN = 35; // Finecorsa homing testa su profilato 2020

// Logica moduli endstop (moduli rossi 3 pin con pull-up onboard: LOW = premuto, HIGH = aperto)
// Se un endstop risulta invertito nel comando 'endstop', imposta il rispettivo flag a false.
constexpr bool ENDSTOP_Z_ACTIVE_LOW  = true;
constexpr bool ENDSTOP_XY_ACTIVE_LOW = true;

// Parametri homing
constexpr long   HOME_Z_FAST_FREQ_HZ   = 1200;  // Discesa ricerca finecorsa Z (step/s)
constexpr long   HOME_Z_SLOW_FREQ_HZ   = 400;   // Secondo tocco di precisione Z (step/s)
constexpr double HOME_Z_BACKOFF_MM     = 3.0;   // Risalita tra primo e secondo tocco Z (mm)
constexpr double HOME_Z_MAX_TRAVEL_MM  = 220.0; // Corsa massima di sicurezza homing Z (mm)

constexpr long   HOME_XY_FAST_FREQ_HZ  = 1200;  // Avvicinamento homing XY (step/s)
constexpr long   HOME_XY_SLOW_FREQ_HZ  = 400;   // Secondo tocco di precisione XY (step/s)
constexpr double HOME_XY_BACKOFF_DEG   = 2.0;   // Rilascio in avanti tra 1° e 2° tocco XY (gradi motore)
constexpr double HOME_XY_MAX_DEG       = 60.0;  // Corsa massima di sicurezza homing XY (gradi motore)
constexpr long   HOME_DOCK_FREQ_HZ     = 2800;  // Velocità dolce di ingresso finale (0, 30mm) -> home (0, 0)
constexpr double HOME_REZERO_CREEP_DEG = 8.0;   // Extra corsa lenta dritta indietro su 'home' per confermare G35
constexpr long   HOME_REZERO_FREQ_HZ   = 650;   // Velocità dolce ricerca G35 al rientro in 'home' (step/s)

// Parametri PWM servo pinza (Miuzei 25 kg 270 deg: 500..2500 us @ 50 Hz)
constexpr int    SERVO_PWM_FREQ_HZ   = 50;
constexpr int    SERVO_PWM_RES_BITS  = 16;
constexpr int    SERVO_LEDC_CHANNEL  = 0;
constexpr int    SERVO_MIN_US        = 500;
constexpr int    SERVO_MAX_US        = 2500;
constexpr double SERVO_MAX_DEG       = 270.0;

// ---------------- Parametri stepper e meccanica ----------------
constexpr int FULL_STEPS_PER_REV = 200; // 17HS19: 1.8 gradi/step
constexpr int MICROSTEPPING_L    = 64;  // TMC2209: MS1 scollegato, MS2 = 3.3V
constexpr int MICROSTEPPING_R    = 64;  // TMC2209: MS1 scollegato, MS2 = 3.3V
constexpr int MICROSTEPPING_Z    = 8;   // TMC2209: MS1 e MS2 scollegati

// Rapporti di riduzione meccanici (giri motore per 1 giro uscita)
// L/R: nominale 16T->100T (6.25), calibrato su 35 punti misurati = 6.51 (RMS ~1.6 mm)
constexpr double GEAR_RATIO_L = 6.51;
constexpr double GEAR_RATIO_R = 6.51;
// Z: 3.0 = riduzione 1:3 | 1.0 = diretto 1:1 | 0.5 = moltiplicazione 2:1 (0.5 giri motore = 1 giro vite)
constexpr double GEAR_RATIO_Z = 0.5;
// Passo (lead) della vite T8 in mm per giro completo della vite:
// T8x8 (4 principi, standard stampanti 3D) = 8.0 mm/giro (se T8x2 metti 2.0, se T8x4 metti 4.0)
constexpr double LEAD_Z_MM    = 8.0;

// Impostare a true se il senso positivo del motore è invertito sul cablaggio fisico
constexpr bool INVERT_DIR_L = false;
constexpr bool INVERT_DIR_R = true;
constexpr bool INVERT_DIR_Z = true; // Se z+10 scende invece di salire, inverti questo flag

constexpr double STEPS_PER_DEG_L =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_L * GEAR_RATIO_L) / 360.0;
constexpr double STEPS_PER_DEG_R =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_R * GEAR_RATIO_R) / 360.0;
constexpr double STEPS_PER_MM_Z =
    (static_cast<double>(FULL_STEPS_PER_REV) * MICROSTEPPING_Z * GEAR_RATIO_Z) / LEAD_Z_MM;

// Temporizzazione step coordinati L/R (1/64 microstepping su TMC2209)
constexpr long STEP_PULSE_US = 2;     // TMC2209 richiede >= 0.1 us
constexpr long MIN_FREQ_HZ   = 1600;  // Frequenza iniziale/finale rampa L/R (coppia sicura StealthChop2)
constexpr long MAX_FREQ_HZ   = 11000; // Frequenza di crociera L/R (step/s)
constexpr long RAMP_STEPS    = 2400;  // Passi di accelerazione/decelerazione L/R

// Approccio unidirezionale anti-backlash in spazio giunti:
// Ogni arrivo su XY termina SEMPRE con L in diminuzione (-APPROACH_DEG_L) e R in aumento (+APPROACH_DEG_R)
// (cioè ritraendo leggermente i bracci verso la base: sicuro sia in home sia su a1..h8 e cemetery)
constexpr bool ENABLE_ANTI_BACKLASH        = true;
constexpr double BACKLASH_APPROACH_DEG     = 1.0;  // gradi extra per appoggio sul dente (~3 mm, corto e dolce)
constexpr long BACKLASH_FREQ_HZ            = 2200; // velocità dolce dell'appoggio finale sul dente (step/s)
constexpr long SLOW_START_FREQ_HZ          = 900;  // frequenza di partenza rampa per movimenti lenti (home/backlash)
constexpr unsigned long BACKLASH_SETTLE_MS = 60;
constexpr long BACKLASH_APPROACH_STEPS_L =
    static_cast<long>(BACKLASH_APPROACH_DEG * STEPS_PER_DEG_L + 0.5);
constexpr long BACKLASH_APPROACH_STEPS_R =
    static_cast<long>(BACKLASH_APPROACH_DEG * STEPS_PER_DEG_R + 0.5);

// Waypoint di sicurezza rettilineo davanti a home (0, 0):
// In home la testa è incastrata/vincolata sul profilato 2020, quindi prima di uscire da home o
// prima di rientrarci passa SEMPRE in rettilineo da (0, HOME_CLEAR_Y_MM) per evitare incastri laterali!
constexpr double HOME_CLEAR_X_MM = 0.0;
constexpr double HOME_CLEAR_Y_MM = 30.0;

// Temporizzazione step asse Z (1/8 microstepping su TMC2209)
constexpr long STEP_PULSE_Z_US = 2;
constexpr long MIN_FREQ_Z_HZ   = 600;
long maxFreqZHz                = 4000; // Modificabile a runtime con 'zf <Hz>'
constexpr long RAMP_STEPS_Z    = 400;

// Limiti software asse Z (attivi dopo homez/homing/forcehome):
// Dopo la prima calibrazione lo script si fida dello zero Z e NON rilegge G34 durante i movimenti normali,
// così un falso contatto sul cavo dell'endstop Z non azzera mai Z a mezz'aria!
constexpr double Z_SOFT_MIN_MM = 0.0;
constexpr double Z_SOFT_MAX_MM = 150.0;

// ---------------- Geometria SCARA & Testa (quote da ChessBot.blend) ----------------
// Coordinate dei due motori L/R nel sistema di riferimento con origine (0, 0) = HOME su endstop G35
constexpr double ORIGIN_L_X = -45.0;
constexpr double ORIGIN_L_Y = -118.12; // Aggiornato da ChessBot.blend (nuova testa su HW_Endstop_XY; era -92.1)
constexpr double ORIGIN_R_X =  45.0;
constexpr double ORIGIN_R_Y = -118.12; // Uguale a ORIGIN_L_Y
constexpr double ARM_A      = 183.0;   // Braccio prossimale (180.0 in ChessBot.blend; 183.0 calibrato sul braccio fisico)
constexpr double ARM_B      = 230.0;   // Braccio distale (gomito -> perno polso)

// Parametri scacchiera (8 caselle reali = 254 mm -> 31.75 mm/casella, centro d1/e1 a Y = 24.29 mm da HOME)
constexpr double SQUARE_SIZE_MM = 254.0 / 8.0;
constexpr double ROW1_CENTER_Y  = 24.29; // Aggiornato da ChessBot.blend (centro pinze in HOME -> centro d1/e1; era 51.4)

// Offset della scacchiera rispetto a home (0, 0) in mm:
// +X = più a destra, +Y = più avanti
constexpr double BOARD_OFFSET_X = 0.0;
constexpr double BOARD_OFFSET_Y = 0.0;

// Correzione angolare di azzeramento home (da calibrazione su 35 punti: dL = -1.55 deg, dR = +0.37 deg)
constexpr double HOME_ANGLE_OFFSET_L = -1.55;
constexpr double HOME_ANGLE_OFFSET_R =  0.37;

// Compensazione automatica caduta (flessione) bracci lungo Y tramite asse Z:
// Da riga 1 (a1) a riga 8 (a8) la testa scende di 3.0 mm -> Z sale linearmente con Y
constexpr double Z_DROOP_MM_A1_TO_A8   = 3.0;
constexpr double Z_COMP_SLOPE_PER_MM_Y = Z_DROOP_MM_A1_TO_A8 / (7.0 * SQUARE_SIZE_MM);

constexpr double RAD_TO_DEG_VAL = 180.0 / PI;

// ---------------- Stato corrente ----------------
// All'avvio il robot NON assume di essere in home finché non riceve il segnale dall'endstop XY (G35)!
bool isHomedXY = false;
bool isHomedZ  = false;

double homeAngleL    = 0.0;
double homeAngleR    = 0.0;
double currentX      = 0.0;
double currentY      = 0.0;
double currentZMm    = 0.0; // Quota logica Z impostata dall'utente (al netto della compensazione Y)
double currentAngleL = 0.0;
double currentAngleR = 0.0;
long currentStepsL   = 0;   // Step relativi alla posizione home (0,0)
long currentStepsR   = 0;
long currentStepsZ   = 0;   // Step fisici Z relativi a Z = 0 mm
long homeClearStepsL = 0;
long homeClearStepsR = 0;
bool servoAttached   = false;
double currentServoDeg = -1.0; // -1 = inattivo (non pilotato all'avvio per sicurezza meccanica)

// ---------------- Lettura Endstop con filtro anti-disturbi ----------------
inline bool readEndstopRaw(int pin, bool activeLow) {
  const int val = digitalRead(pin);
  return activeLow ? (val == LOW) : (val == HIGH);
}

// Filtro rapido per i loop di homing (0 overhead quando aperto; 8 letture consecutive quando scatta)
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

// Filtro debounce robusto (15 ms) per rilevamento a riposo / avvio / attesa homing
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

// ---------------- Controllo Servo Pinza ----------------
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

// ---------------- Cinematica Inversa (IK) ----------------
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

// ---------------- Movimento Motori L/R (XY) ----------------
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

// Movimento simmetrico lento lungo Y per homing XY (-Y = verso home: L negativo, R positivo)
// Restituisce true se fermato dall'endstop XY (o se stopOnTrigger == false, al termine dei passi).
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

  // Direzione di arrivo unidirezionale scelta: L negativo (verso home), R positivo (verso home).
  // Se entrambi gli assi si stanno già avvicinando in quel verso con corsa sufficiente, movimento diretto!
  const bool alreadyAlignedL = (deltaL <= -BACKLASH_APPROACH_STEPS_L);
  const bool alreadyAlignedR = (deltaR >=  BACKLASH_APPROACH_STEPS_R);

  if (!ENABLE_ANTI_BACKLASH || (alreadyAlignedL && alreadyAlignedR)) {
    moveMotorsSimultaneous(deltaL, deltaR);
    return;
  }

  // Punto di pre-avvicinamento: sposta di soli BACKLASH_APPROACH_DEG (+1 deg su L, -1 deg su R)
  // e fa l'appoggio finale sul dente LENTAMENTE (BACKLASH_FREQ_HZ) per evitare perdita passi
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

  // 1) Se parto da home verso un altro punto: esco prima in rettilineo a (0, +HOME_CLEAR_Y_MM)
  if (startingFromHome && !goingToHome) {
    moveMotorsSimultaneousEx(homeClearStepsL - currentStepsL, homeClearStepsR - currentStepsR, HOME_DOCK_FREQ_HZ, false);
    currentStepsL = homeClearStepsL;
    currentStepsR = homeClearStepsR;
    moveXYWithAntiBacklash(targetStepsL, targetStepsR);
    return;
  }

  // 2) Se sto tornando in home da un altro punto: mi allineo prima a (0, +HOME_CLEAR_Y_MM),
  //    poi entro dritto a (0, 0) PIANO (HOME_DOCK_FREQ_HZ) fermandomi subito appena scatta l'endstop G35!
  if (goingToHome && !startingFromHome) {
    moveMotorsSimultaneous(homeClearStepsL - currentStepsL, homeClearStepsR - currentStepsR);
    currentStepsL = homeClearStepsL;
    currentStepsR = homeClearStepsR;
    delay(BACKLASH_SETTLE_MS);
    moveMotorsSimultaneousEx(targetStepsL - currentStepsL, targetStepsR - currentStepsR, HOME_DOCK_FREQ_HZ, true);
    return;
  }

  // 3) Movimento normale fuori dalla home
  moveXYWithAntiBacklash(targetStepsL, targetStepsR);
}

// ---------------- Movimento Asse Z con protezione finecorsa G34 ----------------
// Restituisce il numero di step con segno realmente eseguiti; hitEndstop = true se bloccato da G34 in discesa.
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
  Serial.printf("Asse Z: 1/%d, gear ratio %.2f, T8 lead %.1f mm -> %.2f step/mm | Comp. caduta a1->a8: +%.2f mm\n",
                MICROSTEPPING_Z, GEAR_RATIO_Z, LEAD_Z_MM, STEPS_PER_MM_Z, Z_DROOP_MM_A1_TO_A8);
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

    if (isHomedZ) {
      double physZMm = targetZMm + compZMm;
      if (physZMm < Z_SOFT_MIN_MM) {
        targetZMm = Z_SOFT_MIN_MM - compZMm;
        Serial.printf("[LIMITE Z] Bloccato al minimo software (%.1f mm).\n", Z_SOFT_MIN_MM);
      } else if (physZMm > Z_SOFT_MAX_MM) {
        targetZMm = Z_SOFT_MAX_MM - compZMm;
        Serial.printf("[LIMITE Z] Bloccato al massimo software (%.1f mm).\n", Z_SOFT_MAX_MM);
      }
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

  // Calcolo step assoluti rispetto agli angoli di home (0,0) per evitare accumulo di errori di arrotondamento
  const long targetStepsL = lround((targetAngleL - homeAngleL) * STEPS_PER_DEG_L);
  const long targetStepsR = lround((targetAngleR - homeAngleR) * STEPS_PER_DEG_R);
  const double targetCompZMm = zCompensationMm(targetY);
  const long targetStepsZ = lround((currentZMm + targetCompZMm) * STEPS_PER_MM_Z);

  const long deltaStepsL = targetStepsL - currentStepsL;
  const long deltaStepsR = targetStepsR - currentStepsR;
  const long deltaStepsZ = targetStepsZ - currentStepsZ;

  Serial.printf("Spostamento verso %s -> XY: (%.2f, %.2f) | Comp Z: %+.2f mm | Angoli L/R: (%.2f, %.2f) deg | Delta step L/R/Z: (%ld, %ld, %ld)\n",
                label.c_str(), targetX, targetY, targetCompZMm, targetAngleL, targetAngleR,
                deltaStepsL, deltaStepsR, deltaStepsZ);

  const bool startingFromHome = (currentStepsL == 0 && currentStepsR == 0);
  const bool goingToHome = (label == "home") || (fabs(targetX) < 1.0 && fabs(targetY) < 1.0);

  // Muove Z separatamente da L/R per evitare picchi di corrente/perdita passi con 3 motori insieme:
  // sale PRIMA di muovere XY (così non striscia) e scende DOPO aver mosso XY
  // (non rilegge G34 durante la compensazione Z: si fida dello zero Z calibrato)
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

  // Se siamo rientrati in home, verifica l'endstop G35 ed eventualmente recupera piccoli giochi fino a HOME_REZERO_CREEP_DEG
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

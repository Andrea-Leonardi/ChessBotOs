/*
 * ChessBotOs — Clock Console HMI Firmware (Node 3: ES3C40P 4.0" IPS Touch + ES8311 Audio)
 *
 * Hardware (diymore / Guition ES3C40P):
 *   - MCU:          ESP32-S3 (16 MB Flash, 8 MB OPI PSRAM, native USB-CDC)
 *   - Display:      4.0" 320x480 IPS ST7796S SPI (used in 480x320 landscape)
 *   - Touch:        FT6336U capacitive touch (I2C port 0: SDA=16, SCL=15, addr 0x38)
 *   - Audio:        ES8311 codec (I2C addr 0x18) + FM8002E speaker amp (PA_EN=GPIO 1, active LOW)
 *                   I2S Full-Duplex: MCLK=4, BCLK=5, DIN=6, WS=7, DOUT=8
 *   - Top Button:   Optional physical MX mechanical switch on GPIO 21 (INPUT_PULLUP -> GND)
 *
 * Required Arduino library:
 *   - LovyanGFX (by lovyan03)
 *
 * Board / CLI settings:
 *   FQBN: esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,CDCOnBoot=cdc
 *
 * Serial / Host JSON-line protocol (115200 baud, ready for Wi-Fi / PC orchestrator):
 *   Console -> Host (events emitted as single-line JSON):
 *     {"evt":"game_start","human_white":true,"elo":1500,"min":10,"inc":0,"untimed":false}
 *     {"evt":"turn_done"}
 *     {"evt":"hint_req"} | {"evt":"draw_offer"} | {"evt":"resign"}
 *     {"evt":"auto_setup"} | {"evt":"calib","action":"homing|gripper|vision|autocal"}
 *     {"evt":"puzzle","id":0} | {"evt":"promo","piece":"q|r|b|n"}
 *   Host -> Console (commands accepted over Serial, one command per line):
 *     STATE:HUMAN | STATE:SCAN | STATE:THINK | STATE:MOVE | STATE:CHECK
 *     MOVE:<txt> (e.g. MOVE:1. e2->e4) | HINT:<txt> | ALERT:<msg> | PROMO
 *     GAMEOVER:<reason>|<winner> | SETUP:<pct>|<msg> | HOST:ONLINE
 */

#include <Arduino.h>
#include <math.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_wifi.h>
#include <WebServer.h>
#include <LovyanGFX.hpp>
#include <driver/i2s_std.h>
#include "credentials.h"

enum ScreenId : uint8_t {
  SCR_HOME = 0,
  SCR_COLOR,
  SCR_DIFF,
  SCR_CUSTOM_ELO,
  SCR_CLOCK,
  SCR_CUSTOM_CLOCK,
  SCR_GAME,
  SCR_PAUSE,
  SCR_GAME_OVER,
  SCR_AUTO_SETUP,
  SCR_PUZZLE,
  SCR_CALIB,
  SCR_SETTINGS,
  SCR_ALERT,
  SCR_PROMO,
  SCR_MOTOR_JOG,
  SCR_BOARD_CHECK,
  SCR_LIVE_TRIM,
  SCR_RESUME_SETUP
};

enum GamePhase : uint8_t {
  PH_HUMAN_TURN = 0,
  PH_SCANNING,
  PH_BOT_THINK,   // Bot clock ticks ONLY here (Fair Clock rule!)
  PH_BOT_MOVING,  // Both clocks paused while SCARA physically moves!
  PH_PAUSED
};

void goScreen(ScreenId s);

// ============================================================================
// 1. HARDWARE PINOUT & LOVYANGFX DISPLAY + TOUCH DRIVER (ES3C40P)
// ============================================================================
static constexpr int        PIN_PA_EN    = 1;           // FM8002E amplifier enable (LOW = ON)
static constexpr int        PIN_MX_BTN   = 21;          // External MX top button (active LOW)
static constexpr gpio_num_t PIN_I2S_MCLK = GPIO_NUM_4;
static constexpr gpio_num_t PIN_I2S_BCLK = GPIO_NUM_5;
static constexpr gpio_num_t PIN_I2S_DIN  = GPIO_NUM_6;
static constexpr gpio_num_t PIN_I2S_WS   = GPIO_NUM_7;
static constexpr gpio_num_t PIN_I2S_DOUT = GPIO_NUM_8;
static constexpr uint8_t    ES8311_ADDR  = 0x18;
static constexpr int        I2C_PORT_NUM = 0;           // Shared safely via LovyanGFX I2C helpers
static constexpr uint32_t   SAMPLE_RATE  = 16000;

class LGFX_ES3C40P : public lgfx::LGFX_Device {
  lgfx::Panel_ST7796 _panel;
  lgfx::Bus_SPI      _bus;
  lgfx::Light_PWM    _light;
  lgfx::Touch_FT5x06 _touch; // FT6336U is register-compatible with FT5x06 (0x38)

public:
  LGFX_ES3C40P() {
    {
      auto cfg = _bus.config();
      cfg.spi_host    = SPI2_HOST;
      cfg.spi_mode    = 0;
      cfg.freq_write  = 40000000;
      cfg.freq_read   = 16000000;
      cfg.spi_3wire   = false;
      cfg.use_lock    = true;
      cfg.dma_channel = SPI_DMA_CH_AUTO;
      cfg.pin_sclk    = 12;
      cfg.pin_mosi    = 11;
      cfg.pin_miso    = 13;
      cfg.pin_dc      = 46;
      _bus.config(cfg);
      _panel.setBus(&_bus);
    }
    {
      auto cfg = _panel.config();
      cfg.pin_cs       = 10;
      cfg.pin_rst      = -1;
      cfg.pin_busy     = -1;
      cfg.panel_width  = 320;
      cfg.panel_height = 480;
      cfg.invert       = true;
      cfg.rgb_order    = false;
      cfg.bus_shared   = false;
      _panel.config(cfg);
    }
    {
      auto cfg = _light.config();
      cfg.pin_bl      = 45;
      cfg.invert      = false;
      cfg.freq        = 44100;
      cfg.pwm_channel = 7;
      _light.config(cfg);
      _panel.setLight(&_light);
    }
    {
      auto cfg = _touch.config();
      cfg.x_min           = 0;
      cfg.x_max           = 319;
      cfg.y_min           = 0;
      cfg.y_max           = 479;
      cfg.pin_int         = 17;
      cfg.pin_rst         = 18;
      cfg.bus_shared      = false;
      cfg.offset_rotation = 0;
      cfg.i2c_port        = I2C_PORT_NUM;
      cfg.i2c_addr        = 0x38;
      cfg.pin_sda         = 16;
      cfg.pin_scl         = 15;
      cfg.freq            = 400000;
      _touch.config(cfg);
      _panel.setTouch(&_touch);
    }
    setPanel(&_panel);
  }
};

LGFX_ES3C40P lcd;

// ============================================================================
// 2. COLOR PALETTE (Minimalist Dark Slate + Emerald + Chess Gold)
// ============================================================================
static constexpr uint16_t COL_BG         = 0x08A3; // #0E131B deep slate
static constexpr uint16_t COL_TOPBAR     = 0x10E4; // #131B26 header bar
static constexpr uint16_t COL_CARD       = 0x1946; // #192434 card surface
static constexpr uint16_t COL_CARD_ALT   = 0x21A8; // #203146 pressed / highlight card
static constexpr uint16_t COL_BORDER     = 0x324B; // #30475E subtle divider
static constexpr uint16_t COL_TEXT       = 0xF7BE; // #F4F7FA primary text
static constexpr uint16_t COL_MUTED      = 0x8C73; // #8A9BB0 secondary text
static constexpr uint16_t COL_EMERALD    = 0x15D0; // #10B981 primary action / active turn
static constexpr uint16_t COL_EMERALD_DK = 0x0B88; // #0B6E4F dark emerald fill
static constexpr uint16_t COL_GOLD       = 0xFCE1; // #F59E0B chess gold / Fair Clock pause
static constexpr uint16_t COL_GOLD_DK    = 0x5260; // #544C00 dark amber fill
static constexpr uint16_t COL_RED        = 0xE9E7; // #EF4444 danger / check / alert
static constexpr uint16_t COL_RED_DK     = 0x60A2; // #601414 dark red fill
static constexpr uint16_t COL_BLUE       = 0x3C3E; // #3B82F6 info / secondary
static constexpr uint16_t COL_CLOCK_ACT  = 0xF7DF; // #F8FAFC active tournament clock face
static constexpr uint16_t COL_CLOCK_TXT  = 0x0883; // #0F172A dark clock digits on active face

// ============================================================================
// 3. ES8311 AUDIO ENGINE (Clean Discrete Chess Chimes & Clicks)
// ============================================================================
static i2s_chan_handle_t i2sTx = nullptr;
static bool codecReady = false;
static uint8_t volLevel = 2; // 0=MUTO, 1=BASSO, 2=MEDIO, 3=ALTO
static const uint8_t VOL_REGS[4]   = { 0x00, 0x9E, 0xB4, 0xC4 };
static const char*   VOL_NAMES[4]  = { "MUTO", "BASSO", "MEDIO", "ALTO" };

bool es8311Write(uint8_t reg, uint8_t val) {
  auto res = lgfx::i2c::writeRegister8(I2C_PORT_NUM, ES8311_ADDR, reg, val, 400000);
  return res.has_value();
}

uint8_t es8311Read(uint8_t reg) {
  auto res = lgfx::i2c::readRegister8(I2C_PORT_NUM, ES8311_ADDR, reg, 400000);
  return res.has_value() ? res.value() : 0xFF;
}

void speakerAmp(bool on) {
  digitalWrite(PIN_PA_EN, on ? LOW : HIGH);
}

bool initAudioHardware() {
  pinMode(PIN_PA_EN, OUTPUT);
  speakerAmp(false);

  i2s_chan_config_t chanCfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chanCfg.auto_clear = true;
  if (i2s_new_channel(&chanCfg, &i2sTx, nullptr) != ESP_OK) return false;

  i2s_std_config_t stdCfg = {};
  stdCfg.clk_cfg               = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
  stdCfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;
  stdCfg.slot_cfg              = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
  stdCfg.gpio_cfg.mclk         = PIN_I2S_MCLK;
  stdCfg.gpio_cfg.bclk         = PIN_I2S_BCLK;
  stdCfg.gpio_cfg.ws           = PIN_I2S_WS;
  stdCfg.gpio_cfg.dout         = PIN_I2S_DOUT;
  stdCfg.gpio_cfg.din          = I2S_GPIO_UNUSED;

  if (i2s_channel_init_std_mode(i2sTx, &stdCfg) != ESP_OK) return false;
  i2s_channel_enable(i2sTx);
  delay(25);

  if (es8311Read(0xFD) != 0x83) return false;

  // Minimal clean DAC-only initialization for crisp UI chimes
  es8311Write(0x00, 0x1F);
  delay(15);
  es8311Write(0x00, 0x00);
  es8311Write(0x00, 0x80);
  es8311Write(0x01, 0x3F);
  es8311Write(0x02, 0x00);
  es8311Write(0x03, 0x10);
  es8311Write(0x04, 0x10);
  es8311Write(0x05, 0x00);
  es8311Write(0x06, 0x03);
  es8311Write(0x07, 0x00);
  es8311Write(0x08, 0xFF);
  es8311Write(0x09, 0x0C);
  es8311Write(0x0B, 0x00);
  es8311Write(0x0C, 0x00);
  es8311Write(0x0D, 0x01);
  delay(15);
  es8311Write(0x12, 0x00);
  es8311Write(0x13, 0x10);
  es8311Write(0x31, 0x00);
  es8311Write(0x32, VOL_REGS[volLevel]);
  es8311Write(0x37, 0x08);
  return true;
}

void setAudioVolume(uint8_t lvl) {
  volLevel = lvl % 4;
  if (codecReady) {
    es8311Write(0x32, VOL_REGS[volLevel]);
  }
}

void playToneRaw(float freqHz, uint16_t durationMs, float amp = 0.28f) {
  if (!codecReady || volLevel == 0 || !i2sTx) return;
  static int16_t buf[256 * 2];
  const size_t totalFrames = (size_t)((uint64_t)SAMPLE_RATE * durationMs / 1000);
  float phase = 0.0f;
  const float step = 2.0f * (float)M_PI * freqHz / (float)SAMPLE_RATE;
  size_t sent = 0;
  while (sent < totalFrames) {
    size_t n = min((size_t)256, totalFrames - sent);
    for (size_t i = 0; i < n; i++) {
      float env = 1.0f;
      size_t idx = sent + i;
      if (idx < 64) env = idx / 64.0f;
      else if (totalFrames - idx < 64) env = (totalFrames - idx) / 64.0f;
      int16_t s = (int16_t)(sinf(phase) * 32767.0f * amp * env);
      buf[i * 2]     = s;
      buf[i * 2 + 1] = s;
      phase += step;
    }
    size_t written = 0;
    i2s_channel_write(i2sTx, buf, n * 4, &written, pdMS_TO_TICKS(80));
    sent += n;
  }
}

void playSilence(uint16_t ms) {
  if (!codecReady || !i2sTx) return;
  static int16_t zeros[128 * 2] = {0};
  const size_t totalFrames = (size_t)((uint64_t)SAMPLE_RATE * ms / 1000);
  size_t sent = 0;
  while (sent < totalFrames) {
    size_t n = min((size_t)128, totalFrames - sent);
    size_t written = 0;
    i2s_channel_write(i2sTx, zeros, n * 4, &written, pdMS_TO_TICKS(50));
    sent += n;
  }
}

// Distinct, pleasant audio cues matching ChessBot UX specs
void sfxTap() {
  if (!codecReady || volLevel == 0) return;
  speakerAmp(true); delay(8);
  playToneRaw(920.0f, 24, 0.16f);
  playSilence(12);
  speakerAmp(false);
}

void sfxClockPress() {
  if (!codecReady || volLevel == 0) return;
  speakerAmp(true); delay(10);
  playToneRaw(620.0f, 35, 0.25f);
  playToneRaw(480.0f, 30, 0.18f);
  playSilence(15);
  speakerAmp(false);
}

void sfxYourTurn() { // Mini-bip when robot returns to Park Pose
  if (!codecReady || volLevel == 0) return;
  speakerAmp(true); delay(12);
  playToneRaw(784.0f, 70, 0.24f);
  playToneRaw(1046.5f, 100, 0.24f);
  playSilence(20);
  speakerAmp(false);
}

void sfxStartup() {
  if (!codecReady || volLevel == 0) return;
  speakerAmp(true); delay(15);
  playToneRaw(523.25f, 95, 0.22f);
  playToneRaw(659.25f, 95, 0.22f);
  playToneRaw(783.99f, 150, 0.25f);
  playSilence(25);
  speakerAmp(false);
}

void sfxAlert() {
  if (!codecReady || volLevel == 0) return;
  speakerAmp(true); delay(12);
  playToneRaw(330.0f, 110, 0.30f);
  playSilence(45);
  playToneRaw(260.0f, 160, 0.30f);
  playSilence(20);
  speakerAmp(false);
}

// ============================================================================
// 4. APPLICATION STATE & CHESS GAME CONFIGURATION
// ============================================================================
struct DiffPreset {
  const char* name;
  const char* sub;
  int         elo;
};

static const DiffPreset DIFF_PRESETS[6] = {
  { "Principiante", "~800 ELO",       800  },
  { "Amatore",      "~1200 ELO",      1200 },
  { "Intermedio",   "~1500 ELO",      1500 },
  { "Avanzato",     "~1900 ELO",      1900 },
  { "Esperto",      "~2300 ELO",      2300 },
  { "Massimo",      "Stockfish Max",  3000 }
};

struct ClockPreset {
  const char* name;
  const char* tag;
  int         minutes;
  int         incSec;
  bool        untimed;
};

static const ClockPreset CLOCK_PRESETS[7] = {
  { "3 + 2",       "Blitz",     3,  2, false },
  { "5 + 0",       "Blitz",     5,  0, false },
  { "5 + 3",       "Blitz",     5,  3, false },
  { "10 + 0",      "Rapid",    10,  0, false },
  { "15 + 10",     "Rapid",    15, 10, false },
  { "30 + 0",      "Classic",  30,  0, false },
  { "Senza Tempo", "Libero",    0,  0, true  }
};

struct PuzzlePreset {
  const char* title;
  const char* sub;
  const char* fen;
};

static const PuzzlePreset PUZZLES[3] = {
  { "Matto in 1 (Corridoio)",  "Bianco muove — Facile",     "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1" },
  { "Matto Affogato (Cavallo)","Bianco muove — Intermedio", "r1b3kr/ppp1Bp1p/1b6/n2P4/2p3q1/2Q2N2/P4PPP/R4RK1 w - - 1 1" },
  { "Sacrificio di Donna",     "Bianco muove — Avanzato",   "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1" }
};

// Runtime state
static ScreenId  curScreen      = SCR_HOME;
static ScreenId  prevScreen     = SCR_HOME;
static bool      hostOnline     = false; // True when PC orchestrator is actively connected
static uint32_t  hostLastSeenMs = 0;
static uint8_t   brightIdx      = 2;
static const uint8_t BRIGHT_LVL[3] = { 80, 165, 255 };
static uint8_t   rotMode        = 1;     // 1 or 3 (480x320 landscape)

// Non-blocking dual-SSID Wi-Fi + HTTP API server (port 80)
static WebServer httpServer(80);
static bool      httpStarted    = false;
static uint8_t   wifiNetIdx     = 0;
static uint32_t  wifiTryStartMs = 0;
static bool      wifiWasConn    = false;
static char      wifiIpStr[24]  = "WiFi...";

// Outbound event queue for Wi-Fi HTTP polling (/events) alongside USB Serial
static constexpr int EVT_Q_CAP  = 16;
static String    evtQueue[EVT_Q_CAP];
static int       evtHead        = 0;
static int       evtTail        = 0;
static int       evtCount       = 0;

void processHostLine(String line);
void renderHome();
void renderSettings();

// New-game selections
static bool      humanIsWhite   = true;
static int       selectedElo    = 1500;
static char      diffLabel[24]  = "Intermedio";
static int       customElo      = 1400;
static int       clockMin       = 10;
static int       clockIncSec    = 0;
static bool      clockUntimed   = false;
static int       customMin      = 10;
static int       customInc      = 5;

// Live game state (Fair Clock)
static GamePhase gamePhase      = PH_HUMAN_TURN;
static GamePhase phaseBeforePause = PH_HUMAN_TURN;
static int64_t   humanTimeMs    = 600000;
static int64_t   botTimeMs      = 600000;
static uint32_t  lastTickMs     = 0;
static uint32_t  simPhaseMs     = 0;     // Standalone interactive simulation when PC offline
static int       moveNumber     = 1;
static bool      inCheck        = false;
static char      lastMoveStr[32]= "Pronti — fai la tua mossa";
static char      hintStr[32]    = "";
static char      gameOverReason[32] = "SCACCO MATTO";
static char      gameOverWinner[32] = "Vince ChessBot";
static char      alertMsg[96]   = "Mossa non valida! Sistema il pezzo e riprova.";

// Auto-setup & calibration status
static uint8_t   setupStage     = 0;     // 0=prompt, 1=running, 2=done
static int       setupPct       = 0;
static char      setupMsg[64]   = "In attesa di conferma...";
static char      calibStatus[64]= "Seleziona un test (richiede PC connesso)";
static char      jogStatus[48]  = "Pronto (XY / Z / Mot L-R)";
static char      boardCheckTitle[40]  = "COLORI INVERTITI!";
static char      boardCheckDetail[96] = "Lato robot (1-2) non corrisponde al colore.";
static bool      boardCheckManual     = false;
static float     trimSessionX         = 0.0f;
static float     trimSessionY         = 0.0f;
static ScreenId  trimReturnScreen     = SCR_GAME;
static char      trimStatus[56]       = "Tocca - / + per correggere subito";

// Concentric Bambu-Lab-style Jog Wheel geometry (left half of SCR_MOTOR_JOG)
static constexpr int JOG_CX    = 128;
static constexpr int JOG_CY    = 152;
static constexpr int JOG_R_HM  = 28;
static constexpr int JOG_R_IN1 = 33;
static constexpr int JOG_R_IN2 = 63;
static constexpr int JOG_R_OT1 = 68;
static constexpr int JOG_R_OT2 = 100;

// Touch & button debounce
static bool      touchWasDown   = false;
static uint32_t  lastTouchMs    = 0;
static bool      mxBtnLast      = HIGH;
static uint32_t  lastMxMs       = 0;

// ============================================================================
// 5. BUTTON HIT-TEST REGISTRY & VECTOR UI HELPERS
// ============================================================================
struct TouchRect {
  int x, y, w, h;
  uint8_t id;
};

static TouchRect hitList[20];
static uint8_t   hitCount = 0;

void clearHits() { hitCount = 0; }

void regHit(int x, int y, int w, int h, uint8_t id) {
  if (hitCount < 20) hitList[hitCount++] = { x, y, w, h, id };
}

int findHit(int tx, int ty) {
  for (uint8_t i = 0; i < hitCount; i++) {
    const auto& r = hitList[i];
    if (tx >= r.x && tx <= r.x + r.w && ty >= r.y && ty <= r.y + r.h) {
      return r.id;
    }
  }
  return -1;
}

void drawCrownIcon(int cx, int cy, int s, uint16_t col) {
  // Crisp minimalist chess crown vector icon
  lcd.fillTriangle(cx - s, cy + s / 2, cx - s, cy - s / 2, cx - s / 3, cy + s / 6, col);
  lcd.fillTriangle(cx - s / 2, cy + s / 2, cx, cy - (s * 3) / 4, cx + s / 2, cy + s / 2, col);
  lcd.fillTriangle(cx + s, cy + s / 2, cx + s, cy - s / 2, cx + s / 3, cy + s / 6, col);
  lcd.fillRoundRect(cx - s, cy + s / 3, s * 2 + 1, max(3, s / 3), 2, col);
}

void drawPawnIcon(int cx, int cy, int s, uint16_t fill, uint16_t outline) {
  lcd.fillCircle(cx, cy - s / 2, s / 3, fill);
  lcd.drawCircle(cx, cy - s / 2, s / 3, outline);
  lcd.fillTriangle(cx, cy - s / 4, cx - (s * 2) / 3, cy + (s * 2) / 3, cx + (s * 2) / 3, cy + (s * 2) / 3, fill);
  lcd.drawLine(cx, cy - s / 4, cx - (s * 2) / 3, cy + (s * 2) / 3, outline);
  lcd.drawLine(cx, cy - s / 4, cx + (s * 2) / 3, cy + (s * 2) / 3, outline);
  lcd.fillRoundRect(cx - (s * 3) / 4, cy + (s * 2) / 3, (s * 3) / 2 + 1, max(4, s / 4), 2, fill);
  lcd.drawRoundRect(cx - (s * 3) / 4, cy + (s * 2) / 3, (s * 3) / 2 + 1, max(4, s / 4), 2, outline);
}

void drawBoardIcon(int x, int y, int sz, uint16_t c1, uint16_t c2) {
  int cell = sz / 4;
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      lcd.fillRect(x + c * cell, y + r * cell, cell, cell, ((r + c) & 1) ? c2 : c1);
    }
  }
  lcd.drawRect(x, y, cell * 4, cell * 4, COL_BORDER);
}

void drawTopBar(const char* title, const char* rightTag = nullptr, bool showBack = false, uint8_t backId = 99) {
  lcd.fillRect(0, 0, 480, 44, COL_TOPBAR);
  lcd.drawFastHLine(0, 44, 480, COL_BORDER);

  if (showBack) {
    lcd.fillRoundRect(10, 7, 84, 30, 7, COL_CARD_ALT);
    lcd.drawRoundRect(10, 7, 84, 30, 7, COL_BORDER);
    lcd.setFont(&fonts::Font2);
    lcd.setTextDatum(MC_DATUM);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString("< Indietro", 52, 22);
    regHit(6, 2, 92, 40, backId);

    lcd.setFont(&fonts::FreeSansBold9pt7b);
    lcd.setTextDatum(ML_DATUM);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString(title, 108, 22);
  } else {
    drawCrownIcon(24, 22, 10, COL_GOLD);
    lcd.setFont(&fonts::FreeSansBold9pt7b);
    lcd.setTextDatum(ML_DATUM);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString(title, 44, 22);
  }

  if (rightTag) {
    lcd.setFont(&fonts::Font2);
    lcd.setTextDatum(MR_DATUM);
    lcd.setTextColor(COL_MUTED);
    lcd.drawString(rightTag, 466, 22);
  } else {
    // Live host / audio status pill on home screen
    const uint16_t pillCol = hostOnline ? COL_EMERALD_DK : COL_CARD;
    const uint16_t dotCol  = hostOnline ? COL_EMERALD    : COL_GOLD;
    lcd.fillRoundRect(348, 9, 122, 26, 13, pillCol);
    lcd.drawRoundRect(348, 9, 122, 26, 13, hostOnline ? COL_EMERALD : COL_BORDER);
    lcd.fillCircle(362, 22, 4, dotCol);
    lcd.setFont(&fonts::Font2);
    lcd.setTextDatum(ML_DATUM);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString(hostOnline ? "PC ONLINE" : "STANDALONE", 372, 22);
  }
}

void drawCardBtn(
  int x, int y, int w, int h,
  const char* title, const char* sub,
  uint16_t fillCol, uint16_t borderCol, uint16_t titleCol,
  uint8_t id, bool bigFont = false
) {
  lcd.fillRoundRect(x, y, w, h, 12, fillCol);
  lcd.drawRoundRect(x, y, w, h, 12, borderCol);
  regHit(x, y, w, h, id);

  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(titleCol);
  if (bigFont) {
    lcd.setFont(&fonts::FreeSansBold12pt7b);
    lcd.drawString(title, x + w / 2, sub ? (y + h / 2 - 11) : (y + h / 2));
  } else {
    lcd.setFont(&fonts::FreeSansBold9pt7b);
    lcd.drawString(title, x + w / 2, sub ? (y + h / 2 - 9) : (y + h / 2));
  }
  if (sub && sub[0]) {
    lcd.setFont(&fonts::Font2);
    lcd.setTextColor(COL_MUTED);
    lcd.drawString(sub, x + w / 2, y + h / 2 + 14);
  }
}

void emitEvent(const char* json) {
  // Always emit on USB Serial AND push into HTTP /events queue so both links stay in sync
  Serial.println(json);
  if (evtCount < EVT_Q_CAP) {
    evtQueue[evtTail] = String(json);
    evtTail = (evtTail + 1) % EVT_Q_CAP;
    evtCount++;
  } else {
    // Drop oldest if queue is full while offline
    evtHead = (evtHead + 1) % EVT_Q_CAP;
    evtQueue[evtTail] = String(json);
    evtTail = (evtTail + 1) % EVT_Q_CAP;
  }
}

void markHostSeen() {
  const bool wasOnline = hostOnline;
  hostOnline = true;
  hostLastSeenMs = millis();
  if (!wasOnline && curScreen == SCR_HOME) {
    renderHome();
  }
}

void startWifiAttempt(uint8_t idx) {
  wifiNetIdx = idx % 2;
  wifiTryStartMs = millis();
  const char* s = (wifiNetIdx == 0) ? ssid : ssid2;
  const char* p = (wifiNetIdx == 0) ? password : password2;
  if (!s || s[0] == '\0') {
    wifiNetIdx = (wifiNetIdx + 1) % 2;
    s = (wifiNetIdx == 0) ? ssid : ssid2;
    p = (wifiNetIdx == 0) ? password : password2;
  }
  WiFi.disconnect(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.begin(s, p);
  Serial.printf("[WIFI] Connecting to SSID #%u...\n", (unsigned)(wifiNetIdx + 1));
}

void setupHttpEndpoints() {
  httpServer.on("/status", HTTP_GET, []() {
    char resp[224];
    snprintf(resp, sizeof(resp),
             "{\"online\":true,\"host_online\":%s,\"screen\":%u,\"phase\":%u,\"ip\":\"%s\",\"rssi\":%d}",
             hostOnline ? "true" : "false", (unsigned)curScreen, (unsigned)gamePhase, wifiIpStr, (int)WiFi.RSSI());
    httpServer.send(200, "application/json", resp);
  });

  httpServer.on("/events", HTTP_GET, []() {
    markHostSeen();
    String out = "[";
    bool first = true;
    while (evtCount > 0) {
      if (!first) out += ",";
      out += evtQueue[evtHead];
      evtHead = (evtHead + 1) % EVT_Q_CAP;
      evtCount--;
      first = false;
    }
    out += "]";
    httpServer.send(200, "application/json", out);
  });

  auto handleCmd = []() {
    markHostSeen();
    String c = httpServer.hasArg("c") ? httpServer.arg("c") : httpServer.arg("plain");
    c.trim();
    if (c.isEmpty()) {
      httpServer.send(400, "text/plain", "missing cmd");
      return;
    }
    // Reply 200 OK immediately so LCD redraws / audio chimes never stall the PC HTTP client
    httpServer.send(200, "text/plain", "OK");
    processHostLine(c);
  };
  httpServer.on("/cmd", HTTP_GET, handleCmd);
  httpServer.on("/cmd", HTTP_POST, handleCmd);

  httpServer.begin();
  httpStarted = true;
  Serial.printf("[HTTP] Console API ready at http://%s/ (endpoints: /status, /events, /cmd)\n", wifiIpStr);
}

static WiFiUDP   wifiKeepaliveUdp;
static uint32_t  lastKeepaliveMs = 0;

void pollWifiAndHttp() {
  const bool conn = (WiFi.status() == WL_CONNECTED);
  if (conn && !wifiWasConn) {
    wifiWasConn = true;
    // Apply HT20 + power-save disable + full 19.5 dBm TX power AFTER WL_CONNECTED (essential for ES3C40P antenna at -88 dBm RSSI!)
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);
    esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
    WiFi.setTxPower(WIFI_POWER_19_5dBm);
    String ip = WiFi.localIP().toString();
    snprintf(wifiIpStr, sizeof(wifiIpStr), "%s", ip.c_str());
    Serial.printf("[WIFI] Connected (HT20, PS=NONE, 19.5dBm, RSSI=%d dBm)! Console IP: http://%s/\n",
                  (int)WiFi.RSSI(), wifiIpStr);
    if (!httpStarted) {
      setupHttpEndpoints();
    } else {
      httpServer.begin();
    }
    lastKeepaliveMs = millis();
    if (curScreen == SCR_SETTINGS) renderSettings();
  } else if (!conn) {
    if (wifiWasConn) {
      wifiWasConn = false;
      snprintf(wifiIpStr, sizeof(wifiIpStr), "WiFi...");
    }
    if (millis() - wifiTryStartMs > 9000) {
      startWifiAttempt(wifiNetIdx + 1);
    }
  }

  if (httpStarted && conn) {
    httpServer.handleClient();
    // Lightweight ARP/router keepalive every 15 s when idle so TIM routers never drop the station
    const uint32_t nowMs = millis();
    if (!hostOnline && (nowMs - lastKeepaliveMs >= 15000)) {
      lastKeepaliveMs = nowMs;
      IPAddress gw = WiFi.gatewayIP();
      if (gw[0] != 0) {
        wifiKeepaliveUdp.beginPacket(gw, 9); // UDP discard port -> refreshes router ARP/assoc cleanly
        wifiKeepaliveUdp.write((uint8_t)'K');
        wifiKeepaliveUdp.endPacket();
      }
    }
  }

  // Drop PC ONLINE indicator cleanly if host stops polling for 12 seconds
  if (hostOnline && (millis() - hostLastSeenMs > 12000)) {
    hostOnline = false;
    if (curScreen == SCR_HOME) renderHome();
  }
}

// ============================================================================
// 6. SCREEN RENDERERS
// ============================================================================
void renderHome() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("CHESSBOT CONSOLE");

  // Hero Row: Nuova Partita (left) + Continua Partita (right), aligned with the 2x2 grid below
  lcd.fillRoundRect(16, 58, 218, 86, 14, COL_EMERALD_DK);
  lcd.drawRoundRect(16, 58, 218, 86, 14, COL_EMERALD);
  lcd.drawRoundRect(17, 59, 216, 84, 13, COL_EMERALD);
  regHit(16, 58, 218, 86, 1);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("NUOVA PARTITA", 125, 90);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(0xBFF6);
  lcd.drawString("Da posizione iniziale", 125, 120);

  lcd.fillRoundRect(246, 58, 218, 86, 14, COL_GOLD_DK);
  lcd.drawRoundRect(246, 58, 218, 86, 14, COL_GOLD);
  lcd.drawRoundRect(247, 59, 216, 84, 13, COL_GOLD);
  regHit(246, 58, 218, 86, 6);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("CONTINUA", 355, 90);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("Riprendi da scacchiera", 355, 120);

  // 2x2 Secondary Minimal Cards
  drawCardBtn(16,  156, 218, 70, "SISTEMA SCACCHIERA", "Auto-Setup 32 pezzi", COL_CARD, COL_BORDER, COL_TEXT, 2);
  drawCardBtn(246, 156, 218, 70, "PUZZLE / FEN",       "Allenamento tattico", COL_CARD, COL_BORDER, COL_TEXT, 3);
  drawCardBtn(16,  238, 218, 68, "CALIBRAZIONE",       "Homing, Pinza, Vision", COL_CARD, COL_BORDER, COL_TEXT, 4);
  drawCardBtn(246, 238, 218, 68, "IMPOSTAZIONI",       "Audio, Luce, Schermo", COL_CARD, COL_BORDER, COL_TEXT, 5);
}

void renderColorSelect() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Scegli il tuo Colore", "Step 1 / 3", true, 99);

  // 3 Tall Tactile Cards: Bianco / Nero / Casuale
  const int cardW = 140, cardH = 196, y0 = 72;

  // Bianco
  lcd.fillRoundRect(18, y0, cardW, cardH, 14, COL_CARD);
  lcd.drawRoundRect(18, y0, cardW, cardH, 14, COL_TEXT);
  drawPawnIcon(18 + cardW / 2, y0 + 68, 28, COL_TEXT, COL_MUTED);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("BIANCO", 18 + cardW / 2, y0 + 136);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Inizi tu", 18 + cardW / 2, y0 + 166);
  regHit(18, y0, cardW, cardH, 1);

  // Nero
  lcd.fillRoundRect(170, y0, cardW, cardH, 14, COL_CARD);
  lcd.drawRoundRect(170, y0, cardW, cardH, 14, COL_BORDER);
  drawPawnIcon(170 + cardW / 2, y0 + 68, 28, COL_BG, COL_TEXT);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("NERO", 170 + cardW / 2, y0 + 136);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Inizia ChessBot", 170 + cardW / 2, y0 + 166);
  regHit(170, y0, cardW, cardH, 2);

  // Casuale (Coin Flip)
  lcd.fillRoundRect(322, y0, cardW, cardH, 14, COL_CARD);
  lcd.drawRoundRect(322, y0, cardW, cardH, 14, COL_GOLD);
  lcd.fillCircle(322 + cardW / 2, y0 + 66, 26, COL_GOLD_DK);
  lcd.drawCircle(322 + cardW / 2, y0 + 66, 26, COL_GOLD);
  lcd.setFont(&fonts::FreeSansBold18pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("?", 322 + cardW / 2, y0 + 68);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("CASUALE", 322 + cardW / 2, y0 + 136);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Estrazione a sorte", 322 + cardW / 2, y0 + 166);
  regHit(322, y0, cardW, cardH, 3);

  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Il robot tiene i pezzi del suo colore dal proprio lato (traverse 1-2)", 240, 296);
}

void runRandomColorAnimation() {
  // Brief coin/pawn spin animation per UX spec 1.1
  bool resWhite = (esp_random() & 1) != 0;
  for (int i = 0; i < 8; i++) {
    bool showW = (i % 2 == 0);
    lcd.fillRoundRect(110, 96, 260, 140, 16, COL_TOPBAR);
    lcd.drawRoundRect(110, 96, 260, 140, 16, COL_GOLD);
    drawPawnIcon(240, 148, 26, showW ? COL_TEXT : COL_BG, COL_TEXT);
    lcd.setFont(&fonts::FreeSansBold12pt7b);
    lcd.setTextDatum(MC_DATUM);
    lcd.setTextColor(COL_GOLD);
    lcd.drawString(showW ? "BIANCO" : "NERO", 240, 206);
    if (codecReady && volLevel > 0) {
      speakerAmp(true);
      playToneRaw(showW ? 720.0f : 560.0f, 32, 0.18f);
      speakerAmp(false);
    }
    delay(85 + i * 22);
  }
  humanIsWhite = resWhite;
  lcd.fillRoundRect(110, 96, 260, 140, 16, COL_EMERALD_DK);
  lcd.drawRoundRect(110, 96, 260, 140, 16, COL_EMERALD);
  drawPawnIcon(240, 148, 28, humanIsWhite ? COL_TEXT : COL_BG, COL_TEXT);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(humanIsWhite ? "GIOCHI BIANCO!" : "GIOCHI NERO!", 240, 206);
  sfxYourTurn();
  delay(650);
}

void renderDiffSelect() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Scegli Difficolta'", "Step 2 / 3", true, 99);

  // 6 presets in 2x3 grid + full-width "Personalizzato" at bottom
  for (int i = 0; i < 6; i++) {
    int col = i % 2;
    int row = i / 2;
    int x = 16 + col * 230;
    int y = 56 + row * 62;
    bool sel = (selectedElo == DIFF_PRESETS[i].elo);
    drawCardBtn(
      x, y, 218, 54,
      DIFF_PRESETS[i].name, DIFF_PRESETS[i].sub,
      sel ? COL_CARD_ALT : COL_CARD,
      sel ? COL_EMERALD : COL_BORDER,
      COL_TEXT,
      (uint8_t)(i + 1)
    );
  }

  // Personalizzato (step 50 ELO) right after Massimo
  drawCardBtn(
    16, 246, 448, 60,
    "Personalizzato (600 - 3000 ELO)",
    "Regolazione fine a step di 50 ELO",
    COL_CARD, COL_GOLD, COL_GOLD, 7
  );
}

void renderCustomElo() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Difficolta' Personalizzata", "Step 2 / 3", true, 99);

  // Big ELO readout
  char buf[24];
  snprintf(buf, sizeof(buf), "%d ELO", customElo);
  lcd.fillRoundRect(120, 66, 240, 82, 14, COL_CARD);
  lcd.drawRoundRect(120, 66, 240, 82, 14, COL_GOLD);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold18pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString(buf, 240, 106);

  // -50 and +50 touch buttons
  drawCardBtn(20,  72, 86, 70, "-50", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 1, true);
  drawCardBtn(374, 72, 86, 70, "+50", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 2, true);

  // Visual progress slider bar (600..3000) — also directly tappable!
  lcd.fillRoundRect(30, 174, 420, 26, 13, COL_CARD);
  lcd.drawRoundRect(30, 174, 420, 26, 13, COL_BORDER);
  int fillW = (int)((long)(customElo - 600) * 412 / 2400);
  if (fillW > 8) lcd.fillRoundRect(34, 178, fillW, 18, 9, COL_GOLD);
  regHit(24, 162, 432, 50, 4);

  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.setTextDatum(ML_DATUM); lcd.drawString("600", 32, 214);
  lcd.setTextDatum(MC_DATUM); lcd.drawString("1800", 240, 214);
  lcd.setTextDatum(MR_DATUM); lcd.drawString("3000", 448, 214);

  drawCardBtn(80, 244, 320, 58, "CONFERMA ELO", nullptr, COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 3, true);
}

void renderClockSelect() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Orologio da Scacchi", "Step 3 / 3", true, 99);

  // 7 presets + Personalizzata in clean 2x4 grid
  for (int i = 0; i < 7; i++) {
    int col = i % 2;
    int row = i / 2;
    int x = 16 + col * 230;
    int y = 56 + row * 62;
    drawCardBtn(
      x, y, 218, 54,
      CLOCK_PRESETS[i].name, CLOCK_PRESETS[i].tag,
      COL_CARD, COL_BORDER, COL_TEXT, (uint8_t)(i + 1)
    );
  }
  drawCardBtn(246, 242, 218, 54, "Personalizzata", "Min + Inc Fischer", COL_CARD, COL_GOLD, COL_GOLD, 8);
}

void renderCustomClock() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Orologio Personalizzato", "Step 3 / 3", true, 99);

  char bMin[20], bInc[20];
  snprintf(bMin, sizeof(bMin), "%d min", customMin);
  snprintf(bInc, sizeof(bInc), "+%d sec", customInc);

  // Row 1: Minutes
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Tempo base (minuti):", 24, 66);
  drawCardBtn(24,  80, 86, 56, "-", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 1, true);
  lcd.fillRoundRect(122, 80, 236, 56, 12, COL_CARD);
  lcd.drawRoundRect(122, 80, 236, 56, 12, COL_BORDER);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(bMin, 240, 108);
  drawCardBtn(370, 80, 86, 56, "+", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 2, true);

  // Row 2: Fischer increment
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Incremento Fischer (secondi/mossa):", 24, 152);
  drawCardBtn(24,  166, 86, 56, "-", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 3, true);
  lcd.fillRoundRect(122, 166, 236, 56, 12, COL_CARD);
  lcd.drawRoundRect(122, 166, 236, 56, 12, COL_BORDER);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString(bInc, 240, 194);
  drawCardBtn(370, 166, 86, 56, "+", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 4, true);

  drawCardBtn(80, 244, 320, 58, "AVVIA PARTITA", nullptr, COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 5, true);
}

// Format milliseconds cleanly as MM:SS (or SS.d when < 20s)
void formatClockStr(int64_t ms, bool untimed, char* out, size_t n) {
  if (untimed) {
    snprintf(out, n, "--:--");
    return;
  }
  if (ms < 0) ms = 0;
  if (ms < 20000) {
    int sec = (int)(ms / 1000);
    int d   = (int)((ms % 1000) / 100);
    snprintf(out, n, "0:%02d.%d", sec, d);
  } else {
    int tot = (int)((ms + 999) / 1000);
    snprintf(out, n, "%02d:%02d", tot / 60, tot % 60);
  }
}

void drawClockPanel(int x, int y, int w, int h, const char* who, bool isWhite, int64_t timeMs, bool active, bool fairPause) {
  uint16_t bg  = active ? COL_CLOCK_ACT : COL_CARD;
  uint16_t bdr = active ? COL_EMERALD   : (fairPause ? COL_GOLD : COL_BORDER);
  uint16_t fg  = active ? COL_CLOCK_TXT : COL_TEXT;
  uint16_t sub = active ? 0x4A69        : COL_MUTED;

  lcd.fillRoundRect(x, y, w, h, 14, bg);
  lcd.drawRoundRect(x, y, w, h, 14, bdr);
  if (active || fairPause) lcd.drawRoundRect(x + 1, y + 1, w - 2, h - 2, 13, bdr);

  // Player badge + color dot
  lcd.fillCircle(x + 22, y + 24, 8, isWhite ? COL_TEXT : COL_BG);
  lcd.drawCircle(x + 22, y + 24, 8, active ? COL_CLOCK_TXT : COL_TEXT);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(fg);
  lcd.drawString(who, x + 38, y + 24);

  // Giant clock digits
  char tbuf[16];
  formatClockStr(timeMs, clockUntimed, tbuf, sizeof(tbuf));
  lcd.setFont(&fonts::Font7);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor((!clockUntimed && timeMs < 20000) ? COL_RED : fg);
  lcd.drawString(tbuf, x + w / 2, y + 98);

  // Footer badge inside panel
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  if (fairPause) {
    lcd.fillRoundRect(x + 16, y + h - 34, w - 32, 24, 6, COL_GOLD_DK);
    lcd.setTextColor(COL_GOLD);
    lcd.drawString("FAIR CLOCK (IN MOTO)", x + w / 2, y + h - 22);
  } else if (active) {
    lcd.setTextColor(COL_EMERALD_DK);
    lcd.drawString(clockUntimed ? "TURNO ATTIVO" : "TEMPO IN CORSO", x + w / 2, y + h - 20);
  } else {
    lcd.setTextColor(sub);
    lcd.drawString(isWhite ? "BIANCO" : "NERO", x + w / 2, y + h - 20);
  }
}

void drawGameTimeOnly() {
  // Ultra-fast flicker-free partial update for live clock digits
  const bool humanAct = (gamePhase == PH_HUMAN_TURN);
  const bool botAct   = (gamePhase == PH_BOT_THINK);
  char hStr[16], bStr[16];
  formatClockStr(humanTimeMs, clockUntimed, hStr, sizeof(hStr));
  formatClockStr(botTimeMs,   clockUntimed, bStr, sizeof(bStr));

  lcd.setFont(&fonts::Font7);
  lcd.setTextDatum(MC_DATUM);

  // Human digits (left panel)
  lcd.fillRect(22, 114, 212, 56, humanAct ? COL_CLOCK_ACT : COL_CARD);
  lcd.setTextColor((!clockUntimed && humanTimeMs < 20000) ? COL_RED : (humanAct ? COL_CLOCK_TXT : COL_TEXT));
  lcd.drawString(hStr, 128, 142);

  // Bot digits (right panel)
  lcd.fillRect(256, 114, 212, 56, botAct ? COL_CLOCK_ACT : COL_CARD);
  lcd.setTextColor((!clockUntimed && botTimeMs < 20000) ? COL_RED : (botAct ? COL_CLOCK_TXT : COL_TEXT));
  lcd.drawString(bStr, 362, 142);
}

void renderGameScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);

  // Compact top bar with ELO, last move / check status, and PAUSE button
  lcd.fillRect(0, 0, 480, 38, COL_TOPBAR);
  lcd.drawFastHLine(0, 38, 480, COL_BORDER);

  char topInfo[48];
  snprintf(topInfo, sizeof(topInfo), "%d ELO  |  %s", selectedElo, lastMoveStr);
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(inCheck ? COL_RED : COL_TEXT);
  lcd.drawString(inCheck ? "SCACCO!" : topInfo, 12, 19);

  // Live Calibration Trim button right next to PAUSA
  lcd.fillRoundRect(320, 5, 66, 28, 7, COL_CARD_ALT);
  lcd.drawRoundRect(320, 5, 66, 28, 7, COL_GOLD);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("CAL", 353, 19);
  regHit(314, 0, 74, 40, 3);

  // Pause button (top-right)
  lcd.fillRoundRect(394, 5, 76, 28, 7, COL_CARD_ALT);
  lcd.drawRoundRect(394, 5, 76, 28, 7, COL_BORDER);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("PAUSA", 432, 19);
  regHit(390, 0, 90, 40, 2);

  // Left & Right Tournament Clocks
  drawClockPanel(12,  46, 222, 186, "TU",       humanIsWhite,  humanTimeMs, gamePhase == PH_HUMAN_TURN, false);
  drawClockPanel(246, 46, 222, 186, "CHESSBOT", !humanIsWhite, botTimeMs,   gamePhase == PH_BOT_THINK,  gamePhase == PH_BOT_MOVING);

  // Bottom Turn-Trigger Bar (mirrors the physical MX top button)
  const char* barTitle = "FINE TURNO / CONFERMA MOSSA";
  uint16_t barFill = COL_EMERALD_DK;
  uint16_t barBdr  = COL_EMERALD;
  if (gamePhase == PH_SCANNING) {
    barTitle = "SCANSIONE SCACCHIERA...";
    barFill = COL_CARD_ALT; barBdr = COL_BLUE;
  } else if (gamePhase == PH_BOT_THINK) {
    barTitle = "CHESSBOT STA PENSANDO...";
    barFill = COL_CARD_ALT; barBdr = COL_GOLD;
  } else if (gamePhase == PH_BOT_MOVING) {
    barTitle = "BRACCIO IN MOVIMENTO (FAIR CLOCK)";
    barFill = COL_GOLD_DK;  barBdr = COL_GOLD;
  }

  lcd.fillRoundRect(12, 242, 456, 68, 14, barFill);
  lcd.drawRoundRect(12, 242, 456, 68, 14, barBdr);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(barTitle, 240, hintStr[0] ? 265 : 276);
  if (hintStr[0]) {
    lcd.setFont(&fonts::Font2);
    lcd.setTextColor(COL_GOLD);
    lcd.drawString(hintStr, 240, 292);
  }
  if (gamePhase == PH_HUMAN_TURN) {
    regHit(12, 242, 456, 68, 1);
  }
}

void renderPauseMenu() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Partita in Pausa", "Tempo fermo");

  drawCardBtn(40,  62, 400, 56, "RIPRENDI PARTITA",     nullptr,                     COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 1, true);
  drawCardBtn(40, 128, 400, 54, "SUGGERIMENTO (HINT)",  "Chiedi mossa migliore a Stockfish", COL_CARD, COL_GOLD, COL_GOLD, 2);
  drawCardBtn(40, 192, 194, 54, "PROPONI PATTA",        nullptr,                     COL_CARD, COL_BORDER, COL_TEXT, 3);
  drawCardBtn(246,192, 194, 54, "ABBANDONA",            nullptr,                     COL_RED_DK, COL_RED, COL_TEXT, 4);
  drawCardBtn(40, 256, 400, 48, "Test Avviso Errore (Demo)", nullptr,                COL_CARD, COL_BORDER, COL_MUTED, 5);
}

void renderGameOver() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Fine Partita");

  lcd.fillRoundRect(24, 58, 432, 122, 14, COL_CARD);
  lcd.drawRoundRect(24, 58, 432, 122, 14, COL_GOLD);
  drawCrownIcon(240, 86, 14, COL_GOLD);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString(gameOverReason, 240, 122);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(gameOverWinner, 240, 156);

  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Sistemare la scacchiera automaticamente ora?", 240, 206);

  drawCardBtn(24,  228, 214, 72, "SI, RIORDINA", "Auto-Setup 32 pezzi", COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 1);
  drawCardBtn(250, 228, 206, 72, "NO, MENU",     "Torna alla Home",     COL_CARD,       COL_BORDER,  COL_TEXT, 2);
}

void renderAutoSetup() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Sistema Scacchiera", "Auto-Setup Lv.2", true, 99);

  if (setupStage == 0) {
    drawBoardIcon(30, 72, 88, 0xCE59, 0x6248);
    lcd.setTextDatum(ML_DATUM);
    lcd.setFont(&fonts::FreeSansBold9pt7b);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString("Riordino Automatico", 138, 86);
    lcd.setFont(&fonts::Font2);
    lcd.setTextColor(COL_MUTED);
    lcd.drawString("1. Metti tutti i 32 pezzi sulla scacchiera", 138, 114);
    lcd.drawString("   (anche in ordine casuale, 1 per casella).", 138, 134);
    lcd.drawString("2. La rete ConvNeXt+DSNT li riconosce", 138, 154);
    lcd.drawString("   e li dispone per una nuova partita.", 138, 174);

    drawCardBtn(24,  222, 324, 72, "CONFERMA E RIORDINA", "Scansione 32 pezzi + riordino", COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 1, true);
    drawCardBtn(360, 222,  96, 72, "CAL", "Trim XY", COL_CARD_ALT, COL_GOLD, COL_GOLD, 5);
  } else if (setupStage == 1) {
    lcd.setTextDatum(MC_DATUM);
    lcd.setFont(&fonts::FreeSansBold12pt7b);
    lcd.setTextColor(COL_GOLD);
    lcd.drawString("RIORDINO IN CORSO...", 240, 108);
    lcd.setFont(&fonts::Font2);
    lcd.setTextColor(COL_TEXT);
    lcd.drawString(setupMsg, 240, 144);

    lcd.fillRoundRect(40, 176, 400, 28, 14, COL_CARD);
    lcd.drawRoundRect(40, 176, 400, 28, 14, COL_BORDER);
    int fw = (setupPct * 392) / 100;
    if (fw > 6) lcd.fillRoundRect(44, 180, fw, 20, 10, COL_EMERALD);

    drawCardBtn(40,  234, 240, 56, "INTERROMPI", nullptr, COL_RED_DK,   COL_RED,  COL_TEXT, 2);
    drawCardBtn(296, 234, 144, 56, "CAL",        "Trim XY", COL_CARD_ALT, COL_GOLD, COL_GOLD, 5);
  } else {
    lcd.setTextDatum(MC_DATUM);
    lcd.setFont(&fonts::FreeSansBold12pt7b);
    lcd.setTextColor(COL_EMERALD);
    lcd.drawString("SCACCHIERA PRONTA!", 240, 118);
    lcd.setFont(&fonts::Font2);
    lcd.setTextColor(COL_MUTED);
    lcd.drawString("Tutti i pezzi sono nella posizione iniziale.", 240, 152);
    drawCardBtn(40,  218, 195, 72, "NUOVA PARTITA", nullptr, COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 3);
    drawCardBtn(248, 218, 192, 72, "MENU HOME",     nullptr, COL_CARD,       COL_BORDER,  COL_TEXT, 4);
  }
}

void renderPuzzleScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Puzzle & Posizioni FEN", nullptr, true, 99);

  for (int i = 0; i < 3; i++) {
    drawCardBtn(18, 56 + i * 62, 444, 54, PUZZLES[i].title, PUZZLES[i].sub, COL_CARD, COL_BORDER, COL_TEXT, (uint8_t)(i + 1));
  }
  drawCardBtn(18, 246, 444, 58, "Carica FEN dalla Web UI", "Incolla un FEN da telefono o PC", COL_CARD, COL_GOLD, COL_GOLD, 4);
}

void renderCalibScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Calibrazione & Test", nullptr, true, 99);

  drawCardBtn(16,  52, 218, 62, "HOMING XY + Z",   "Azzera su G35 e G34",    COL_CARD, COL_EMERALD, COL_TEXT, 1);
  drawCardBtn(246, 52, 218, 62, "TEST PINZA",      "Apri s0 / Chiudi s110",  COL_CARD, COL_BORDER,  COL_TEXT, 2);
  drawCardBtn(16, 122, 218, 62, "CHECK VISIONE",   "Griglia 8x8 + ID4/5/6",  COL_CARD, COL_BORDER,  COL_TEXT, 3);
  drawCardBtn(246,122, 218, 62, "AUTOCAL 1 PEZZO", "Affine 2D automatica",   COL_CARD, COL_GOLD,    COL_GOLD, 4);

  // Dedicated Bambu-style Motor & Jog screen launcher
  drawCardBtn(16, 192, 448, 62, "CONTROLLO MOTORI & JOG", "Ruota XY / Z / Home + Test verso Mot L & R", COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 5);

  lcd.fillRoundRect(16, 264, 448, 44, 10, COL_TOPBAR);
  lcd.drawRoundRect(16, 264, 448, 44, 10, COL_BORDER);
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(calibStatus, 240, 286);
}

void drawHomeHouseIcon(int cx, int cy, uint16_t col) {
  // Minimalist Bambu-style house icon inside the center Home circle
  lcd.fillTriangle(cx, cy - 12, cx - 13, cy - 1, cx + 13, cy - 1, col);
  lcd.fillRect(cx - 9, cy - 1, 19, 12, col);
  lcd.fillRect(cx - 3, cy + 3, 7, 8, COL_CARD_ALT);
}

void drawJogWheel(int activeSector = -1) {
  // activeSector: -1=none, 0=Home, 1=Y+1, 2=X+1, 3=Y-1, 4=X-1, 5=Y+10, 6=X+10, 7=Y-10, 8=X-10
  // Note: LovyanGFX fillArc angles: 0=right (+X), 90=down (-Y), 180=left (-X), 270=up (+Y)
  const uint16_t outerCol = 0x29E9; // elevated slate outer ring
  const uint16_t innerCol = 0x1966; // slightly darker slate inner ring

  // Clear wheel bounding box
  lcd.fillCircle(JOG_CX, JOG_CY, JOG_R_OT2 + 3, COL_BG);

  // Outer ring (10 mm step): Top=+Y(225..315), Right=+X(315..45), Bottom=-Y(45..135), Left=-X(135..225)
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_OT2, JOG_R_OT1, 226, 314, (activeSector == 5) ? COL_EMERALD_DK : outerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_OT2, JOG_R_OT1, 316,  44, (activeSector == 6) ? COL_EMERALD_DK : outerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_OT2, JOG_R_OT1,  46, 134, (activeSector == 7) ? COL_EMERALD_DK : outerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_OT2, JOG_R_OT1, 136, 224, (activeSector == 8) ? COL_EMERALD_DK : outerCol);

  // Inner ring (1 mm step)
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_IN2, JOG_R_IN1, 226, 314, (activeSector == 1) ? COL_EMERALD_DK : innerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_IN2, JOG_R_IN1, 316,  44, (activeSector == 2) ? COL_EMERALD_DK : innerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_IN2, JOG_R_IN1,  46, 134, (activeSector == 3) ? COL_EMERALD_DK : innerCol);
  lcd.fillArc(JOG_CX, JOG_CY, JOG_R_IN2, JOG_R_IN1, 136, 224, (activeSector == 4) ? COL_EMERALD_DK : innerCol);

  // Crisp subtle borders + green active sector outline
  lcd.drawCircle(JOG_CX, JOG_CY, JOG_R_OT2, COL_BORDER);
  lcd.drawCircle(JOG_CX, JOG_CY, JOG_R_IN2, COL_BORDER);
  if (activeSector >= 1 && activeSector <= 4) {
    int a0 = (activeSector == 1) ? 226 : (activeSector == 2 ? 316 : (activeSector == 3 ? 46 : 136));
    lcd.drawArc(JOG_CX, JOG_CY, JOG_R_IN2, JOG_R_IN1, a0, (a0 + 88) % 360, COL_EMERALD);
  } else if (activeSector >= 5 && activeSector <= 8) {
    int a0 = (activeSector == 5) ? 226 : (activeSector == 6 ? 316 : (activeSector == 7 ? 46 : 136));
    lcd.drawArc(JOG_CX, JOG_CY, JOG_R_OT2, JOG_R_OT1, a0, (a0 + 88) % 360, COL_EMERALD);
  }

  // Clean 45-degree dark spokes (Bambu Lab style separation)
  for (int k = 0; k < 4; k++) {
    float rad = (45.0f + k * 90.0f) * (float)M_PI / 180.0f;
    int x1 = JOG_CX + (int)(cosf(rad) * JOG_R_HM);
    int y1 = JOG_CY + (int)(sinf(rad) * JOG_R_HM);
    int x2 = JOG_CX + (int)(cosf(rad) * (JOG_R_OT2 + 2));
    int y2 = JOG_CY + (int)(sinf(rad) * (JOG_R_OT2 + 2));
    lcd.drawWideLine(x1, y1, x2, y2, 3.5f, COL_BG);
  }

  // Center Home button
  lcd.fillCircle(JOG_CX, JOG_CY, JOG_R_HM, (activeSector == 0) ? COL_EMERALD_DK : COL_CARD_ALT);
  lcd.drawCircle(JOG_CX, JOG_CY, JOG_R_HM, COL_EMERALD);
  drawHomeHouseIcon(JOG_CX, JOG_CY, COL_EMERALD);

  // Outer axis labels (+Y, +X, -Y, -X) & step badges (10 / 1)
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("Y",  JOG_CX,      JOG_CY - 83);
  lcd.drawString("X",  JOG_CX + 83, JOG_CY);
  lcd.drawString("-Y", JOG_CX,      JOG_CY + 83);
  lcd.drawString("-X", JOG_CX - 83, JOG_CY);

  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("+1",  JOG_CX,      JOG_CY - 47);
  lcd.drawString("+1",  JOG_CX + 47, JOG_CY);
  lcd.drawString("-1",  JOG_CX,      JOG_CY + 47);
  lcd.drawString("-1",  JOG_CX - 47, JOG_CY);
  lcd.setTextColor(COL_EMERALD);
  lcd.drawString("10",  JOG_CX + 60, JOG_CY - 60);
  lcd.drawString("10",  JOG_CX - 60, JOG_CY + 60);
}

void drawJogStatusBar() {
  lcd.fillRoundRect(262, 264, 206, 46, 10, COL_TOPBAR);
  lcd.drawRoundRect(262, 264, 206, 46, 10, COL_BORDER);
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(jogStatus, 365, 287);
}

void renderMotorJogScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Controllo Motori & Jog", "XY / Z / L-R", true, 99);

  // 1. Left: Bambu-Lab-style concentric XY + Home Jog Wheel
  drawJogWheel(-1);
  // Register whole wheel bounding box as ID 50 (decoded in exact polar coords!)
  regHit(JOG_CX - JOG_R_OT2 - 4, JOG_CY - JOG_R_OT2 - 4, (JOG_R_OT2 + 4) * 2, (JOG_R_OT2 + 4) * 2, 50);

  // 2. Bottom-Left: Bambu-style Z-axis bar: [^10] [^1]  Z  [v1] [v10]
  const int zy = 264, zh = 46;
  drawCardBtn(10,  zy, 54, zh, "^10", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 10);
  drawCardBtn(68,  zy, 48, zh, "^1",  nullptr, COL_CARD,     COL_BORDER, COL_TEXT, 11);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("Z", 129, zy + zh / 2);
  drawCardBtn(142, zy, 48, zh, "v1",  nullptr, COL_CARD,     COL_BORDER, COL_TEXT, 12);
  drawCardBtn(194, zy, 54, zh, "v10", nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 13);

  // 3. Right Top Card: Left Motor (mot_L) CCW / CW direct test (ml-5 / ml+5)
  lcd.fillRoundRect(262, 52, 206, 98, 12, COL_CARD);
  lcd.drawRoundRect(262, 52, 206, 98, 12, COL_BORDER);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("MOTORE SX (L)", 365, 70);
  drawCardBtn(270, 86, 90, 56, "ANTIOR.", "ml -5 deg", COL_CARD_ALT, COL_BLUE,    COL_TEXT, 20);
  drawCardBtn(370, 86, 90, 56, "ORARIO",  "ml +5 deg", COL_CARD_ALT, COL_EMERALD, COL_TEXT, 21);

  // 4. Right Middle Card: Right Motor (mot_R) CCW / CW direct test (mr-5 / mr+5)
  lcd.fillRoundRect(262, 158, 206, 98, 12, COL_CARD);
  lcd.drawRoundRect(262, 158, 206, 98, 12, COL_BORDER);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("MOTORE DX (R)", 365, 176);
  drawCardBtn(270, 192, 90, 56, "ANTIOR.", "mr -5 deg", COL_CARD_ALT, COL_BLUE,    COL_TEXT, 22);
  drawCardBtn(370, 192, 90, 56, "ORARIO",  "mr +5 deg", COL_CARD_ALT, COL_EMERALD, COL_TEXT, 23);

  // 5. Right Bottom: Live Jog Status readout
  drawJogStatusBar();
}

void renderSettings() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Impostazioni", "ES3C40P", true, 99);

  char vSub[24], bSub[24], rSub[24];
  snprintf(vSub, sizeof(vSub), "Attuale: %s", VOL_NAMES[volLevel]);
  snprintf(bSub, sizeof(bSub), "Attuale: %d%%", (BRIGHT_LVL[brightIdx] * 100) / 255);
  snprintf(rSub, sizeof(rSub), "Orientamento: %s", (rotMode == 1) ? "0 deg" : "180 deg");

  drawCardBtn(16,  58, 218, 84, "VOLUME AUDIO",    vSub, COL_CARD, COL_BORDER, COL_TEXT, 1);
  drawCardBtn(246, 58, 218, 84, "LUMINOSITA'",     bSub, COL_CARD, COL_BORDER, COL_TEXT, 2);
  drawCardBtn(16, 154, 218, 84, "RUOTA 180 DEG",   rSub, COL_CARD, COL_BORDER, COL_TEXT, 3);
  drawCardBtn(246,154, 218, 84, "TEST SUONO",      codecReady ? "ES8311 OK" : "ES8311 ERR", COL_CARD, COL_GOLD, COL_GOLD, 4);

  char info[96];
  snprintf(info, sizeof(info), "IP: %s  |  Audio: %s  |  MX: GPIO%d",
           wifiIpStr, codecReady ? "OK" : "ERR", PIN_MX_BTN);
  lcd.fillRoundRect(16, 254, 448, 50, 10, COL_TOPBAR);
  lcd.drawRoundRect(16, 254, 448, 50, 10, COL_BORDER);
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString(info, 240, 279);
}

void renderAlertScreen() {
  clearHits();
  lcd.fillScreen(COL_RED_DK);
  lcd.fillRoundRect(24, 34, 432, 168, 16, COL_BG);
  lcd.drawRoundRect(24, 34, 432, 168, 16, COL_RED);
  lcd.drawRoundRect(25, 35, 430, 166, 15, COL_RED);

  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_RED);
  lcd.drawString("ATTENZIONE — ANOMALIA", 240, 74);

  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(alertMsg, 240, 122);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Sistema la scacchiera e premi per rifare la scansione.", 240, 156);

  drawCardBtn(24,  224, 300, 70, "RIPROVA SCANSIONE", nullptr, COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 1, true);
  drawCardBtn(336, 224, 120, 70, "MENU",              nullptr, COL_CARD,       COL_BORDER,  COL_TEXT, 99);
}

void renderPromoScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Promozione Pedone", "Seleziona pezzo");

  drawCardBtn(16,  66, 218, 106, "DONNA",   "Queen (Q)",  COL_CARD, COL_GOLD,   COL_GOLD, 1, true);
  drawCardBtn(246, 66, 218, 106, "TORRE",   "Rook (R)",   COL_CARD, COL_BORDER, COL_TEXT, 2, true);
  drawCardBtn(16, 188, 218, 106, "ALFIERE", "Bishop (B)", COL_CARD, COL_BORDER, COL_TEXT, 3, true);
  drawCardBtn(246,188, 218, 106, "CAVALLO", "Knight (N)", COL_CARD, COL_BORDER, COL_TEXT, 4, true);
}

void renderBoardCheckScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Controllo Scacchiera", boardCheckManual ? "Manuale" : "Pre-Partita", true, 99);

  // Status & required color-side card
  lcd.fillRoundRect(16, 52, 448, 108, 12, COL_CARD);
  lcd.drawRoundRect(16, 52, 448, 108, 12, COL_GOLD);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold12pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString(boardCheckTitle, 240, 80);

  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(boardCheckDetail, 240, 112);

  lcd.setTextColor(COL_EMERALD);
  lcd.drawString(
    humanIsWhite
      ? "Richiesto -> Lato Robot (1-2): NERI  |  Tuo lato (7-8): BIANCHI"
      : "Richiesto -> Lato Robot (1-2): BIANCHI  |  Tuo lato (7-8): NERI",
    240, 140
  );

  if (!boardCheckManual) {
    // Choice mode: let the robot arrange the pieces OR user arranges manually
    drawCardBtn(16,  172, 218, 78, "SISTEMA IL ROBOT", "Riordino automatico",       COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 1);
    drawCardBtn(246, 172, 218, 78, "LI SISTEMO IO",    "Sposto a mano e controllo", COL_CARD_ALT,   COL_BLUE,    COL_TEXT, 2);
    drawCardBtn(16,  260, 448, 48, "RICONTROLLA SCACCHIERA ORA", nullptr,           COL_CARD,       COL_BORDER,  COL_TEXT, 3);
  } else {
    // Manual mode: user rearranges pieces by hand then taps CONTROLLA SCACCHIERA
    drawCardBtn(16,  172, 448, 76, "CONTROLLA SCACCHIERA", "Scansione camera e verifica pezzi", COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 3, true);
    drawCardBtn(16,  258, 448, 50, "Oppure: FAI SISTEMARE AL ROBOT", nullptr,                   COL_CARD_ALT,   COL_GOLD,    COL_GOLD, 1);
  }
}

void drawTrimStatusArea() {
  // Update cumulative offset banner + bottom status box without full-screen flicker
  lcd.fillRoundRect(16, 48, 448, 46, 10, COL_CARD);
  lcd.drawRoundRect(16, 48, 448, 46, 10, COL_GOLD);
  char totBuf[64];
  snprintf(totBuf, sizeof(totBuf), "Trim salvato ->  Y: %+.1f mm  |  X: %+.1f mm", trimSessionY, trimSessionX);
  lcd.setTextDatum(MC_DATUM);
  lcd.setFont(&fonts::FreeSansBold9pt7b);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString(totBuf, 240, 64);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("Se prende troppo AVANTI -> premi INDIETRO (-)", 240, 83);

  lcd.fillRoundRect(16, 264, 294, 46, 10, COL_TOPBAR);
  lcd.drawRoundRect(16, 264, 294, 46, 10, COL_BORDER);
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString(trimStatus, 163, 287);
}

void renderLiveTrimScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Trim Calibrazione Live", (trimReturnScreen == SCR_AUTO_SETUP) ? "In Riordino" : "In Partita", true, 99);

  drawTrimStatusArea();

  // Row 1: Y-Axis (Forward / Backward) — primary axis for grip centering
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_TEXT);
  lcd.drawString("ASSE Y  (INDIETRO verso robot  <-->  AVANTI verso te)", 18, 107);
  drawCardBtn(16,  118, 106, 58, "-2 mm",  "INDIETRO", COL_CARD_ALT, COL_BLUE,    COL_TEXT, 1);
  drawCardBtn(130, 118, 106, 58, "-0.5",   "INDIETRO", COL_CARD,     COL_BLUE,    COL_TEXT, 2);
  drawCardBtn(244, 118, 106, 58, "+0.5",   "AVANTI",   COL_CARD,     COL_EMERALD, COL_TEXT, 3);
  drawCardBtn(358, 118, 106, 58, "+2 mm",  "AVANTI",   COL_CARD_ALT, COL_EMERALD, COL_TEXT, 4);

  // Row 2: X-Axis (Left / Right) — secondary fine lateral trim
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("ASSE X  (SINISTRA -X  <-->  DESTRA +X)", 18, 190);
  drawCardBtn(16,  201, 106, 50, "-2 mm",  nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 5);
  drawCardBtn(130, 201, 106, 50, "-0.5",   nullptr, COL_CARD,     COL_BORDER, COL_TEXT, 6);
  drawCardBtn(244, 201, 106, 50, "+0.5",   nullptr, COL_CARD,     COL_BORDER, COL_TEXT, 7);
  drawCardBtn(358, 201, 106, 50, "+2 mm",  nullptr, COL_CARD_ALT, COL_BORDER, COL_TEXT, 8);

  // Bottom-right Resume button
  drawCardBtn(318, 264, 146, 46, "RIPRENDI", nullptr, COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 99);
}

void renderResumeSetupScreen() {
  clearHits();
  lcd.fillScreen(COL_BG);
  drawTopBar("Continua Partita", "Scan Scacchiera", true, 99);

  // 1. Human color toggle
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_MUTED);
  lcd.drawString("1. Il tuo colore (lato robot 1-2 ha l'altro colore):", 18, 56);
  drawCardBtn(16,  68, 218, 48, "BIANCO", nullptr,
              humanIsWhite ? COL_EMERALD_DK : COL_CARD,
              humanIsWhite ? COL_EMERALD : COL_BORDER, COL_TEXT, 1);
  drawCardBtn(246, 68, 218, 48, "NERO",   nullptr,
              !humanIsWhite ? COL_EMERALD_DK : COL_CARD,
              !humanIsWhite ? COL_EMERALD : COL_BORDER, COL_TEXT, 2);

  // Quick ELO & Clock selectors (single-tap cycle)
  char eloBuf[24], clkBuf[24];
  snprintf(eloBuf, sizeof(eloBuf), "ELO: %d", selectedElo);
  if (clockUntimed) snprintf(clkBuf, sizeof(clkBuf), "Senza Tempo");
  else snprintf(clkBuf, sizeof(clkBuf), "Tempo: %d+%d", clockMin, clockIncSec);
  drawCardBtn(16,  126, 218, 50, eloBuf, "Tocca per cambiare", COL_CARD, COL_BORDER, COL_TEXT, 3);
  drawCardBtn(246, 126, 218, 50, clkBuf, "Tocca per cambiare", COL_CARD, COL_BORDER, COL_TEXT, 4);

  // 2. Who moves next? (Immediately scans board & resumes!)
  lcd.setFont(&fonts::Font2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(COL_GOLD);
  lcd.drawString("2. A chi tocca muovere ora? (Scansiona e riprende)", 18, 194);
  drawCardBtn(16,  208, 218, 96, "TOCCA A TE",     "Scansiona e giochi tu", COL_EMERALD_DK, COL_EMERALD, COL_TEXT, 5);
  drawCardBtn(246, 208, 218, 96, "TOCCA AL ROBOT", "Scansiona e muove lui", COL_GOLD_DK,    COL_GOLD,    COL_GOLD, 6);
}

void goScreen(ScreenId s) {
  prevScreen = curScreen;
  curScreen = s;
  switch (s) {
    case SCR_HOME:         renderHome();         break;
    case SCR_COLOR:        renderColorSelect();  break;
    case SCR_DIFF:         renderDiffSelect();   break;
    case SCR_CUSTOM_ELO:   renderCustomElo();    break;
    case SCR_CLOCK:        renderClockSelect();  break;
    case SCR_CUSTOM_CLOCK: renderCustomClock();  break;
    case SCR_GAME:         renderGameScreen();   break;
    case SCR_PAUSE:        renderPauseMenu();    break;
    case SCR_GAME_OVER:    renderGameOver();     break;
    case SCR_AUTO_SETUP:   renderAutoSetup();    break;
    case SCR_PUZZLE:       renderPuzzleScreen(); break;
    case SCR_CALIB:        renderCalibScreen();  break;
    case SCR_SETTINGS:     renderSettings();     break;
    case SCR_ALERT:        renderAlertScreen();    break;
    case SCR_PROMO:        renderPromoScreen();    break;
    case SCR_MOTOR_JOG:    renderMotorJogScreen(); break;
    case SCR_BOARD_CHECK:  renderBoardCheckScreen(); break;
    case SCR_LIVE_TRIM:    renderLiveTrimScreen(); break;
    case SCR_RESUME_SETUP: renderResumeSetupScreen(); break;
  }
}

// ============================================================================
// 7. GAME FLOW & INTERACTION HANDLERS
// ============================================================================
void startNewGame() {
  humanTimeMs = (int64_t)clockMin * 60000LL;
  botTimeMs   = (int64_t)clockMin * 60000LL;
  moveNumber  = 1;
  inCheck     = false;
  hintStr[0]  = '\0';

  if (hostOnline) {
    // Hold clocks in SCANNING until PC confirms board colors & piece positions!
    gamePhase = PH_SCANNING;
    snprintf(lastMoveStr, sizeof(lastMoveStr), "Controllo scacchiera...");
  } else if (humanIsWhite) {
    gamePhase = PH_HUMAN_TURN;
    snprintf(lastMoveStr, sizeof(lastMoveStr), "Tuo turno (Bianco)");
  } else {
    gamePhase = PH_BOT_THINK;
    snprintf(lastMoveStr, sizeof(lastMoveStr), "ChessBot apre (Bianco)");
  }

  char ev[140];
  snprintf(ev, sizeof(ev),
           "{\"evt\":\"game_start\",\"human_white\":%s,\"elo\":%d,\"min\":%d,\"inc\":%d,\"untimed\":%s}",
           humanIsWhite ? "true" : "false", selectedElo, clockMin, clockIncSec, clockUntimed ? "true" : "false");
  emitEvent(ev);

  sfxStartup();
  goScreen(SCR_GAME);
  // Capture clock baseline AFTER startup chime & screen render so first tick never underflows
  lastTickMs = millis();
  simPhaseMs = lastTickMs;
}

void triggerHumanTurnDone() {
  if (curScreen != SCR_GAME || gamePhase != PH_HUMAN_TURN) return;
  sfxClockPress();
  if (!clockUntimed && clockIncSec > 0) {
    humanTimeMs += (int64_t)clockIncSec * 1000LL;
  }
  gamePhase  = PH_SCANNING;
  hintStr[0] = '\0';
  simPhaseMs = millis();
  emitEvent("{\"evt\":\"turn_done\"}");
  renderGameScreen();
}

void handleTouchAction(uint8_t id, int tx, int ty) {
  // Back navigation
  if (id == 99) {
    sfxTap();
    if (curScreen == SCR_COLOR || curScreen == SCR_AUTO_SETUP || curScreen == SCR_PUZZLE ||
        curScreen == SCR_CALIB || curScreen == SCR_SETTINGS || curScreen == SCR_RESUME_SETUP ||
        curScreen == SCR_ALERT) {
      goScreen(SCR_HOME);
    } else if (curScreen == SCR_DIFF) {
      goScreen(SCR_COLOR);
    } else if (curScreen == SCR_CUSTOM_ELO) {
      goScreen(SCR_DIFF);
    } else if (curScreen == SCR_CLOCK) {
      goScreen(SCR_DIFF);
    } else if (curScreen == SCR_CUSTOM_CLOCK) {
      goScreen(SCR_CLOCK);
    } else if (curScreen == SCR_MOTOR_JOG) {
      goScreen(SCR_CALIB);
    } else if (curScreen == SCR_BOARD_CHECK) {
      emitEvent("{\"evt\":\"pregame_fix\",\"mode\":\"abort\"}");
      goScreen(SCR_HOME);
    } else if (curScreen == SCR_LIVE_TRIM) {
      if (trimReturnScreen == SCR_AUTO_SETUP) {
        if (setupStage == 1) {
          emitEvent("{\"evt\":\"auto_setup_resume\"}");
        }
        goScreen(SCR_AUTO_SETUP);
      } else {
        gamePhase = phaseBeforePause;
        goScreen(SCR_GAME);
        lastTickMs = millis();
      }
    }
    return;
  }

  switch (curScreen) {
    case SCR_HOME:
      sfxTap();
      if (id == 1) goScreen(SCR_COLOR);
      else if (id == 2) { setupStage = 0; setupPct = 0; goScreen(SCR_AUTO_SETUP); }
      else if (id == 3) goScreen(SCR_PUZZLE);
      else if (id == 4) goScreen(SCR_CALIB);
      else if (id == 5) goScreen(SCR_SETTINGS);
      else if (id == 6) goScreen(SCR_RESUME_SETUP);
      break;

    case SCR_COLOR:
      if (id == 1) { sfxTap(); humanIsWhite = true;  goScreen(SCR_DIFF); }
      else if (id == 2) { sfxTap(); humanIsWhite = false; goScreen(SCR_DIFF); }
      else if (id == 3) { runRandomColorAnimation(); goScreen(SCR_DIFF); }
      break;

    case SCR_DIFF:
      sfxTap();
      if (id >= 1 && id <= 6) {
        selectedElo = DIFF_PRESETS[id - 1].elo;
        snprintf(diffLabel, sizeof(diffLabel), "%s", DIFF_PRESETS[id - 1].name);
        goScreen(SCR_CLOCK);
      } else if (id == 7) {
        goScreen(SCR_CUSTOM_ELO);
      }
      break;

    case SCR_CUSTOM_ELO:
      sfxTap();
      if (id == 1) { customElo = max(600, customElo - 50); renderCustomElo(); }
      else if (id == 2) { customElo = min(3000, customElo + 50); renderCustomElo(); }
      else if (id == 4) {
        int raw = 600 + ((constrain(tx, 34, 446) - 34) * 2400) / 412;
        customElo = constrain(((raw + 25) / 50) * 50, 600, 3000);
        renderCustomElo();
      } else if (id == 3) {
        selectedElo = customElo;
        snprintf(diffLabel, sizeof(diffLabel), "Custom %d", selectedElo);
        goScreen(SCR_CLOCK);
      }
      break;

    case SCR_CLOCK:
      sfxTap();
      if (id >= 1 && id <= 7) {
        clockMin     = CLOCK_PRESETS[id - 1].minutes;
        clockIncSec  = CLOCK_PRESETS[id - 1].incSec;
        clockUntimed = CLOCK_PRESETS[id - 1].untimed;
        startNewGame();
      } else if (id == 8) {
        goScreen(SCR_CUSTOM_CLOCK);
      }
      break;

    case SCR_CUSTOM_CLOCK:
      sfxTap();
      if (id == 1) { customMin = max(1, customMin - 1); renderCustomClock(); }
      else if (id == 2) { customMin = min(90, customMin + 1); renderCustomClock(); }
      else if (id == 3) { customInc = max(0, customInc - 1); renderCustomClock(); }
      else if (id == 4) { customInc = min(30, customInc + 1); renderCustomClock(); }
      else if (id == 5) {
        clockMin = customMin; clockIncSec = customInc; clockUntimed = false;
        startNewGame();
      }
      break;

    case SCR_GAME:
      if (id == 1) {
        triggerHumanTurnDone();
      } else if (id == 2) {
        sfxTap();
        phaseBeforePause = gamePhase;
        gamePhase = PH_PAUSED;
        goScreen(SCR_PAUSE);
      } else if (id == 3) {
        sfxTap();
        phaseBeforePause = gamePhase;
        gamePhase = PH_PAUSED;
        trimReturnScreen = SCR_GAME;
        goScreen(SCR_LIVE_TRIM);
      }
      break;

    case SCR_PAUSE:
      if (id == 1) {
        sfxTap();
        gamePhase = phaseBeforePause;
        lastTickMs = millis();
        goScreen(SCR_GAME);
      } else if (id == 2) {
        sfxTap();
        emitEvent("{\"evt\":\"hint_req\"}");
        snprintf(hintStr, sizeof(hintStr), hostOnline ? "Richiesta Hint inviata..." : "Hint (demo): Nf3 -> e5");
        gamePhase = phaseBeforePause;
        lastTickMs = millis();
        goScreen(SCR_GAME);
      } else if (id == 3) {
        sfxTap();
        emitEvent("{\"evt\":\"draw_offer\"}");
        snprintf(gameOverReason, sizeof(gameOverReason), "PATTA CONCORDATA");
        snprintf(gameOverWinner, sizeof(gameOverWinner), "1/2 - 1/2");
        goScreen(SCR_GAME_OVER);
      } else if (id == 4) {
        sfxAlert();
        emitEvent("{\"evt\":\"resign\"}");
        snprintf(gameOverReason, sizeof(gameOverReason), "ABBANDONO");
        snprintf(gameOverWinner, sizeof(gameOverWinner), "Vince ChessBot");
        goScreen(SCR_GAME_OVER);
      } else if (id == 5) {
        sfxAlert();
        snprintf(alertMsg, sizeof(alertMsg), "Mossa illegale o mano rilevata! Riposiziona il pezzo.");
        goScreen(SCR_ALERT);
      }
      break;

    case SCR_GAME_OVER:
      sfxTap();
      if (id == 1) { setupStage = 0; setupPct = 0; goScreen(SCR_AUTO_SETUP); }
      else if (id == 2) goScreen(SCR_HOME);
      break;

    case SCR_AUTO_SETUP:
      sfxTap();
      if (id == 1) {
        setupStage = 1;
        setupPct = 10;
        snprintf(setupMsg, sizeof(setupMsg), "Scansione 32 pezzi (ConvNeXt + DSNT)...");
        simPhaseMs = millis();
        emitEvent("{\"evt\":\"auto_setup\"}");
        renderAutoSetup();
      } else if (id == 2) {
        emitEvent("{\"evt\":\"auto_setup_abort\"}");
        goScreen(SCR_HOME);
      } else if (id == 3) {
        goScreen(SCR_COLOR);
      } else if (id == 4) {
        goScreen(SCR_HOME);
      } else if (id == 5) {
        trimReturnScreen = SCR_AUTO_SETUP;
        if (setupStage == 1) {
          emitEvent("{\"evt\":\"auto_setup_pause\"}");
          snprintf(trimStatus, sizeof(trimStatus), "Riordino in pausa — regola e premi RIPRENDI");
        }
        goScreen(SCR_LIVE_TRIM);
      }
      break;

    case SCR_PUZZLE:
      sfxTap();
      if (id >= 1 && id <= 3) {
        char ev[160];
        snprintf(ev, sizeof(ev), "{\"evt\":\"puzzle\",\"id\":%u,\"fen\":\"%s\"}", id - 1, PUZZLES[id - 1].fen);
        emitEvent(ev);
        humanIsWhite = true; selectedElo = 2300; clockUntimed = true;
        startNewGame();
      } else if (id == 4) {
        emitEvent("{\"evt\":\"puzzle_webui\"}");
        goScreen(SCR_HOME);
      }
      break;

    case SCR_CALIB:
      sfxTap();
      if (id == 1) { snprintf(calibStatus, sizeof(calibStatus), "Inviato: Homing XY (G35) + Z (G34)"); emitEvent("{\"evt\":\"calib\",\"action\":\"homing\"}"); renderCalibScreen(); }
      else if (id == 2) { snprintf(calibStatus, sizeof(calibStatus), "Inviato: Test Pinza (s0 -> s110 -> s0)"); emitEvent("{\"evt\":\"calib\",\"action\":\"gripper\"}"); renderCalibScreen(); }
      else if (id == 3) { snprintf(calibStatus, sizeof(calibStatus), "Inviato: Scan Griglia 8x8 + ArUco ID4/5/6"); emitEvent("{\"evt\":\"calib\",\"action\":\"vision\"}"); renderCalibScreen(); }
      else if (id == 4) { snprintf(calibStatus, sizeof(calibStatus), "Inviato: Avvio Autocalibrazione 1 Pezzo"); emitEvent("{\"evt\":\"calib\",\"action\":\"autocal\"}"); renderCalibScreen(); }
      else if (id == 5) { goScreen(SCR_MOTOR_JOG); }
      break;

    case SCR_MOTOR_JOG:
      if (id == 50) {
        // Exact polar decoding on the Bambu-Lab-style concentric jog wheel
        const float dx = (float)(tx - JOG_CX);
        const float dy = (float)(ty - JOG_CY);
        const float r  = hypotf(dx, dy);
        if (r <= JOG_R_HM) {
          sfxClockPress();
          drawJogWheel(0);
          snprintf(jogStatus, sizeof(jogStatus), "Invio: HOME (0, 0)...");
          drawJogStatusBar();
          emitEvent("{\"evt\":\"jog\",\"kind\":\"home\"}");
          delay(120);
          drawJogWheel(-1);
        } else if (r >= JOG_R_IN1 && r <= JOG_R_OT2 + 4) {
          const bool isOuter = (r >= JOG_R_OT1 - 2);
          const int stepMm   = isOuter ? 10 : 1;
          // Angle in degrees [0..360): 0=right (+X), 90=down (-Y), 180=left (-X), 270=up (+Y)
          float deg = atan2f(dy, dx) * 180.0f / (float)M_PI;
          if (deg < 0.0f) deg += 360.0f;
          int quad = 0; // 0=+Y, 1=+X, 2=-Y, 3=-X
          if (deg >= 225.0f && deg < 315.0f) quad = 0;
          else if (deg >= 315.0f || deg < 45.0f) quad = 1;
          else if (deg >= 45.0f && deg < 135.0f) quad = 2;
          else quad = 3;

          const int jdx = (quad == 1) ? stepMm : (quad == 3 ? -stepMm : 0);
          const int jdy = (quad == 0) ? stepMm : (quad == 2 ? -stepMm : 0);
          const int sec = (isOuter ? 5 : 1) + quad;
          sfxTap();
          drawJogWheel(sec);
          snprintf(jogStatus, sizeof(jogStatus), "Jog XY (%+d, %+d) mm...", jdx, jdy);
          drawJogStatusBar();
          char ev[64];
          snprintf(ev, sizeof(ev), "{\"evt\":\"jog\",\"kind\":\"xy\",\"dx\":%d,\"dy\":%d}", jdx, jdy);
          emitEvent(ev);
          delay(120);
          drawJogWheel(-1);
        }
      } else if (id >= 10 && id <= 13) {
        const int dz = (id == 10) ? 10 : (id == 11 ? 1 : (id == 12 ? -1 : -10));
        sfxTap();
        snprintf(jogStatus, sizeof(jogStatus), "Jog Z %+d mm...", dz);
        drawJogStatusBar();
        char ev[64];
        snprintf(ev, sizeof(ev), "{\"evt\":\"jog\",\"kind\":\"z\",\"dz\":%d}", dz);
        emitEvent(ev);
      } else if (id >= 20 && id <= 23) {
        const char side = (id <= 21) ? 'L' : 'R';
        const int  deg  = (id == 20 || id == 22) ? -5 : 5;
        sfxTap();
        snprintf(jogStatus, sizeof(jogStatus), "Mot %c %+d deg (%s)...", side, deg, deg > 0 ? "CW" : "CCW");
        drawJogStatusBar();
        char ev[72];
        snprintf(ev, sizeof(ev), "{\"evt\":\"jog\",\"kind\":\"motor\",\"side\":\"%c\",\"deg\":%d}", side, deg);
        emitEvent(ev);
      }
      break;

    case SCR_SETTINGS:
      if (id == 1) {
        setAudioVolume(volLevel + 1);
        sfxTap();
        renderSettings();
      } else if (id == 2) {
        brightIdx = (brightIdx + 1) % 3;
        lcd.setBrightness(BRIGHT_LVL[brightIdx]);
        sfxTap();
        renderSettings();
      } else if (id == 3) {
        rotMode = (rotMode == 1) ? 3 : 1;
        lcd.setRotation(rotMode);
        sfxTap();
        renderSettings();
      } else if (id == 4) {
        sfxStartup();
      }
      break;

    case SCR_ALERT:
      if (id == 1) {
        sfxTap();
        emitEvent("{\"evt\":\"retry_scan\"}");
        gamePhase = PH_HUMAN_TURN;
        lastTickMs = millis();
        goScreen(SCR_GAME);
      }
      break;

    case SCR_PROMO: {
      sfxTap();
      const char pChar = (id == 1) ? 'q' : (id == 2 ? 'r' : (id == 3 ? 'b' : 'n'));
      char ev[48];
      snprintf(ev, sizeof(ev), "{\"evt\":\"promo\",\"piece\":\"%c\"}", pChar);
      emitEvent(ev);
      goScreen(SCR_GAME);
      break;
    }

    case SCR_BOARD_CHECK:
      sfxTap();
      if (id == 1) {
        setupStage = 1;
        setupPct = 5;
        snprintf(setupMsg, sizeof(setupMsg), "Riordino pezzi per questa partita...");
        emitEvent("{\"evt\":\"pregame_fix\",\"mode\":\"robot\"}");
        goScreen(SCR_AUTO_SETUP);
      } else if (id == 2) {
        boardCheckManual = true;
        renderBoardCheckScreen();
      } else if (id == 3) {
        snprintf(boardCheckDetail, sizeof(boardCheckDetail), "Scansione camera in corso...");
        renderBoardCheckScreen();
        emitEvent("{\"evt\":\"pregame_fix\",\"mode\":\"check\"}");
      }
      break;

    case SCR_LIVE_TRIM: {
      float tdx = 0.0f, tdy = 0.0f;
      if (id == 1) tdy = -2.0f;
      else if (id == 2) tdy = -0.5f;
      else if (id == 3) tdy = +0.5f;
      else if (id == 4) tdy = +2.0f;
      else if (id == 5) tdx = -2.0f;
      else if (id == 6) tdx = -0.5f;
      else if (id == 7) tdx = +0.5f;
      else if (id == 8) tdx = +2.0f;
      if (tdx != 0.0f || tdy != 0.0f) {
        sfxTap();
        trimSessionX += tdx;
        trimSessionY += tdy;
        snprintf(trimStatus, sizeof(trimStatus), "Invio trim dX=%+.1f dY=%+.1f...", tdx, tdy);
        drawTrimStatusArea();
        char ev[72];
        snprintf(ev, sizeof(ev), "{\"evt\":\"cal_trim\",\"dx\":%.1f,\"dy\":%.1f}", tdx, tdy);
        emitEvent(ev);
      }
      break;
    }

    case SCR_RESUME_SETUP: {
      sfxTap();
      if (id == 1) {
        humanIsWhite = true;
        renderResumeSetupScreen();
      } else if (id == 2) {
        humanIsWhite = false;
        renderResumeSetupScreen();
      } else if (id == 3) {
        static const int ELO_STEPS[6] = { 800, 1200, 1500, 1900, 2300, 3000 };
        int nextIdx = 0;
        for (int i = 0; i < 6; i++) {
          if (ELO_STEPS[i] > selectedElo) { nextIdx = i; break; }
        }
        selectedElo = ELO_STEPS[nextIdx];
        renderResumeSetupScreen();
      } else if (id == 4) {
        // Cycle: Senza Tempo -> 5+0 -> 10+0 -> 15+10 -> 30+0 -> Senza Tempo
        if (clockUntimed) { clockUntimed = false; clockMin = 5; clockIncSec = 0; }
        else if (clockMin <= 5) { clockMin = 10; clockIncSec = 0; }
        else if (clockMin <= 10) { clockMin = 15; clockIncSec = 10; }
        else if (clockMin <= 15) { clockMin = 30; clockIncSec = 0; }
        else { clockUntimed = true; clockMin = 0; clockIncSec = 0; }
        renderResumeSetupScreen();
      } else if (id == 5 || id == 6) {
        const bool humanTurn = (id == 5);
        humanTimeMs = (int64_t)clockMin * 60000LL;
        botTimeMs   = (int64_t)clockMin * 60000LL;
        inCheck     = false;
        hintStr[0]  = '\0';
        gamePhase   = PH_SCANNING;
        snprintf(lastMoveStr, sizeof(lastMoveStr), "Scansione scacchiera...");
        char ev[140];
        snprintf(ev, sizeof(ev),
                 "{\"evt\":\"resume_game\",\"human_white\":%s,\"human_turn\":%s,\"elo\":%d}",
                 humanIsWhite ? "true" : "false", humanTurn ? "true" : "false", selectedElo);
        emitEvent(ev);
        goScreen(SCR_GAME);
        lastTickMs = millis();
        simPhaseMs = lastTickMs;
      }
      break;
    }
  }
}

// ============================================================================
// 8. SERIAL HOST PROTOCOL PARSER (PC Orchestrator -> Console)
// ============================================================================
void processHostLine(String line) {
  line.trim();
  if (line.isEmpty()) return;

  if (line == "HOST:ONLINE" || line == "PING") {
    markHostSeen();
    Serial.println("{\"evt\":\"pong\",\"ip\":\"" + String(wifiIpStr) + "\",\"rssi\":" + String(WiFi.RSSI()) + "}");
  } else if (line == "WIFI:INFO") {
    Serial.printf("[WIFI] status=%d ip=%s rssi=%d ch=%d txpwr=%d\n",
                  (int)WiFi.status(), wifiIpStr, (int)WiFi.RSSI(), (int)WiFi.channel(), (int)WiFi.getTxPower());
  } else if (line.startsWith("TX:")) {
    int lvl = line.substring(3).toInt();
    wifi_power_t pwr = WIFI_POWER_11dBm;
    if (lvl <= 8) pwr = WIFI_POWER_8_5dBm;
    else if (lvl <= 11) pwr = WIFI_POWER_11dBm;
    else if (lvl <= 15) pwr = WIFI_POWER_15dBm;
    else pwr = WIFI_POWER_19_5dBm;
    WiFi.setTxPower(pwr);
    Serial.printf("[WIFI] TX power set to enum=%d (req=%d dBm) | RSSI=%d\n", (int)WiFi.getTxPower(), lvl, (int)WiFi.RSSI());
  } else if (line.startsWith("CALIB:")) {
    markHostSeen();
    snprintf(calibStatus, sizeof(calibStatus), "%s", line.substring(6).c_str());
    sfxYourTurn();
    if (curScreen == SCR_CALIB) renderCalibScreen();
  } else if (line.startsWith("JOG:")) {
    markHostSeen();
    snprintf(jogStatus, sizeof(jogStatus), "%s", line.substring(4).c_str());
    if (curScreen == SCR_MOTOR_JOG) drawJogStatusBar();
  } else if (line.startsWith("TRIM_SYNC:")) {
    markHostSeen();
    String rest = line.substring(10);
    int sep = rest.indexOf('|');
    if (sep > 0) {
      trimSessionX = rest.substring(0, sep).toFloat();
      trimSessionY = rest.substring(sep + 1).toFloat();
      if (curScreen == SCR_LIVE_TRIM) drawTrimStatusArea();
    }
  } else if (line.startsWith("TRIM:")) {
    markHostSeen();
    snprintf(trimStatus, sizeof(trimStatus), "%s", line.substring(5).c_str());
    if (curScreen == SCR_LIVE_TRIM) drawTrimStatusArea();
  } else if (line == "STATE:HUMAN") {
    markHostSeen();
    gamePhase = PH_HUMAN_TURN;
    inCheck = false;
    sfxYourTurn();
    if (curScreen == SCR_GAME) renderGameScreen();
    lastTickMs = millis();
  } else if (line == "STATE:CHECK") {
    gamePhase = PH_HUMAN_TURN;
    inCheck = true;
    sfxAlert();
    if (curScreen == SCR_GAME) renderGameScreen();
    lastTickMs = millis();
  } else if (line == "STATE:SCAN") {
    gamePhase = PH_SCANNING;
    if (curScreen == SCR_GAME) renderGameScreen();
    lastTickMs = millis();
  } else if (line == "STATE:THINK") {
    gamePhase = PH_BOT_THINK;
    if (curScreen == SCR_GAME) renderGameScreen();
    lastTickMs = millis();
  } else if (line == "STATE:MOVE") {
    if (gamePhase == PH_BOT_THINK && !clockUntimed && clockIncSec > 0) {
      botTimeMs += (int64_t)clockIncSec * 1000LL;
    }
    gamePhase = PH_BOT_MOVING;
    if (curScreen == SCR_GAME) renderGameScreen();
    lastTickMs = millis();
  } else if (line.startsWith("MOVE:")) {
    snprintf(lastMoveStr, sizeof(lastMoveStr), "%s", line.substring(5).c_str());
    if (curScreen == SCR_GAME) renderGameScreen();
  } else if (line.startsWith("HINT:")) {
    snprintf(hintStr, sizeof(hintStr), "Hint: %s", line.substring(5).c_str());
    if (curScreen == SCR_GAME) renderGameScreen();
  } else if (line.startsWith("ALERT:")) {
    snprintf(alertMsg, sizeof(alertMsg), "%s", line.substring(6).c_str());
    sfxAlert();
    goScreen(SCR_ALERT);
  } else if (line == "PROMO") {
    sfxYourTurn();
    goScreen(SCR_PROMO);
  } else if (line.startsWith("GAMEOVER:")) {
    String rest = line.substring(9);
    int sep = rest.indexOf('|');
    if (sep > 0) {
      snprintf(gameOverReason, sizeof(gameOverReason), "%s", rest.substring(0, sep).c_str());
      snprintf(gameOverWinner, sizeof(gameOverWinner), "%s", rest.substring(sep + 1).c_str());
    } else {
      snprintf(gameOverReason, sizeof(gameOverReason), "%s", rest.c_str());
    }
    sfxAlert();
    goScreen(SCR_GAME_OVER);
  } else if (line.startsWith("BOARDCHECK:")) {
    markHostSeen();
    String rest = line.substring(11);
    int sep = rest.indexOf('|');
    if (sep > 0) {
      snprintf(boardCheckTitle, sizeof(boardCheckTitle), "%s", rest.substring(0, sep).c_str());
      snprintf(boardCheckDetail, sizeof(boardCheckDetail), "%s", rest.substring(sep + 1).c_str());
    } else {
      snprintf(boardCheckTitle, sizeof(boardCheckTitle), "SCACCHIERA NON PRONTA");
      snprintf(boardCheckDetail, sizeof(boardCheckDetail), "%s", rest.c_str());
    }
    if (curScreen != SCR_BOARD_CHECK) {
      boardCheckManual = false;
    }
    sfxAlert();
    goScreen(SCR_BOARD_CHECK);
  } else if (line == "BOARDCHECK_OK") {
    markHostSeen();
    humanTimeMs = (int64_t)clockMin * 60000LL;
    botTimeMs   = (int64_t)clockMin * 60000LL;
    if (humanIsWhite) {
      gamePhase = PH_HUMAN_TURN;
      snprintf(lastMoveStr, sizeof(lastMoveStr), "Tuo turno (Bianco)");
    } else {
      gamePhase = PH_BOT_THINK;
      snprintf(lastMoveStr, sizeof(lastMoveStr), "ChessBot apre (Bianco)");
    }
    sfxYourTurn();
    goScreen(SCR_GAME);
    lastTickMs = millis();
  } else if (line.startsWith("RESUME_OK:")) {
    markHostSeen();
    String rest = line.substring(10);
    int sep = rest.indexOf('|');
    bool hTurn = (sep > 0) ? (rest.substring(0, sep).toInt() != 0) : true;
    String msg = (sep > 0) ? rest.substring(sep + 1) : String("Partita ripresa!");
    humanTimeMs = (int64_t)clockMin * 60000LL;
    botTimeMs   = (int64_t)clockMin * 60000LL;
    gamePhase   = hTurn ? PH_HUMAN_TURN : PH_BOT_THINK;
    snprintf(lastMoveStr, sizeof(lastMoveStr), "%s", msg.c_str());
    sfxYourTurn();
    goScreen(SCR_GAME);
    lastTickMs = millis();
  } else if (line.startsWith("SETUP:")) {
    String rest = line.substring(6);
    int sep = rest.indexOf('|');
    if (sep > 0) {
      setupPct = constrain(rest.substring(0, sep).toInt(), 0, 100);
      snprintf(setupMsg, sizeof(setupMsg), "%s", rest.substring(sep + 1).c_str());
      setupStage = (setupPct >= 100) ? 2 : 1;
      if (setupStage == 2) sfxStartup();
      if (curScreen == SCR_AUTO_SETUP) renderAutoSetup();
    }
  }
}

// ============================================================================
// 9. SETUP & MAIN LOOP
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(250);
  Serial.println("\n=== ChessBotOs Clock Console (ES3C40P 4.0\" IPS) ===");

  pinMode(PIN_MX_BTN, INPUT_PULLUP);

  lcd.init();
  lcd.setRotation(rotMode);
  lcd.setBrightness(BRIGHT_LVL[brightIdx]);

  codecReady = initAudioHardware();
  Serial.printf("Display: %dx%d | PSRAM: %u bytes | Audio ES8311: %s\n",
                lcd.width(), lcd.height(), (unsigned)ESP.getPsramSize(),
                codecReady ? "OK" : "FAIL");

  goScreen(SCR_HOME);
  sfxStartup();
  startWifiAttempt(0);
}

void loop() {
  const uint32_t now = millis();

  // 0. Non-blocking Wi-Fi auto-connect & HTTP API polling
  pollWifiAndHttp();

  // 1. Poll Host Serial commands
  static String rxLine;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      markHostSeen();
      processHostLine(rxLine);
      rxLine = "";
    } else if (c != '\r' && rxLine.length() < 160) {
      rxLine += c;
    }
  }

  // 2. Poll external physical MX top switch (falling edge -> confirm human turn)
  bool mxState = digitalRead(PIN_MX_BTN);
  if (mxBtnLast == HIGH && mxState == LOW && (now - lastMxMs > 280)) {
    lastMxMs = now;
    if (curScreen == SCR_GAME && gamePhase == PH_HUMAN_TURN) {
      triggerHumanTurnDone();
    }
  }
  mxBtnLast = mxState;

  // 3. Poll capacitive touch (edge-triggered with clean debounce)
  uint16_t tx = 0, ty = 0;
  bool touching = lcd.getTouch(&tx, &ty);
  if (touching && !touchWasDown && (now - lastTouchMs > 180)) {
    lastTouchMs = now;
    int hitId = findHit(tx, ty);
    if (hitId >= 0) {
      handleTouchAction((uint8_t)hitId, tx, ty);
    }
  }
  touchWasDown = touching;

  // 4. Update Fair Clock timers during live game
  static uint32_t lastClockDrawMs = 0;
  if (curScreen == SCR_GAME && gamePhase != PH_PAUSED) {
    // Always read a fresh millis() here: touch/HTTP handlers above may have updated lastTickMs!
    const uint32_t clkNow = millis();
    const int32_t rawDiff = (int32_t)(clkNow - lastTickMs);
    const uint32_t dt = (rawDiff > 0) ? (uint32_t)min<int32_t>(rawDiff, 2000) : 0U;
    lastTickMs = clkNow;

    if (!clockUntimed) {
      if (gamePhase == PH_HUMAN_TURN) {
        humanTimeMs -= dt;
        if (humanTimeMs <= 0) {
          humanTimeMs = 0;
          snprintf(gameOverReason, sizeof(gameOverReason), "TEMPO SCADUTO");
          snprintf(gameOverWinner, sizeof(gameOverWinner), "Vince ChessBot");
          sfxAlert();
          goScreen(SCR_GAME_OVER);
          return;
        }
      } else if (gamePhase == PH_BOT_THINK) {
        botTimeMs -= dt;
        if (botTimeMs <= 0) {
          botTimeMs = 0;
          snprintf(gameOverReason, sizeof(gameOverReason), "TEMPO SCADUTO");
          snprintf(gameOverWinner, sizeof(gameOverWinner), "Hai Vinto!");
          sfxStartup();
          goScreen(SCR_GAME_OVER);
          return;
        }
      }
    }

    if ((int32_t)(clkNow - lastClockDrawMs) >= 100) {
      lastClockDrawMs = clkNow;
      drawGameTimeOnly();
    }

    // Standalone demo loop when PC host is not yet connected (lets user test Fair Clock on desk!)
    if (!hostOnline) {
      if (gamePhase == PH_SCANNING && (int32_t)(clkNow - simPhaseMs) > 900) {
        gamePhase = PH_BOT_THINK;
        simPhaseMs = clkNow;
        lastTickMs = clkNow;
        renderGameScreen();
      } else if (gamePhase == PH_BOT_THINK && (int32_t)(clkNow - simPhaseMs) > 1600) {
        if (!clockUntimed && clockIncSec > 0) botTimeMs += (int64_t)clockIncSec * 1000LL;
        gamePhase = PH_BOT_MOVING;
        simPhaseMs = clkNow;
        renderGameScreen();
      } else if (gamePhase == PH_BOT_MOVING && (int32_t)(clkNow - simPhaseMs) > 1800) {
        gamePhase = PH_HUMAN_TURN;
        snprintf(lastMoveStr, sizeof(lastMoveStr), "Mossa %d completata", moveNumber++);
        sfxYourTurn();
        renderGameScreen();
        lastTickMs = millis();
      }
    }
  }

  // 5. Standalone demo progress for Auto-Setup preview when PC offline
  if (!hostOnline && curScreen == SCR_AUTO_SETUP && setupStage == 1 && (now - simPhaseMs > 650)) {
    simPhaseMs = now;
    setupPct += 25;
    if (setupPct < 50) snprintf(setupMsg, sizeof(setupMsg), "Riconosciuti 32 pezzi — calcolo piano...");
    else if (setupPct < 100) snprintf(setupMsg, sizeof(setupMsg), "Spostamento pezzi in corso (%d%%)...", setupPct);
    else { setupPct = 100; setupStage = 2; sfxStartup(); }
    renderAutoSetup();
  }

  delay(2);
}

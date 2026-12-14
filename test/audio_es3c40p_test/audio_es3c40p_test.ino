/*
 * ChessBot — Test Microfono & Speaker (SKU: ES3C40P)
 * Hardware:
 *   - ESP32-S3 + Display 4.0" ST7796S + Touch FT6336U
 *   - Codec Audio ES8311 (I2C condiviso su SDA=16, SCL=15, addr 0x18)
 *   - Amplificatore Speaker FM8002E (AUDIO_EN = GPIO 1, ATTIVO BASSO!)
 *   - Bus I2S Full-Duplex: MCLK=4, BCLK=5, LRCK/WS=7, DOUT(Speaker)=8, DIN(Mic)=6
 *
 * Librerie richieste:
 *   - LovyanGFX (già installata, nessuna libreria audio extra necessaria!)
 *
 * Impostazioni Arduino IDE -> Strumenti:
 *   - Scheda:            ESP32S3 Dev Module
 *   - USB CDC On Boot:   Enabled
 *   - Flash Size:        16MB (128Mb)
 *   - PSRAM:             OPI PSRAM
 */

#include <math.h>
#include <LovyanGFX.hpp>
#include <driver/i2s_std.h>

struct Btn {
  int x, y, w, h;
  const char* label;
  uint16_t color;
};

// ============================================================================
// PINOUT AUDIO ES3C40P
// ============================================================================
static constexpr int      PIN_PA_EN        = 1;     // FM8002E Enable: LOW = ON, HIGH = MUTE
static constexpr gpio_num_t PIN_I2S_MCLK   = GPIO_NUM_4;
static constexpr gpio_num_t PIN_I2S_BCLK   = GPIO_NUM_5;
static constexpr gpio_num_t PIN_I2S_DIN    = GPIO_NUM_6; // ES8311 ASDOUT -> Mic IN
static constexpr gpio_num_t PIN_I2S_WS     = GPIO_NUM_7; // LRCK
static constexpr gpio_num_t PIN_I2S_DOUT   = GPIO_NUM_8; // ESP32 -> ES8311 DSDIN (Speaker OUT)
static constexpr uint8_t  ES8311_ADDR      = 0x18;
static constexpr int      I2C_PORT_NUM     = 0;     // Condiviso con LovyanGFX Touch (SDA=16, SCL=15)
static constexpr uint32_t SAMPLE_RATE      = 16000; // 16 kHz -> MCLK 256fs = 4.096 MHz
static constexpr size_t   REC_SECONDS      = 3;
static constexpr size_t   REC_SAMPLES      = SAMPLE_RATE * REC_SECONDS;

// ============================================================================
// DISPLAY + TOUCH (LovyanGFX — identico al test display)
// ============================================================================
class LGFX_ES3C40P : public lgfx::LGFX_Device {
  lgfx::Panel_ST7796 _panel_instance;
  lgfx::Bus_SPI      _bus_instance;
  lgfx::Light_PWM    _light_instance;
  lgfx::Touch_FT5x06 _touch_instance;

public:
  LGFX_ES3C40P(void) {
    {
      auto cfg = _bus_instance.config();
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
      _bus_instance.config(cfg);
      _panel_instance.setBus(&_bus_instance);
    }
    {
      auto cfg = _panel_instance.config();
      cfg.pin_cs       = 10;
      cfg.pin_rst      = -1;
      cfg.pin_busy     = -1;
      cfg.panel_width  = 320;
      cfg.panel_height = 480;
      cfg.invert       = true;
      cfg.rgb_order    = false;
      cfg.bus_shared   = false;
      _panel_instance.config(cfg);
    }
    {
      auto cfg = _light_instance.config();
      cfg.pin_bl      = 45;
      cfg.invert      = false;
      cfg.freq        = 44100;
      cfg.pwm_channel = 7;
      _light_instance.config(cfg);
      _panel_instance.setLight(&_light_instance);
    }
    {
      auto cfg = _touch_instance.config();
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
      _touch_instance.config(cfg);
      _panel_instance.setTouch(&_touch_instance);
    }
    setPanel(&_panel_instance);
  }
};

LGFX_ES3C40P lcd;
static i2s_chan_handle_t i2s_tx = nullptr;
static i2s_chan_handle_t i2s_rx = nullptr;
static int16_t*          recBuf = nullptr;

// Volume DAC ES8311 (0x00 = mute, 0xBF = 0 dB, 0xD0 = +8.5 dB)
static uint8_t volIdx = 1;
static const uint8_t VOL_REGS[3]   = { 0x9C, 0xB4, 0xC6 };
static const char*   VOL_LABELS[3] = { "VOL: BASSO", "VOL: MEDIO", "VOL: ALTO" };
static bool          codecFound    = false;
static uint32_t      lastBtnMs     = 0;

// ============================================================================
// DRIVER ES8311 (via I2C condiviso con LovyanGFX -> nessun conflitto col Touch)
// ============================================================================
bool es8311_write(uint8_t reg, uint8_t val) {
  auto res = lgfx::i2c::writeRegister8(I2C_PORT_NUM, ES8311_ADDR, reg, val, 400000);
  if (!res.has_value()) {
    Serial.printf("[ES8311] Errore scrittura reg 0x%02X\n", reg);
    return false;
  }
  return true;
}

uint8_t es8311_read(uint8_t reg) {
  auto res = lgfx::i2c::readRegister8(I2C_PORT_NUM, ES8311_ADDR, reg, 400000);
  return res.has_value() ? res.value() : 0xFF;
}

void speakerEnable(bool on) {
  digitalWrite(PIN_PA_EN, on ? LOW : HIGH); // FM8002E attivo BASSO
}

bool initI2S() {
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chan_cfg.auto_clear = true;
  if (i2s_new_channel(&chan_cfg, &i2s_tx, &i2s_rx) != ESP_OK) {
    Serial.println("[I2S] Errore i2s_new_channel");
    return false;
  }

  i2s_std_config_t std_cfg = {};
  std_cfg.clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
  std_cfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;
  std_cfg.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
  std_cfg.gpio_cfg.mclk = PIN_I2S_MCLK;
  std_cfg.gpio_cfg.bclk = PIN_I2S_BCLK;
  std_cfg.gpio_cfg.ws   = PIN_I2S_WS;
  std_cfg.gpio_cfg.dout = PIN_I2S_DOUT;
  std_cfg.gpio_cfg.din  = PIN_I2S_DIN;
  std_cfg.gpio_cfg.invert_flags.mclk_inv = false;
  std_cfg.gpio_cfg.invert_flags.bclk_inv = false;
  std_cfg.gpio_cfg.invert_flags.ws_inv   = false;

  if (i2s_channel_init_std_mode(i2s_tx, &std_cfg) != ESP_OK ||
      i2s_channel_init_std_mode(i2s_rx, &std_cfg) != ESP_OK) {
    Serial.println("[I2S] Errore init_std_mode");
    return false;
  }
  i2s_channel_enable(i2s_tx);
  i2s_channel_enable(i2s_rx);
  return true;
}

bool initES8311() {
  uint8_t id1 = es8311_read(0xFD);
  uint8_t id2 = es8311_read(0xFE);
  Serial.printf("[ES8311] Chip ID letto: 0x%02X 0x%02X (atteso 0x83 0x11)\n", id1, id2);
  if (id1 != 0x83) {
    return false;
  }

  // Sequenza reset + clock 16 kHz / MCLK 256fs
  es8311_write(0x00, 0x1F); // Soft reset
  delay(20);
  es8311_write(0x00, 0x00);
  es8311_write(0x00, 0x80); // CSM_ON = 1

  es8311_write(0x01, 0x3F); // Abilita MCLK, BCLK, clock ADC e DAC (digitali + analogici)
  es8311_write(0x02, 0x00); // Pre-div = 1, Pre-mult = 1
  es8311_write(0x03, 0x10); // ADC OSR single speed
  es8311_write(0x04, 0x10); // DAC OSR single speed
  es8311_write(0x05, 0x00); // Divisori ADC/DAC = 1
  es8311_write(0x06, 0x03); // BCLK div
  es8311_write(0x07, 0x00); // LRCK div H
  es8311_write(0x08, 0xFF); // LRCK div L

  // Formato I2S Philips 16-bit
  es8311_write(0x09, 0x0C); // DAC SDP IN  (16-bit I2S)
  es8311_write(0x0A, 0x0C); // ADC SDP OUT (16-bit I2S)

  // Alimentazione sezione analogica & VMID
  es8311_write(0x0B, 0x00);
  es8311_write(0x0C, 0x00);
  es8311_write(0x0D, 0x01); // Power up analog + VMID
  delay(20);
  es8311_write(0x0E, 0x02); // Abilita PGA e modulatore ADC
  delay(20);

  // Percorso DAC (Speaker)
  es8311_write(0x12, 0x00); // Power up DAC
  es8311_write(0x13, 0x10); // Abilita driver uscita verso FM8002E
  es8311_write(0x31, 0x00); // DAC unmute
  es8311_write(0x32, VOL_REGS[volIdx]); // Volume iniziale
  es8311_write(0x37, 0x08); // DAC EQ bypass

  // Percorso ADC (Microfono analogico integrato)
  es8311_write(0x14, 0x1A); // Seleziona MIC1P/1N + guadagno PGA (+30 dB)
  es8311_write(0x16, 0x24); // ADC scale
  es8311_write(0x17, 0xC8); // Volume digitale ADC (+4.5 dB)
  es8311_write(0x1C, 0x6A); // Filtro passa-alto DC + EQ bypass

  return true;
}

// ============================================================================
// RIPRODUZIONE TONI & REGISTRAZIONE/PLAYBACK
// ============================================================================
void playTone(float freqHz, uint16_t durationMs, float amplitude = 0.35f) {
  static int16_t chunk[256 * 2]; // 256 frame stereo
  size_t totalFrames = (size_t)((uint64_t)SAMPLE_RATE * durationMs / 1000);
  float phase = 0.0f;
  float step  = 2.0f * (float)M_PI * freqHz / (float)SAMPLE_RATE;

  size_t sent = 0;
  while (sent < totalFrames) {
    size_t n = min((size_t)256, totalFrames - sent);
    for (size_t i = 0; i < n; i++) {
      // Breve fade-in / fade-out (5 ms) per evitare "click"
      float env = 1.0f;
      size_t idx = sent + i;
      if (idx < 80) env = idx / 80.0f;
      else if (totalFrames - idx < 80) env = (totalFrames - idx) / 80.0f;
      int16_t s = (int16_t)(sinf(phase) * 32767.0f * amplitude * env);
      chunk[i * 2]     = s;
      chunk[i * 2 + 1] = s;
      phase += step;
    }
    size_t written = 0;
    i2s_channel_write(i2s_tx, chunk, n * 4, &written, pdMS_TO_TICKS(100));
    sent += n;
  }
}

void playSilence(uint16_t durationMs) {
  static int16_t zeros[256 * 2] = {0};
  size_t totalFrames = (size_t)((uint64_t)SAMPLE_RATE * durationMs / 1000);
  size_t sent = 0;
  while (sent < totalFrames) {
    size_t n = min((size_t)256, totalFrames - sent);
    size_t written = 0;
    i2s_channel_write(i2s_tx, zeros, n * 4, &written, pdMS_TO_TICKS(100));
    sent += n;
  }
}

void playChessChime() {
  speakerEnable(true);
  delay(20);
  playTone(523.25f, 130); // Do5
  playTone(659.25f, 130); // Mi5
  playTone(783.99f, 220); // Sol5
  playSilence(40);
  speakerEnable(false);
}

// ============================================================================
// INTERFACCIA GRAFICA TOUCH
// ============================================================================
static const Btn BTN_BEEP = { 15, 255, 145, 50, "TEST BEEP",    0x1B50 };
static const Btn BTN_REC  = {172, 255, 165, 50, "REC 3s -> PLAY", 0xA000 };
static const Btn BTN_VOL  = {350, 255, 115, 50, "VOL: MEDIO",   0x2965 };

bool hitBtn(const Btn& b, int x, int y) {
  return (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
}

void drawBtn(const Btn& b, const char* overrideLabel = nullptr, uint16_t overrideColor = 0) {
  uint16_t col = overrideColor ? overrideColor : b.color;
  lcd.fillRoundRect(b.x, b.y, b.w, b.h, 8, col);
  lcd.drawRoundRect(b.x, b.y, b.w, b.h, 8, TFT_WHITE);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(TFT_WHITE);
  lcd.setTextSize(1);
  lcd.setFont(&fonts::Font2);
  lcd.drawString(overrideLabel ? overrideLabel : b.label, b.x + b.w / 2, b.y + b.h / 2);
}

void setStatus(const char* msg, uint16_t color = TFT_CYAN) {
  lcd.fillRect(15, 222, 450, 24, 0x10A2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(color);
  lcd.setFont(&fonts::Font2);
  lcd.drawString(msg, 18, 234);
}

void drawUI() {
  lcd.fillScreen(0x10A2);

  // Barra titolo
  lcd.fillRect(0, 0, 480, 44, 0x18E3);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(TFT_WHITE);
  lcd.setFont(&fonts::Font4);
  lcd.drawString("ChessBot ES3C40P Audio", 14, 22);

  lcd.setTextDatum(MR_DATUM);
  lcd.setFont(&fonts::Font2);
  lcd.setTextColor(codecFound ? TFT_GREEN : TFT_RED);
  lcd.drawString(codecFound ? "ES8311 OK" : "ES8311 ERR", 466, 22);

  // Box VU-Meter microfono live
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(0xCE79);
  lcd.setFont(&fonts::Font2);
  lcd.drawString("Livello Microfono (parla o batti le mani):", 18, 62);
  lcd.fillRoundRect(15, 78, 450, 34, 6, TFT_BLACK);
  lcd.drawRoundRect(15, 78, 450, 34, 6, 0x4A69);

  // Box forma d'onda
  lcd.fillRoundRect(15, 122, 450, 92, 8, TFT_BLACK);
  lcd.drawRoundRect(15, 122, 450, 92, 8, 0x4A69);

  setStatus(codecFound ? "Pronto! Prova TEST BEEP o REC 3s -> PLAY"
                       : "Errore I2C ES8311 (controlla Monitor Seriale)",
            codecFound ? TFT_CYAN : TFT_RED);

  drawBtn(BTN_BEEP);
  drawBtn(BTN_REC);
  drawBtn(BTN_VOL, VOL_LABELS[volIdx]);
}

void updateMicVisualizer() {
  static int16_t rxChunk[256 * 2];
  size_t bytesRead = 0;
  if (i2s_channel_read(i2s_rx, rxChunk, sizeof(rxChunk), &bytesRead, pdMS_TO_TICKS(30)) != ESP_OK || bytesRead < 8) {
    return;
  }

  size_t frames = bytesRead / 4;
  int32_t peak = 0;
  for (size_t i = 0; i < frames; i++) {
    int32_t s = abs((int32_t)rxChunk[i * 2]);
    if (s > peak) peak = s;
  }

  // Barra VU-Meter (scala logaritmica/morbida)
  float norm = min(1.0f, (float)peak / 14000.0f);
  int barW = (int)(norm * 442.0f);
  lcd.fillRect(19, 82, 442, 26, TFT_BLACK);
  if (barW > 2) {
    uint16_t col = (norm < 0.55f) ? TFT_GREEN : (norm < 0.85f ? TFT_YELLOW : TFT_RED);
    lcd.fillRect(19, 82, barW, 26, col);
  }

  // Forma d'onda live (128 campioni nel box nero)
  lcd.fillRect(19, 126, 442, 84, TFT_BLACK);
  lcd.drawFastHLine(19, 168, 442, 0x2104);
  int prevY = 168;
  for (int x = 0; x < 220; x++) {
    size_t idx = (size_t)x * frames / 220;
    int val = rxChunk[idx * 2];
    int y = 168 - constrain(val / 350, -38, 38);
    if (x > 0) {
      lcd.drawLine(19 + (x - 1) * 2, prevY, 19 + x * 2, y, TFT_CYAN);
    }
    prevY = y;
  }
}

void recordAndPlayback() {
  if (!recBuf) {
    setStatus("Memoria buffer non disponibile!", TFT_RED);
    return;
  }

  // 1. REGISTRAZIONE 3 SECONDI
  speakerEnable(false); // Muta speaker durante registrazione per evitare eco
  setStatus("REGISTRAZIONE IN CORSO... parla vicino al microfono!", TFT_RED);
  drawBtn(BTN_REC, "REC...", TFT_RED);

  static int16_t rxChunk[256 * 2];
  size_t captured = 0;
  while (captured < REC_SAMPLES) {
    size_t n = min((size_t)256, REC_SAMPLES - captured);
    size_t bytesRead = 0;
    if (i2s_channel_read(i2s_rx, rxChunk, n * 4, &bytesRead, pdMS_TO_TICKS(100)) == ESP_OK) {
      size_t got = bytesRead / 4;
      for (size_t i = 0; i < got && captured < REC_SAMPLES; i++) {
        recBuf[captured++] = rxChunk[i * 2]; // canale sinistro mono
      }
      int progW = (int)((uint64_t)captured * 442 / REC_SAMPLES);
      lcd.fillRect(19, 82, progW, 26, TFT_RED);
    }
  }

  // Normalizzazione leggera del volume registrato per un ascolto chiaro
  int32_t maxAmp = 1;
  for (size_t i = 0; i < REC_SAMPLES; i++) {
    int32_t a = abs((int32_t)recBuf[i]);
    if (a > maxAmp) maxAmp = a;
  }
  float gain = min(6.0f, 22000.0f / (float)maxAmp);
  Serial.printf("[REC] Registrati %u campioni, picco=%ld, gain=%.2fx\n",
                (unsigned)REC_SAMPLES, (long)maxAmp, gain);

  // 2. RIPRODUZIONE SULLO SPEAKER
  setStatus("RIPRODUZIONE SULLO SPEAKER...", TFT_GREEN);
  drawBtn(BTN_REC, "PLAY...", 0x04E0);
  speakerEnable(true);
  delay(25);

  static int16_t txChunk[256 * 2];
  size_t played = 0;
  while (played < REC_SAMPLES) {
    size_t n = min((size_t)256, REC_SAMPLES - played);
    for (size_t i = 0; i < n; i++) {
      int32_t v = (int32_t)(recBuf[played + i] * gain);
      int16_t s = (int16_t)constrain(v, -32767, 32767);
      txChunk[i * 2]     = s;
      txChunk[i * 2 + 1] = s;
    }
    size_t written = 0;
    i2s_channel_write(i2s_tx, txChunk, n * 4, &written, pdMS_TO_TICKS(100));
    played += n;
    int progW = (int)((uint64_t)played * 442 / REC_SAMPLES);
    lcd.fillRect(19, 82, progW, 26, TFT_GREEN);
  }
  playSilence(40);
  speakerEnable(false);

  drawBtn(BTN_REC);
  setStatus("Fatto! Premi di nuovo per riprovare.", TFT_CYAN);
}

// ============================================================================
// SETUP & LOOP
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ChessBot ES3C40P Test Microfono & Speaker ===");

  pinMode(PIN_PA_EN, OUTPUT);
  speakerEnable(false);

  // Inizializza display + touch (inizializza anche I2C porta 0 su SDA=16, SCL=15)
  lcd.init();
  lcd.setRotation(1);
  lcd.setBrightness(210);

  // Avvia I2S (genera MCLK 4.096 MHz necessario a ES8311) e configura ES8311
  initI2S();
  delay(30);
  codecFound = initES8311();

  // Alloca buffer registrazione (96 KB, in PSRAM se disponibile)
  if (psramFound()) {
    recBuf = (int16_t*)ps_malloc(REC_SAMPLES * sizeof(int16_t));
  }
  if (!recBuf) {
    recBuf = (int16_t*)malloc(REC_SAMPLES * sizeof(int16_t));
  }
  Serial.printf("Buffer REC (%u bytes): %s\n", (unsigned)(REC_SAMPLES * 2), recBuf ? "OK" : "FAIL");

  drawUI();

  // Suono breve di benvenuto all'avvio se codec trovato
  if (codecFound) {
    playChessChime();
  }
}

void loop() {
  if (codecFound) {
    updateMicVisualizer();
  }

  uint16_t tx = 0, ty = 0;
  if (lcd.getTouch(&tx, &ty)) {
    uint32_t now = millis();
    if (now - lastBtnMs > 350) {
      if (hitBtn(BTN_BEEP, tx, ty)) {
        lastBtnMs = now;
        setStatus("Riproduzione jingle di test...", TFT_YELLOW);
        playChessChime();
        setStatus("Beep completato!", TFT_CYAN);
      } else if (hitBtn(BTN_REC, tx, ty)) {
        lastBtnMs = now;
        recordAndPlayback();
      } else if (hitBtn(BTN_VOL, tx, ty)) {
        lastBtnMs = now;
        volIdx = (volIdx + 1) % 3;
        es8311_write(0x32, VOL_REGS[volIdx]);
        drawBtn(BTN_VOL, VOL_LABELS[volIdx]);
        setStatus(VOL_LABELS[volIdx], TFT_YELLOW);
        playChessChime();
      }
    }
  }
}

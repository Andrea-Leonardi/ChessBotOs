/*
 * ChessBot — Test Display & Touch Capacitivo (SKU: ES3C40P)
 * Hardware: ESP32-S3 + 4.0" IPS 320x480 (ST7796S SPI) + Touch FT6336U (I2C)
 *
 * Libreria richiesta (Gestore Librerie Arduino IDE):
 *   - LovyanGFX (by lovyan03)
 *
 * Impostazioni Arduino IDE -> Strumenti:
 *   - Scheda:            ESP32S3 Dev Module
 *   - USB CDC On Boot:   Enabled
 *   - Flash Size:        16MB (128Mb)
 *   - PSRAM:             OPI PSRAM
 *   - Partition Scheme:  16M Flash (3MB APP/9.9MB FATFS)
 */

#include <LovyanGFX.hpp>

class LGFX_ES3C40P : public lgfx::LGFX_Device {
  lgfx::Panel_ST7796 _panel_instance;
  lgfx::Bus_SPI      _bus_instance;
  lgfx::Light_PWM    _light_instance;
  lgfx::Touch_FT5x06 _touch_instance; // FT6336U compatibile FT5x06 (I2C 0x38)

public:
  LGFX_ES3C40P(void) {
    // 1. Bus SPI Display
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

    // 2. Pannello ST7796S (320x480 IPS)
    {
      auto cfg = _panel_instance.config();
      cfg.pin_cs       = 10;
      cfg.pin_rst      = -1;   // collegato al reset della scheda
      cfg.pin_busy     = -1;
      cfg.panel_width  = 320;
      cfg.panel_height = 480;
      cfg.offset_x     = 0;
      cfg.offset_y     = 0;
      cfg.invert       = true; // cambiare in false se i colori risultano invertiti
      cfg.rgb_order    = false;
      cfg.dlen_16bit   = false;
      cfg.bus_shared   = false;
      _panel_instance.config(cfg);
    }

    // 3. Retroilluminazione PWM (GPIO 45)
    {
      auto cfg = _light_instance.config();
      cfg.pin_bl      = 45;
      cfg.invert      = false;
      cfg.freq        = 44100;
      cfg.pwm_channel = 7;
      _light_instance.config(cfg);
      _panel_instance.setLight(&_light_instance);
    }

    // 4. Touch Capacitivo FT6336U (I2C 0x38)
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
      cfg.i2c_port        = 0;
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

// Stato UI di test
static uint8_t  currentRot        = 1;   // 1 o 3 per orizzontale 480x320
static uint8_t  brightnessIdx     = 2;
static const uint8_t BRIGHT_VALS[3] = {70, 160, 255};
static uint32_t lastBtnMs         = 0;

struct Btn {
  int x, y, w, h;
  const char* label;
  uint16_t color;
};

static const Btn BTN_CLEAR  = { 15, 268, 120, 40, "PULISCI", 0x2965 };
static const Btn BTN_BRIGHT = {150, 268, 145, 40, "LUCE 100%", 0x1B50 };
static const Btn BTN_ROT    = {310, 268, 155, 40, "RUOTA 180", 0x4208 };

bool hitBtn(const Btn& b, int x, int y) {
  return (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
}

void drawBtn(const Btn& b, const char* overrideLabel = nullptr) {
  lcd.fillRoundRect(b.x, b.y, b.w, b.h, 8, b.color);
  lcd.drawRoundRect(b.x, b.y, b.w, b.h, 8, TFT_WHITE);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(TFT_WHITE);
  lcd.setTextSize(2);
  lcd.drawString(overrideLabel ? overrideLabel : b.label, b.x + b.w / 2, b.y + b.h / 2);
}

void drawTestUI() {
  lcd.fillScreen(0x10A2); // grigio antracite scuro

  // Barra titolo + controllo colori R / G / B
  lcd.fillRect(0, 0, 480, 44, 0x18E3);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(TFT_WHITE);
  lcd.setTextSize(2);
  lcd.drawString("ChessBot ES3C40P - Test", 14, 22);

  // Quadretti RGB per verificare che i colori non siano invertiti
  lcd.fillRoundRect(355, 10, 32, 24, 4, TFT_RED);
  lcd.fillRoundRect(395, 10, 32, 24, 4, TFT_GREEN);
  lcd.fillRoundRect(435, 10, 32, 24, 4, TFT_BLUE);

  // Area disegno / test touch
  lcd.fillRoundRect(15, 56, 450, 175, 10, TFT_BLACK);
  lcd.drawRoundRect(15, 56, 450, 175, 10, 0x4A69);
  lcd.setTextDatum(MC_DATUM);
  lcd.setTextColor(0x7BEF);
  lcd.setTextSize(2);
  lcd.drawString("Disegna qui per testare il Touch", 240, 143);

  // Barra stato coordinate
  lcd.fillRect(15, 238, 450, 22, 0x10A2);
  lcd.setTextDatum(ML_DATUM);
  lcd.setTextColor(TFT_CYAN);
  lcd.setTextSize(2);
  lcd.drawString("Touch: in attesa...", 18, 249);

  // Pulsanti
  drawBtn(BTN_CLEAR);
  char bLbl[16];
  snprintf(bLbl, sizeof(bLbl), "LUCE %d%%", (BRIGHT_VALS[brightnessIdx] * 100) / 255);
  drawBtn(BTN_BRIGHT, bLbl);
  drawBtn(BTN_ROT);
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== ChessBot ES3C40P Display & Touch Test ===");

  lcd.init();
  lcd.setRotation(currentRot);
  lcd.setBrightness(BRIGHT_VALS[brightnessIdx]);

  drawTestUI();
  Serial.printf("Display OK (%dx%d), PSRAM: %u bytes\n",
                lcd.width(), lcd.height(), (unsigned)ESP.getPsramSize());
}

void loop() {
  uint16_t tx = 0, ty = 0;
  if (lcd.getTouch(&tx, &ty)) {
    // Aggiorna coordinate
    lcd.fillRect(15, 238, 450, 22, 0x10A2);
    lcd.setTextDatum(ML_DATUM);
    lcd.setTextColor(TFT_YELLOW);
    lcd.setTextSize(2);
    char buf[48];
    snprintf(buf, sizeof(buf), "Touch: X=%3u  Y=%3u  (rot=%u)", tx, ty, currentRot);
    lcd.drawString(buf, 18, 249);
    Serial.println(buf);

    // Disegno nell'area canvas
    if (tx > 21 && tx < 459 && ty > 62 && ty < 225) {
      lcd.fillCircle(tx, ty, 5, TFT_CYAN);
    }

    // Pulsanti inferiori (con debounce)
    uint32_t now = millis();
    if (now - lastBtnMs > 300) {
      if (hitBtn(BTN_CLEAR, tx, ty)) {
        lastBtnMs = now;
        drawTestUI();
      } else if (hitBtn(BTN_BRIGHT, tx, ty)) {
        lastBtnMs = now;
        brightnessIdx = (brightnessIdx + 1) % 3;
        lcd.setBrightness(BRIGHT_VALS[brightnessIdx]);
        char bLbl[16];
        snprintf(bLbl, sizeof(bLbl), "LUCE %d%%", (BRIGHT_VALS[brightnessIdx] * 100) / 255);
        drawBtn(BTN_BRIGHT, bLbl);
      } else if (hitBtn(BTN_ROT, tx, ty)) {
        lastBtnMs = now;
        currentRot = (currentRot == 1) ? 3 : 1;
        lcd.setRotation(currentRot);
        drawTestUI();
      }
    }
    delay(12);
  }
}

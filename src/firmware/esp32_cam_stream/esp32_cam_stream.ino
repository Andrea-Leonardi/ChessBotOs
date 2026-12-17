#include "esp_camera.h"
#include "ESP32_OV5640_AF.h"
#include <WiFi.h>

// ===========================
// Select camera model in board_config.h
// ===========================
#include "board_config.h"

// ===========================
// Wi-Fi credentials
// Include credentials.h if present (ignored by git for security)
// ===========================
#if __has_include("credentials.h")
#include "credentials.h"
#else
// If credentials.h does not exist, enter credentials here or leave empty
// to automatically start the "ESP32S3-CAM" Hotspot (pass: 12345678)
const char *ssid      = "";
const char *password  = "";
const char *ssid2     = "";
const char *password2 = "";
#endif

OV5640 ov5640;
bool usingStaMode = false;

void startCameraServer();
void setupLedFlash();

bool isValidSsid(const char *s) {
  return (s != NULL && strlen(s) > 0 && strcmp(s, "**********") != 0);
}

bool tryConnectNetwork(const char *netSsid, const char *netPass, int maxChecks) {
  if (!isValidSsid(netSsid)) {
    return false;
  }
  WiFi.disconnect(false);
  delay(100);
  WiFi.begin(netSsid, netPass);
  WiFi.setSleep(false);
  Serial.printf("Connecting to '%s'...", netSsid);
  for (int i = 0; i < maxChecks && WiFi.status() != WL_CONNECTED; ++i) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi connected successfully!");
    Serial.printf("Open in browser: http://%s\n", WiFi.localIP().toString().c_str());
    return true;
  }
  Serial.println(" failed.");
  return false;
}

bool connectCyclingKnownNetworks(int rounds) {
  const char *ssids[2] = {ssid, ssid2};
  const char *passes[2] = {password, password2};

  WiFi.mode(WIFI_STA);

  // Quick scan first so if one of the two networks is already visible we connect immediately
  int n = WiFi.scanNetworks(false, false);
  for (int idx = 0; idx < 2; ++idx) {
    if (!isValidSsid(ssids[idx])) continue;
    for (int i = 0; i < n; ++i) {
      if (WiFi.SSID(i) == ssids[idx]) {
        Serial.printf("Found '%s' in Wi-Fi scan.\n", ssids[idx]);
        if (tryConnectNetwork(ssids[idx], passes[idx], 20)) {
          WiFi.scanDelete();
          return true;
        }
      }
    }
  }
  WiFi.scanDelete();

  // Cycle between Wi-Fi 1 and Wi-Fi 2
  for (int r = 0; r < rounds; ++r) {
    for (int idx = 0; idx < 2; ++idx) {
      if (tryConnectNetwork(ssids[idx], passes[idx], 16)) {
        return true;
      }
    }
  }
  return false;
}

void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  Serial.println();

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size = FRAMESIZE_QXGA;
  config.pixel_format = PIXFORMAT_JPEG;  // for streaming
  //config.pixel_format = PIXFORMAT_RGB565; // for face detection/recognition
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.jpeg_quality = 12;
  config.fb_count = 1;

  // if PSRAM IC present, init with UXGA resolution and higher JPEG quality
  //                      for larger pre-allocated frame buffer.
  if (config.pixel_format == PIXFORMAT_JPEG) {
    if (psramFound()) {
      config.jpeg_quality = 10;
      config.fb_count = 2;
      config.grab_mode = CAMERA_GRAB_LATEST;
    } else {
      // Limit the frame size when PSRAM is not available
      config.frame_size = FRAMESIZE_SVGA;
      config.fb_location = CAMERA_FB_IN_DRAM;
    }
  } else {
    // Best option for face detection/recognition
    config.frame_size = FRAMESIZE_240X240;
#if CONFIG_IDF_TARGET_ESP32S3
    config.fb_count = 2;
#endif
  }

#if defined(CAMERA_MODEL_ESP_EYE)
  pinMode(13, INPUT_PULLUP);
  pinMode(14, INPUT_PULLUP);
#endif

  // camera init
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x", err);
    return;
  }

  sensor_t *s = esp_camera_sensor_get();
  // initial sensors are flipped vertically and colors are a bit saturated
  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 1);        // flip it back
    s->set_brightness(s, 1);   // up the brightness just a bit
    s->set_saturation(s, -2);  // lower the saturation
  }
  // drop down frame size for higher initial frame rate
  if (config.pixel_format == PIXFORMAT_JPEG) {
    s->set_framesize(s, FRAMESIZE_QVGA);
  }

#if defined(CAMERA_MODEL_M5STACK_WIDE) || defined(CAMERA_MODEL_M5STACK_ESP32CAM)
  s->set_vflip(s, 1);
  s->set_hmirror(s, 1);
#endif

#if defined(CAMERA_MODEL_ESP32S3_EYE)
  s->set_vflip(s, 1);
#endif

  if (s->id.PID == OV5640_PID) {
    ov5640.start(s);
    if (ov5640.focusInit() == 0) {
      Serial.println("OV5640_Focus_Init Successful!");
      if (ov5640.autoFocusMode() == 0) {
        Serial.println("OV5640_Auto_Focus Successful!");
      } else {
        Serial.println("OV5640_Auto_Focus Failed!");
      }
    } else {
      Serial.println("OV5640_Focus_Init Failed!");
    }
  }

// Setup LED FLash if LED pin is defined in camera_pins.h
#if defined(LED_GPIO_NUM)
  setupLedFlash();
#endif

  bool connected = connectCyclingKnownNetworks(2);
  usingStaMode = connected;

  if (!connected) {
    Serial.println("No known Wi-Fi connected. Starting Wi-Fi Hotspot...");
    WiFi.mode(WIFI_AP);
    WiFi.softAP("ESP32S3-CAM", "12345678");
    Serial.println("\n========================================");
    Serial.println("Wi-Fi Hotspot started!");
    Serial.println("1. Connect from PC or smartphone to network:");
    Serial.println("   SSID:     ESP32S3-CAM");
    Serial.println("   Password: 12345678");
    Serial.printf ("2. Open browser at: http://%s\n", WiFi.softAPIP().toString().c_str());
    Serial.println("========================================\n");
  }

  startCameraServer();

  if (connected) {
    Serial.print("Camera Ready! Use 'http://");
    Serial.print(WiFi.localIP());
    Serial.println("' to connect");
  } else {
    Serial.print("Camera Ready! Use 'http://");
    Serial.print(WiFi.softAPIP());
    Serial.println("' to connect");
  }
}

void loop() {
  // Se la connessione Wi-Fi cade, ricicla automaticamente tra le due reti salvate
  if (usingStaMode && WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost! Cycling between known networks...");
    connectCyclingKnownNetworks(1);
  }
  delay(5000);
}

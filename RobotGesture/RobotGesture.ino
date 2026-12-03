//**************************************************************
// ROBOT BELA NEGARA BNU GEN 2 - firmware GestureDrive
//**************************************************************
// Pengembangan dari Robot.ino:
//  1. PWM roda KIRI dan KANAN memakai channel TERPISAH
//     (di Robot.ino lama keduanya channel 0, jadi kecepatannya selalu sama)
//  2. Perintah baru dari 3_kendali_robot.py:
//        "M,<kiri>,<kanan>\n"   nilai -255..255 (negatif = mundur)
//     -> robot bisa belok melengkung dan atur kecepatan
//  3. Watchdog: 500 ms tanpa paket M -> robot berhenti sendiri
//  4. Ramp: perubahan kecepatan bertahap (halus, arus lonjakan kecil)
//  5. TETAP menerima perintah lama 1 karakter, jadi robot.py dan
//     robotyolo.py masih bisa dipakai:
//        '1' maju  '2' kiri  '3' kanan  '4' mundur  '5' stop+kiri  '0' stop
//
// Pin & wiring SAMA dengan Robot.ino, tidak perlu ubah rangkaian.
// Bisa dikompilasi di ESP32 Arduino core 2.x maupun 3.x.
//**************************************************************

// Motor Kiri
const int motor1Pin1 = 22;
const int motor1Pin2 = 23;
const int enable1Pin = 21;

// Motor Kanan
const int motor2Pin1 = 17;
const int motor2Pin2 = 18;
const int enable2Pin = 16;

// PWM
const int PWM_FREQ     = 30000;
const int PWM_RES      = 8;
const int PWM_CH_KIRI  = 0;
const int PWM_CH_KANAN = 1;     // <-- channel berbeda
const int DUTY_LAMA    = 215;   // kecepatan perintah lama (sama seperti Robot.ino)
const int PWM_MIN      = 110;   // duty minimum agar motor mulai berputar (atur sesuai motor)

const unsigned long WATCHDOG_MS = 500;
const unsigned long RAMP_MS     = 10;
const int RAMP_STEP             = 20;   // perubahan duty maks tiap RAMP_MS

// Kompatibel dengan ESP32 core 2.x (ledcSetup/ledcAttachPin) dan 3.x (ledcAttach)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  #define PWM_PASANG(pin, ch)       ledcAttach((pin), PWM_FREQ, PWM_RES)
  #define PWM_TULIS(pin, ch, duty)  ledcWrite((pin), (duty))
#else
  #define PWM_PASANG(pin, ch)       do { ledcSetup((ch), PWM_FREQ, PWM_RES); ledcAttachPin((pin), (ch)); } while (0)
  #define PWM_TULIS(pin, ch, duty)  ledcWrite((ch), (duty))
#endif

// Status
bool modeGesture = false;
bool watchdogAktif = false;
int targetKiri = 0, targetKanan = 0;   // sudah dikompensasi PWM_MIN, -255..255
int aktualKiri = 0, aktualKanan = 0;
unsigned long tPaketTerakhir = 0, tRamp = 0, tLapor = 0;

char buf[24];
uint8_t idx = 0;
bool dalamPaket = false;
bool buangSampaiNewline = false;   // dipakai bila paket terlalu panjang

// ------------------------------------------------------------
void setMotor(int pinA, int pinB, int pinEn, int ch, int nilai) {
  if (nilai > 0)      { digitalWrite(pinA, HIGH); digitalWrite(pinB, LOW);  }
  else if (nilai < 0) { digitalWrite(pinA, LOW);  digitalWrite(pinB, HIGH); }
  else                { digitalWrite(pinA, LOW);  digitalWrite(pinB, LOW);  }
  PWM_TULIS(pinEn, ch, abs(nilai));
}

void setKiri(int v)  { setMotor(motor1Pin1, motor1Pin2, enable1Pin, PWM_CH_KIRI,  v); }
void setKanan(int v) { setMotor(motor2Pin1, motor2Pin2, enable2Pin, PWM_CH_KANAN, v); }

// 1..255 dipetakan ke PWM_MIN..255 agar perintah kecil tetap menggerakkan motor
int kompensasi(int v) {
  if (v == 0) return 0;
  int m = constrain(abs(v), 1, 255);
  int d = PWM_MIN + (long)(m - 1) * (255 - PWM_MIN) / 254;
  return v > 0 ? d : -d;
}

int dekati(int sekarang, int target, int langkah) {
  if (sekarang < target) return min(sekarang + langkah, target);
  if (sekarang > target) return max(sekarang - langkah, target);
  return sekarang;
}

// ------------------------------------------------------------
// Perintah lama (perilaku sama persis dengan Robot.ino)
void perintahLama(char c) {
  modeGesture = false;
  targetKiri = targetKanan = aktualKiri = aktualKanan = 0;

  if (c == '1') {
    Serial.println("Robot Maju !!!");
    setKiri(DUTY_LAMA);  setKanan(DUTY_LAMA);
  } else if (c == '2') {
    Serial.println("Robot belok Kiri !!!");
    setKiri(-DUTY_LAMA); setKanan(DUTY_LAMA);
    delay(200);
  } else if (c == '3') {
    Serial.println("Robot Belok Kanan !!!");
    setKiri(DUTY_LAMA);  setKanan(-DUTY_LAMA);
    delay(200);
  } else if (c == '4') {
    Serial.println("Robot Mundur !!!");
    setKiri(-DUTY_LAMA); setKanan(-DUTY_LAMA);
  } else if (c == '5') {
    Serial.println("Robot Berhenti lalu belok kiri !!!");
    setKiri(0); setKanan(0);
    delay(200);
    setKiri(-DUTY_LAMA); setKanan(DUTY_LAMA);
    delay(200);
  } else if (c == '0') {
    Serial.println("Robot Berhenti !!!");
    setKiri(0); setKanan(0);
  }
}

// Paket baru: isi buf = ",<kiri>,<kanan>"
void prosesPaket(const char *s) {
  int l, r;
  if (sscanf(s, ",%d,%d", &l, &r) != 2) return;
  l = constrain(l, -255, 255);
  r = constrain(r, -255, 255);
  if (!modeGesture) Serial.println("MODE GESTURE aktif");
  modeGesture = true;
  watchdogAktif = false;
  targetKiri = kompensasi(l);
  targetKanan = kompensasi(r);
  tPaketTerakhir = millis();
}

void bacaSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (buangSampaiNewline) {          // sisa paket rusak jangan dibaca sebagai perintah lama
      if (c == '\n' || c == '\r') buangSampaiNewline = false;
      continue;
    }
    if (dalamPaket) {
      if (c == '\n' || c == '\r') {
        buf[idx] = '\0';
        prosesPaket(buf);
        dalamPaket = false;
        idx = 0;
      } else if (idx < sizeof(buf) - 1) {
        buf[idx++] = c;
      } else {               // paket terlalu panjang -> buang sampai newline
        dalamPaket = false;
        idx = 0;
        buangSampaiNewline = true;
      }
    } else if (c == 'M') {
      dalamPaket = true;
      idx = 0;
    } else if (c >= '0' && c <= '5') {
      perintahLama(c);
    }
    // karakter lain (spasi, newline) diabaikan
  }
}

// ------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  pinMode(motor1Pin1, OUTPUT);
  pinMode(motor1Pin2, OUTPUT);
  pinMode(enable1Pin, OUTPUT);
  pinMode(motor2Pin1, OUTPUT);
  pinMode(motor2Pin2, OUTPUT);
  pinMode(enable2Pin, OUTPUT);

  PWM_PASANG(enable1Pin, PWM_CH_KIRI);
  PWM_PASANG(enable2Pin, PWM_CH_KANAN);
  setKiri(0);
  setKanan(0);
  Serial.println("GestureDrive siap (perintah lama 0-5 & paket M,kiri,kanan)");
}

void loop() {
  bacaSerial();
  if (!modeGesture) return;

  unsigned long now = millis();
  if (now - tPaketTerakhir > WATCHDOG_MS) {
    targetKiri = targetKanan = 0;
    if (!watchdogAktif) {
      Serial.println("WATCHDOG: tidak ada perintah, robot berhenti");
      watchdogAktif = true;
    }
  }
  if (now - tRamp >= RAMP_MS) {
    tRamp = now;
    aktualKiri  = dekati(aktualKiri,  targetKiri,  RAMP_STEP);
    aktualKanan = dekati(aktualKanan, targetKanan, RAMP_STEP);
    setKiri(aktualKiri);
    setKanan(aktualKanan);
  }
  if (now - tLapor >= 500) {
    tLapor = now;
    Serial.printf("L=%d R=%d\n", aktualKiri, aktualKanan);
  }
}

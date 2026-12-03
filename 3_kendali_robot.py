"""
LANGKAH 3 - GestureDrive: Kemudi & Persneling Virtual untuk Robot Mobil ESP32
==============================================================================
Konsep (seperti menyetir mobil matic, pakai dua tangan di depan webcam):

  TANGAN KIRI  = PERSNELING  -> dikenali model Machine Learning (hasil langkah 2)
        kepal = P (parkir/rem)   telapak = D (maju)   V = R (mundur)   jempol = T (turbo)

  TANGAN KANAN = SETIR + GAS -> geometri landmark (analog / proporsional)
        miringkan telapak kiri/kanan  -> besar belokan
        jarak jempol-telunjuk (titik 4 & 8) -> gas 0-100 %

  Output: kecepatan roda kiri & kanan berbeda (differential drive),
          dikirim ke ESP32 sebagai paket "M,<kiri>,<kanan>\\n" (-255..255).

Keamanan:
  * tangan kanan hilang  -> gas = 0 seketika (dead-man switch)
  * tangan kiri hilang > 1 s -> gigi P
  * ganti arah D<->R hanya saat gas hampir 0
  * SPASI = rem darurat (E-STOP), ESP32 juga berhenti sendiri bila 0.5 s tanpa perintah
  * opsional: kamera kedua + YOLO (pengembangan robotyolo.py) memblokir gerak MAJU
    bila rintangan sudah dekat (kotak objek besar), mundur & putar tetap boleh.

Contoh:
    python 3_kendali_robot.py --port COM11
    python 3_kendali_robot.py --tanpa-robot              (uji tanpa ESP32)
    python 3_kendali_robot.py --port COM11 --mode-lama   (pakai Robot.ino lama, tanpa flash ulang)
    python 3_kendali_robot.py --port COM11 --kamera-rintangan 1
    python 3_kendali_robot.py --tanpa-ml                 (gigi pakai aturan hitung jari, pembanding)

Tombol: Q/ESC keluar | SPASI rem darurat | Z kalibrasi cubit RAPAT | X kalibrasi cubit LEBAR
"""

import argparse
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from common import (ARAH_GIGI, BATAS_GIGI, INDEX_TIP, KELAS, PATH_MODEL_ML, THUMB_TIP, WARNA_KELAS,
                    PelacakTangan, buka_kamera, ekstrak_fitur, gambar_tangan, gesture_aturan,
                    rasio_cubit, sudut_kemiringan, teks)

# ---------------------------------------------------------------------------
# PARAMETER KENDALI (boleh disesuaikan)
# ---------------------------------------------------------------------------
SUDUT_MATI = 10.0      # derajat; kemiringan di bawah ini dianggap lurus
SUDUT_PENUH = 40.0     # derajat; kemiringan ini = belok maksimum
BELOK_MAKS = 0.60      # porsi kecepatan untuk belok (0..1)
CUBIT_RAPAT = 0.25     # rasio cubit saat jempol-telunjuk rapat (gas 0)
CUBIT_LEBAR = 1.10     # rasio cubit saat terbuka lebar (gas 100%)
GAS_MATI = 0.08        # gas di bawah ini dibulatkan ke 0
ALPHA_HALUS = 0.35     # filter EMA (0..1); kecil = lebih halus tapi lebih lambat
JENDELA_VOTING = 8     # jumlah frame terakhir untuk voting gigi
VOTE_GANTI = {"P": 3, "D": 5, "R": 5, "T": 5}  # P (rem) sengaja paling cepat
BATAS_GAS_GANTI_ARAH = 0.15
TIMEOUT_TANGAN_GIGI = 1.0  # detik
INTERVAL_KIRIM = 0.05      # detik (20 Hz) untuk mode baru


# ---------------------------------------------------------------------------
# KONEKSI SERIAL KE ESP32
# ---------------------------------------------------------------------------
def cari_port_otomatis():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    kunci = ("CP210", "CH340", "CH910", "SILICON LABS", "USB-SERIAL", "USB SERIAL", "UART", "WCH")
    for p in ports:
        info = f"{p.description} {p.hwid} {p.manufacturer}".upper()
        if any(k in info for k in kunci):
            return p.device
    if len(ports) == 1:
        return ports[0].device
    print("[INFO] Port tersedia:")
    for p in ports:
        print(f"   {p.device}: {p.description}")
    return None


class Robot:
    """Mengirim perintah ke ESP32. mode_lama=True -> karakter '0'..'4' seperti robot.py."""

    def __init__(self, port, baud=115200, mode_lama=False, simulasi=False):
        self.mode_lama, self.simulasi = mode_lama, simulasi
        self.ser = None
        self.terakhir_kirim = 0.0
        self.char_terakhir = None
        self.paket_terakhir = "-"
        self.balasan = ""
        if simulasi:
            self.port = "SIMULASI"
            return
        import serial
        if port in (None, "", "auto"):
            port = cari_port_otomatis()
            if port is None:
                raise SystemExit("[ERROR] Port ESP32 tidak ditemukan. Pakai --port COMx atau --tanpa-robot")
        self.port = port
        try:
            self.ser = serial.Serial(port, baud, timeout=0)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[ERROR] Gagal membuka {port}: {e}")
        print(f"[INFO] Terhubung ke {port} @ {baud}. Menunggu ESP32 siap ...")
        time.sleep(2.0)  # ESP32 reset otomatis saat port dibuka
        self.ser.reset_input_buffer()

    @staticmethod
    def ke_karakter(kiri, kanan):
        """Konversi kecepatan analog -> perintah lama Robot.ino."""
        if abs(kiri) < 0.15 and abs(kanan) < 0.15:
            return "0"
        if kiri > 0 and kanan > 0 and abs(kiri - kanan) < 0.5:
            return "1"
        if kiri < 0 and kanan < 0 and abs(kiri - kanan) < 0.5:
            return "4"
        return "2" if kiri < kanan else "3"

    def kirim(self, kiri, kanan, paksa=False):
        sekarang = time.monotonic()
        if self.mode_lama:
            c = self.ke_karakter(kiri, kanan)
            if c != self.char_terakhir or paksa:  # kirim hanya saat berubah (firmware lama pakai delay)
                self._tulis(c.encode())
                self.char_terakhir = c
                self.paket_terakhir = f"'{c}'"
            return
        if not paksa and sekarang - self.terakhir_kirim < INTERVAL_KIRIM:
            return
        self.terakhir_kirim = sekarang
        pl, pr = int(round(kiri * 255)), int(round(kanan * 255))
        self.paket_terakhir = f"M,{pl},{pr}"
        self._tulis(f"M,{pl},{pr}\n".encode())

    def _tulis(self, data):
        if self.ser is not None:
            try:
                self.ser.write(data)
            except Exception as e:  # noqa: BLE001
                self.balasan = f"Serial error: {e}"

    def baca(self):
        if self.ser is None:
            return self.balasan
        try:
            n = self.ser.in_waiting
            if n:
                baris = self.ser.read(n).decode(errors="ignore").strip().splitlines()
                if baris:
                    self.balasan = baris[-1][:60]
        except Exception:  # noqa: BLE001
            pass
        return self.balasan

    def stop(self):
        if self.mode_lama:
            self._tulis(b"0")
        else:
            self._tulis(b"M,0,0\n")
        self.char_terakhir = "0"

    def tutup(self):
        self.stop()
        if self.ser is not None:
            time.sleep(0.05)
            self.ser.close()


# ---------------------------------------------------------------------------
# DETEKTOR RINTANGAN (opsional, pengembangan robotyolo.py)
# ---------------------------------------------------------------------------
class DetektorRintangan(threading.Thread):
    """YOLO di kamera kedua (mis. HP via DroidCam / IP Webcam yang ditaruh di robot).

    Berbeda dengan robotyolo.py yang berhenti untuk SEMUA objek ber-confidence > 0.7,
    di sini robot hanya diblokir MAJU bila objek cukup DEKAT (luas kotak >= ambang).
    """

    def __init__(self, sumber, ambang_luas=0.20, conf=0.5, model="yolov8n.pt"):
        super().__init__(daemon=True)
        from ultralytics import YOLO
        self.model = YOLO(model)
        self.cap = buka_kamera(sumber)
        self.ambang, self.conf = ambang_luas, conf
        self.bahaya, self.label, self.luas = False, "", 0.0
        self.t_update = time.monotonic()
        self.frame = None
        self.jalan = True

    def run(self):
        while self.jalan:
            ok, img = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            h, w = img.shape[:2]
            hasil = self.model(img, verbose=False)[0]
            luas_maks, label = 0.0, ""
            for b in hasil.boxes:
                if float(b.conf[0]) < self.conf:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                luas = (x2 - x1) * (y2 - y1) / float(w * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                if luas > luas_maks:
                    luas_maks, label = luas, hasil.names[int(b.cls[0])]
            self.luas, self.label = luas_maks, label
            self.bahaya = luas_maks >= self.ambang
            self.frame = img
            self.t_update = time.monotonic()

    @property
    def blokir_maju(self):
        # fail-safe: bila detektor macet > 1 s, anggap bahaya
        return self.bahaya or (time.monotonic() - self.t_update > 1.0)

    def berhenti(self):
        self.jalan = False
        self.join(timeout=1.0)
        self.cap.release()


# ---------------------------------------------------------------------------
# LOGIKA KENDALI
# ---------------------------------------------------------------------------
class Kendali:
    def __init__(self, paket_model=None, ambang_prob=0.75):
        self.paket = paket_model
        self.ambang = ambang_prob
        self.gigi = "P"
        self.riwayat = deque(maxlen=JENDELA_VOTING)
        self.gas = 0.0
        self.setir = 0.0
        self.cubit_rapat, self.cubit_lebar = CUBIT_RAPAT, CUBIT_LEBAR
        self.t_gigi_terlihat = -1e9
        self.pesan = ""
        self.prob = {}
        self.sudut = 0.0
        self.rasio = 0.0

    # --- tangan kiri: klasifikasi gigi ---
    def klasifikasi(self, lm):
        if self.paket is None:  # mode --tanpa-ml
            g = gesture_aturan(lm)
            self.prob = {k: (1.0 if k == g else 0.0) for k in KELAS}
            return g, 1.0 if g else 0.0
        X = ekstrak_fitur(lm).reshape(1, -1)
        p = self.paket["model"].predict_proba(X)[0]
        self.prob = dict(zip(self.paket["kelas"], p))
        i = int(np.argmax(p))
        return self.paket["kelas"][i], float(p[i])

    def _coba_ganti_gigi(self, baru):
        if baru == self.gigi:
            return
        arah_lama, arah_baru = ARAH_GIGI[self.gigi], ARAH_GIGI[baru]
        if arah_lama and arah_baru and arah_lama != arah_baru and self.gas > BATAS_GAS_GANTI_ARAH:
            self.pesan = "Kurangi gas (rapatkan jari) sebelum ganti arah!"
            return
        self.gigi = baru
        self.pesan = f"Gigi -> {baru}"

    def langkah(self, tangan, lebar_frame, t, blokir_maju=False, estop=False):
        """tangan: list landmark (urut kiri->kanan layar). Return (kiri, kanan, info)."""
        lm_gigi = lm_setir = None
        if len(tangan) >= 2:
            lm_gigi, lm_setir = tangan[0], tangan[-1]
        elif len(tangan) == 1:
            if tangan[0][0, 0] < lebar_frame / 2:
                lm_gigi = tangan[0]
            else:
                lm_setir = tangan[0]

        # ---- persneling ----
        label = None
        if lm_gigi is not None:
            self.t_gigi_terlihat = t
            label, p = self.klasifikasi(lm_gigi)
            self.riwayat.append(label if (label and p >= self.ambang) else None)
            hitung = Counter(x for x in self.riwayat if x)
            if hitung:
                kandidat, n = hitung.most_common(1)[0]
                if n >= VOTE_GANTI.get(kandidat, 5):
                    self._coba_ganti_gigi(kandidat)
        else:
            self.riwayat.append(None)
            self.prob = {}
            if t - self.t_gigi_terlihat > TIMEOUT_TANGAN_GIGI and self.gigi != "P":
                self.gigi = "P"
                self.pesan = "Tangan persneling hilang -> P"

        # ---- setir + gas ----
        if lm_setir is not None:
            self.sudut = sudut_kemiringan(lm_setir)
            self.rasio = rasio_cubit(lm_setir)
            s = (abs(self.sudut) - SUDUT_MATI) / (SUDUT_PENUH - SUDUT_MATI)
            target_setir = float(np.clip(s, 0, 1)) * np.sign(self.sudut)
            g = (self.rasio - self.cubit_rapat) / max(self.cubit_lebar - self.cubit_rapat, 1e-3)
            target_gas = float(np.clip(g, 0, 1))
            if target_gas < GAS_MATI:
                target_gas = 0.0
            self.gas += ALPHA_HALUS * (target_gas - self.gas)
            self.setir += ALPHA_HALUS * (target_setir - self.setir)
        else:
            self.gas = self.setir = 0.0  # dead-man switch

        # ---- mixing differential drive ----
        v = ARAH_GIGI[self.gigi] * self.gas * BATAS_GIGI[self.gigi]
        belok = self.setir * BELOK_MAKS if self.gigi != "P" else 0.0
        if blokir_maju and v > 0:
            v = 0.0
        if estop:
            v = belok = 0.0
        kiri, kanan = v + belok, v - belok
        m = max(1.0, abs(kiri), abs(kanan))
        kiri, kanan = kiri / m, kanan / m

        info = dict(gigi=self.gigi, label=label, prob=self.prob, gas=self.gas, setir=self.setir,
                    sudut=self.sudut, rasio=self.rasio, lm_gigi=lm_gigi, lm_setir=lm_setir,
                    pesan=self.pesan)
        return kiri, kanan, info


# ---------------------------------------------------------------------------
# TAMPILAN (HUD)
# ---------------------------------------------------------------------------
def bar_h(img, x, y, w, h, nilai, warna, tengah=False):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), -1)
    if tengah:  # nilai -1..1, mulai dari tengah
        cx = x + w // 2
        ujung = int(cx + nilai * w / 2)
        cv2.rectangle(img, (min(cx, ujung), y), (max(cx, ujung), y + h), warna, -1)
        cv2.line(img, (cx, y - 2), (cx, y + h + 2), (255, 255, 255), 1)
    else:  # nilai 0..1
        cv2.rectangle(img, (x, y), (x + int(np.clip(nilai, 0, 1) * w), y + h), warna, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (150, 150, 150), 1)


def gambar_hud(frame, kiri, kanan, info, robot, fps, rintangan, estop, mode_gigi):
    h, w = frame.shape[:2]
    lp = 300
    kanvas = np.zeros((max(h, 520), w + lp, 3), dtype=np.uint8)
    kanvas[:h, :w] = frame
    f = kanvas[:h, :w]

    # garis pembagi zona tangan
    cv2.line(f, (w // 2, 0), (w // 2, h), (90, 90, 90), 1)
    teks(f, "PERSNELING (kiri)", (10, 22), 0.55, (255, 255, 0))
    teks(f, "SETIR + GAS (kanan)", (w // 2 + 10, 22), 0.55, (0, 255, 255))

    if info["lm_gigi"] is not None:
        gambar_tangan(f, info["lm_gigi"], WARNA_KELAS.get(info["gigi"], (0, 255, 0)))
        x0, y0 = info["lm_gigi"][0, :2].astype(int)
        lab = info["label"] or "?"
        teks(f, f"{lab} {max(info['prob'].values(), default=0) * 100:.0f}%", (x0 - 30, y0 + 30), 0.7,
             (255, 255, 255), 2)
    if info["lm_setir"] is not None:
        lm = info["lm_setir"]
        gambar_tangan(f, lm, (0, 255, 255))
        a = tuple(lm[THUMB_TIP, :2].astype(int))
        b = tuple(lm[INDEX_TIP, :2].astype(int))
        cv2.line(f, a, b, (255, 0, 255), 3)
        tengah = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        cv2.circle(f, a, 9, (255, 0, 255), -1)
        cv2.circle(f, b, 9, (255, 0, 255), -1)
        cv2.circle(f, tengah, 7, (0, 255, 0) if info["gas"] > 0.05 else (0, 0, 255), -1)
        teks(f, f"{info['sudut']:+.0f} deg", (int(lm[0, 0]) - 30, int(lm[0, 1]) + 30), 0.6, (0, 255, 255), 2)
    if estop:
        cv2.rectangle(f, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        teks(f, "E-STOP (tekan SPASI)", (w // 2 - 150, h // 2), 1.0, (0, 0, 255), 3)
    if rintangan is not None and rintangan.blokir_maju:
        teks(f, f"RINTANGAN DEKAT: {rintangan.label or '?'} - maju diblokir", (10, h - 15), 0.6,
             (0, 0, 255), 2)

    # panel kanan
    x = w + 15
    g = info["gigi"]
    cv2.putText(kanvas, g, (x, 95), cv2.FONT_HERSHEY_SIMPLEX, 3.2, WARNA_KELAS[g], 8, cv2.LINE_AA)
    teks(kanvas, {"P": "PARKIR", "D": "MAJU", "R": "MUNDUR", "T": "TURBO"}[g], (x + 95, 55), 0.8,
         WARNA_KELAS[g], 2)
    teks(kanvas, f"gigi: {mode_gigi}", (x + 95, 85), 0.45, (180, 180, 180))
    y = 120
    for k in KELAS:
        teks(kanvas, k, (x, y + 12), 0.5, WARNA_KELAS[k])
        bar_h(kanvas, x + 20, y, 240, 14, info["prob"].get(k, 0.0), WARNA_KELAS[k])
        y += 22
    y += 12
    teks(kanvas, f"SETIR {info['setir']:+.2f}", (x, y), 0.5)
    bar_h(kanvas, x, y + 6, 260, 14, info["setir"], (0, 255, 255), tengah=True)
    y += 40
    teks(kanvas, f"GAS {info['gas'] * 100:3.0f}%  (cubit {info['rasio']:.2f})", (x, y), 0.5)
    bar_h(kanvas, x, y + 6, 260, 14, info["gas"], (255, 0, 255))
    y += 40
    teks(kanvas, f"RODA KIRI  {int(round(kiri * 255)):+4d}", (x, y), 0.5)
    bar_h(kanvas, x, y + 6, 260, 14, kiri, (80, 200, 80) if kiri >= 0 else (0, 140, 255), tengah=True)
    y += 40
    teks(kanvas, f"RODA KANAN {int(round(kanan * 255)):+4d}", (x, y), 0.5)
    bar_h(kanvas, x, y + 6, 260, 14, kanan, (80, 200, 80) if kanan >= 0 else (0, 140, 255), tengah=True)
    y += 44
    teks(kanvas, f"Port: {robot.port}  {'(mode lama)' if robot.mode_lama else ''}", (x, y), 0.45)
    y += 20
    teks(kanvas, f"Kirim: {robot.paket_terakhir}", (x, y), 0.45)
    y += 20
    teks(kanvas, f"ESP32: {robot.baca()[:30]}", (x, y), 0.45, (180, 255, 180))
    y += 20
    teks(kanvas, f"FPS: {fps:4.1f}", (x, y), 0.45)
    if info["pesan"]:
        y += 22
        teks(kanvas, info["pesan"][:38], (x, y), 0.42, (0, 255, 255))
    teks(kanvas, "Q keluar | SPASI rem darurat", (x, kanvas.shape[0] - 30), 0.42, (170, 170, 170))
    teks(kanvas, "Z cubit rapat | X cubit lebar", (x, kanvas.shape[0] - 10), 0.42, (170, 170, 170))
    return kanvas


# ---------------------------------------------------------------------------
# PROGRAM UTAMA
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="GestureDrive - kendali robot mobil dengan gesture + ML")
    ap.add_argument("--port", default="auto", help="port ESP32, mis. COM11 (default: auto)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--kamera", default="0", help="webcam untuk tangan (default 0)")
    ap.add_argument("--tanpa-robot", action="store_true", help="simulasi tanpa ESP32")
    ap.add_argument("--mode-lama", action="store_true", help="kirim '0'-'4' untuk Robot.ino lama")
    ap.add_argument("--tanpa-ml", action="store_true", help="gigi pakai aturan hitung jari (baseline)")
    ap.add_argument("--ambang", type=float, default=0.75, help="confidence minimum ML (default 0.75)")
    ap.add_argument("--kamera-rintangan", default=None, help="kamera ke-2 untuk YOLO (indeks/URL)")
    ap.add_argument("--ambang-rintangan", type=float, default=0.20, help="luas kotak objek (0-1)")
    ap.add_argument("--model-yolo", default="yolov8n.pt")
    args = ap.parse_args()

    paket = None
    if not args.tanpa_ml:
        if not os.path.exists(PATH_MODEL_ML):
            raise SystemExit("[ERROR] Model ML belum ada. Jalankan 1_kumpul_data.py lalu 2_latih_model.py\n"
                             "        (atau coba dulu dengan --tanpa-ml)")
        import joblib
        paket = joblib.load(PATH_MODEL_ML)
        print(f"[INFO] Model {paket['nama_model'].upper()} | kelas {paket['kelas']} | "
              f"akurasi uji {paket['akurasi_uji'] * 100:.1f}%")

    robot = Robot(args.port, args.baud, args.mode_lama, args.tanpa_robot)
    rintangan = None
    if args.kamera_rintangan is not None:
        rintangan = DetektorRintangan(args.kamera_rintangan, args.ambang_rintangan, model=args.model_yolo)
        rintangan.start()

    cap = buka_kamera(args.kamera)
    pelacak = PelacakTangan(maks_tangan=2)
    kendali = Kendali(paket, args.ambang)
    estop = False
    fps, t_lalu = 0.0, time.monotonic()
    mode_gigi = "aturan" if paket is None else f"ML-{paket['nama_model'].upper()}"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Frame kamera tidak terbaca.")
                break
            frame = cv2.flip(frame, 1)  # efek cermin agar gerakan intuitif
            t = time.monotonic()
            tangan = pelacak.proses(frame)
            blokir = rintangan.blokir_maju if rintangan else False
            kiri, kanan, info = kendali.langkah(tangan, frame.shape[1], t, blokir, estop)
            robot.kirim(kiri, kanan)

            dt = t - t_lalu
            t_lalu = t
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            cv2.imshow("GestureDrive - Kemudi & Persneling Virtual",
                       gambar_hud(frame, kiri, kanan, info, robot, fps, rintangan, estop, mode_gigi))
            if rintangan is not None and rintangan.frame is not None:
                cv2.imshow("Kamera Rintangan (YOLO)", rintangan.frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                estop = not estop
                robot.kirim(0, 0, paksa=True)
            elif key == ord("z") and info["lm_setir"] is not None:
                kendali.cubit_rapat = info["rasio"]
                kendali.pesan = f"Cubit rapat = {info['rasio']:.2f}"
            elif key == ord("x") and info["lm_setir"] is not None:
                kendali.cubit_lebar = info["rasio"]
                kendali.pesan = f"Cubit lebar = {info['rasio']:.2f}"
    finally:
        robot.tutup()
        cap.release()
        pelacak.tutup()
        if rintangan is not None:
            rintangan.berhenti()
        cv2.destroyAllWindows()
        print("[INFO] Robot dihentikan. Selesai.")


if __name__ == "__main__":
    main()

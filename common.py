"""
common.py - Modul bersama GestureDrive (Kemudi & Persneling Virtual)
=====================================================================
Dipakai oleh:
  1_kumpul_data.py   -> merekam dataset gesture persneling
  2_latih_model.py   -> melatih & mengevaluasi model machine learning
  3_kendali_robot.py -> mengendalikan robot mobil secara real-time

Isi modul:
  - Konfigurasi (kelas gesture, path file, batas kecepatan)
  - PelacakTangan : pembungkus MediaPipe Hand Landmarker (21 titik tangan)
  - ekstrak_fitur : mengubah 21 titik tangan menjadi vektor fitur untuk ML
  - fungsi geometri untuk tangan setir (sudut kemiringan & jarak cubit)
  - gesture_aturan: klasifikasi berbasis aturan (baseline pembanding ML)
"""

import os
import sys
import time
import urllib.request

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))

PATH_MODEL_TANGAN = os.path.join(FOLDER, "hand_landmarker.task")
URL_MODEL_TANGAN = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                    "hand_landmarker/float16/latest/hand_landmarker.task")

PATH_DATASET = os.path.join(FOLDER, "data", "dataset_persneling.csv")       # data latih
PATH_DATASET_UJI = os.path.join(FOLDER, "data", "dataset_uji.csv")          # data uji terpisah
PATH_MODEL_ML = os.path.join(FOLDER, "model", "model_persneling.joblib")

# Kelas gesture tangan PERSNELING (tangan kiri).
# Huruf = tombol keyboard saat merekam data di 1_kumpul_data.py
KELAS = ["P", "D", "R", "T"]
NAMA_KELAS = {
    "P": "Parkir/Rem - kepalkan tangan",
    "D": "Drive/Maju - telapak terbuka (5 jari)",
    "R": "Mundur - dua jari (tanda V)",
    "T": "Turbo - jempol ke atas",
}
WARNA_KELAS = {  # BGR
    "P": (60, 60, 230),
    "D": (80, 200, 80),
    "R": (0, 165, 255),
    "T": (230, 200, 40),
}
# Batas kecepatan maksimum tiap gigi (0..1 dari PWM 255)
BATAS_GIGI = {"P": 0.0, "D": 0.70, "R": 0.60, "T": 1.00}
ARAH_GIGI = {"P": 0, "D": 1, "R": -1, "T": 1}

# Nomor titik landmark MediaPipe (lihat gambar 21 titik tangan)
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
UJUNG_JARI = [4, 8, 12, 16, 20]
RANTAI_JARI = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
KONEKSI_TANGAN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                  (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                  (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

JUMLAH_LANDMARK = 21


# ---------------------------------------------------------------------------
# MODEL MEDIAPIPE
# ---------------------------------------------------------------------------
def pastikan_model_tangan():
    """Unduh hand_landmarker.task (sekali saja) jika belum ada."""
    if os.path.exists(PATH_MODEL_TANGAN) and os.path.getsize(PATH_MODEL_TANGAN) > 1_000_000:
        return PATH_MODEL_TANGAN
    print("[INFO] Mengunduh model MediaPipe hand_landmarker.task (~7.8 MB) ...")
    try:
        urllib.request.urlretrieve(URL_MODEL_TANGAN, PATH_MODEL_TANGAN)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] Gagal mengunduh model: {e}")
        print("        Unduh manual dari:\n        " + URL_MODEL_TANGAN)
        print(f"        lalu simpan sebagai: {PATH_MODEL_TANGAN}")
        sys.exit(1)
    print("[INFO] Model tersimpan:", PATH_MODEL_TANGAN)
    return PATH_MODEL_TANGAN


class PelacakTangan:
    """Deteksi hingga 2 tangan dan kembalikan 21 titik (x, y, z) dalam satuan piksel.

    Hasil diurutkan dari tangan paling KIRI di layar ke paling KANAN, sehingga
    pembagian peran tangan tidak bergantung pada label Left/Right MediaPipe
    (yang sering tertukar pada gambar mirror).
    """

    def __init__(self, maks_tangan=2, conf_deteksi=0.6, conf_lacak=0.5):
        import mediapipe as mp  # diimpor di sini agar modul lain tetap ringan

        self._mp = mp
        pastikan_model_tangan()
        vision = mp.tasks.vision
        opsi = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=PATH_MODEL_TANGAN),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=maks_tangan,
            min_hand_detection_confidence=conf_deteksi,
            min_hand_presence_confidence=conf_deteksi,
            min_tracking_confidence=conf_lacak,
        )
        self.detektor = vision.HandLandmarker.create_from_options(opsi)
        self._t0 = time.monotonic()
        self._ts_terakhir = -1

    def proses(self, frame_bgr):
        """frame_bgr: gambar OpenCV (sudah di-mirror). Return: list array (21,3)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._ts_terakhir:  # timestamp mode VIDEO wajib naik terus
            ts = self._ts_terakhir + 1
        self._ts_terakhir = ts
        gambar = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        hasil = self.detektor.detect_for_video(gambar, ts)
        daftar = []
        for titik in hasil.hand_landmarks:
            daftar.append(np.array([[p.x * w, p.y * h, p.z * w] for p in titik], dtype=np.float32))
        daftar.sort(key=lambda lm: lm[WRIST, 0])
        return daftar

    def tutup(self):
        self.detektor.close()


# ---------------------------------------------------------------------------
# FITUR UNTUK MACHINE LEARNING
# ---------------------------------------------------------------------------
def _normalisasi(lm):
    """Geser ke pergelangan, putar agar telapak tegak, skala dengan panjang telapak.

    Hasilnya tidak bergantung pada posisi tangan di layar, jarak ke kamera,
    maupun kemiringan tangan -> model cukup belajar BENTUK tangan.
    """
    p = lm.astype(np.float64) - lm[WRIST]
    v = p[MIDDLE_MCP, :2]
    skala = np.linalg.norm(v) + 1e-6
    theta = np.arctan2(v[0], -v[1])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, s], [-s, c]])
    p[:, :2] = p[:, :2] @ rot.T
    return p / skala


def _sudut(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def ekstrak_fitur(lm):
    """21 titik (21,3) -> vektor fitur 73 dimensi.

    63 : koordinat x,y,z ternormalisasi
     5 : jarak ujung jari ke pergelangan
     5 : total sudut tekuk tiap jari (radian; 0 = lurus)
    """
    p = _normalisasi(lm)
    jarak = [np.linalg.norm(p[i]) for i in UJUNG_JARI]
    tekuk = []
    for r in RANTAI_JARI:
        v1, v2, v3 = p[r[1]] - p[r[0]], p[r[2]] - p[r[1]], p[r[3]] - p[r[2]]
        tekuk.append(_sudut(v1, v2) + _sudut(v2, v3))
    return np.concatenate([p.reshape(-1), jarak, tekuk]).astype(np.float32)


def fitur_dari_baris(baris63):
    """Baris CSV (63 angka mentah) -> fitur."""
    return ekstrak_fitur(np.asarray(baris63, dtype=np.float32).reshape(JUMLAH_LANDMARK, 3))


def muat_dataset_csv(path):
    """Baca CSV dataset -> (label array, landmark mentah (N,63), fitur (N,73)).
    Return None bila file belum ada / masih kosong."""
    import csv
    if not os.path.exists(path):
        return None
    label, mentah = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) == 64 and row[0] in KELAS:
                label.append(row[0])
                mentah.append([float(v) for v in row[1:]])
    if not mentah:
        return None
    mentah = np.array(mentah, dtype=np.float32)
    X = np.array([fitur_dari_baris(b) for b in mentah])
    return np.array(label), mentah, X


def simpan_confusion_png(cm, kelas, path, judul, kelas_kolom=None):
    """Simpan confusion matrix sebagai gambar (untuk laporan). kelas_kolom: label kolom prediksi
    bila berbeda dari baris (mis. ada kolom '?' = tidak dikenali)."""
    kelas_kolom = kelas_kolom or kelas
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib tidak ada, gambar confusion matrix dilewati")
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(kelas_kolom)), kelas_kolom)
    ax.set_yticks(range(len(kelas)), kelas)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(judul, fontsize=10)
    batas = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > batas else "black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# BASELINE BERBASIS ATURAN (pembanding model ML di laporan)
# ---------------------------------------------------------------------------
def jari_terbuka(lm):
    """Return list 5 boolean [jempol, telunjuk, tengah, manis, kelingking]."""
    p = _normalisasi(lm)
    hasil = []
    # jempol: ujungnya jauh dari pangkal jari tengah (9) dan lebih jauh dari sendi IP-nya
    d_tip, d_ip = np.linalg.norm(p[4, :2] - p[9, :2]), np.linalg.norm(p[3, :2] - p[9, :2])
    hasil.append(d_tip > 0.65 and d_tip > d_ip)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        hasil.append(np.linalg.norm(p[tip, :2]) > 1.1 * np.linalg.norm(p[pip, :2]))
    return hasil


def gesture_aturan(lm):
    """Klasifikasi gesture dengan aturan hitung jari (tanpa ML). None = tidak dikenal."""
    j, t, m, r, k = jari_terbuka(lm)
    if t and m and r and k:
        return "D"
    if t and m and not r and not k:
        return "R"
    if j and not (t or m or r or k):
        return "T"
    if not (j or t or m or r or k):
        return "P"
    return None


# ---------------------------------------------------------------------------
# GEOMETRI TANGAN SETIR
# ---------------------------------------------------------------------------
def sudut_kemiringan(lm):
    """Derajat kemiringan telapak (pergelangan -> pangkal jari tengah).
    0 = tegak, + = miring ke kanan layar, - = miring ke kiri layar."""
    v = lm[MIDDLE_MCP, :2] - lm[WRIST, :2]
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def rasio_cubit(lm):
    """Jarak ujung jempol (4) - ujung telunjuk (8) dibagi panjang telapak (0-9).
    Tidak terpengaruh jarak tangan ke kamera."""
    d = np.linalg.norm(lm[THUMB_TIP, :2] - lm[INDEX_TIP, :2])
    telapak = np.linalg.norm(lm[MIDDLE_MCP, :2] - lm[WRIST, :2]) + 1e-6
    return float(d / telapak)


# ---------------------------------------------------------------------------
# UTILITAS TAMPILAN & KAMERA
# ---------------------------------------------------------------------------
def gambar_tangan(img, lm, warna=(0, 255, 0), tebal=2):
    for a, b in KONEKSI_TANGAN:
        cv2.line(img, (int(lm[a, 0]), int(lm[a, 1])), (int(lm[b, 0]), int(lm[b, 1])), warna, tebal)
    for x, y, _ in lm:
        cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)


def teks(img, s, xy, skala=0.55, warna=(255, 255, 255), tebal=1):
    """Teks dengan bayangan hitam (bayangan digeser, bukan ditebalkan, agar tidak dobel)."""
    x, y = xy
    cv2.putText(img, s, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), tebal, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, skala, warna, tebal, cv2.LINE_AA)


def buka_kamera(sumber, lebar=640, tinggi=480):
    """sumber: '0', '1', ... (indeks webcam) atau URL/file video."""
    if isinstance(sumber, str) and sumber.isdigit():
        sumber = int(sumber)
    cap = None
    if isinstance(sumber, int) and os.name == "nt":
        cap = cv2.VideoCapture(sumber, cv2.CAP_DSHOW)  # lebih cepat dibuka di Windows
        if not cap.isOpened():
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(sumber)
    if not cap.isOpened():
        print(f"[ERROR] Kamera/sumber video '{sumber}' tidak bisa dibuka.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    return cap

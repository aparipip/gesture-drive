"""
LANGKAH 2 - Melatih model Machine Learning gesture persneling
=============================================================
Cara pakai:
    python 2_latih_model.py              (otomatis pilih model terbaik)
    python 2_latih_model.py --model svm  (paksa: knn | svm | rf | mlp)

Alur:
  1. Baca data/dataset_persneling.csv (21 titik mentah per sampel)
  2. Ekstraksi fitur 73 dimensi (lihat common.ekstrak_fitur)
  3. Bandingkan 4 algoritma dengan 5-fold cross validation:
        KNN, SVM (RBF), Random Forest, MLP (neural network)
  4. Evaluasi model terbaik pada data uji 20% -> akurasi, precision, recall,
     F1, confusion matrix, waktu inferensi
  5. Bandingkan juga dengan BASELINE berbasis aturan (hitung jari)
  6. Latih ulang dengan seluruh data -> simpan model/model_persneling.joblib

Opsi --gabung-uji: ikutkan data/dataset_uji.csv ke training. Pakai HANYA setelah
hasil 4_uji_model.py dicatat untuk laporan, karena setelah digabung data uji tidak
lagi "belum pernah dilihat" model.

Hasil untuk laporan: model/laporan_training.txt dan model/confusion_matrix.png
"""

import argparse
import os
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (KELAS, NAMA_KELAS, PATH_DATASET, PATH_DATASET_UJI, PATH_MODEL_ML, gesture_aturan,
                    muat_dataset_csv, simpan_confusion_png)

VERSI_FITUR = 1


def buat_kandidat():
    # Urutan = prioritas bila akurasinya seri (SVM/RF/MLP memberi probabilitas yang lebih halus
    # daripada KNN, sehingga ambang confidence di langkah 3 lebih bermakna).
    # SVM dibungkus CalibratedClassifierCV agar punya predict_proba (pengganti probability=True).
    return {
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma="scale"), cv=3, ensemble=False)),
        "rf": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),  # n_jobs=1: cepat utk 1 sampel
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                                                             early_stopping=True, random_state=42)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }


def muat_data(gabung_uji=False):
    hasil = muat_dataset_csv(PATH_DATASET)
    if hasil is None:
        raise SystemExit(f"[ERROR] Dataset latih masih KOSONG / belum ada: {PATH_DATASET}\n"
                         "        Jalankan 1_kumpul_data.py, klik jendela kamera, lalu tekan P/D/R/T\n"
                         "        sampai muncul tulisan 'Tersimpan ... sampel'.")
    y, mentah, X = hasil
    n_uji = 0
    if gabung_uji:
        uji = muat_dataset_csv(PATH_DATASET_UJI)
        if uji is None:
            raise SystemExit(f"[ERROR] --gabung-uji dipakai tapi data uji kosong: {PATH_DATASET_UJI}")
        y = np.concatenate([y, uji[0]])
        mentah = np.concatenate([mentah, uji[1]])
        X = np.concatenate([X, uji[2]])
        n_uji = len(uji[0])
    return X, y, mentah, n_uji


def main():
    ap = argparse.ArgumentParser(description="Latih model gesture persneling")
    ap.add_argument("--model", default="auto", choices=["auto", "knn", "svm", "rf", "mlp"])
    ap.add_argument("--gabung-uji", action="store_true",
                    help="ikutkan data/dataset_uji.csv ke training (lakukan SETELAH 4_uji_model.py)")
    args = ap.parse_args()

    X, y, mentah, n_uji = muat_data(args.gabung_uji)
    kelas_ada = [k for k in KELAS if k in set(y)]
    log = []

    def cetak(s=""):
        print(s)
        log.append(s)

    cetak("=" * 64)
    cetak(f"LAPORAN TRAINING GESTURE PERSNELING  -  {datetime.now():%Y-%m-%d %H:%M}")
    cetak("=" * 64)
    cetak(f"Jumlah sampel : {len(y)}    Dimensi fitur : {X.shape[1]}")
    if n_uji:
        cetak(f"  (termasuk {n_uji} sampel data uji yang digabung -> 4_uji_model.py tidak lagi independen)")
    for k in kelas_ada:
        n = int((y == k).sum())
        cetak(f"  {k} ({NAMA_KELAS[k]}): {n}" + ("   <-- kurang, rekam lagi" if n < 100 else ""))
    if len(kelas_ada) < 2 or min((y == k).sum() for k in kelas_ada) < 10:
        raise SystemExit("[ERROR] Minimal 2 kelas dan 10 sampel per kelas.")

    # ---------- 1. Bandingkan algoritma (5-fold CV) ----------
    cetak("\n[1] Perbandingan algoritma (5-fold stratified cross validation)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    kandidat = buat_kandidat()
    skor = {}
    for nama, mdl in kandidat.items():
        if args.model != "auto" and nama != args.model:
            continue
        t0 = time.perf_counter()
        s = cross_val_score(mdl, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        skor[nama] = s.mean()
        cetak(f"    {nama.upper():4s}: akurasi {s.mean() * 100:6.2f}% +/- {s.std() * 100:4.2f}%"
              f"   ({time.perf_counter() - t0:.1f} s)")
    terbaik = max(skor, key=skor.get)
    cetak(f"    -> Model dipilih: {terbaik.upper()}")

    # ---------- 2. Evaluasi pada data uji 20% ----------
    cetak("\n[2] Evaluasi pada data uji (20% data, tidak dipakai training)")
    idx = np.arange(len(y))
    i_lat, i_uji = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    mdl = buat_kandidat()[terbaik]
    mdl.fit(X[i_lat], y[i_lat])
    pred = mdl.predict(X[i_uji])
    akurasi = accuracy_score(y[i_uji], pred)
    cetak(f"    Akurasi uji: {akurasi * 100:.2f}%")
    cetak(classification_report(y[i_uji], pred, labels=kelas_ada, digits=3, zero_division=0))
    cm = confusion_matrix(y[i_uji], pred, labels=kelas_ada)
    cetak("    Confusion matrix (baris = sebenarnya, kolom = prediksi):")
    cetak("         " + "".join(f"{k:>6s}" for k in kelas_ada))
    for k, baris in zip(kelas_ada, cm):
        cetak(f"    {k:>4s} " + "".join(f"{v:6d}" for v in baris))

    t0 = time.perf_counter()
    for i in i_uji[:200]:
        mdl.predict_proba(X[i:i + 1])
    ms = (time.perf_counter() - t0) / min(200, len(i_uji)) * 1000
    cetak(f"    Waktu inferensi: {ms:.2f} ms/gesture  (real-time jika << 33 ms)")

    # ---------- 3. Baseline aturan (tanpa ML) ----------
    cetak("\n[3] Baseline berbasis aturan hitung jari (tanpa ML) pada data uji yang sama")
    pred_aturan = [gesture_aturan(mentah[i].reshape(21, 3)) for i in i_uji]
    benar = sum(p == t for p, t in zip(pred_aturan, y[i_uji]))
    tak_kenal = sum(p is None for p in pred_aturan)
    cetak(f"    Akurasi aturan: {benar / len(i_uji) * 100:.2f}%   (tidak dikenali: {tak_kenal})")
    cetak(f"    Akurasi ML    : {akurasi * 100:.2f}%")

    # ---------- 4. Latih ulang dengan semua data & simpan ----------
    final = buat_kandidat()[terbaik]
    final.fit(X, y)
    os.makedirs(os.path.dirname(PATH_MODEL_ML), exist_ok=True)
    joblib.dump({
        "model": final,
        "nama_model": terbaik,
        "kelas": [str(c) for c in final.classes_],
        "versi_fitur": VERSI_FITUR,
        "akurasi_uji": float(akurasi),
        "akurasi_cv": float(skor[terbaik]),
        "jumlah_sampel": int(len(y)),
        "gabung_uji": bool(n_uji),
        "tanggal": datetime.now().isoformat(timespec="seconds"),
    }, PATH_MODEL_ML)
    folder = os.path.dirname(PATH_MODEL_ML)
    simpan_confusion_png(cm, kelas_ada, os.path.join(folder, "confusion_matrix.png"),
                         f"{terbaik.upper()} - akurasi uji {akurasi * 100:.1f}%")
    with open(os.path.join(folder, "laporan_training.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    cetak(f"\n[OK] Model disimpan  : {PATH_MODEL_ML}")
    cetak(f"[OK] Laporan & grafik: {folder}")
    if os.path.exists(PATH_DATASET_UJI) and not n_uji:
        print("[NEXT] Ada data uji terpisah. Jalankan: python 4_uji_model.py")
    print("[NEXT] Jalankan: python 3_kendali_robot.py --port COM11")


if __name__ == "__main__":
    main()

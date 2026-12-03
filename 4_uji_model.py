"""
LANGKAH 2b - Menguji model pada DATA UJI TERPISAH
==================================================
Cara pakai:
    python 1_kumpul_data.py --uji     (rekam data uji di kondisi berbeda)
    python 4_uji_model.py             (uji model yang sudah dilatih)

Kenapa perlu?
  Akurasi di 2_latih_model.py dihitung dari potongan data yang direkam pada sesi yang
  sama (frame berurutan, cahaya & latar sama), jadi hasilnya cenderung terlalu bagus.
  Di sini model diuji dengan data yang BELUM PERNAH dilihat sama sekali dan direkam
  di kondisi lain. Hasil ini yang lebih jujur untuk laporan.

Yang dihitung:
  1. Akurasi, precision, recall, F1, confusion matrix model ML
  2. Akurasi bila memakai ambang confidence (seperti saat kendali robot):
     berapa persen gesture ditolak karena ragu, dan akurasi dari yang diterima
  3. Baseline aturan hitung jari pada data yang sama (pembanding tanpa ML)

Hasil: model/laporan_uji.txt, model/confusion_matrix_uji.png,
       model/confusion_matrix_uji_aturan.png
"""

import argparse
import os
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import (KELAS, NAMA_KELAS, PATH_DATASET_UJI, PATH_MODEL_ML, gesture_aturan,
                    muat_dataset_csv, simpan_confusion_png)


def main():
    ap = argparse.ArgumentParser(description="Uji model pada data uji terpisah")
    ap.add_argument("--ambang", type=float, default=0.75, help="ambang confidence (default 0.75)")
    args = ap.parse_args()

    if not os.path.exists(PATH_MODEL_ML):
        raise SystemExit("[ERROR] Model belum ada. Jalankan dulu: python 2_latih_model.py")
    uji = muat_dataset_csv(PATH_DATASET_UJI)
    if uji is None:
        raise SystemExit(f"[ERROR] Data uji masih KOSONG / belum ada: {PATH_DATASET_UJI}\n"
                         "        Rekam dulu: python 1_kumpul_data.py --uji")
    y, mentah, X = uji
    paket = joblib.load(PATH_MODEL_ML)
    model = paket["model"]
    kelas_ada = [k for k in KELAS if k in set(y)]
    log = []

    def cetak(s=""):
        print(s)
        log.append(s)

    cetak("=" * 64)
    cetak(f"LAPORAN UJI DATA TERPISAH  -  {datetime.now():%Y-%m-%d %H:%M}")
    cetak("=" * 64)
    cetak(f"Model         : {paket['nama_model'].upper()} (dilatih {paket['tanggal']}, "
          f"{paket['jumlah_sampel']} sampel, akurasi uji internal {paket['akurasi_uji'] * 100:.1f}%)")
    if paket.get("gabung_uji"):
        cetak("PERINGATAN    : model ini dilatih DENGAN data uji (--gabung-uji), jadi hasil di bawah")
        cetak("                tidak independen. Latih ulang tanpa --gabung-uji untuk angka laporan.")
    cetak(f"Data uji      : {len(y)} sampel  ({PATH_DATASET_UJI})")
    for k in kelas_ada:
        n = int((y == k).sum())
        cetak(f"  {k} ({NAMA_KELAS[k]}): {n}" + ("   <-- sedikit" if n < 30 else ""))

    # ---------- 1. Model ML ----------
    proba = model.predict_proba(X)
    kelas_model = [str(c) for c in paket["kelas"]]
    pred = np.array([kelas_model[i] for i in proba.argmax(axis=1)])
    conf = proba.max(axis=1)
    akurasi = accuracy_score(y, pred)
    cetak(f"\n[1] Model ML ({paket['nama_model'].upper()})")
    cetak(f"    Akurasi: {akurasi * 100:.2f}%   ({int((pred == y).sum())}/{len(y)} benar)")
    cetak(classification_report(y, pred, labels=kelas_ada, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred, labels=kelas_ada)
    cetak("    Confusion matrix (baris = sebenarnya, kolom = prediksi):")
    cetak("         " + "".join(f"{k:>6s}" for k in kelas_ada))
    for k, baris in zip(kelas_ada, cm):
        cetak(f"    {k:>4s} " + "".join(f"{v:6d}" for v in baris))

    # ---------- 2. Dengan ambang confidence ----------
    terima = conf >= args.ambang
    cetak(f"\n[2] Dengan ambang confidence {args.ambang:.2f} (seperti saat kendali robot)")
    cetak(f"    Ditolak karena ragu : {int((~terima).sum())} sampel ({(~terima).mean() * 100:.1f}%)"
          "  -> robot mempertahankan gigi sebelumnya")
    if terima.any():
        cetak(f"    Akurasi yang diterima: {accuracy_score(y[terima], pred[terima]) * 100:.2f}%"
              f"   (salah gigi: {int((pred[terima] != y[terima]).sum())} sampel)")
    cetak(f"    Rata-rata confidence : {conf.mean() * 100:.1f}%  (min {conf.min() * 100:.1f}%)")

    # ---------- 3. Baseline aturan ----------
    pred_aturan = np.array([gesture_aturan(m.reshape(21, 3)) or "?" for m in mentah])
    akurasi_aturan = float((pred_aturan == y).mean())
    cetak("\n[3] Baseline aturan hitung jari (tanpa ML)")
    cetak(f"    Akurasi aturan: {akurasi_aturan * 100:.2f}%   (tidak dikenali '?': "
          f"{int((pred_aturan == '?').sum())})")
    label_aturan = kelas_ada + ["?"]
    cm_aturan = confusion_matrix(y, pred_aturan, labels=label_aturan)[:len(kelas_ada)]
    cetak("         " + "".join(f"{k:>6s}" for k in label_aturan))
    for k, baris in zip(kelas_ada, cm_aturan):
        cetak(f"    {k:>4s} " + "".join(f"{v:6d}" for v in baris))

    cetak("\n[RINGKASAN]")
    cetak(f"    ML ({paket['nama_model'].upper()}) : {akurasi * 100:.2f}%")
    cetak(f"    Aturan     : {akurasi_aturan * 100:.2f}%")
    selisih = (akurasi - akurasi_aturan) * 100
    cetak(f"    Selisih    : {selisih:+.2f} poin "
          + ("(ML lebih baik)" if selisih > 0 else "(aturan lebih baik)" if selisih < 0 else "(sama)"))

    folder = os.path.dirname(PATH_MODEL_ML)
    simpan_confusion_png(cm, kelas_ada, os.path.join(folder, "confusion_matrix_uji.png"),
                         f"Data uji - {paket['nama_model'].upper()} {akurasi * 100:.1f}%")
    simpan_confusion_png(cm_aturan, kelas_ada, os.path.join(folder, "confusion_matrix_uji_aturan.png"),
                         f"Data uji - aturan {akurasi_aturan * 100:.1f}%", kelas_kolom=label_aturan)
    with open(os.path.join(folder, "laporan_uji.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"\n[OK] Laporan & grafik: {folder}")
    print("[INFO] Setelah hasil ini dicatat, data uji boleh digabung untuk model final:")
    print("       python 2_latih_model.py --gabung-uji")


if __name__ == "__main__":
    main()

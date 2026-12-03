"""
LANGKAH 1 - Merekam dataset gesture PERSNELING (tangan kiri)
=============================================================
Cara pakai:
    python 1_kumpul_data.py              (webcam 0)
    python 1_kumpul_data.py --kamera 1   (webcam lain)
    python 1_kumpul_data.py --uji        (rekam DATA UJI terpisah -> data/dataset_uji.csv)

Tombol:
    P / D / R / T : mulai merekam gesture kelas tersebut (setelah hitung mundur)
    SPASI         : hentikan rekaman lebih awal
    U             : batalkan (hapus) rekaman terakhir
    Q / ESC       : simpan & keluar

Tips agar model akurat:
  * Gunakan TANGAN KIRI di sisi kiri layar (sama seperti saat mengendalikan robot).
  * Saat merekam, gerakkan tangan pelan: maju-mundur, sedikit miring, geser posisi.
  * Rekam tiap kelas 2-3 kali (mis. lampu berbeda / latar berbeda), target >= 300 sampel/kelas.

Data uji (--uji) sebaiknya direkam di kondisi BERBEDA dari data latih: lampu lain,
latar lain, jarak lain, atau tangan orang lain. Data ini TIDAK dipakai untuk melatih,
hanya untuk menguji model di 4_uji_model.py (cukup +-100 sampel per gesture).

Data disimpan sebagai 21 titik mentah (63 angka) per baris di data/dataset_persneling.csv,
sehingga fitur bisa diubah nanti tanpa merekam ulang.
"""

import argparse
import csv
import os
import time

import cv2

from common import (KELAS, NAMA_KELAS, PATH_DATASET, PATH_DATASET_UJI, WARNA_KELAS, PelacakTangan,
                    buka_kamera, gambar_tangan, teks)

HEADER = ["label"] + [f"{s}{i}" for i in range(21) for s in ("x", "y", "z")]


def muat_dataset(path=PATH_DATASET):
    data = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = csv.reader(f)
            next(r, None)
            data = [row for row in r if len(row) == 64]
    return data


def simpan_dataset(data, path=PATH_DATASET):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(data)


def main():
    ap = argparse.ArgumentParser(description="Rekam dataset gesture persneling")
    ap.add_argument("--kamera", default="0", help="indeks webcam atau URL (default 0)")
    ap.add_argument("--jumlah", type=int, default=None,
                    help="sampel per sekali rekam (default 150, mode --uji 100)")
    ap.add_argument("--uji", action="store_true", help="rekam data UJI terpisah (tidak untuk training)")
    args = ap.parse_args()
    path = PATH_DATASET_UJI if args.uji else PATH_DATASET
    if args.jumlah is None:
        args.jumlah = 100 if args.uji else 150
    jenis = "DATA UJI" if args.uji else "DATA LATIH"

    data = muat_dataset(path)
    print(f"[INFO] {jenis} lama: {len(data)} sampel -> {path}")
    riwayat_batch = []  # panjang tiap batch, untuk fitur undo

    cap = buka_kamera(args.kamera)
    pelacak = PelacakTangan(maks_tangan=2)

    status = "siap"  # siap | hitung | rekam
    kelas_aktif, t_mulai, batch = None, 0.0, []
    pesan, t_pesan = "", 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Frame kamera tidak terbaca.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            tangan = pelacak.proses(frame)
            lm = tangan[0] if tangan else None  # tangan paling kiri = tangan persneling

            for i, t in enumerate(tangan):
                gambar_tangan(frame, t, (0, 255, 0) if i == 0 else (120, 120, 120))

            # ---------------- mesin status rekam ----------------
            sekarang = time.monotonic()
            if status == "hitung":
                sisa = 1.5 - (sekarang - t_mulai)
                teks(frame, f"SIAPKAN GESTURE '{kelas_aktif}' ... {max(sisa, 0):.1f}",
                     (20, h // 2), 0.9, WARNA_KELAS[kelas_aktif], 2)
                if sisa <= 0:
                    status, batch = "rekam", []
            elif status == "rekam":
                if lm is not None:
                    batch.append([kelas_aktif] + [f"{v:.2f}" for v in lm.reshape(-1)])
                n = len(batch)
                cv2.rectangle(frame, (20, h - 40), (20 + int((w - 40) * n / args.jumlah), h - 20),
                              WARNA_KELAS[kelas_aktif], -1)
                teks(frame, f"MEREKAM '{kelas_aktif}' {n}/{args.jumlah}  (gerakkan tangan pelan)",
                     (20, h - 50), 0.6, WARNA_KELAS[kelas_aktif], 2)
                if n >= args.jumlah:
                    status = "selesai"
            if status == "selesai":
                data.extend(batch)
                riwayat_batch.append(len(batch))
                simpan_dataset(data, path)
                pesan, t_pesan = f"Tersimpan {len(batch)} sampel '{kelas_aktif}'", sekarang
                status, kelas_aktif = "siap", None

            # ---------------- panel info ----------------
            jumlah = {k: 0 for k in KELAS}
            for row in data:
                if row[0] in jumlah:
                    jumlah[row[0]] += 1
            y = 25
            teks(frame, f"{jenis} PERSNELING (tangan kiri)", (10, y), 0.6,
                 (0, 200, 255) if args.uji else (255, 255, 0), 2)
            for k in KELAS:
                y += 24
                teks(frame, f"[{k}] {NAMA_KELAS[k]} : {jumlah[k]}", (10, y), 0.5, WARNA_KELAS[k])
            y += 24
            teks(frame, "SPASI=stop  U=undo  Q=simpan & keluar", (10, y), 0.5, (200, 200, 200))
            if lm is None:
                teks(frame, "Tangan tidak terdeteksi", (w - 260, 25), 0.55, (0, 0, 255), 2)
            if pesan and sekarang - t_pesan < 2.5:
                teks(frame, pesan, (10, h - 70), 0.7, (0, 255, 255), 2)

            cv2.imshow(f"1 - Kumpul {jenis.title()} Persneling", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            huruf = chr(key).upper() if key < 128 else ""
            if huruf in KELAS and status == "siap":
                status, kelas_aktif, t_mulai = "hitung", huruf, time.monotonic()
            elif key == ord(" ") and status in ("hitung", "rekam"):
                status = "selesai" if status == "rekam" and batch else "siap"
                if status == "siap":
                    kelas_aktif = None
            elif huruf == "U" and status == "siap" and riwayat_batch:
                n = riwayat_batch.pop()
                del data[-n:]
                simpan_dataset(data, path)
                pesan, t_pesan = f"Rekaman terakhir ({n} sampel) dihapus", time.monotonic()
    finally:
        if status == "rekam" and batch:
            data.extend(batch)
        simpan_dataset(data, path)
        cap.release()
        cv2.destroyAllWindows()
        pelacak.tutup()

    print(f"[INFO] Total {len(data)} sampel {jenis} tersimpan di {path}")
    for k in KELAS:
        print(f"       {k}: {sum(1 for r in data if r[0] == k)}")
    print("[NEXT] Jalankan: python 4_uji_model.py" if args.uji else "[NEXT] Jalankan: python 2_latih_model.py")


if __name__ == "__main__":
    main()

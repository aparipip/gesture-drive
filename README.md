# GestureDrive: Kemudi & Persneling Virtual

Pengembangan robot mobil ESP32 (Robot Bela Negara BNU Gen 2): robot dikendalikan dengan **dua tangan di depan webcam**, cara kerjanya mirip menyetir mobil matic.

| Tangan | Peran | Cara kerja |
|---|---|---|
| **Kiri** (sisi kiri layar) | **Persneling**, dikenali **model Machine Learning** yang dilatih sendiri | ✊ kepal = **P** (parkir/rem) · ✋ telapak terbuka = **D** (maju, maks 70%) · ✌️ dua jari = **R** (mundur, maks 60%) · 👍 jempol = **T** (turbo, maks 100%) |
| **Kanan** (sisi kanan layar) | **Setir + gas** (analog) | Miringkan telapak ke kiri/kanan untuk belok (makin miring, makin tajam). Jarak **jempol–telunjuk (titik 4 & 8)** mengatur gas: rapat = 0%, lebar = 100%. |

Kecepatan roda kiri dan kanan dihitung terpisah (differential drive), jadi robot bisa **belok melengkung, pelan, cepat, atau berputar di tempat** (gas 0 + tangan dimiringkan).

### Bedanya dengan konsep "arah jari"

| Arah jari (teman) | GestureDrive |
|---|---|
| Perintah diskrit: maju / kiri / kanan | Kecepatan proporsional 0–100%, belok halus |
| Aturan tetap (if-else posisi jari) | Model ML (SVM / Random Forest / MLP / KNN) dilatih dari tangan pengguna sendiri, lalu dibandingkan dengan baseline aturan |
| Satu tangan, satu perintah | Dua tangan dengan peran berbeda: persneling + setir/gas |
| Tanpa pengaman | Dead-man switch, rem darurat, watchdog di ESP32, larangan ganti arah saat masih ngegas, opsi YOLO anti-tabrak |

## Isi folder

```
gesture_drive/
├── RobotGesture/RobotGesture.ino  firmware ESP32 baru (pin sama dengan Robot.ino)
├── common.py                      modul bersama (MediaPipe, fitur ML, geometri)
├── 1_kumpul_data.py               rekam dataset gesture persneling
├── 2_latih_model.py               latih & evaluasi model ML
├── 3_kendali_robot.py             program kendali real-time
├── 4_uji_model.py                 uji model pada data uji terpisah
├── GestureDrive.ipynb             notebook untuk menjalankan semua langkah
├── requirements.txt
├── data/                          (dibuat otomatis) dataset_persneling.csv (latih), dataset_uji.csv (uji)
└── model/                         (dibuat otomatis) model, laporan, confusion matrix
```

## Persiapan

```bash
pip install -r requirements.txt
```
Saat pertama kali dijalankan, program otomatis mengunduh `hand_landmarker.task` (±7,8 MB) dari Google, jadi pastikan laptop terhubung internet.

## Langkah 0: Flash firmware (sekali saja)

Buka `RobotGesture/RobotGesture.ino` di Arduino IDE, lalu upload ke ESP32 dengan board dan port yang sama seperti biasa. Rangkaiannya **tidak berubah**.

Firmware ini **tetap menerima perintah lama** `0`–`5`, jadi `robot.py` dan `robotyolo.py` masih bisa dipakai.
Kalau belum mau flash ulang, jalankan langkah 3 dengan `--mode-lama` (robot hanya bisa maju/mundur/kiri/kanan diskrit).

## Langkah 1: Rekam data

```bash
python 1_kumpul_data.py
```
Letakkan **tangan kiri** di sisi kiri layar. Tekan **P / D / R / T** untuk merekam (150 sampel tiap rekaman). Selama merekam, gerakkan tangan pelan: maju-mundur, sedikit miring, geser posisi.
Target **≥ 300 sampel per gesture** (rekam 2–3 kali, sebaiknya dengan cahaya/latar berbeda). Tombol **U** membatalkan rekaman terakhir.

## Langkah 2: Latih model

```bash
python 2_latih_model.py
```
Program membandingkan 4 algoritma (5-fold cross validation), memilih yang terbaik, lalu menampilkan akurasi, precision/recall/F1, confusion matrix, waktu inferensi, dan **perbandingan dengan baseline aturan hitung jari**. Hasilnya tersimpan di `model/laporan_training.txt` dan `model/confusion_matrix.png`, yang bisa langsung dipakai untuk laporan EAS.

## Langkah 2b: Uji dengan data terpisah (disarankan untuk laporan)

Akurasi di langkah 2 dihitung dari potongan data sesi yang sama (frame berurutan, cahaya dan latar sama), jadi hasilnya cenderung terlalu bagus. Untuk angka yang lebih jujur:

```bash
python 1_kumpul_data.py --uji     # rekam di kondisi BERBEDA, cukup ±100 sampel per gesture
python 4_uji_model.py             # uji model tanpa melatih ulang
```
Hasilnya di `model/laporan_uji.txt`, `model/confusion_matrix_uji.png`, dan `model/confusion_matrix_uji_aturan.png`, berisi perbandingan ML dengan aturan hitung jari, termasuk persentase gesture yang ditolak karena confidence di bawah ambang.

Data uji disimpan di file terpisah (`data/dataset_uji.csv`) dan tidak ikut training. **Setelah** hasilnya dicatat, data uji boleh digabung untuk model final:
```bash
python 2_latih_model.py --gabung-uji
```
Setelah digabung, `4_uji_model.py` akan memberi peringatan bahwa hasilnya tidak independen lagi.

## Langkah 3: Kendalikan robot

```bash
python 3_kendali_robot.py --port COM11
```

| Opsi | Fungsi |
|---|---|
| `--port auto` | cari port ESP32 otomatis (CP210x/CH340) |
| `--tanpa-robot` | uji tanpa ESP32 (simulasi, cocok untuk latihan) |
| `--mode-lama` | kirim `0`–`4` untuk `Robot.ino` lama |
| `--tanpa-ml` | gigi memakai aturan hitung jari (pembanding) |
| `--ambang 0.75` | confidence minimum model ML |
| `--kamera-rintangan 1` | kamera kedua (mis. HP lewat DroidCam yang ditaruh di robot) + YOLO: maju diblokir bila objek sudah dekat |

**Tombol:** `Q` keluar · `SPASI` rem darurat · `Z` kalibrasi cubit rapat · `X` kalibrasi cubit lebar

**Urutan pakai:** tunjukkan ✊ (P) → ✋ (D) dengan tangan kiri → dengan tangan kanan, buka jempol–telunjuk untuk gas lalu miringkan untuk belok. Turunkan tangan kanan untuk berhenti.

### Fitur keamanan
- Tangan kanan hilang dari kamera → gas langsung 0.
- Tangan kiri hilang lebih dari 1 detik → gigi P.
- Gigi P (kepal) cukup dikenali 3 dari 8 frame terakhir, sedangkan gigi lain butuh 5 dari 8 (voting anti-kedip).
- Ganti arah D↔R ditolak selama gas masih di atas 15%.
- ESP32 berhenti sendiri bila 0,5 detik tidak menerima paket (kabel lepas / program crash).
- Perubahan kecepatan dibuat bertahap (ramp), jadi tidak ada sentakan.

## Protokol serial (laptop → ESP32, 115200 baud)

| Perintah | Arti |
|---|---|
| `M,<kiri>,<kanan>\n` | kecepatan roda −255..255 (negatif = mundur), dikirim 20×/detik |
| `1` `2` `3` `4` `5` `0` | perintah lama (sama seperti Robot.ino) |

## Parameter yang bisa disetel

- `3_kendali_robot.py` (bagian atas): `SUDUT_MATI`, `SUDUT_PENUH`, `BELOK_MAKS`, `ALPHA_HALUS`, `VOTE_GANTI`.
- `common.py`: `BATAS_GIGI` (kecepatan maksimum tiap gigi).
- `RobotGesture.ino`: `PWM_MIN`. Naikkan nilainya kalau roda tidak mau berputar saat gas kecil.

Kalau robot berbelok ke arah yang salah, tukar kabel motor atau tukar pin `motor1Pin1`/`motor1Pin2` di firmware.

## Catatan perbaikan dari kode lama
- `Robot.ino`: `pwmChanne2 = 0` membuat kedua motor memakai satu channel PWM yang sama, sehingga kecepatan kiri dan kanan tidak bisa dibedakan. Sudah diperbaiki di firmware baru (channel 0 dan 1).
- `robotyolo.py`: byte dikirim per objek per frame, sehingga serial kebanjiran. Kalau tidak ada objek, tidak ada perintah yang dikirim, jadi robot tidak jalan lagi setelah rintangan hilang. Di `--kamera-rintangan`, robot hanya diblokir **maju** saat objek **dekat** (luas kotak ≥ 20% layar).
- `robot.py`: rantai `if/if/elif` membuat input `1`–`3` juga mencetak "Perintah tidak dikenal", dan `ser.close()` setelah `break` tidak pernah dijalankan.

## Masalah umum
- **Contoh kode lain error `module 'mediapipe' has no attribute 'solutions'`**: penyebabnya MediaPipe versi baru sudah menghapus `mp.solutions.hands`. Program ini memakai Tasks API (`HandLandmarker`), jadi tetap jalan.
- **Error `cv2` setelah install ultralytics**: jalankan `pip uninstall opencv-python opencv-contrib-python -y`, lalu `pip install opencv-contrib-python`.
- **Port sibuk**: tutup Serial Monitor Arduino IDE sebelum menjalankan program Python.
- **Gigi sering salah**: rekam data tambahan di kondisi cahaya saat demo, latih ulang, atau naikkan `--ambang`.

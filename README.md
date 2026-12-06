# Klasifikasi Tingkat Kematangan Buah Tomat (SVM)

Tugas UAS Pengolahan Citra Digital, Informatika UPN Veteran Jawa Timur.
Kelompok 5: Syafira Nurul Hanifa (23081010216) dan Muflichatur Rofiah (23081010302).

**Demo aplikasi:** https://kematangan-tomat-pcd-b081.streamlit.app

## Deskripsi
Sistem mengklasifikasikan foto tomat ke tiga kelas kematangan: **Matang**, **Setengah Matang**, dan **Mentah**.
Foto disegmentasi dengan Otsu pada channel saturation, lalu fitur warna dari area tomat diklasifikasikan dengan SVM.

## Alur sistem
Foto tomat -> resize (maks. 400 px) -> HSV, channel saturation -> median 5x5 -> Otsu
-> opening + closing -> kontur terbesar (mask tomat) -> 20 fitur warna -> SVM (RBF) -> kelas kematangan.

## Cara menggunakan aplikasi
1. Buka link demo di atas.
2. Klik **Upload** dan pilih foto tomat (JPG/PNG).
3. Lihat hasil prediksi, tahap segmentasi, serta skor dan fitur warna.

Saran foto: satu tomat, latar polos terang, cahaya merata.

## Dataset
Kaggle: [kevinbagaskara/kematangan-buah-tomat](https://www.kaggle.com/datasets/kevinbagaskara/kematangan-buah-tomat)
(201 citra; 150 citra seimbang, 50 per kelas, dipakai untuk pelatihan).

## Hasil singkat
- Akurasi 5-fold cross validation: 99,2%
- Akurasi pada 30 citra uji: 100%

## Keterbatasan
Model dilatih pada satu tomat dengan latar putih polos. Hasil pada foto dengan latar berbeda atau berisi lebih dari
satu tomat belum terjamin. Aplikasi memberi peringatan otomatis untuk foto yang tidak sesuai. Data uji kecil (30 citra),
sehingga akurasi 100% perlu dikonfirmasi pada data yang lebih banyak.

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Isi repository
- `app.py` : tampilan aplikasi (Streamlit)
- `tomat_core.py` : segmentasi, ekstraksi fitur, dan prediksi
- `model_svm_tomat.joblib` : model SVM terlatih
- `requirements.txt` : daftar paket

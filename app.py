import cv2
import numpy as np
import pandas as pd
import streamlit as st
from tomat_core import muat_model, decode_citra, prediksi

st.set_page_config(page_title="Klasifikasi Kematangan Tomat", page_icon="🍅", layout="wide")

WARNA = {"Matang": "#C0392B", "Setengah Matang": "#E08A1E", "Mentah": "#3B6847"}
KET = {
    "Matang": "Didominasi warna merah. Siap dipetik atau dikonsumsi.",
    "Setengah Matang": "Peralihan hijau ke jingga/merah. Masih perlu waktu untuk matang penuh.",
    "Mentah": "Didominasi warna hijau. Belum siap dikonsumsi.",
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #C0392B 0%, #E08A1E 100%); color: #fff; padding: 26px 30px;
       border-radius: 18px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2rem; color: #fff;}
.hero p {margin: 6px 0 0 0; opacity: .92; font-size: .98rem;}
.hasil {border-radius: 16px; padding: 22px 26px; color: #fff; margin: 6px 0 14px 0;}
.hasil .kecil {font-size: .85rem; opacity: .9; letter-spacing: .06em; text-transform: uppercase;}
.hasil .besar {font-size: 2.2rem; font-weight: 700; line-height: 1.15;}
.hasil .ket {margin-top: 4px; opacity: .95;}
.langkah {font-size: .8rem; color: #5b6770; text-align: center; margin-top: -6px;}
</style>
<div class="hero">
  <h1>🍅 Klasifikasi Tingkat Kematangan Tomat</h1>
  <p>Pengolahan Citra Digital · Segmentasi Otsu pada channel saturation · 20 fitur warna · SVM (RBF)</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def _model():
    return muat_model("model_svm_tomat.joblib")


try:
    model, kolom, ukuran_maks = _model()
except Exception as e:
    st.error("Model `model_svm_tomat.joblib` tidak ditemukan atau gagal dimuat. "
             "Letakkan file itu di folder yang sama dengan app.py.")
    st.exception(e)
    st.stop()

with st.sidebar:
    st.header("Tentang sistem")
    st.markdown(
        "**Alur:**\n"
        "1. Foto tomat → resize (maks. 400 px)\n"
        "2. HSV, ambil channel saturation, median 5×5\n"
        "3. Otsu → opening + closing → kontur terbesar (mask tomat)\n"
        "4. 20 fitur warna dari area tomat\n"
        "5. SVM RBF → kelas kematangan\n\n"
        "**Kelas:** Matang · Setengah Matang · Mentah\n\n"
        "**Saran foto:** satu tomat, latar polos terang, cahaya merata."
    )
    st.info("Model dilatih pada 150 citra (dataset Kaggle *Kematangan Buah Tomat*). Akurasi pada 30 citra uji "
            "100%, tetapi data uji kecil dan latarnya seragam, sehingga hasil pada foto dengan latar berbeda "
            "belum terjamin.")

file = st.file_uploader("Unggah foto tomat (JPG/PNG)", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Silakan unggah foto tomat untuk diprediksi.")
    st.stop()

try:
    im = decode_citra(file.getvalue(), ukuran_maks)
except ValueError as e:
    st.error(str(e)); st.stop()

hasil = prediksi(model, kolom, im)
m = hasil["mask"]
potong = cv2.bitwise_and(im, im, mask=m)
label = hasil["label"]
f = hasil["fitur"]
warna = WARNA.get(label, "#444")

st.markdown(
    f'<div class="hasil" style="background:{warna}"><div class="kecil">Hasil prediksi</div>'
    f'<div class="besar">{label}</div><div class="ket">{KET.get(label, "")}</div></div>',
    unsafe_allow_html=True)

for pesan in hasil["peringatan"]:
    st.warning("⚠️ " + pesan + " Hasil prediksi di bawah ini **tidak dapat diandalkan**.")

if hasil["luas"] < 0.02 or hasil["luas"] > 0.85:
    st.warning(f"Mask hanya mencakup {hasil['luas']*100:.1f}% citra, jadi segmentasi kemungkinan gagal "
               "(buah terlalu kecil/besar atau latar tidak polos). Hasil prediksi kurang dapat diandalkan.")

m1, m2, m3 = st.columns(3)
m1.metric("Rata-rata hue", f"{f['hue_mean']:.1f}°", help="Matang ≈ 13°, Setengah Matang ≈ 35°, Mentah ≈ 73° (rata-rata dataset)")
m2.metric("Rasio R/G", f"{f['rasio_RG']:.2f}", help="Matang ≈ 2,8, Setengah Matang ≈ 1,6, Mentah ≈ 0,8 (rata-rata dataset)")
m3.metric("Luas tomat di frame", f"{hasil['luas']*100:.1f}%")

tab1, tab2 = st.tabs(["Tahap segmentasi", "Skor dan fitur"])
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); c1.markdown('<div class="langkah">1. Citra masukan</div>', unsafe_allow_html=True)
    c2.image(m); c2.markdown('<div class="langkah">2. Mask (Otsu pada saturation)</div>', unsafe_allow_html=True)
    c3.image(cv2.cvtColor(potong, cv2.COLOR_BGR2RGB)); c3.markdown('<div class="langkah">3. Hasil segmentasi</div>', unsafe_allow_html=True)
with tab2:
    a, b = st.columns(2)
    with a:
        st.markdown("**Skor tiap kelas** (skor keputusan SVM, bukan probabilitas; makin tinggi makin condong ke kelas itu)")
        st.bar_chart(pd.Series(hasil["skor"]).rename("skor SVM"))
    with b:
        st.markdown("**Fitur warna dari area tomat**")
        st.table(pd.DataFrame({
            "Fitur": ["Rata-rata hue (derajat)", "Rasio R/G", "Rata-rata R", "Rata-rata G", "Rata-rata B", "Rata-rata S", "Rata-rata V"],
            "Nilai": [f"{f['hue_mean']:.1f}", f"{f['rasio_RG']:.2f}", f"{f['R']:.1f}", f"{f['G']:.1f}",
                      f"{f['B']:.1f}", f"{f['S']:.1f}", f"{f['V']:.1f}"],
        }))

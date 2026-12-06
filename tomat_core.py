"""Inti sistem: citra -> resize -> mask (Otsu pada channel S) -> 20 fitur warna -> SVM.
Kode di sini HARUS sama dengan notebook UAS (Sel 3, 5, 9) supaya hasilnya identik."""
import cv2
import numpy as np
import pandas as pd
import joblib

UKURAN_MAKS_DEFAULT = 400
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def muat_model(path="model_svm_tomat.joblib"):
    paket = joblib.load(path)
    return paket["model"], paket["kolom"], paket.get("ukuran_maks", UKURAN_MAKS_DEFAULT)


def decode_citra(data_bytes, maks=UKURAN_MAKS_DEFAULT):
    """Byte berkas unggahan -> citra BGR yang sudah di-resize (sisi terpanjang <= maks)."""
    im = cv2.imdecode(np.frombuffer(data_bytes, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Berkas bukan citra yang bisa dibaca.")
    s = maks / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def _mask_awal(im):
    """HSV -> channel S -> median 5 -> Otsu -> opening+closing (sebelum memilih kontur terbesar)."""
    x = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1]
    x = cv2.medianBlur(x, 5)
    m = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K5), cv2.MORPH_CLOSE, K5)


def buat_mask(im):
    """Pipeline final: _mask_awal -> kontur terbesar diisi penuh."""
    m = _mask_awal(im)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return out


# Ambang peringatan (dikalibrasi: foto dataset solidity 0,96-0,99 & 1 objek; tomat di pohon solidity 0,54 & 3 objek)
AMBANG_OBJEK_BESAR = 0.10   # kontur dianggap "objek besar" bila luasnya >= 10% kontur terbesar
AMBANG_SOLIDITY = 0.75      # luas mask / luas convex hull; buah utuh mendekati 1


def periksa_mask(im):
    """Cek apakah foto tampak berisi SATU buah. Mengembalikan (daftar_pesan, n_objek_besar, solidity)."""
    m = _mask_awal(im)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return ["Tidak ada objek berwarna pekat yang terdeteksi pada foto."], 0, 0.0
    luas = sorted([cv2.contourArea(c) for c in cnts], reverse=True)
    terbesar = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(terbesar))
    solidity = float(luas[0] / hull) if hull > 0 else 1.0
    n_besar = int(sum(1 for a in luas if a >= AMBANG_OBJEK_BESAR * luas[0]))
    pesan = []
    if n_besar >= 2:
        pesan.append(f"Terdeteksi {n_besar} objek besar pada foto (kemungkinan lebih dari satu tomat atau ada objek lain, "
                     "misalnya daun). Sistem dirancang untuk satu tomat per foto.")
    if solidity < AMBANG_SOLIDITY:
        pesan.append(f"Bentuk area terdeteksi tidak menyerupai satu buah utuh (solidity {solidity:.2f}); "
                     "daun, tangkai, atau bayangan pekat kemungkinan ikut terdeteksi.")
    return pesan, n_besar, solidity


def _hue_stat(h):
    a = np.deg2rad(h.astype(float) * 2)
    s, c = np.sin(a).mean(), np.cos(a).mean()
    R = np.hypot(s, c)
    return np.rad2deg(np.arctan2(s, c)), np.rad2deg(np.sqrt(-2 * np.log(max(R, 1e-9))))


def fitur_warna(im, m):
    fg = m > 0
    if fg.sum() == 0:
        fg = np.ones(m.shape, bool)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0][fg], hsv[:, :, 1][fg], hsv[:, :, 2][fg]
    b, g, r = [im[:, :, c][fg].astype(float).mean() for c in range(3)]
    hm, hsd = _hue_stat(h)
    hist = np.histogram(h, bins=12, range=(0, 180))[0] / max(len(h), 1)
    return dict(hue_mean=hm, hue_std=hsd, **{f"hue_bin{i}": x for i, x in enumerate(hist)},
                rasio_RG=r / (g + 1e-6), R=r, G=g, B=b, S=s.mean(), V=v.mean())


def prediksi(model, kolom, im):
    """Kembalikan dict: label, skor per kelas, mask, fitur, proporsi luas mask."""
    m = buat_mask(im)
    w = fitur_warna(im, m)
    x = pd.DataFrame([w])[kolom].values
    label = str(model.predict(x)[0])
    skor = model.decision_function(x)[0]
    pesan, n_besar, solidity = periksa_mask(im)
    return dict(label=label, skor={str(k): float(v) for k, v in zip(model.classes_, skor)},
                mask=m, fitur=w, luas=float((m > 0).mean()),
                peringatan=pesan, n_objek=n_besar, solidity=solidity)

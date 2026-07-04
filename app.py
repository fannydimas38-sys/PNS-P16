import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# --- 1. Konfigurasi Path ---
# Menggunakan pathlib agar path selalu merujuk ke lokasi file saat ini
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'model_risiko_v1.joblib'
SCALER_PATH = BASE_DIR / 'scaler_risiko_v1.joblib'

# --- 2. Fungsi Load Model (Prinsip Inference & Efisiensi) ---
# Menggunakan @st.cache_resource agar model hanya dimuat sekali di memori
@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

# Memanggil fungsi pemuatan
try:
    loaded_model, loaded_scaler = load_assets()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file .joblib ada di folder proyek. Error: {e}")
    st.stop()

# --- 3. Antarmuka Pengguna (Streamlit UI) ---
st.title("Simulator Risiko Kegagalan Sistem")
st.write("Aplikasi untuk memprediksi skor risiko mesin berdasarkan input sensor.")

# Input dari pengguna
suhu_input = st.number_input("Suhu Mesin (°C)", value=85.0)
getaran_input = st.number_input("Getaran Mesin (Hz)", value=7.0)

# --- 4. Monitoring Drift (Prinsip Robustness) ---
# Memberikan peringatan jika input di luar range data latihan
if suhu_input > 120 or suhu_input < 10:
    st.warning("⚠️ Input di luar jangkauan data latihan. Hasil simulasi mungkin tidak akurat!")

# --- 5. Proses Prediksi ---
if st.button("Jalankan Simulasi"):
    # Proses data input
    data_baru = np.array([[suhu_input, getaran_input]])
    
    # Skalasi data menggunakan scaler yang sudah ada
    data_baru_scaled = loaded_scaler.transform(data_baru)
    
    # Prediksi menggunakan model yang sudah ada
    hasil_simulasi = loaded_model.predict(data_baru_scaled)
    
    # Tampilkan hasil di web
    st.success(f"Hasil Simulasi Skor Risiko: {hasil_simulasi[0]:.2f}")
    
    # Peringatan tambahan jika hasil prediksi sangat tinggi
    if hasil_simulasi[0] > 80:
        st.error("⚠️ Skor risiko kritis! Segera periksa mesin.")
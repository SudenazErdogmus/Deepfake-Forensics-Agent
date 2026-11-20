import os
import streamlit as st
from agent import run_forensics_agent

st.set_page_config(
    page_title="Deepfake Forensics Agent",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Deepfake Forensics Agent — Adli Görüntü Analizi")
st.write("Şüpheli bir fotoğraf yükleyin; yapay zeka ajanı kendi araçlarını (Metadata, ELA, FFT) kullanarak görüntüyü analiz etsin.")

uploaded_file = st.file_uploader("Fotoğraf Yükle (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_path = "uploaded_image.png"
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.image(image_path, caption="Yüklenen Fotoğraf", width=350)

    if st.button("Analizi Başlat", type="primary"):
        with st.spinner("Ajan görüntü işleme araçlarını çalıştırıyor ve kanıtları inceliyor..."):
            result = run_forensics_agent(image_path)

        st.divider()

        # 1. Agent Trace (Düşünme ve Araç Kullanım Adımları)
        st.subheader("🤖 Ajanın Düşünme ve Araç Kullanım Adımları (Agent Trace)")
        trace_list = result.get("trace", [])
        if trace_list:
            for i, step in enumerate(trace_list, 1):
                with st.expander(f"Adım {i}", expanded=False):
                    if isinstance(step, dict):
                        st.json(step)
                    else:
                        st.write(step)
        else:
            st.info("Araç kullanım kaydı bulunamadı.")

        # 2. Görsel Kanıtlar (ELA & FFT)
        st.subheader("📊 Görsel Kanıtlar")
        col1, col2 = st.columns(2)
        ela_path = result.get("ela_image", "temp_ela.png")
        fft_path = result.get("fft_image", "temp_fft.png")

        with col1:
            if ela_path and os.path.exists(ela_path):
                st.image(ela_path, caption="ELA (Hata Seviyesi Analizi) Isı Haritası", use_container_width=True)
            else:
                st.warning("ELA görseli oluşturulmadı.")

        with col2:
            if fft_path and os.path.exists(fft_path):
                st.image(fft_path, caption="FFT (Frekans Spektrumu) Analizi", use_container_width=True)
            else:
                st.warning("FFT görseli oluşturulmadı.")

        # 3. Adli Analiz Raporu
        st.subheader("📝 Adli Analiz Raporu")
        st.markdown(result.get("report", "Rapor oluşturulamadı."))
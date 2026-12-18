import hashlib
import json
import tempfile
import time

from pathlib import Path

import streamlit as st

from agent import (
    run_forensics_agent,
    generate_ollama_report,
)

from inference import (
    available_models,
    default_model,
    MODEL_NAMES,
)


st.set_page_config(
    page_title="Deepfake Forensics Agent",
    page_icon="🔍",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"

st.title("Deepfake Forensics Agent")

st.caption(
    "Derin öğrenme ve dijital adli görüntü "
    "ve video analizi"
)

models = available_models()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Analiz Ayarları")

    st.caption(
        "Yerel çalışma · Harici API gerektirmez"
    )

    st.subheader("Görüntü analizi ayarları")

    if models:

        selected = default_model()

        model_name = st.selectbox(
            "Tespit modeli",
            models,
            index=(
                models.index(selected)
                if selected in models else 0
            ),
            format_func=lambda name: MODEL_NAMES[name],
        )

    else:

        model_name = None

        st.warning(
            "Eğitilmiş model dosyaları bekleniyor."
        )

    compare_models = st.checkbox(
        "Tüm modelleri karşılaştır",
        value=True,
        disabled=len(models) < 2,
    )

    already_cropped = st.checkbox(
        "Görüntü önceden kırpılmış bir insan yüzü",
        value=False,
    )

    st.divider()

    st.subheader("Analiz yöntemleri")

    st.markdown(
        "- Deepfake sınıflandırması\n"
        "- Grad-CAM\n"
        "- EXIF metadata\n"
        "- ELA sıkıştırma analizi\n"
        "- FFT frekans analizi\n"
        "- Video kare analizi\n"
        "- SRM tabanlı tespit\n"
        "- BiGRU Temporal Attention"
    )

    st.caption(
        "Sonuçlar araştırma amaçlıdır ve kesin "
        "adli doğrulama niteliği taşımaz."
    )


# ==================================================
# SEKMELER
# ==================================================

analysis_tab, video_tab, performance_tab = st.tabs([
    "Görüntü Analizi",
    "Video Analizi",
    "Model Performansı",
])


# ==================================================
# GÖRÜNTÜ ANALİZİ
# ==================================================

with analysis_tab:

    uploaded = st.file_uploader(
        "Analiz edilecek görüntüyü yükleyin",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is None:

        st.info(
            "Analize başlamak için bir fotoğraf yükleyin."
        )

    else:

        image_data = uploaded.getvalue()

        analysis_key = (
            hashlib.sha256(image_data).hexdigest(),
            model_name,
            compare_models,
            already_cropped,
        )

        if (
            st.session_state.get("analysis_key")
            != analysis_key
        ):

            st.session_state["analysis_key"] = (
                analysis_key
            )

            st.session_state["analysis"] = None
            st.session_state["ollama_report"] = None
            st.session_state["pdf_data"] = None

        left, right = st.columns([1, 2])

        with left:

            st.image(
                image_data,
                caption="Yüklenen görüntü",
                use_container_width=True,
            )

        with right:

            st.markdown("### Görüntü incelemesi")

            st.write("Dosya:", uploaded.name)

            st.caption(
                f"Boyut: {len(image_data) / 1024:.1f} KB"
            )

            if st.button(
                "Analizi Başlat",
                type="primary",
            ):

                st.session_state["analysis"] = None
                st.session_state["ollama_report"] = None
                st.session_state["pdf_data"] = None

                try:

                    with st.spinner(
                        "Görüntü analiz ediliyor..."
                    ):

                        with tempfile.TemporaryDirectory() as folder:

                            suffix = Path(
                                uploaded.name
                            ).suffix.lower()

                            path = (
                                Path(folder)
                                / f"uploaded{suffix}"
                            )

                            path.write_bytes(image_data)

                            result = run_forensics_agent(
                                str(path),
                                model_name=model_name,
                                compare_models=compare_models,
                                already_cropped=already_cropped,
                            )

                            st.session_state["analysis"] = (
                                result
                            )

                except Exception as error:

                    st.error(
                        f"Analiz hatası: {error}"
                    )

        result = st.session_state.get("analysis")


        # ==========================================
        # ANALİZ SONUÇLARI
        # ==========================================

        if result:

            st.divider()


            # ======================================
            # PDF RAPORU
            # ======================================

            try:

                from pdf_report import build_pdf_report

                if st.session_state.get("pdf_data") is None:

                    with st.spinner(
                        "PDF raporu hazırlanıyor..."
                    ):

                        st.session_state["pdf_data"] = (
                            build_pdf_report(
                                result,
                                image_data,
                                uploaded.name,
                            )
                        )

                st.download_button(
                    "Tam Analiz Raporunu İndir (PDF)",
                    data=st.session_state["pdf_data"],
                    file_name=(
                        f"{Path(uploaded.name).stem}_analiz.pdf"
                    ),
                    mime="application/pdf",
                    type="primary",
                    key="download_pdf_report",
                )

                st.caption(
                    "Model tahminleri, Grad-CAM, EXIF, "
                    "ELA, FFT ve işlem sürelerini içerir."
                )

            except Exception as error:

                st.warning(
                    f"PDF raporu oluşturulamadı: {error}"
                )

            st.divider()


            # ======================================
            # DEEPFAKE TESPİT SONUCU
            # ======================================

            model = result["model"]

            st.subheader("Deepfake Tespit Sonucu")

            selected = model.get("selected_model")

            prediction = model.get(
                "predictions", {}
            ).get(selected)

            if prediction:

                if prediction["prediction"] == "fake":

                    st.error(
                        "Model sonucu: Manipülasyon şüphesi"
                    )

                else:

                    st.success(
                        "Model sonucu: Gerçek sınıfına eğilim"
                    )

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.metric(
                        "Sahte sınıfı skoru",
                        f"{prediction['fake_score']:.2%}",
                    )

                    st.progress(
                        prediction["fake_score"]
                    )

                with c2:

                    st.metric(
                        "Gerçek sınıfı skoru",
                        f"{prediction['real_score']:.2%}",
                    )

                    st.progress(
                        prediction["real_score"]
                    )

                with c3:

                    st.metric(
                        "Analiz süresi",
                        f"{result['total_seconds']:.2f} sn",
                    )

                    st.caption(
                        prediction["model_name"]
                    )

                st.caption(
                    "Skorlar model çıktılarıdır; "
                    "kalibre edilmiş kesin olasılıklar "
                    "değildir. Karar eşiği: 0.50."
                )

            else:

                st.warning(
                    model.get(
                        "message",
                        "Model sonucu oluşturulamadı.",
                    )
                )


            # ======================================
            # YÜZ ANALİZİ VE GRAD-CAM
            # ======================================

            if model.get("face_crop") is not None:

                st.subheader(
                    "Yüz Analizi ve Grad-CAM"
                )

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.image(
                        model["annotated_image"],
                        caption="İncelenen yüz bölgesi",
                        use_container_width=True,
                    )

                with c2:

                    st.image(
                        model["face_crop"],
                        caption="Model girdisi",
                        use_container_width=True,
                    )

                with c3:

                    if model.get("gradcam") is not None:

                        st.image(
                            model["gradcam"],
                            caption="Grad-CAM",
                            use_container_width=True,
                        )

                    else:

                        st.info(
                            "Grad-CAM henüz hazır değil."
                        )

                if (model.get("face_count") or 0) > 1:

                    st.info(
                        "Birden fazla yüz bulundu. "
                        "En büyük yüz analiz edildi."
                    )

                st.caption(
                    "Grad-CAM, modelin RGB görüntü "
                    "kolundaki karar bölgelerini gösterir."
                )


            # ======================================
            # MODEL KARŞILAŞTIRMASI
            # ======================================

            if len(model.get("predictions", {})) > 1:

                st.subheader("Model Karşılaştırması")

                comparison = []

                for pred in model["predictions"].values():

                    comparison.append({

                        "Model": pred["model_name"],

                        "Gerçek skoru": (
                            f"{pred['real_score']:.2%}"
                        ),

                        "Sahte skoru": (
                            f"{pred['fake_score']:.2%}"
                        ),

                        "Tahmin": (
                            "Sahte"
                            if pred["prediction"] == "fake"
                            else "Gerçek"
                        ),
                    })

                st.dataframe(
                    comparison,
                    hide_index=True,
                    use_container_width=True,
                )

            if model.get("errors"):

                with st.expander(
                    "Model teknik uyarıları"
                ):

                    st.json(model["errors"])


            # ======================================
            # DİJİTAL ADLİ ANALİZ
            # ======================================

            st.divider()

            st.subheader("Dijital Adli Analiz")

            tool_columns = st.columns(4)

            for col, step in zip(
                tool_columns,
                result["trace"],
            ):

                with col:

                    st.metric(
                        step["tool"],
                        f"{step['duration_seconds']:.3f} sn",
                    )

            with tool_columns[3]:

                st.metric(
                    "Model",
                    f"{result['model_seconds']:.3f} sn",
                )

            c1, c2 = st.columns(2)

            with c1:

                if result["ela_bytes"]:

                    st.image(
                        result["ela_bytes"],
                        caption="ELA — Error Level Analysis",
                        use_container_width=True,
                    )

            with c2:

                if result["fft_bytes"]:

                    st.image(
                        result["fft_bytes"],
                        caption="FFT — Frekans Spektrumu",
                        use_container_width=True,
                    )

            for step in result["trace"]:

                with st.expander(
                    f"{step['tool']} — Teknik detaylar"
                ):

                    st.json(step["result"])


            # ======================================
            # ADLİ ANALİZ RAPORU
            # ======================================

            st.divider()

            st.subheader("Adli Analiz Raporu")

            st.markdown(result["report"])

            st.download_button(
                "Metin raporunu indir",
                data=result["report"],
                file_name="deepfake_analiz_raporu.md",
                mime="text/markdown",
            )


            # ======================================
            # OLLAMA RAPORU
            # ======================================

            st.divider()

            st.subheader(
                "Yapay Zekâ Destekli Rapor"
            )

            st.caption(
                "İsteğe bağlı yerel Qwen 2.5 3B analizi."
            )

            if st.button("Ollama ile özet oluştur"):

                try:

                    with st.spinner(
                        "Yerel dil modeli çalışıyor..."
                    ):

                        start = time.perf_counter()

                        st.session_state["ollama_report"] = (
                            generate_ollama_report(result)
                        )

                        st.session_state["ollama_seconds"] = (
                            time.perf_counter() - start
                        )

                except Exception as error:

                    st.session_state["ollama_report"] = None

                    st.warning(
                        f"Ollama rapor hatası: {error}"
                    )

            if st.session_state.get("ollama_report"):

                st.markdown(
                    st.session_state["ollama_report"]
                )

                st.caption(
                    "Oluşturma süresi: "
                    f"{st.session_state['ollama_seconds']:.2f} sn"
                )

                st.caption(
                    "Dil modeli yorumları hata "
                    "içerebilir. Teknik bulgular "
                    "esas alınmalıdır."
                )


# ==================================================
# VİDEO ANALİZİ
# ==================================================

with video_tab:

    try:

        from video_dashboard import render_video_dashboard

        render_video_dashboard()

    except Exception as error:

        st.error(
            f"Video analiz modülü hatası: {error}"
        )

        st.caption(
            "Görüntü analizi ve diğer uygulama "
            "özellikleri kullanılmaya devam edilebilir."
        )


# ==================================================
# MODEL PERFORMANSI
# ==================================================

with performance_tab:

    st.header("Bilimsel Model Değerlendirmesi")

    metrics_path = CHECKPOINTS / "metrics.json"

    if not metrics_path.exists():

        st.info(
            "Bağımsız test sonuçları eğitim "
            "tamamlandıktan sonra gösterilecek."
        )

    else:

        report = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Veri seti",
            "20.000 görüntü",
        )

        c2.metric(
            "Bağımsız test",
            report["test_size"],
        )

        c3.metric(
            "Seçilen model",
            MODEL_NAMES.get(
                report["selected_model"],
                report["selected_model"],
            ),
        )

        st.caption(
            "Ana model validation AUROC değerine "
            "göre seçilmiştir."
        )

        rows = []

        for name, metrics in report["models"].items():

            rows.append({

                "Model": MODEL_NAMES.get(name, name),

                "Accuracy": (
                    f"{metrics['accuracy']:.2%}"
                ),

                "Precision": (
                    f"{metrics['precision']:.4f}"
                ),

                "Recall": (
                    f"{metrics['recall']:.4f}"
                ),

                "F1": (
                    f"{metrics['f1']:.4f}"
                ),

                "AUROC": (
                    f"{metrics['auroc']:.4f}"
                ),
            })

        st.dataframe(
            rows,
            hide_index=True,
            use_container_width=True,
        )

        for filename, title in [

            (
                "model_comparison.png",
                "Model Performans Karşılaştırması",
            ),

            (
                "roc_comparison.png",
                "ROC Eğrileri",
            ),

            (
                "learning_curves.png",
                "Eğitim Grafikleri",
            ),

            (
                "method_comparison.png",
                "Manipülasyon Türü Başarısı",
            ),

        ]:

            path = CHECKPOINTS / filename

            if path.exists():

                st.subheader(title)

                st.image(
                    str(path),
                    use_container_width=True,
                )

        matrix_model = st.selectbox(
            "Hata matrisi",
            list(report["models"]),
            format_func=lambda name: MODEL_NAMES.get(
                name,
                name,
            ),
        )

        matrix = (
            CHECKPOINTS
            / f"confusion_{matrix_model}.png"
        )

        if matrix.exists():

            st.image(
                str(matrix),
                width=500,
            )

        st.caption(
            "Bu ölçümler seçilen FaceForensics++ "
            "alt kümesinin test sonuçlarıdır. "
            "Tüm gerçek dünya deepfake türlerine "
            "genellenemez."
        )
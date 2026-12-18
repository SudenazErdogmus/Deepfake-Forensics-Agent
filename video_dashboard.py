import hashlib
import tempfile
import time

from pathlib import Path

import pandas as pd
import streamlit as st

from video_temporal import (
    available_video_methods,
    get_method_label,
    run_video_analysis,
)


def render_video_dashboard():

    st.header("Video Adli Analizi")

    st.caption(
        "Kare bazlı derin öğrenme, zamansal analiz "
        "ve karşılaştırmalı model değerlendirmesi"
    )

    st.warning(
        "Araştırma prototipi: V2 modellerinin DF26 "
        "üzerindeki genelleme performansı sınırlıdır. "
        "Model skorları kesin adli kanıt değildir."
    )

    available = available_video_methods()

    if not available:

        st.warning(
            "Eğitilmiş video modeli bulunamadı."
        )

        return

    uploaded = st.file_uploader(
        "İncelenecek videoyu yükleyin",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="video_upload",
    )

    left, right = st.columns([1, 1])

    with left:

        defaults = [
            name
            for name in [
                "v2_rgb_clean",
                "mean_feature",
                "bigru_attention",
            ]
            if name in available
        ]

        methods = st.multiselect(
            "Analiz yöntemleri",
            available,
            default=defaults or available[:1],
            format_func=get_method_label,
            key="video_methods",
        )

    with right:

        threshold_mode = st.selectbox(
            "Karar eşiği",
            [
                "default",
                "ffpp_validation",
            ],
            format_func=lambda item: {
                "default": "Standart — 0.50",
                "ffpp_validation": "FF++ doğrulama eşiği",
            }[item],
            key="video_threshold_mode",
        )

    if threshold_mode == "ffpp_validation":

        st.caption(
            "Eşikler FF++ doğrulama setinde %5 FPR "
            "hedefiyle belirlenmiştir. Yeni videolarda "
            "aynı hata oranı garanti edilmez. "
            "Eşiği bulunmayan modeller 0.50 kullanır."
        )

    if uploaded is None:

        st.info(
            "Analize başlamak için video yükleyin."
        )

        return

    video_data = uploaded.getvalue()

    file_hash = hashlib.sha256(
        video_data
    ).hexdigest()

    analysis_key = (
        file_hash,
        tuple(methods),
        threshold_mode,
    )

    if (
        st.session_state.get("video_analysis_key")
        != analysis_key
    ):

        st.session_state["video_analysis_key"] = (
            analysis_key
        )

        st.session_state["video_result"] = None

    preview, settings = st.columns([3, 2])

    with preview:

        st.video(video_data)

    with settings:

        st.subheader("Dosya bilgileri")

        st.write("Dosya:", uploaded.name)

        st.metric(
            "Dosya boyutu",
            f"{len(video_data) / 1024**2:.2f} MB",
        )

        st.write("Örnekleme: 16 kare")

        with st.expander("SHA-256 dosya özeti"):

            st.code(file_hash)

        if st.button(
            "Video analizini başlat",
            type="primary",
            disabled=not methods,
            key="start_video_analysis",
            use_container_width=True,
        ):

            st.session_state["video_result"] = None

            try:

                with st.spinner(
                    "Yüzler tespit ediliyor ve "
                    "modeller çalıştırılıyor..."
                ):

                    start = time.perf_counter()

                    with tempfile.TemporaryDirectory() as folder:

                        suffix = Path(
                            uploaded.name
                        ).suffix.lower()

                        path = (
                            Path(folder)
                            / f"video{suffix}"
                        )

                        path.write_bytes(video_data)

                        result = run_video_analysis(
                            path,
                            methods=methods,
                            threshold_mode=threshold_mode,
                        )

                    result["total_seconds"] = round(
                        time.perf_counter() - start,
                        2,
                    )

                    st.session_state["video_result"] = (
                        result
                    )

            except Exception as error:

                st.error(
                    f"Video analiz hatası: {error}"
                )

    result = st.session_state.get("video_result")

    if result is None:
        return

    st.divider()

    # ==========================================
    # VIDEO VE KAPSAMA BİLGİLERİ
    # ==========================================

    st.subheader("Analiz kapsamı")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Video süresi",
        f"{result['duration']:.2f} sn",
    )

    c2.metric(
        "FPS",
        f"{result['fps']:.2f}",
    )

    c3.metric(
        "Geçerli kareler",
        (
            f"{result['valid_frames']}"
            f"/{result['planned_frames']}"
        ),
    )

    c4.metric(
        "Analiz süresi",
        f"{result['total_seconds']:.2f} sn",
    )

    st.progress(result["coverage"])

    if result.get("multiple_faces"):

        st.warning(
            "Videoda birden fazla yüz bulundu. "
            "Her karede en büyük yüz incelendi. "
            "Aynı kişinin takip edilmesi garanti değildir."
        )

    if result["status"] == "insufficient_frames":

        st.warning(result["message"])
        return

    predictions = result["predictions"]

    if not predictions:

        st.error(
            "Geçerli model sonucu oluşturulamadı."
        )

        st.json(result["errors"])
        return

    # ==========================================
    # MODEL KARŞILAŞTIRMASI
    # ==========================================

    st.subheader("Model karşılaştırması")

    rows = []

    for name, prediction in predictions.items():

        rows.append({
            "Model": prediction["model_name"],
            "Sahte skoru": prediction["fake_score"],
            "Gerçek skoru": prediction["real_score"],
            "Karar eşiği": prediction["threshold"],
            "Eşik kaynağı": prediction["threshold_source"],
            "Model kararı": (
                "Manipülasyon şüphesi"
                if prediction["prediction"] == "fake"
                else "Gerçek sınıfına eğilim"
            ),
        })

    comparison = pd.DataFrame(rows)

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Sahte skoru": st.column_config.NumberColumn(
                format="%.4f",
            ),
            "Gerçek skoru": st.column_config.NumberColumn(
                format="%.4f",
            ),
            "Karar eşiği": st.column_config.NumberColumn(
                format="%.4f",
            ),
        },
    )

    chart_data = comparison.set_index("Model")[
        ["Sahte skoru"]
    ]

    st.bar_chart(chart_data)

    # ==========================================
    # AYRINTILI MODEL ANALİZİ
    # ==========================================

    st.divider()

    selected = st.selectbox(
        "Ayrıntılı incelenecek yöntem",
        list(predictions),
        format_func=get_method_label,
        key="video_detail_model",
    )

    prediction = predictions[selected]

    score = prediction["fake_score"]

    c1, c2 = st.columns(2)

    c1.metric(
        "Sahte sınıfı skoru",
        f"{score:.2%}",
    )

    c2.metric(
        "Karar eşiği",
        f"{prediction['threshold']:.4f}",
    )

    if prediction["prediction"] == "fake":

        st.error(
            "Model kararı: Manipülasyon şüphesi"
        )

    else:

        st.info(
            "Model kararı: Gerçek sınıfına eğilim"
        )

    st.caption(
        "Bu karar yalnızca seçili modelin "
        "çıktısını ve karar eşiğini temsil eder."
    )

    # ==========================================
    # KARE BAZLI SKOR GRAFİĞİ
    # ==========================================

    frame_scores = prediction.get("frame_scores")

    reference_only = False

    if not frame_scores:

        frame_scores = prediction.get(
            "rgb_reference_scores",
            [],
        )

        reference_only = True

    if frame_scores:

        st.subheader("Kare bazlı skor dağılımı")

        frame_table = pd.DataFrame(frame_scores)

        if reference_only:

            st.caption(
                "Grafik RGB Clean modelinin referans "
                "kare skorlarını gösterir; temporal "
                "modelin bağımsız kare tahmini değildir."
            )

        else:

            st.caption(
                "Grafik 16 örneklenmiş karenin "
                "sahte sınıfı skorlarını gösterir."
            )

        st.line_chart(
            frame_table,
            x="time_seconds",
            y="fake_score",
        )

        st.download_button(
            "Kare skorlarını indir (CSV)",
            data=frame_table.to_csv(index=False),
            file_name=f"{selected}_frame_scores.csv",
            mime="text/csv",
            key="download_video_frames",
        )

    # ==========================================
    # BIGRU ATTENTION
    # ==========================================

    attention = prediction.get("attention_weights")

    if attention is not None:

        st.subheader("Zamansal Attention")

        valid = [
            item
            for item in result["records"]
            if item["status"] == "ok"
        ]

        attention_table = pd.DataFrame({
            "time_seconds": [
                item["time_seconds"]
                for item in valid
            ],
            "attention_weight": attention,
        })

        st.bar_chart(
            attention_table,
            x="time_seconds",
            y="attention_weight",
        )

        st.caption(
            "Attention ağırlıkları, temporal modelin "
            "hangi karelere daha fazla ağırlık verdiğini "
            "gösterir. Manipülasyon olasılığı değildir."
        )

    # ==========================================
    # YÜKSEK SKORLU KARELER
    # ==========================================

    suspicious_frames = prediction.get(
        "suspicious_frames",
        [],
    )

    if suspicious_frames:

        st.subheader("En yüksek skorlu üç yüz karesi")

        columns = st.columns(3)

        for column, frame in zip(
            columns,
            suspicious_frames,
        ):

            with column:

                st.image(
                    frame["image"],
                    use_container_width=True,
                )

                st.metric(
                    "Kare skoru",
                    f"{frame['fake_score']:.2%}",
                )

                st.caption(
                    f"{frame['time_seconds']:.2f}. saniye"
                )

    # ==========================================
    # ÖRNEKLENEN YÜZ KARELERİ
    # ==========================================

    with st.expander("Örneklenen 16 yüz karesi"):

        valid = [
            item
            for item in result["records"]
            if item["status"] == "ok"
        ]

        for offset in range(0, len(valid), 4):

            columns = st.columns(4)

            for column, item in zip(
                columns,
                valid[offset:offset + 4],
            ):

                with column:

                    st.image(
                        item["image"],
                        caption=(
                            f"{item['time_seconds']:.2f} sn"
                        ),
                        use_container_width=True,
                    )

    # ==========================================
    # RAPOR
    # ==========================================

    st.divider()

    st.subheader("Video analiz raporu")

    report = [
        "# Video Adli Analiz Raporu",
        "",
        f"Dosya: {uploaded.name}",
        f"SHA-256: {file_hash}",
        f"Video süresi: {result['duration']:.2f} sn",
        f"FPS: {result['fps']:.2f}",
        (
            f"Geçerli kareler: "
            f"{result['valid_frames']}/"
            f"{result['planned_frames']}"
        ),
        (
            f"Analiz süresi: "
            f"{result['total_seconds']:.2f} sn"
        ),
        "",
        "## Model sonuçları",
        "",
    ]

    for item in rows:

        report.extend([
            f"### {item['Model']}",
            (
                f"- Sahte skoru: "
                f"{item['Sahte skoru']:.4f}"
            ),
            (
                f"- Karar eşiği: "
                f"{item['Karar eşiği']:.4f}"
            ),
            f"- Eşik kaynağı: {item['Eşik kaynağı']}",
            f"- Model kararı: {item['Model kararı']}",
            "",
        ])

    report.extend([
        "## Sınırlılıklar",
        "",
        "Model çıktıları kesin adli kanıt değildir.",
        "Analiz yalnızca örneklenen yüz karelerini kapsar.",
        "Ses içerikleri analiz edilmemiştir.",
        "Kişi kimliği takibi yapılmamıştır.",
        (
            "DF26 bağımsız değerlendirmesinde V2 "
            "modellerinin genelleme performansı sınırlıdır."
        ),
    ])

    if result.get("errors"):

        report.extend([
            "",
            "## İşlem uyarıları",
        ])

        for name, error in result["errors"].items():

            report.append(f"- {name}: {error}")

        with st.expander("Teknik uyarılar"):

            st.json(result["errors"])

    report_text = "\n".join(report)

    st.markdown(report_text)

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "Analiz raporunu indir",
            data=report_text,
            file_name="video_adli_analiz.md",
            mime="text/markdown",
            key="download_video_report",
            use_container_width=True,
        )

    with c2:

        st.download_button(
            "Model sonuçlarını indir (CSV)",
            data=comparison.to_csv(index=False),
            file_name="video_model_results.csv",
            mime="text/csv",
            key="download_video_comparison",
            use_container_width=True,
        )


if __name__ == "__main__":

    st.set_page_config(
        page_title="Video Forensics",
        layout="wide",
    )

    render_video_dashboard()
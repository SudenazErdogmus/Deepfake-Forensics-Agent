import json
import time
import urllib.request

from pathlib import Path
from threading import Lock

from tools.forensics_tools import (
    analyze_metadata,
    perform_ela,
    analyze_frequency,
)

from inference import run_deepfake_inference


ANALYSIS_LOCK = Lock()

TOOLS = {
    "EXIF": analyze_metadata,
    "ELA": perform_ela,
    "FFT": analyze_frequency,
}

OLLAMA_MODEL = "qwen2.5:3b"


def read_evidence(result, key):
    if not result.get("success"):
        return None

    path = result.get(key)

    if path and Path(path).is_file():
        return Path(path).read_bytes()

    return None


def build_report(results, model_result):
    sections = [
        "# Adli Görüntü Analiz Raporu",
        "## Derin öğrenme değerlendirmesi",
    ]

    selected = model_result.get("selected_model")

    prediction = model_result.get(
        "predictions", {}
    ).get(selected)

    if prediction:
        label = (
            "Manipülasyon şüphesi"
            if prediction["prediction"] == "fake"
            else "Gerçek sınıfına eğilim"
        )

        sections.extend([
            f"- Model: {prediction['model_name']}",
            f"- Model kararı: **{label}**",
            (
                f"- Sahte sınıfı skoru: "
                f"%{prediction['fake_score'] * 100:.2f}"
            ),
            (
                f"- Gerçek sınıfı skoru: "
                f"%{prediction['real_score'] * 100:.2f}"
            ),
            "- Karar eşiği: 0.50",
        ])
    else:
        sections.append(
            model_result.get(
                "message",
                "Geçerli model tahmini oluşturulamadı.",
            )
        )

    for name in ["EXIF", "ELA", "FFT"]:
        result = results.get(name, {})

        sections.append(f"## {name} bulguları")

        if result.get("success"):
            sections.append(
                str(
                    result.get(
                        "summary",
                        "Analiz tamamlandı.",
                    )
                )
            )
        else:
            sections.append(
                "Analiz gerçekleştirilemedi: "
                + str(result.get("error", "Bilinmiyor"))
            )

    sections.extend([
        "## Sonuç ve sınırlılıklar",
        (
            "Derin öğrenme modeli yüz manipülasyonları "
            "üzerinde eğitilmiştir. Model skorları "
            "kesin doğruluk olasılıkları değildir."
        ),
        (
            "EXIF, ELA ve FFT destekleyici teknik "
            "bulgulardır. Tek başlarına bir görüntünün "
            "gerçek veya deepfake olduğunu kanıtlamazlar."
        ),
        (
            "Grad-CAM modelin karar bölgelerini gösterir; "
            "manipülasyonun kesin konumunu belirlemez."
        ),
    ])

    return "\n\n".join(sections)


def run_forensics_agent(
    image_path,
    model_name=None,
    compare_models=False,
    already_cropped=False,
):
    start = time.perf_counter()

    results = {}
    trace = []

    # Mevcut adli araçları yerel olarak çalıştır.
    with ANALYSIS_LOCK:
        for name, function in TOOLS.items():
            tool_start = time.perf_counter()

            try:
                result = function(image_path)

            except Exception as error:
                result = {
                    "success": False,
                    "error": str(error),
                }

            results[name] = result

            trace.append({
                "tool": name,
                "duration_seconds": round(
                    time.perf_counter() - tool_start,
                    3,
                ),
                "result": result,
            })

        ela_bytes = read_evidence(
            results["ELA"],
            "ela_image_path",
        )

        fft_bytes = read_evidence(
            results["FFT"],
            "spectrum_image_path",
        )

    # Derin öğrenme analizi
    model_start = time.perf_counter()

    try:
        model_result = run_deepfake_inference(
            image_path,
            model_name=model_name,
            compare_models=compare_models,
            already_cropped=already_cropped,
        )

    except Exception as error:
        model_result = {
            "status": "error",
            "message": str(error),
        }

    model_seconds = round(
        time.perf_counter() - model_start,
        3,
    )

    return {
        "results": results,
        "trace": trace,
        "model": model_result,
        "ela_bytes": ela_bytes,
        "fft_bytes": fft_bytes,
        "report": build_report(
            results,
            model_result,
        ),
        "model_seconds": model_seconds,
        "total_seconds": round(
            time.perf_counter() - start,
            3,
        ),
    }


def generate_ollama_report(analysis):
    results = analysis["results"]
    model = analysis["model"]

    meta = results.get("EXIF", {})
    ela = results.get("ELA", {})
    fft = results.get("FFT", {})

    selected = model.get("selected_model")

    compact = {
        "EXIF": {
            "success": meta.get("success"),
            "has_exif": bool(meta.get("exif")),
            "software_trace_found": meta.get(
                "software_trace_found"
            ),
        },
        "ELA": {
            "success": ela.get("success"),
            "mean_difference": ela.get(
                "mean_difference"
            ),
            "max_difference": ela.get(
                "max_difference"
            ),
        },
        "FFT": {
            "success": fft.get("success"),
            "high_frequency_energy_ratio": fft.get(
                "high_frequency_energy_ratio"
            ),
        },
        "model_status": model.get("status"),
        "model_prediction": model.get(
            "predictions", {}
        ).get(selected),
    }

    prompt = (
        "Türkçe, kısa ve bilimsel bir görüntü "
        "analiz raporu oluştur.\n"
        "EXIF metadata bilgisidir.\n"
        "ELA Error Level Analysis anlamına gelir.\n"
        "FFT Fast Fourier Transform anlamına gelir.\n"
        "Sadece verilen teknik sonuçları yorumla.\n"
        "Yeni sayı, kanıt veya sonuç uydurma.\n"
        "Model skorlarını kesin doğruluk olasılığı "
        "olarak ifade etme.\n"
        "Model tahmini yoksa sahte veya gerçek "
        "kararı verme.\n"
        "Başarısız analizleri kanıt olarak kullanma.\n"
        "En fazla 5 kısa madde yaz.\n\n"
        + json.dumps(
            compact,
            ensure_ascii=False,
            default=str,
        )
    )

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.1,
            "num_predict": 180,
            "num_ctx": 4096,
        },
    }).encode("utf-8")

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={
            "Content-Type": "application/json"
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=60,
    ) as response:
        data = json.loads(
            response.read().decode("utf-8")
        )

    text = data.get("response", "").strip()

    if not text:
        raise RuntimeError(
            "Ollama boş yanıt verdi."
        )

    return text
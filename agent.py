import json
import os
import urllib.request
from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools.forensics_tools import analyze_metadata, perform_ela, analyze_frequency

load_dotenv()

TOOL_MAP = {
    "analyze_metadata": analyze_metadata,
    "perform_ela": perform_ela,
    "analyze_frequency": analyze_frequency,
}

SYSTEM_PROMPT = (
    "Sen bir Adli Görüntü Analizi (Image Forensics) Uzmanısın. "
    "Verilen görselin deepfake veya manipülasyon olup olmadığını anlamak için "
    "elindeki araçları (analyze_metadata, perform_ela, analyze_frequency) kullan. "
    "Tüm kanıtları birleştirerek Türkçe, net, maddeli ve gerekçeli bir adli analiz raporu yaz."
)


def _run_tools_locally(image_path: str) -> tuple[list, dict]:
    """Üç adli görüntü işleme aracını yerelde çalıştırır ve trace listesi döner."""
    trace = []
    results = {}
    for name, func in TOOL_MAP.items():
        res = func(image_path)
        results[name] = res
        trace.append({"tool": name, "args": {"image_path": image_path}, "result": res})
    return trace, results


def _call_ollama(prompt: str) -> str | None:
    """Bilgisayarda çalışan Ollama servisinden ilk yüklü modeli bulup yanıt alır."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        models = tags_data.get("models", [])
        if not models:
            return None

        model_name = models[0]["name"]
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")

        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("response", "").strip()
            return f"*[Yerel Ollama ({model_name}) ile üretildi]*\n\n{text}" if text else None
    except Exception:
        return None


def _build_local_report(results: dict) -> str:
    """Hem Gemini hem Ollama erişilemezse araç çıktılarından temiz bir rapor oluşturur."""
    meta = results.get("analyze_metadata", {})
    ela = results.get("perform_ela", {})
    fft = results.get("analyze_frequency", {})

    return (
        "*[Yerel Analiz Motoru ile üretildi — Bulut/Ollama erişimi yok]*\n\n"
        "### 1. Metadata (EXIF) Bulguları\n"
        f"- **Özet:** `{json.dumps(meta, ensure_ascii=False)}`\n\n"
        "### 2. ELA (Hata Seviyesi Analizi) Bulguları\n"
        f"- **Skorlar:** `{json.dumps(ela, ensure_ascii=False)}`\n\n"
        "### 3. FFT (Frekans Spektrumu) Bulguları\n"
        f"- **Spektrum:** `{json.dumps(fft, ensure_ascii=False)}`\n\n"
        "### Genel Değerlendirme\n"
        "Yukarıdaki görsel kanıtları (ELA parlak bölgeleri ve FFT yüksek frekans desenleri) "
        "birlikte inceleyerek manipülasyon şüphesini değerlendirebilirsiniz."
    )


def run_forensics_agent(image_path: str) -> dict:
    if not os.path.exists(image_path):
        return {
            "report": f"Hata: Görüntü dosyası bulunamadı ({image_path}).",
            "trace": [],
            "ela_image": "temp_ela.png",
            "fft_image": "temp_fft.png",
        }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    trace = []

    # 1. Önce Gemini API (Function Calling) dene
    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[analyze_metadata, perform_ela, analyze_frequency],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            contents = [f"Lütfen '{image_path}' yolundaki görüntüyü tüm araçları kullanarak analiz et ve raporla."]

            for _ in range(6):
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=contents,
                    config=config,
                )
                if not response.function_calls:
                    return {
                        "report": f"*[Gemini API ile üretildi]*\n\n{response.text}",
                        "trace": trace,
                        "ela_image": "temp_ela.png",
                        "fft_image": "temp_fft.png",
                    }

                contents.append(response.candidates[0].content)
                tool_parts = []
                for call in response.function_calls:
                    fn_name = call.name
                    fn_args = dict(call.args) if call.args else {}
                    fn_args["image_path"] = image_path
                    res = TOOL_MAP[fn_name](**fn_args) if fn_name in TOOL_MAP else {"error": "Bilinmeyen araç"}
                    trace.append({"tool": fn_name, "args": fn_args, "result": res})
                    tool_parts.append(
                        types.Part.from_function_response(name=fn_name, response={"result": res})
                    )
                contents.append(types.Content(role="user", parts=tool_parts))
        except Exception as e:
            trace.append({"tool": "gemini_fallback", "note": f"Gemini yanıt vermedi ({e}), yerel moda geçiliyor."})

    # 2. Gemini başarısız olursa araçları yerelde çalıştır ve Ollama'ya sor
    local_trace, results = _run_tools_locally(image_path)
    trace.extend(local_trace)

    ollama_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Aşağıda '{image_path}' görüntüsü için çalıştırılan adli görüntü işleme araçlarının sonuçları var:\n"
        f"{json.dumps(results, ensure_ascii=False, indent=2)}\n\n"
        "Bu teknik verilere dayanarak Türkçe, anlaşılır ve profesyonel bir adli analiz raporu yaz."
    )
    ollama_report = _call_ollama(ollama_prompt)
    final_report = ollama_report if ollama_report else _build_local_report(results)

    return {
        "report": final_report,
        "trace": trace,
        "ela_image": "temp_ela.png",
        "fft_image": "temp_fft.png",
    }
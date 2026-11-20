"""Geleneksel görüntü adli analizi araçları.

Bu modüldeki fonksiyonlar birbirinden bağımsızdır ve Gemini Function Calling
ile doğrudan çağrılabilir. Her fonksiyon hata durumunda istisna yükseltmek
yerine success=False içeren bir sözlük döndürür.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


# Metadata metninde aranan düzenleme ve üretken yapay zeka izleri.
_EDITOR_TERMS: dict[str, str] = {
    "photoshop": "Adobe Photoshop",
    "lightroom": "Adobe Lightroom",
    "gimp": "GIMP",
    "affinity photo": "Affinity Photo",
    "paint.net": "Paint.NET",
    "capture one": "Capture One",
}
_AI_TERMS: dict[str, str] = {
    "stable diffusion": "Stable Diffusion",
    "midjourney": "Midjourney",
    "dall-e": "DALL-E",
    "dalle": "DALL-E",
    "firefly": "Adobe Firefly",
    "generative fill": "Generative Fill",
    "comfyui": "ComfyUI",
    "automatic1111": "Automatic1111",
    "novelai": "NovelAI",
    "leonardo.ai": "Leonardo.Ai",
    "imagen": "Google Imagen",
}


def _error(message: str) -> dict[str, Any]:
    """Fonksiyon çağrısı için tutarlı bir hata sözlüğü üretir."""
    return {"success": False, "error": message}


def _safe_text(value: object, limit: int = 500) -> str:
    """EXIF ve metadata değerlerini JSON'a uygun kısa metne çevirir."""
    if isinstance(value, bytes):
        return f"<ikili veri, {len(value)} bayt>"
    text = str(value).replace("\x00", "").strip()
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _collect_exif(image: Image.Image) -> dict[str, str]:
    """Pillow EXIF alanlarını okunabilir bir sözlüğe dönüştürür."""
    exif = image.getexif()
    if not exif:
        return {}

    readable: dict[str, str] = {}
    for tag_id, value in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        readable[str(tag_name)] = _safe_text(value)
    return readable


def _collect_info(image: Image.Image) -> dict[str, str]:
    """PNG metin alanları ve diğer Pillow info kayıtlarını toplar."""
    info: dict[str, str] = {}
    for key, value in image.info.items():
        # Ham EXIF baytları ayrı fonksiyonda okunur.
        if key == "exif":
            continue
        info[str(key)] = _safe_text(value)
    return info


def analyze_metadata(image_path: str) -> dict[str, Any]:
    """Görüntünün boyutunu, formatını ve varsa EXIF/metadata bilgisini okur.

    Software ve serbest metin alanlarında Photoshop gibi düzenleme
    yazılımları ile bilinen üretken yapay zeka araçlarının izini arar.
    Metadata izi bulunmaması, görüntünün orijinal olduğunu kanıtlamaz.

    Args:
        image_path: Analiz edilecek görüntü dosyasının yolu.

    Returns:
        Boyut, format, EXIF, ek metadata, bulunan yazılım izleri ve kısa
        bir özet içeren sözlük. Dosya okunamazsa success=False döner.
    """
    try:
        if not image_path or not os.path.isfile(image_path):
            return _error(f"Görüntü dosyası bulunamadı: {image_path}")

        with Image.open(image_path) as image:
            width, height = image.size
            image_format = image.format
            image_mode = image.mode
            exif_data = _collect_exif(image)
            extra_info = _collect_info(image)

        searchable = " ".join(
            list(exif_data.values()) + list(extra_info.values())
        ).lower()
        editor_hits = sorted(
            {label for term, label in _EDITOR_TERMS.items() if term in searchable}
        )
        ai_hits = sorted(
            {label for term, label in _AI_TERMS.items() if term in searchable}
        )
        software_value = exif_data.get("Software") or extra_info.get("Software")

        if editor_hits or ai_hits or software_value:
            parts: list[str] = []
            if software_value:
                parts.append(f"Software alanı: {software_value}")
            if editor_hits:
                parts.append("Düzenleme yazılımı izi: " + ", ".join(editor_hits))
            if ai_hits:
                parts.append("Yapay zeka aracı izi: " + ", ".join(ai_hits))
            summary = ". ".join(parts) + "."
        elif not exif_data and not extra_info:
            summary = (
                "EXIF veya ek metadata bulunamadı. Bu durum ekran görüntüsü, "
                "yeniden dışa aktarma ya da bazı yapay zeka çıktılarında sık görülür."
            )
        else:
            summary = "Bilinen Photoshop veya yapay zeka yazılım izi bulunamadı."

        return {
            "success": True,
            "width": width,
            "height": height,
            "format": image_format,
            "mode": image_mode,
            "exif": exif_data,
            "extra_metadata": extra_info,
            "software_value": software_value,
            "editor_traces": editor_hits,
            "ai_traces": ai_hits,
            "software_trace_found": bool(editor_hits or ai_hits or software_value),
            "summary": summary,
        }
    except Exception as exc:
        return _error(f"Metadata okunamadı: {exc}")


def perform_ela(image_path: str, quality: int = 90) -> dict[str, Any]:
    """Error Level Analysis (ELA) ile yeniden sıkıştırma farkını hesaplar.

    Görüntü geçici bir JPEG dosyasına verilen kalitede kaydedilir, ardından
    orijinal RGB pikselleriyle mutlak fark alınır. Ortalama ve maksimum fark
    ham piksel değerleri üzerinden hesaplanır. Görselleştirme için fark
    görüntüsü 8 bite ölçeklenip "temp_ela.png" olarak kaydedilir.

    Args:
        image_path: Analiz edilecek görüntü dosyasının yolu.
        quality: Geçici JPEG kaydının kalitesi (1-100). Varsayılan 90.

    Returns:
        Ortalama fark, maksimum fark, ELA görselinin yolu ve kısa bir özet
        içeren sözlük. Hata durumunda success=False döner.
    """
    temp_path = ""
    try:
        if not image_path or not os.path.isfile(image_path):
            return _error(f"Görüntü dosyası bulunamadı: {image_path}")
        if not isinstance(quality, int) or not 1 <= quality <= 100:
            return _error("quality değeri 1 ile 100 arasında bir tam sayı olmalı.")

        with Image.open(image_path) as source:
            original = source.convert("RGB")

        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        original.save(temp_path, format="JPEG", quality=quality)

        with Image.open(temp_path) as recompressed_image:
            recompressed = recompressed_image.convert("RGB")

        original_arr = np.asarray(original, dtype=np.int16)
        recompressed_arr = np.asarray(recompressed, dtype=np.int16)
        if original_arr.shape != recompressed_arr.shape:
            return _error("Yeniden sıkıştırılan görüntünün boyutu orijinalle eşleşmiyor.")

        difference = np.abs(original_arr - recompressed_arr)
        mean_difference = float(difference.mean())
        max_difference = float(difference.max())

        # Ham fark çoğu görüntüde çok koyu kalır; kaydedilen görsel büyütülür.
        scale = 255.0 / max(max_difference, 1.0)
        ela_visual = np.clip(difference.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        ela_path = "temp_ela.png"
        Image.fromarray(ela_visual, mode="RGB").save(ela_path)

        if mean_difference >= 8.0:
            level = "yüksek"
        elif mean_difference >= 3.0:
            level = "orta"
        else:
            level = "düşük"

        return {
            "success": True,
            "quality": quality,
            "mean_difference": round(mean_difference, 4),
            "max_difference": max_difference,
            "ela_image_path": ela_path,
            "summary": (
                f"ELA ortalama fark {mean_difference:.2f}, maksimum fark "
                f"{max_difference:.0f} ({level} seviye, JPEG kalitesi {quality}). "
                "Yerel parlak bölgeler, çevresinden farklı sıkıştırılmış alanları gösterebilir."
            ),
        }
    except Exception as exc:
        return _error(f"ELA hesaplanamadı: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def analyze_frequency(image_path: str) -> dict[str, Any]:
    """Gri tonlamalı görüntünün 2D FFT spektrumunu ve yüksek frekans oranını çıkarır.

    Spektrum merkeze kaydırılır. Merkezdeki düşük frekans diskinin dışındaki
    enerji, toplam enerjiye bölünerek yüksek frekans enerji oranı bulunur.
    Logaritmik genlik spektrumu "temp_fft.png" olarak kaydedilir.

    Args:
        image_path: Analiz edilecek görüntü dosyasının yolu.

    Returns:
        Yüksek frekans enerji oranı, spektrum görselinin yolu ve kısa bir
        özet içeren sözlük. Hata durumunda success=False döner.
    """
    try:
        if not image_path or not os.path.isfile(image_path):
            return _error(f"Görüntü dosyası bulunamadı: {image_path}")

        # Windows'ta Unicode yollarda cv2.imread başarısız olabildiği için
        # dosya baytları NumPy ile okunup OpenCV ile çözülür.
        file_bytes = np.fromfile(image_path, dtype=np.uint8)
        gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return _error("Görüntü OpenCV ile gri tonlamaya çevrilemedi.")

        spectrum = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
        magnitude = np.abs(spectrum)

        height, width = magnitude.shape
        center_y, center_x = height // 2, width // 2
        # Merkez diski düşük frekans kabul edilir; yarıçap kısa kenarın 1/8'idir.
        radius = max(min(height, width) // 8, 1)
        y_grid, x_grid = np.ogrid[:height, :width]
        low_frequency_mask = (y_grid - center_y) ** 2 + (x_grid - center_x) ** 2 <= radius ** 2

        energy = np.square(magnitude, dtype=np.float64)
        total_energy = float(energy.sum())
        if total_energy <= 0.0:
            return _error("Frekans enerjisi hesaplanamadı; görüntü boş olabilir.")

        low_energy = float(energy[low_frequency_mask].sum())
        high_ratio = (total_energy - low_energy) / total_energy

        log_magnitude = np.log1p(magnitude)
        spectrum_visual = cv2.normalize(
            log_magnitude, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        spectrum_path = "temp_fft.png"
        if not cv2.imwrite(spectrum_path, spectrum_visual):
            return _error("FFT spektrum görseli kaydedilemedi.")

        if high_ratio >= 0.35:
            level = "yüksek"
        elif high_ratio >= 0.15:
            level = "orta"
        else:
            level = "düşük"

        return {
            "success": True,
            "width": int(width),
            "height": int(height),
            "low_frequency_radius_px": int(radius),
            "high_frequency_energy_ratio": round(float(high_ratio), 6),
            "spectrum_image_path": spectrum_path,
            "summary": (
                f"Yüksek frekans enerji oranı {high_ratio:.4f} ({level} seviye). "
                "Düzenli ızgara veya halka desenleri, sentetik üretim ya da ağır "
                "sıkıştırmanın frekans izi olabilir."
            ),
        }
    except Exception as exc:
        return _error(f"Frekans analizi yapılamadı: {exc}")

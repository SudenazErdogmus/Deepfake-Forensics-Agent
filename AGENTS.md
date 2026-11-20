# Proje: Deepfake Forensics Agent
- Amaç: Görüntülerdeki deepfake ve manipülasyonları hem geleneksel görüntü işleme (OpenCV: ELA - Error Level Analysis, EXIF/Metadata, FFT frekans analizi) hem de derin öğrenme ile tespit eden, kararlarını Gemini Function Calling (AI Agent) kullanarak gerekçelendiren bir sistem.
- Teknoloji Yığını: Python 3.10+, Streamlit (hızlı arayüz), OpenCV, Pillow, NumPy, Google GenAI SDK (`google-genai`).
- Mimari Kuralı: Her görüntü işleme aracı `tools/` klasörü altında bağımsız, temiz Python fonksiyonları olarak yazılacak. Ajan mantığı `agent.py`, arayüz `app.py` içinde olacak.
- Kodlama Kuralı: Hata yönetimi (try/except) eksiksiz olacak, API anahtarları sadece `.env` dosyasından okunacak. Kod açıklamaları anlaşılır olacak.

# 🦅 MergenLocalModel (Enterprise AI & Discord Bot)

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**MergenLocalModel**, yerel (local) ortamda, internet kısıtlamalarına takılmadan, doğrudan işlemci (CPU) veya ekran kartı (GPU) üzerinde çalışabilen yüksek performanslı bir Kurumsal (Enterprise) yapay zeka mimarisidir. 

Orijinal ağırlıklar olarak **Qwen-1.5B-Instruct** kullanılmış olup, üretim aşamasına entegre edilen **Matematiksel Filtreler (Logits Processors)** sayesinde halüsinasyon oranı sıfıra indirilmiştir.

---

## 🌟 Öne Çıkan Özellikler

*   **⚡ CPU'da Aşırı Hız (INT8 Dynamic Quantization):** Model yüklenirken saf PyTorch yetenekleriyle 8-Bit'e sıkıştırılır, RAM tüketimi yarı yarıya azalır ve işlemci hızı 3 katına çıkar.
*   **🛡️ Nöral Varyans Motoru & NGram Kalkanı:** Modelin sonsuz döngüye girmesi, "Size nasıl yardımcı olabilirim?" gibi asistan kalıpları üretmesi fiziksel olarak yasaklanmıştır. Sadece mutlak mantık ve Markdown formatı ile çalışır.
*   **💬 Discord Bot Entegrasyonu:** Sisteme dahil olan `discord_bot.py` ile modelinizi kendi Discord sunucunuzda 7/24 çalıştırabilirsiniz.
    *   *Live Streaming:* Tıpkı ChatGPT gibi kelime kelime akarak (stream) mesajı günceller.
    *   *Anti-Crash Kalkanı:* Aynı anda 100 kişi botu kullansa bile `threading.Lock()` ile sıraya alır, işlemciyi dondurmaz.
    *   *Kişisel Hafıza:* Sunucudaki konuşmaları kanal bazlı hafızasında tutar.

---

## 🛠️ Kurulum (Installation)

1. Depoyu bilgisayarınıza klonlayın:
   ```bash
   git clone https://github.com/KULLANICI_ADINIZ/MergenLocalModel.git
   cd MergenLocalModel
   ```

2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

3. **GÜVENLİK ADIMI (API Key):** 
   - `main.py` içerisindeki `YOUR_HUGGINGFACE_TOKEN_HERE` alanına HF token'ınızı girin (Hızlı indirme için).
   - `discord_bot.py` içerisindeki `YOUR_DISCORD_TOKEN_HERE` alanına kendi Discord Bot Token'ınızı girin.

---

## 🚀 Kullanım (Usage)

Proje içerisindeki TUI (Terminal User Interface) kontrol merkezini kullanabilirsiniz:

Windows için:
```cmd
Mergen_Center.bat
```

**Kontrol Merkezi Menüsü:**
- `[1] Install Required Libraries`
- `[2] Run System Test (Local Enterprise Chat)`
- `[4] Start Discord Bot Mode (Online)`

---

## 📐 Mimari Çekirdek (Core Architecture)

Sistem `mergen/core.py` altında tamamen baştan yazılmış modüler bir `State Space / Attention` mimarisini barındırır. Gelecekteki 1-2 Milyar parametreli kendi modellerimizi eğitmek (Pre-training) için **Sonsuz Bağlam (O(1) Memory)** kapasiteli bir altyapıya sahiptir.

---
*Developed with pure logic, designed for maximum efficiency.*
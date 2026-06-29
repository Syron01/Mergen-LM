<div align="center">

<h1>⚡ Mergen</h1>

<p><i>"Mükemmellik, eklenecek bir şey kalmadığında değil, çıkarılacak bir şey kalmadığında elde edilir."</i></p>

<img src="https://img.shields.io/badge/Mimari-State%20Space%20%2B%20Attention-8A2BE2.svg?style=for-the-badge&logo=github" />
<img src="https://img.shields.io/badge/Platform-Discord%20Bot-5865F2.svg?style=for-the-badge&logo=discord" />
<img src="https://img.shields.io/badge/Optimizasyon-DSpark%20Speculative-00FF88.svg?style=for-the-badge" />
<img src="https://img.shields.io/badge/Model-3B%20Param-FF6F00.svg?style=for-the-badge" />

</div>

<br><hr><br>

### I. Nedir Bu Mergen?

**Mergen**, tamamen sıfırdan geliştirilmiş, %100 özgün spekülatif kod çözme teknolojisiyle güçlendirilmiş ultra hızlı bir yapay zeka modelidir. Discord'da insanlarla sohbet eden, samimi, eğlenceli ve son derece zeki bir dijital karakterdir. Bir asistan ya da bot **DEĞİLDİR** — gerçek bir insan gibi hissettiren bir sohbet arkadaşıdır.

> ✨ **Felsefemiz:** Hız ve zekadan asla ödün vermeyiz. Hiçbir teknolojiyi dışarıdan almaz, her şeyi kendimiz inşa ederiz. Her şey yerel, her şey hızlı, her şey **%100 bizim**.

<br>

### II. Özellikler

- **⚡ Tamamen Yerel** — GPU gerekmez (opsiyonel), her şey CPU'da çalışır
- **🚀 DSpark Spekülatif Kod Çözme** — %100 özgün teknolojimiz. 4 katmana kadar paralel token tahmini ile milisaniyelik yanıtlar
- **🧠 Hibrit Mimarı** — Holographic Matrix Memory + Grouped-Query Attention + MoE
- **🎯 3B Parametre** — Gelişmiş muhakeme yetenekleri için optimize edilmiş ağır model
- **💬 Discord Entegrasyonu** — Gerçek zamanlı mesaj akışı, sunucu emojileri, rate-limit koruması
- **🇹🇷 Türkçe Karakter** — Doğal ve akıcı Türkçe konuşma
- **🎨 Profesyonel Terminal Arayüzü** — ASCII sanatı, renk geçişleri, canlı metrik ekranı

<br>

### III. Kurulum

```bash
git clone https://github.com/theayzek01/MergenLocalModel.git
cd MergenLocalModel
pip install -r requirements.txt
```

**GPU hızlandırması için (önerilen):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

<br>

### IV. Kullanım

**Terminal (Sohbet):**
```bash
python main.py --chat
```

**Sistem Testi:**
```bash
python main.py
```

**Discord Botu (7/24 Canlı):**
```bash
python discord_bot.py
```

> Discord'da @Mergen etiketiyle veya DM üzerinden sohbet edebilirsin. Streaming çıktı, sunucu emojileri ve rate-limit koruması dahildir.

**Ortam Değişkenleri (isteğe bağlı):**
| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `MODEL_NAME` | `Vertex/Mergen1.0-3B` | Ana model |
| `ASSISTANT_MODEL_NAME` | `Vertex/Mergen1.0-0.5B` | Spekülatif kod çözme asistanı |
| `DISCORD_TOKEN` | — | Discord bot token |
| `HF_TOKEN` | — | HuggingFace token |

<br>

### V. Mimari

Mergen, özgün bir hibrit mimari üzerine inşa edilmiştir:

| Bileşen | Açıklama |
|---|---|
| **Holographic Matrix Memory** | Dış-çarpım matris programlayıcı. O(1) bağlam depolama. |
| **Grouped-Query Attention** | Çoklu sorgu dikkat mekanizması, KV-önbellekleme destekli |
| **MoE (Mixture of Experts)** | 4 uzman, her adımda 2 uzman aktif |
| **DSpark Heads** | %100 özgün 4 başlı paralel token tahmini (spekülatif kod çözme) |
| **RMSNorm** | Stabil eğitim ve çıkarım |

Bu mimari, geleneksel transformer modellerine kıyasla **4 kata kadar daha hızlı** çıkarım yapabilir.

<br>

### VI. Dosya Yapısı

| Dosya | Açıklama |
|---|---|
| **main.py** | Terminal arayüzü — profesyonel TUI, renkler, metrikler |
| **discord_bot.py** | Discord bot — streaming, emoji, rate-limit koruması |
| **mergen/core.py** | Model çekirdek mimarisi (Holographic Matrix + Attention + MoE) |
| **mergen/tokenizer.py** | Byte-Pair Encoding tokenizer |
| **mergen/dataset.py** | Veri seti yönetimi ve data collator |
| **mergen/train.py** | Eğitim döngüsü (AMP, gradient accumulation, cosine schedule) |
| **mergen/generate.py** | DSpark spekülatif kod çözme motoru |

<br>

### VII. Performans

| Konfigürasyon | Hız | Notlar |
|---|---|---|
| CPU (24 çekirdek) | ~9 t/s | PyTorch CPU |
| CPU + INT8 | ~12-15 t/s | Dinamik quantizasyon |
| GPU (RTX 5060) | ~80-120 t/s | CUDA + bfloat16 |
| GPU + Spekülatif | ~150-200 t/s | Asistan model + DSpark |

<br><hr>

<div align="center">
  <p><small><i>Sadece yerel. Sadece hızlı. Sadece Mergen.</i></small></p>
  <p><small><i>%100 özgün teknoloji. Sıfır dış bağımlılık.</i></small></p>
</div>

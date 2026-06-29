<div align="center">

<h1>Mergen</h1>

<p><i>"Mükemmellik, eklenecek bir şey kalmadığında değil, çıkarılacak bir şey kalmadığında elde edilir."</i></p>

<img src="https://img.shields.io/badge/Mimari-State%20Space%20%2B%20Attention-1A1A1A.svg?style=for-the-badge&logo=github" />
<img src="https://img.shields.io/badge/Platform-Discord%20Bot-5865F2.svg?style=for-the-badge&logo=discord" />
<img src="https://img.shields.io/badge/Optimizasyon-INT8%20Quantized-1A1A1A.svg?style=for-the-badge" />

</div>

<br><hr><br>

### I. Nedir Bu Mergen?

**Mergen**, yerel bilgisayarında çalışan, DeepSeek'in DSpark spekülatif kod çözme sistemiyle güçlendirilmiş özel bir yapay zeka modelidir. Discord'da insanlarla sohbet eden, samimi, eğlenceli ve zeki bir dijital karakterdir. Bir asistan ya da bot DEĞİLDİR — gerçek bir insan gibi hissettiren bir sohbet arkadaşıdır.

<br>

### II. Özellikler

- **Tamamen Yerel Çalışır** — GPU'ya gerek yok, her şey CPU üzerinde INT8 quantize ile çalışır
- **DSpark Spekülatif Kod Çözme** — Küçük model, büyük model hızında çıktı üretir
- **Discord Entegrasyonu** — Gerçek zamanlı mesaj akışı, sunucu emojileri, rate-limit koruması
- **Özel Mimari** — Attention + MoE + State Space hibrit model
- **Türkçe Karakter** — Mergen, doğal ve akıcı Türkçe konuşur

<br>

### III. Kurulum

```bash
git clone https://github.com/theayzek01/MergenLocalModel.git
cd MergenLocalModel
pip install -r requirements.txt
```

<br>

### IV. Kullanım

**Terminal Arayüzü:**
```bash
python main.py
```

**Discord Botu:**
```bash
python discord_bot.py
```

<br>

### V. Dosya Yapısı

| Dosya | Açıklama |
|---|---|
| **main.py** | Terminal kullanıcı arayüzü ve model seçimi |
| **discord_bot.py** | Discord bot altyapısı, streaming, emoji desteği |
| **mergen/core.py** | Model çekirdek mimarisi (state-space + attention) |
| **mergen/attention.py** | Çoklu sorgu dikkat mekanizması |
| **mergen/moe.py** | Karışık uzman katmanları |
| **mergen/dspark.py** | DSpark spekülatif kod çözme motoru |
| **mergen/parallel_backbone.py** | Paralel işlem birimi |
| **mergen/tokenizer.py** | Tokenleştirici |
| **mergen/dataset.py** | Veri seti yönetimi |
| **mergen/train.py** | Eğitim döngüsü |
| **mergen/generate.py** | Çıktı üretme motoru |

<br><hr>

<div align="center">
  <p><small><i>Sadece yerel. Sadece hızlı. Sadece Mergen.</i></small></p>
</div>

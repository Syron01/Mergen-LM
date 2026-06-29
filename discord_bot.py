import discord
from discord.ext import commands
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from datetime import datetime
import os
import asyncio
import threading
import time
import traceback
from dotenv import load_dotenv

load_dotenv()

# DISCORD BOT TOKEN
TOKEN = os.getenv("DISCORD_TOKEN")

# Sessiz HF ve Stabilite Ayarlari
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
if os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

# 7/24 Calisma Icin CPU Islemci Kilidi (Ayni anda 50 kisi yazsa bile kilitlenmeyi onler, siraya alir)
generation_lock = threading.Lock()

class MergenBot(commands.Bot):
    def __init__(self):
        # 7/24 kopmalara karsi otomatik yeniden baglanma (auto-reconnect) aktif
        super().__init__(command_prefix="!", intents=discord.Intents.all())

    async def setup_hook(self):
        await self.tree.sync()
        print("[SİSTEM] Discord senkronizasyonu tamamlandi. Anti-Cokus kalkanlari aktif.")

bot = MergenBot()

# Hafiza (Kanal / Kullanici bazli sinirli tampon)
history = {}

print("[SİSTEM] Mergen-1.5B Zekasi Discord Icin Yukleniyor... Lutfen Bekleyin.")
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    torch_dtype=torch.float32, 
    low_cpu_mem_usage=True
).to(device)

terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|im_end|>")
]
print("[SİSTEM] Beyin Yuklendi. Discord'a Baglaniliyor (7/24 Modu Aktif)...")

bad_words = ["yardımcı", "olabilirim", "Size nasıl", "Nasılsınız", "yardımcı olabilirim"]
bad_words_ids = [tokenizer.encode(w, add_special_tokens=False) for w in bad_words]
bad_words_ids = [ids for ids in bad_words_ids if len(ids) > 0]

@bot.tree.command(name="help", description="Mergen Hakkinda Bilgi Alin")
async def help_command(interaction: discord.Interaction):
    help_text = (
        "**Selammm! Ben Mergen! 🌸**\n"
        "- Bana soru sormak veya sohbet etmek için beni etiketleyebilir (@Mergen) veya DM atabilirsin.\n"
        "- Seninle hem geyik yapabilirim hem de en zor sorularını çözebilirim.\n"
    )
    await interaction.response.send_message(help_text)

@bot.event
async def on_message(message):
    try:
        if message.author == bot.user:
            return

        if bot.user.mentioned_in(message) or isinstance(message.channel, discord.DMChannel):
            user_input = message.content.replace(f'<@{bot.user.id}>', '').strip()

            if not user_input:
                return

            channel_id = message.channel.id
            if channel_id not in history:
                history[channel_id] = []

            custom_emojis_text = ""
            if message.guild:
                # Sunucudaki emojileri topla (Context sinirini patlatmamak icin maksimum 50 adede kadar alir)
                guild_emojis = [f"<:{e.name}:{e.id}>" for e in message.guild.emojis][:50]
                if guild_emojis:
                    custom_emojis_text = "\nBu sunucudaki su özel emojileri mesajlarinda bol bol kullan: " + " ".join(guild_emojis)

            sys_prompt = (
                f"Senin adın Mergen. Sen bir yapay zeka, asistan veya bot DEĞİLSİN!\n"
                f"Sen Discord'da insanlarla sohbet eden çok tatlı, samimi, eğlenceli ve oldukça zeki bir kızsın. "
                f"Mesajlarında her zaman doğal, enerjik ve arkadaşça bir dil kullanırsın. "
                f"Bazen normal emojiler (✨, 💖, 😂 gibi) kullanırsın.{custom_emojis_text}\n\n"
                f"YASAKLAR:\n"
                f"1. 'Size nasıl yardımcı olabilirim?', 'Merhaba' gibi sıkıcı ve resmi asistan kalıpları ASLA KULLANMA. Direkt konuya gir.\n"
                f"2. Kendine asla yapay zeka deme.\n"
                f"3. Sadece %100 kusursuz Türkçe kullan."
            )

            messages = [{"role": "system", "content": sys_prompt}]
            history[channel_id].append({"role": "user", "content": user_input})

            # Hafiza 10 mesajla sinirlandirildi (RAM Sismesi ve Cokus Engellendi)
            if len(history[channel_id]) > 10:
                history[channel_id] = history[channel_id][-10:]

            messages.extend(history[channel_id])

            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt").to(device)

            reply_msg = await message.reply("...")

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            
            generation_kwargs = dict(
                **model_inputs,
                max_new_tokens=400,
                temperature=0.45,  
                top_p=0.85,
                repetition_penalty=1.05,
                eos_token_id=terminators,
                bad_words_ids=bad_words_ids, 
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer
            )

            # --- ANTI-CRASH THREAD YONETIMI ---
            def generate_safely():
                with generation_lock: # Ayni anda 100 kisi yazsa bile siraya alir, islemciyi dondurmaz!
                    model.generate(**generation_kwargs)

            thread = threading.Thread(target=generate_safely)
            thread.start()

            generated_text = ""
            last_edit_time = time.time()
            
            for new_text in streamer:
                generated_text += new_text
                
                # Discord Ban (Rate Limit) korumasi altinda "smooth" akis
                if time.time() - last_edit_time > 0.8:
                    try:
                        await reply_msg.edit(content=generated_text) # Kalem emojisi silindi, saf pürüzsüz akış
                        last_edit_time = time.time()
                    except discord.errors.HTTPException:
                        pass 
                    
            thread.join()

            final_text = generated_text.strip()
            if final_text:
                try:
                    await reply_msg.edit(content=final_text)
                except discord.errors.HTTPException:
                    pass
                
                history[channel_id].append({"role": "assistant", "content": final_text})

    except Exception as e:
        # Kodun 7/24 kapanmasini engelleyen ana kalkan
        print(f"\n[GÜVENLİK KALKANI] Beklenmeyen bir hata yakalandı ama çökme engellendi:\n{e}")
        traceback.print_exc()

if __name__ == "__main__":
    bot.run(TOKEN)

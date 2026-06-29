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

TOKEN = os.getenv("DISCORD_TOKEN")

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
if os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

generation_lock = threading.Lock()
history = {}

has_gpu = False
try:
    import subprocess
    res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0:
        has_gpu = True
except Exception:
    pass

if has_gpu and not torch.cuda.is_available():
    print("[DİKKAT] NVIDIA GPU var fakat PyTorch CPU sürümü yüklü!")
    print("pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall\n")

model_name = os.getenv("MODEL_NAME", "Vertex/Mergen1.0-3B")
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[SİSTEM] Mergen ({model_name}) yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

if device == "cuda":
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    print(f"[SİSTEM] CUDA aktif. Precision: {torch_dtype}")
else:
    torch_dtype = torch.float32
    print("[SİSTEM] CPU aktif. Float32 precision.")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True,
    attn_implementation="flash_attention_2"
).to(device)

assistant_model_name = os.getenv("ASSISTANT_MODEL_NAME", "Vertex/Mergen1.0-0.5B")
assistant_model = None
if assistant_model_name and assistant_model_name.lower() != "none":
    try:
        assistant_model = AutoModelForCausalLM.from_pretrained(
            assistant_model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2"
        ).to(device)
        print("[SİSTEM] Spekülatif decoding asistanı yüklendi.")
    except Exception as e:
        print(f"[UYARI] Asistan yüklenemedi: {e}")

terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|im_end|>")
]

bad_words = ["yardımcı", "olabilirim", "Size nasıl", "Nasılsınız", "yardımcı olabilirim"]
bad_words_ids = [ids for ids in [tokenizer.encode(w, add_special_tokens=False) for w in bad_words] if len(ids) > 0]

class MergenBot(commands.Bot):
    def __init__(self):
        super().__init__(command_prefix="!", intents=discord.Intents.all())

    async def setup_hook(self):
        await self.tree.sync()
        print("[SİSTEM] Discord senkronize edildi.")

bot = MergenBot()

@bot.tree.command(name="help", description="Mergen Hakkinda Bilgi Alin")
async def help_command(interaction: discord.Interaction):
    await interaction.response.send_message(
        "**Selammm! Ben Mergen!** \n"
        "- @Mergen ile etiketle veya DM at.\n"
        "- Her konuda sohbet edebilirim!"
    )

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
                guild_emojis = [f"<:{e.name}:{e.id}>" for e in message.guild.emojis][:50]
                if guild_emojis:
                    custom_emojis_text = "\nSunucu emojileri: " + " ".join(guild_emojis)

            sys_prompt = (
                f"Senin adın Mergen. Discord'da insanlarla sohbet eden samimi, eğlenceli ve zeki bir kızsın. "
                f"Asla yapay zeka veya bot olduğunu söyleme. Doğal ve arkadaşça konuş. "
                f"Bol bol emoji kullan.{custom_emojis_text}\n\n"
                f"YASAKLAR:\n"
                f"1. 'Size nasıl yardımcı olabilirim?' gibi resmi asistan kalıpları yasak.\n"
                f"2. Kendine asla yapay zeka deme.\n"
                f"3. Sadece kusursuz Türkçe kullan."
            )

            messages = [{"role": "system", "content": sys_prompt}]
            history[channel_id].append({"role": "user", "content": user_input})

            if len(history[channel_id]) > 10:
                history[channel_id] = history[channel_id][-10:]

            messages.extend(history[channel_id])

            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt").to(device)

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
            if assistant_model is not None:
                generation_kwargs["assistant_model"] = assistant_model

            def generate_safely():
                with generation_lock:
                    model.generate(**generation_kwargs)

            async with message.channel.typing():
                thread = threading.Thread(target=generate_safely)
                thread.start()

                generated_text = ""
                reply_msg = None
                last_edit_time = time.time()

                for new_text in streamer:
                    generated_text += new_text

                    if not reply_msg and len(generated_text.strip()) > 10:
                        try:
                            reply_msg = await message.reply(generated_text)
                            last_edit_time = time.time()
                        except discord.errors.HTTPException:
                            pass
                    elif reply_msg and time.time() - last_edit_time > 1.2:
                        try:
                            await reply_msg.edit(content=generated_text)
                            last_edit_time = time.time()
                        except discord.errors.HTTPException:
                            pass

                thread.join()

                final_text = generated_text.strip()
                if final_text:
                    if not reply_msg:
                        try:
                            reply_msg = await message.reply(final_text)
                        except discord.errors.HTTPException:
                            pass
                    else:
                        try:
                            await reply_msg.edit(content=final_text)
                        except discord.errors.HTTPException:
                            pass

                history[channel_id].append({"role": "assistant", "content": final_text})

    except Exception as e:
        print(f"[GÜVENLİK KALKANI] Hata: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    bot.run(TOKEN)

import os
import sys
import torch
import threading
import time
import logging
from datetime import datetime

from mergen.core import Mergen1B, MergenConfig
from mergen.tokenizer import MergenTokenizer
from mergen.dataset import get_dataloader, stream_wikipedia_dataset
from mergen.train import train_mergen
from mergen.generate import generate_dspark

os.system('') if os.name == 'nt' else None

from dotenv import load_dotenv

load_dotenv()

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
if os.getenv("HF_TOKEN"):
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
import warnings
warnings.filterwarnings("ignore")

torch.set_num_threads(os.cpu_count())
torch.set_float32_matmul_precision('high')

# ── Professional Color Palette ──────────────────────────────────────────────
class Style:
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    RESET = "\033[0m"

    # Foreground
    FG_BLACK = "\033[30m"
    FG_RED = "\033[31m"
    FG_GREEN = "\033[32m"
    FG_YELLOW = "\033[33m"
    FG_BLUE = "\033[34m"
    FG_MAGENTA = "\033[35m"
    FG_CYAN = "\033[36m"
    FG_WHITE = "\033[37m"
    FG_BRIGHT_BLACK = "\033[90m"
    FG_BRIGHT_RED = "\033[91m"
    FG_BRIGHT_GREEN = "\033[92m"
    FG_BRIGHT_YELLOW = "\033[93m"
    FG_BRIGHT_BLUE = "\033[94m"
    FG_BRIGHT_MAGENTA = "\033[95m"
    FG_BRIGHT_CYAN = "\033[96m"
    FG_BRIGHT_WHITE = "\033[97m"

    # Background
    BG_BLACK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"
    BG_WHITE = "\033[47m"
    BG_BRIGHT_BLACK = "\033[100m"
    BG_BRIGHT_RED = "\033[101m"
    BG_BRIGHT_GREEN = "\033[102m"
    BG_BRIGHT_YELLOW = "\033[103m"
    BG_BRIGHT_BLUE = "\033[104m"
    BG_BRIGHT_MAGENTA = "\033[105m"
    BG_BRIGHT_CYAN = "\033[106m"
    BG_BRIGHT_WHITE = "\033[107m"

    # Box drawing
    H = "\u2500"
    V = "\u2502"
    TL = "\u250c"
    TR = "\u2510"
    BL = "\u2514"
    BR = "\u2518"
    TM = "\u252c"
    BM = "\u2534"
    LM = "\u251c"
    RM = "\u2524"
    MM = "\u253c"

def c(text, fg=None, bg=None, bold=False):
    codes = []
    if bold: codes.append(Style.BOLD)
    if fg: codes.append(fg)
    if bg: codes.append(bg)
    return "".join(codes) + text + Style.RESET if codes else text

def box(title, width=72):
    pad = width - len(title) - 4
    lp = pad // 2
    rp = pad - lp
    return (c(f"{Style.TL}{Style.H*(width-1)}", fg=Style.FG_BRIGHT_CYAN) + "\n"
            + c(f"{Style.V}", fg=Style.FG_BRIGHT_CYAN) + c(" "*(lp-1) + title + " "*(rp-1), fg=Style.FG_BRIGHT_WHITE, bold=True) + c(f" {Style.V}", fg=Style.FG_BRIGHT_CYAN) + "\n"
            + c(f"{Style.BL}{Style.H*(width-1)}", fg=Style.FG_BRIGHT_CYAN))

def gradient_text(text, colors):
    out = ""
    for i, ch in enumerate(text):
        out += c(ch, fg=colors[min(i, len(colors)-1)])
    return out

LOGO = c(r"""
    __  ___  _____  ____   _____  _   _  _   _
   |  \/  | |  ___||  _ \ |_   _|| \ | || \ | |
   | |\/| | | |_   | |_) |  | |  |  \| ||  \| |
   | |  | | |  _|  |  _ <   | |  | |\  || |\  |
   |_|  |_| |_|    |_| \_\  |_|  |_| \_||_| \_|
""", fg=Style.FG_BRIGHT_CYAN, bold=True)

SEPARATOR = c(f"{Style.LM}{Style.H*76}{Style.RM}", fg=Style.FG_BRIGHT_BLACK)

def show_splash():
    os.system('cls' if os.name == 'nt' else 'clear')
    print()
    for line in LOGO.split("\n"):
        print(c(" " * 8, fg=Style.FG_BRIGHT_BLACK) + line + Style.RESET)
    print()
    print(c(" " * 18, fg=Style.FG_BRIGHT_BLACK) + c("▸ ENTERPRISE NEURAL INTERFACE ◂", fg=Style.FG_BRIGHT_WHITE, bold=True))
    print(c(" " * 12, fg=Style.FG_BRIGHT_BLACK) + c("───  ultralocal · ultraintelligent · ultra fast  ───", fg=Style.FG_BRIGHT_BLACK, bold=False))
    print()
    print(SEPARATOR)
    print()

def status_bar(msg, color=Style.FG_BRIGHT_CYAN):
    sys.stdout.write(f"\r{c(' ■ ', fg=Style.FG_BRIGHT_BLACK)}{c(msg, fg=color)}")
    sys.stdout.flush()

def run_test():
    show_splash()
    print(c("  ⚡ SYSTEM TEST SEQUENCE INITIALIZED", fg=Style.FG_BRIGHT_YELLOW, bold=True))
    print(c(f"  {Style.H*60}", fg=Style.FG_BRIGHT_BLACK))
    print()

    config = MergenConfig(
        vocab_size=1000,
        d_model=64,
        n_layers=2,
        state_dim=16,
        dspark_tokens=4
    )
    model = Mergen1B(config)
    print(c(f"  ✓ Test modeli oluşturuldu", fg=Style.FG_BRIGHT_GREEN))

    tokenizer = MergenTokenizer(vocab_size=1000)
    texts = [
        "mergen yapay zeka mimarisidir",
        "bu bir test cumlesidir ve model egitilecektir",
        "mergen cok hizli milisaniyeler icinde cevap verir",
        "mergen harika calisiyor ve akillidir"
    ]
    tokenizer.train_from_iterator(texts)

    test_file = "test_data.txt"
    with open(test_file, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t + "\n")

    dataloader = get_dataloader(test_file, tokenizer, batch_size=2, seq_len=16)

    print(c(f"  ✓ Tokenizer ve data hazır", fg=Style.FG_BRIGHT_GREEN))

    train_mergen(model, dataloader, epochs=1, lr=1e-3)

    print()
    prompt = "mergen"
    generated_text = generate_dspark(model, tokenizer, prompt, max_new_tokens=10, temperature=0.7)
    print(c(f"  ├─ Prompt : ", fg=Style.FG_BRIGHT_BLACK) + c(prompt, fg=Style.FG_BRIGHT_WHITE))
    print(c(f"  └─ Output : ", fg=Style.FG_BRIGHT_BLACK) + c(generated_text, fg=Style.FG_BRIGHT_CYAN))
    print()
    print(c(f"  {Style.H*60}", fg=Style.FG_BRIGHT_BLACK))
    print(c(f"  ✓ TEST SEQUENCE COMPLETE", fg=Style.FG_BRIGHT_GREEN, bold=True))

def interactive_chat():
    show_splash()
    print(c("  ⚡ INITIALIZING CHAT INTERFACE", fg=Style.FG_BRIGHT_CYAN, bold=True))
    print(c(f"  {Style.H*60}", fg=Style.FG_BRIGHT_BLACK))
    print()

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
        import transformers
        transformers.logging.set_verbosity_error()
    except ImportError:
        print(c("  ✗ 'transformers' library missing. Install requirements.", fg=Style.FG_BRIGHT_RED, bold=True))
        return

    has_gpu = False
    try:
        import subprocess
        res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0:
            has_gpu = True
    except Exception:
        pass

    if has_gpu and not torch.cuda.is_available():
        print(c("  ⚠ NVIDIA GPU detected but PyTorch CPU-only is installed!", fg=Style.FG_BRIGHT_YELLOW, bold=True))
        print(c("  ⚠ Install CUDA PyTorch for 10-15x speedup:", fg=Style.FG_BRIGHT_YELLOW))
        print(c("  ⚠ pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall", fg=Style.FG_BRIGHT_YELLOW))
        print()

    model_name = os.getenv("MODEL_NAME", "Vertex/Mergen1.0-3B")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    else:
        torch_dtype = torch.float32

    status_bar(f"Loading {model_name}...")
    download_active = True
    def show_spinner():
        chars = ['▰', '▱', '▰', '▱']
        idx = 0
        while download_active:
            elapsed = int(time.time() - t0)
            sys.stdout.write(f"\r{c(' ■ ', fg=Style.FG_BRIGHT_BLACK)}{c(f'Loading {model_name}  {chars[idx % 4]}  {elapsed}s', fg=Style.FG_BRIGHT_YELLOW)}{' ' * 20}")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.15)

    t0 = time.time()
    spinner_thread = threading.Thread(target=show_spinner)
    spinner_thread.start()

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2"
        ).to(device)

        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception:
            pass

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
                try:
                    assistant_model = torch.compile(assistant_model, mode="reduce-overhead")
                except Exception:
                    pass
            except Exception:
                pass
    finally:
        download_active = False
        spinner_thread.join()

    sys.stdout.write(f"\r{' ' * 80}\r")
    sys.stdout.flush()

    elapsed = time.time() - t0
    print(c(f"  ✓ Model loaded in {elapsed:.1f}s", fg=Style.FG_BRIGHT_GREEN, bold=True))
    print(c(f"  ├─ Device : ", fg=Style.FG_BRIGHT_BLACK) + c(f"{device.upper()}", fg=Style.FG_BRIGHT_CYAN, bold=True))
    print(c(f"  └─ Model  : ", fg=Style.FG_BRIGHT_BLACK) + c(f"{model_name}", fg=Style.FG_BRIGHT_CYAN))
    print()
    print(c(f"  {Style.H*60}", fg=Style.FG_BRIGHT_BLACK))
    print(c(f"  ✓ SYSTEM READY", fg=Style.FG_BRIGHT_GREEN, bold=True))
    print(c(f"  ✓ Commands: {c('exit', Style.FG_BRIGHT_RED)} / {c('clear', Style.FG_BRIGHT_YELLOW)} / {c('reset', Style.FG_BRIGHT_MAGENTA)}", fg=Style.FG_BRIGHT_BLACK))
    print()

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    messages = [{"role": "system", "content": ""}]

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    ]

    while True:
        try:
            user_input = input(f"  {c('┌', Style.FG_BRIGHT_CYAN)} {c('USER', Style.FG_BRIGHT_YELLOW, bold=True)} {c('─', Style.FG_BRIGHT_BLACK)} ")
            user_input = user_input.strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit']:
                print()
                print(c(f"  {c('└', Style.FG_BRIGHT_CYAN)} {c('Session terminated.', Style.FG_BRIGHT_MAGENTA)}"))
                break

            if user_input.lower() == 'clear':
                os.system('cls' if os.name == 'nt' else 'clear')
                show_splash()
                print(c(f"  {c('└', Style.FG_BRIGHT_CYAN)} {c('Display cleared.', Style.FG_BRIGHT_BLACK)}"))
                print()
                continue

            if user_input.lower() == 'reset':
                messages = [{"role": "system", "content": ""}]
                print(c(f"  {c('└', Style.FG_BRIGHT_CYAN)} {c('Memory wiped. Context reset.', Style.FG_BRIGHT_MAGENTA)}"))
                continue

            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d %H:%M:%S")

            messages[0]["content"] = (
                f"Senin adın MERGEN. Dünyanın en elit, analitik ve düzenli çalışan yapay zeka mimarisin. "
                f"Mevcut Zaman: {date_str}. "
                f"KURALLAR:\n"
                f"1. 'Merhaba', 'Size nasıl yardımcı olabilirim?' gibi asistan kalıpları kullanma. Doğrudan, soğuk ve net bir şekilde cevaba geç.\n"
                f"2. Bütün cevaplarını ZORUNLU OLARAK Markdown formatında yaz. Önemli kelimeleri **kalın** yap.\n"
                f"3. Bilgileri her zaman madde işaretleri (-) ile listele.\n"
                f"4. Karşılaştırma veya veri analizi yaparken Markdown Tablosu (| Sütun | Sütun |) kullan.\n"
                f"5. Sadece %100 mükemmel Türkçe kullan."
            )

            messages.append({"role": "user", "content": user_input})

            if len(messages) > 21:
                active_messages = [messages[0]] + messages[-20:]
            else:
                active_messages = messages

            text = tokenizer.apply_chat_template(
                active_messages,
                tokenize=False,
                add_generation_prompt=True
            )
            model_inputs = tokenizer([text], return_tensors="pt").to(device)

            sys.stdout.write(f"  {c('├', Style.FG_BRIGHT_CYAN)} {c('MERGEN', Style.FG_BRIGHT_CYAN, bold=True)} {c('─', Style.FG_BRIGHT_BLACK)} {c('', Style.FG_BRIGHT_WHITE)}")
            sys.stdout.flush()

            start_time = time.time()

            gen_kwargs = dict(
                **model_inputs,
                max_new_tokens=400,
                temperature=0.3,
                top_p=0.85,
                repetition_penalty=1.05,
                eos_token_id=terminators,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer
            )
            if assistant_model is not None:
                gen_kwargs["assistant_model"] = assistant_model

            generated_ids = model.generate(**gen_kwargs)

            end_time = time.time()

            total_time = end_time - start_time
            output_ids = generated_ids[0][model_inputs.input_ids.shape[1]:]
            token_count = len(output_ids)
            tps = token_count / total_time if total_time > 0 else 0

            reply = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": reply})

            print()
            print(c(f"  {c('└', Style.FG_BRIGHT_CYAN)} {c('─' * 40, Style.FG_BRIGHT_BLACK)}"))
            print(c(f"  {c('⚡', Style.FG_BRIGHT_YELLOW)} {c(f'{tps:.1f} t/s', fg=Style.FG_BRIGHT_GREEN, bold=True)} "
                  + c(f'│ Latency: {total_time:.2f}s │ Tokens: {token_count} │ {date_str}', fg=Style.FG_BRIGHT_BLACK)))
            print()

        except KeyboardInterrupt:
            print()
            print(c(f"  {c('└', Style.FG_BRIGHT_CYAN)} {c('Session terminated by user.', Style.FG_BRIGHT_MAGENTA)}"))
            break

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--chat":
        interactive_chat()
    else:
        run_test()

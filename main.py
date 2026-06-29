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

CYAN = "\033[1;36m"
GREEN = "\033[1;32m"
YELLOW = "\033[1;33m"
PURPLE = "\033[1;35m"
RESET = "\033[0m"

import os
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

def run_test():
    pass

def interactive_chat():
    print(f"\n{CYAN}=== MERGEN-1B ENTERPRISE TERMINAL ==={RESET}")
    print(f"Type 'exit' to terminate the session.\n")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
        import transformers
        transformers.logging.set_verbosity_error()
    except ImportError:
        print(f"Error: 'transformers' library is missing. Run [1] to install requirements.")
        return

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    download_active = True
    def show_spinner():
        chars = ['-', '\\', '|', '/']
        start_time = time.time()
        idx = 0
        while download_active:
            elapsed = int(time.time() - start_time)
            sys.stdout.write(f"\r{CYAN}[i] Loading Mergen-1.5B core into memory... {chars[idx]} {elapsed}s{RESET}")
            sys.stdout.flush()
            idx = (idx + 1) % len(chars)
            time.sleep(0.1)
            
    spinner_thread = threading.Thread(target=show_spinner)
    spinner_thread.start()
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float32, 
            low_cpu_mem_usage=True
        ).to(device)
    finally:
        download_active = False
        spinner_thread.join()
        print(f"\r{' '*80}\r", end="") 
        print(f"{GREEN}[SYSTEM] Engine initialized successfully. Ready for input.{RESET}\n")

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    messages = [
        {"role": "system", "content": ""} 
    ]
    
    # Qwen modellerinin susmasini saglayan (Kill-Switch) tokenlari
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    ]
    
    while True:
        try:
            user_input = input(f"{CYAN}USER >{RESET} ")
            user_input = user_input.strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                break
                
            if user_input.lower() == 'clear':
                os.system('cls' if os.name == 'nt' else 'clear')
                continue
                
            if user_input.lower() == 'reset':
                messages = [{"role": "system", "content": ""}]
                print(f"{PURPLE}[SYSTEM] Memory wiped. Context reset.{RESET}\n")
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
            
            print(f"{GREEN}MERGEN >{RESET} ", end="", flush=True)
            
            start_time = time.time()
            
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=400,
                temperature=0.3,
                top_p=0.85,
                repetition_penalty=1.05,
                eos_token_id=terminators, # <--- SUSMA ŞALTERİ BURADA
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                streamer=streamer      
            )
            
            end_time = time.time()
            
            total_time = end_time - start_time
            output_ids = generated_ids[0][model_inputs.input_ids.shape[1]:]
            token_count = len(output_ids)
            tps = token_count / total_time if total_time > 0 else 0
            
            reply = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": reply})
            
            print(f"\n\n{PURPLE}[METRICS] Speed: {tps:.2f} t/s | Latency: {total_time:.2f}s | Output: {token_count} tokens{RESET}\n")
            
        except KeyboardInterrupt:
            print(f"\n\n{CYAN}[SYSTEM] Session terminated by user. Goodbye.{RESET}")
            break

if __name__ == "__main__":
    os.system('color')
    if len(sys.argv) > 1 and sys.argv[1] == "--chat":
        interactive_chat()
    else:
        run_test()

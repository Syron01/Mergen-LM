```
           |
          /|\
         / | \
        /  |  \
       /   |   \
      /    |    \
     /_____|_____\
           |
           |
           >
           |
           |
```

# Mergen

Mergen is a locally run language model built and trained from scratch in Python. It is a conversational model with fast speculative decoding. It runs on CPU, and optionally on GPU. The name comes from Turkish; it means "archer" or "skilled marksman".

## Install

```bash
git clone https://github.com/theayzek01/MergenLocalModel.git
cd MergenLocalModel
pip install -r requirements.txt
```

For GPU acceleration (optional): `pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall`

## Usage

Terminal chat: `python main.py --chat`

System test: `python main.py`

Discord bot: `python discord_bot.py`

The Discord bot supports @mentions or DMs, streaming replies, server emoji reactions, and rate-limit handling.

Optional environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `Vertex/Mergen1.0-3B` | Main model |
| `ASSISTANT_MODEL_NAME` | `Vertex/Mergen1.0-0.5B` | Speculative decoding assistant |
| `DISCORD_TOKEN` | - | Discord bot token |
| `HF_TOKEN` | - | HuggingFace token |

## Architecture

Mergen uses a custom hybrid architecture: Holographic Matrix Memory (outer-product matrix programmer for context storage), Grouped-Query Attention (multi-query attention with KV-cache), MoE (4 experts, 2 active per step), DSpark Heads (4 parallel token prediction heads for speculative decoding), and RMSNorm. The main model is about 3B parameters.

Reported throughput:

| Setup | Speed |
|---|---|
| CPU (24 cores) | ~9 t/s |
| CPU + INT8 | ~12-15 t/s |
| GPU (RTX 5060) | ~80-120 t/s |
| GPU + speculative | ~150-200 t/s |

## Project layout

| File | Description |
|---|---|
| `main.py` | Terminal interface (TUI, colors, live metrics) |
| `discord_bot.py` | Discord bot (streaming, emoji, rate-limit handling) |
| `mergen/core.py` | Model core (Holographic Matrix + Attention + MoE) |
| `mergen/tokenizer.py` | Byte-Pair Encoding tokenizer |
| `mergen/dataset.py` | Dataset management and data collator |
| `mergen/train.py` | Training loop (AMP, gradient accumulation, cosine schedule) |
| `mergen/generate.py` | DSpark speculative decoding engine |

## Limitations

- Throughput figures are from a single reported setup; results vary by hardware.
- The model is tuned for conversational use, not general-purpose tasks.
- GPU is optional but recommended for usable speeds.

## License

See the LICENSE file in the repository.

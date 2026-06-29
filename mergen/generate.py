import torch
from torch.amp import autocast

@torch.inference_mode()
def generate_dspark(model, tokenizer, prompt, max_new_tokens=100, temperature=0.7, confidence_threshold=0.85):
    device = next(model.parameters()).device
    model.eval()

    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    generated = input_ids.tolist()[0]
    prompt_len = len(generated)

    with autocast(device_type=device.type, enabled=(device.type == "cuda")):
        logits, hidden_states, kv_caches = model(input_ids, None, None)

    while len(generated) < prompt_len + max_new_tokens:
        added_tokens = []

        head_0_logits = logits[0, -1, 0, :]
        if temperature > 0:
            probs = torch.softmax(head_0_logits / temperature, dim=-1)
            token = torch.multinomial(probs, num_samples=1).item()
        else:
            token = torch.argmax(head_0_logits, dim=-1).item()

        added_tokens.append(token)
        generated.append(token)

        if token == tokenizer.special_tokens[0] or len(generated) >= prompt_len + max_new_tokens:
            break

        dspark_tokens = model.config.dspark_tokens
        for head_idx in range(1, dspark_tokens):
            head_logits = logits[0, -1, head_idx, :]
            probs = torch.softmax(head_logits, dim=-1)
            max_prob, token = torch.max(probs, dim=-1)

            if max_prob.item() > confidence_threshold:
                token_id = token.item()
                added_tokens.append(token_id)
                generated.append(token_id)
                if token_id == tokenizer.special_tokens[0] or len(generated) >= prompt_len + max_new_tokens:
                    break
            else:
                break

        if any(tok == tokenizer.special_tokens[0] for tok in added_tokens):
            break

        x = torch.tensor([added_tokens], dtype=torch.long).to(device)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, hidden_states, kv_caches = model(x, hidden_states, kv_caches)

    return tokenizer.decode(generated)

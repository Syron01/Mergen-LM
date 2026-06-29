import torch
from torch.amp import autocast

@torch.inference_mode()
def generate_dspark(model, tokenizer, prompt, max_new_tokens=100, temperature=0.7):
    device = next(model.parameters()).device
    model.eval()
    
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    generated = input_ids.tolist()[0]
    
    while len(generated) < len(input_ids.tolist()[0]) + max_new_tokens:
        x = torch.tensor([generated], dtype=torch.long).to(device)
        
        with autocast(device_type=device.type, enabled=(device.type=="cuda")):
            logits, _ = model(x, None)
            next_token_logits = logits[0, -1, :, :]
        
        if temperature > 0:
            probs = torch.softmax(next_token_logits / temperature, dim=-1)
            predicted_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
        else:
            predicted_tokens = torch.argmax(next_token_logits, dim=-1).tolist()
            
        generated.append(predicted_tokens[0])
        
        if predicted_tokens[0] == tokenizer.special_tokens[0]:
            break
            
    return tokenizer.decode(generated)

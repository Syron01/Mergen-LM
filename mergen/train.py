import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from .core import Mergen1B, MergenConfig

def train_mergen(model, dataloader, epochs=3, lr=3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    use_scaler = device.type == "cuda"
    scaler = GradScaler(device.type) if use_scaler else None
    
    loss_weights = [1.0, 0.5, 0.25, 0.125]
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            with autocast(device_type=device.type, enabled=use_scaler):
                logits, _ = model(x)
                loss = 0
                
                for i in range(model.config.dspark_tokens):
                    if y.size(1) > i:
                        shift_logits = logits[:, :-1, i, :].contiguous()
                        shift_labels = y[:, 1+i:].contiguous()
                        
                        min_len = min(shift_logits.size(1), shift_labels.size(1))
                        
                        shift_logits = shift_logits[:, :min_len, :].reshape(-1, model.config.vocab_size)
                        shift_labels = shift_labels[:, :min_len].reshape(-1)
                        
                        head_loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels)
                        loss += head_loss * loss_weights[i]
            
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            total_loss += loss.item()
            
            if step % 10 == 0:
                print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")
                
        print(f"--- Epoch {epoch} Completed. Avg Loss: {total_loss/len(dataloader):.4f} ---")

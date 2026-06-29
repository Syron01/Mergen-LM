import os
import time
import math
import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
from .core import Mergen1B, MergenConfig

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_mergen(model, dataloader, epochs=3, lr=3e-4, weight_decay=0.01, warmup_ratio=0.1, grad_accum_steps=4, checkpoint_dir="checkpoints"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. Parameter grouping for weight decay
    # Decay weights, do not decay biases or LayerNorm/RMSNorm weights
    decay_params = []
    no_decay_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if len(p.shape) >= 2 and ("weight" in n) and ("norm" not in n) and ("embed" not in n):
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]
    optimizer = optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    # 2. LR Scheduler setup
    total_steps = len(dataloader) * epochs
    num_warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, total_steps)

    # 3. AMP Setup
    use_scaler = device.type == "cuda"
    scaler = GradScaler(device.type) if use_scaler else None

    # Multi-token prediction loss weights
    loss_weights = [1.0, 0.5, 0.25, 0.125]
    total_loss_weight = sum(loss_weights)

    model.train()
    print(f"\nTraining started on {device.type.upper()}. Total steps: {total_steps} | Warmup steps: {num_warmup_steps}")

    for epoch in range(epochs):
        total_loss = 0
        epoch_start_time = time.time()
        
        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)

            with autocast(device_type=device.type, enabled=use_scaler):
                logits, _, _ = model(x)
                loss = 0

                # Compute multi-head token prediction loss
                for i in range(model.config.dspark_tokens):
                    if y.size(1) > i:
                        shift_logits = logits[:, :-1, i, :].contiguous()
                        shift_labels = y[:, 1+i:].contiguous()

                        min_len = min(shift_logits.size(1), shift_labels.size(1))
                        shift_logits = shift_logits[:, :min_len, :].reshape(-1, model.config.vocab_size)
                        shift_labels = shift_labels[:, :min_len].reshape(-1)

                        head_loss = torch.nn.functional.cross_entropy(
                            shift_logits, shift_labels, ignore_index=0
                        )
                        loss += head_loss * loss_weights[i]

                # Normalize loss for gradient accumulation
                loss = loss / grad_accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * grad_accum_steps

            # Optimizer step with gradient accumulation
            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                
                optimizer.zero_grad()
                scheduler.step()

            # Logging metrics
            if step % 10 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Epoch {epoch} | Step {step}/{len(dataloader)} | Loss: {loss.item() * grad_accum_steps:.4f} | LR: {current_lr:.6f}")

        # Epoch Metrics
        avg_loss = total_loss / len(dataloader)
        elapsed = time.time() - epoch_start_time
        print(f"--- Epoch {epoch} Completed in {elapsed:.2f}s. Avg Loss: {avg_loss:.4f} ---")

        # Save checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f"mergen_epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'config': model.config
        }, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

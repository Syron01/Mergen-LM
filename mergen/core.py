import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class MergenConfig:
    vocab_size: int = 128000
    d_model: int = 2048
    n_layers: int = 16
    state_dim: int = 128
    dspark_tokens: int = 4
    dropout: float = 0.1
    num_experts: int = 4
    num_experts_per_tok: int = 2

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm_x = torch.mean(x ** 2, dim=-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(norm_x + self.eps))

class MergenExpert(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_model * 2, bias=False)
        self.w2 = nn.Linear(config.d_model, config.d_model * 2, bias=False)
        self.w3 = nn.Linear(config.d_model * 2, config.d_model, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class MergenMoE(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList([MergenExpert(config) for _ in range(self.num_experts)])

    def forward(self, x):
        b, seq_len, d_model = x.size()
        x_flat = x.view(-1, d_model)
        
        router_logits = self.gate(x_flat)
        routing_weights = F.softmax(router_logits, dim=1)
        
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        
        final_output = torch.zeros_like(x_flat)
        
        for i, expert in enumerate(self.experts):
            expert_mask = (selected_experts == i).any(dim=-1)
            if not expert_mask.any(): continue
            
            expert_out = expert(x_flat[expert_mask])
            
            for k in range(self.top_k):
                k_mask = selected_experts[:, k] == i
                if k_mask.any():
                    weight = routing_weights[k_mask, k].unsqueeze(-1)
                    final_output[k_mask] += expert_out[k_mask[expert_mask].nonzero().squeeze(-1)] * weight

        return final_output.view(b, seq_len, d_model)

class HarmonicWaveMemory(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.d_model = config.d_model
        self.state_dim = config.state_dim
        self.x_proj = nn.Linear(self.d_model, self.state_dim * 2, bias=False)
        self.dt_proj = nn.Linear(self.state_dim, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(self, x, prev_state):
        x_proj = self.x_proj(x)
        phase, amplitude = x_proj.chunk(2, dim=-1)
        
        energy = F.softplus(phase)
        new_state = (prev_state * torch.cos(energy)) + (amplitude * torch.sin(energy))
        
        out = self.dt_proj(new_state)
        return self.out_proj(out), new_state

class MergenBlock(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.memory = HarmonicWaveMemory(config)
        self.norm2 = RMSNorm(config.d_model)
        self.moe = MergenMoE(config)

    def forward(self, x, prev_state):
        m_out, new_state = self.memory(self.norm1(x), prev_state)
        x = x + m_out
        x = x + self.moe(self.norm2(x))
        return x, new_state

class MergenDSparkHead(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.n_tokens = config.dspark_tokens
        
        self.reasoning_core = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 2, bias=False),
            nn.SiLU(),
            nn.Linear(config.d_model * 2, config.d_model, bias=False)
        )
        
        self.heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size, bias=False) 
            for _ in range(self.n_tokens)
        ])

    def forward(self, x):
        x = x + self.reasoning_core(x)
        return torch.stack([head(x) for head in self.heads], dim=2)

class Mergen1B(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([MergenBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.dspark_head = MergenDSparkHead(config)
        
        for head in self.dspark_head.heads:
            head.weight = self.embed.weight

    def forward(self, input_ids, hidden_states=None):
        b, seq_len = input_ids.size()
        if hidden_states is None:
            hidden_states = [
                torch.zeros(b, seq_len, self.config.state_dim, device=input_ids.device) 
                for _ in range(self.config.n_layers)
            ]
        
        new_hidden_states = []
        x = self.embed(input_ids)
        
        for i, layer in enumerate(self.layers):
            x, h_new = layer(x, hidden_states[i])
            new_hidden_states.append(h_new)
            
        x = self.norm(x)
        return self.dspark_head(x), new_hidden_states

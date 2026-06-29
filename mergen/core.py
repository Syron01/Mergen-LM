import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class MergenConfig:
    vocab_size: int = 128000
    d_model: int = 2048
    n_layers: int = 16
    state_dim: int = 64  # Dimension of the Holographic Memory matrix (mem_dim)
    dspark_tokens: int = 4
    dropout: float = 0.1
    num_experts: int = 4
    num_experts_per_tok: int = 2
    num_attention_heads: int = 8
    num_key_value_heads: int = 2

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
            if not expert_mask.any():
                continue

            expert_out = expert(x_flat[expert_mask])

            for k in range(self.top_k):
                k_mask = selected_experts[:, k] == i
                if k_mask.any():
                    weight = routing_weights[k_mask, k].unsqueeze(-1)
                    final_output[k_mask] += expert_out[k_mask[expert_mask].nonzero().squeeze(-1)] * weight

        return final_output.view(b, seq_len, d_model)

class HolographicMatrixMemory(nn.Module):
    """
    Futuristic Fast-Weight Matrix Programmer.
    Replaces standard vector recurrence with an outer-product association matrix.
    Learns to write and read mappings on-the-fly, enabling O(1) context storage.
    """
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.d_model = config.d_model
        self.mem_dim = config.state_dim
        
        self.q_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        
        self.gate_proj = nn.Linear(self.d_model, 1, bias=False)
        self.out_proj = nn.Linear(self.mem_dim, self.d_model, bias=False)

    def forward(self, x, prev_matrix):
        b, seq_len, _ = x.size()
        
        q = torch.sigmoid(self.q_proj(x))
        k = torch.softmax(self.k_proj(x), dim=-1)
        v = self.v_proj(x)
        gate = torch.sigmoid(self.gate_proj(x))
        
        if prev_matrix.dim() == 4:
            matrix = prev_matrix[:, 0, :, :]
        else:
            matrix = prev_matrix

        outputs = []
        for t in range(seq_len):
            g = gate[:, t, :].unsqueeze(-1)
            kt = k[:, t, :].unsqueeze(-1)
            vt = v[:, t, :].unsqueeze(-2)
            
            # Hebbian Association update (Outer Product)
            update = torch.matmul(kt, vt)
            matrix = matrix * (1.0 - g) + update
            
            # Read mapping
            qt = q[:, t, :].unsqueeze(-2)
            rt = torch.matmul(qt, matrix.transpose(-1, -2))
            outputs.append(rt)
            
        out = torch.cat(outputs, dim=1)
        return self.out_proj(out), matrix

def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = self.d_model // self.num_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        
        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)

    def forward(self, x, kv_cache=None):
        b, seq_len, _ = x.size()
        q = self.q_proj(x).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim))
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().view(1, 1, seq_len, self.head_dim)
        sin = emb.sin().view(1, 1, seq_len, self.head_dim)
        
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=-2)
            v = torch.cat([v_prev, v], dim=-2)
        
        new_kv = (k, v)
        
        total_seq_len = k.size(-2)
        if total_seq_len > seq_len:
            t_full = torch.arange(total_seq_len, device=x.device, dtype=torch.float32)
            freqs_full = torch.outer(t_full, inv_freq)
            emb_full = torch.cat((freqs_full, freqs_full), dim=-1)
            cos_full = emb_full.cos().view(1, 1, total_seq_len, self.head_dim)
            sin_full = emb_full.sin().view(1, 1, total_seq_len, self.head_dim)
            
            q_cos = cos_full[:, :, -seq_len:, :]
            q_sin = sin_full[:, :, -seq_len:, :]
            q, _ = apply_rotary_pos_emb(q, q, q_cos, q_sin)
            k, _ = apply_rotary_pos_emb(k, k, cos_full, sin_full)
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            
        k_rep = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v_rep = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        
        attn_weights = torch.matmul(q, k_rep.transpose(-1, -2)) / (self.head_dim ** 0.5)
        
        if seq_len > 1:
            mask = torch.full((seq_len, total_seq_len), float("-inf"), device=x.device)
            mask = torch.triu(mask, diagonal=total_seq_len - seq_len + 1)
            attn_weights = attn_weights + mask.unsqueeze(0).unsqueeze(0)
            
        attn_probs = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_probs, v_rep)
        out = out.transpose(1, 2).contiguous().view(b, seq_len, -1)
        return self.o_proj(out), new_kv

class MergenBlock(nn.Module):
    def __init__(self, config: MergenConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.memory = HolographicMatrixMemory(config)
        self.norm2 = RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(config)
        self.norm3 = RMSNorm(config.d_model)
        self.moe = MergenMoE(config)

    def forward(self, x, prev_state, kv_cache=None):
        m_out, new_state = self.memory(self.norm1(x), prev_state)
        x = x + m_out
        
        attn_out, new_kv = self.attn(self.norm2(x), kv_cache)
        x = x + attn_out
        
        x = x + self.moe(self.norm3(x))
        return x, new_state, new_kv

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

    def forward(self, input_ids, hidden_states=None, kv_caches=None):
        b, seq_len = input_ids.size()
        if hidden_states is None:
            # We initialize hidden_states as Holographic Matrix (mem_dim, mem_dim)
            hidden_states = [
                torch.zeros(b, self.config.state_dim, self.config.state_dim, device=input_ids.device)
                for _ in range(self.config.n_layers)
            ]
        if kv_caches is None:
            kv_caches = [None] * self.config.n_layers

        new_hidden_states = []
        new_kv_caches = []
        x = self.embed(input_ids)

        for i, layer in enumerate(self.layers):
            x, h_new, kv_new = layer(x, hidden_states[i], kv_caches[i])
            new_hidden_states.append(h_new)
            new_kv_caches.append(kv_new)

        x = self.norm(x)
        return self.dspark_head(x), new_hidden_states, new_kv_caches

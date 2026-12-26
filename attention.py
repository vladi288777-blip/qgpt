import torch
import torch.nn as nn
import torch.nn.functional as F
from norm import RMSNorm
from rope import apply_rope

class QwenAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.d_head = d_model // num_heads
        self.dropout = dropout

        self.wq = nn.Linear(d_model, num_heads * self.d_head, bias=False)
        self.wk = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        self.wv = nn.Linear(d_model, num_kv_heads * self.d_head, bias=False)
        self.wo = nn.Linear(num_heads * self.d_head, d_model, bias=False)

        # QK-Norm (фирменная стабилизация Qwen 3 / Qwen 4)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

    def forward(self, x, cos, sin):
        B, T, D = x.shape

        q = self.wq(x).view(B, T, self.num_heads, self.d_head)
        k = self.wk(x).view(B, T, self.num_kv_heads, self.d_head)
        v = self.wv(x).view(B, T, self.num_kv_heads, self.d_head)

        # Применяем QK-Norm и переносим оси в (B, Heads, T, d_head)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # Вращательные позиционные эмбеддинги (RoPE)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Дублируем KV-головы под количество Q-голов (Grouped-Query Attention)
        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)

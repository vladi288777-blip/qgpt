import torch.nn as nn
from norm import RMSNorm
from attention import QwenAttention
from ffn import QwenMoE

class QwenBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = QwenAttention(d_model, num_heads, num_kv_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.moe = QwenMoE(d_model, num_experts, top_k, dropout)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        moe_out, aux_loss = self.moe(self.norm2(x))
        x = x + moe_out
        return x, aux_loss

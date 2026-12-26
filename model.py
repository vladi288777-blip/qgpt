import torch
import torch.nn as nn
import torch.nn.functional as F
from norm import RMSNorm
from rope import precompute_rope_freqs
from block import QwenBlock

class CustomGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 512,
        d_model: int = 384,
        num_heads: int = 6,
        num_kv_heads: int = None,
        num_layers: int = 6,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Если num_kv_heads не задан явно, ставим в 2 раза меньше num_heads (GQA)
        if num_kv_heads is None:
            num_kv_heads = max(1, num_heads // 2)

        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            QwenBlock(d_model, num_heads, num_kv_heads, num_experts, top_k, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.tok_emb.weight = self.lm_head.weight

        cos, sin = precompute_rope_freqs(d_model // num_heads, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        total_aux_loss = 0.0

        for block in self.blocks:
            x, aux_loss = block(x, self.rope_cos, self.rope_sin)
            total_aux_loss = total_aux_loss + aux_loss

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            # Добавляем небольшой коэффициент балансировки экспертов (0.01), чтобы работали все эксперты
            loss = ce_loss + 0.01 * (total_aux_loss / len(self.blocks))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8, top_k: int = 40, repetition_penalty: float = 1.25):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                for token_id in set(idx_cond[0].tolist()):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= repetition_penalty
                    else:
                        logits[0, token_id] /= repetition_penalty

            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        self.train()
        return idx

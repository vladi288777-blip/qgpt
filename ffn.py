import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class QwenMoE(nn.Module):
    """Смесь экспертов по архитектуре Qwen (1 общий эксперт + Top-K маршрутизируемых)"""
    def __init__(self, d_model: int, num_experts: int = 4, top_k: int = 2, dropout: float = 0.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.dropout = nn.Dropout(dropout)

        # Компактный размер каждого эксперта, выровненный под ядра GPU
        expert_dim = int(d_model * 4 / 3)
        expert_dim = max(64, ((expert_dim + 63) // 64) * 64)

        # Общий эксперт (активен всегда для каждого токена)
        self.shared_expert = SwiGLUExpert(d_model, expert_dim)
        self.shared_gate = nn.Linear(d_model, 1, bias=False)

        # Пул специализированных экспертов и роутер
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLUExpert(d_model, expert_dim) for _ in range(num_experts)
        ])

    def forward(self, x):
        B, T, D = x.shape
        x_flat = x.view(-1, D)  # (N, D), где N = B * T
        N = x_flat.size(0)

        # 1. Вычисляем вклад общего эксперта
        shared_out = torch.sigmoid(self.shared_gate(x_flat)) * self.shared_expert(x_flat)

        # 2. Роутинг по специализированным экспертам
        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)

        top_k_weights, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        # Вспомогательный штраф за дисбаланс нагрузки между экспертами (Load Balancing Loss)
        expert_mask = F.one_hot(top_k_indices, num_classes=self.num_experts).sum(dim=1).float()
        tokens_per_expert = expert_mask.mean(dim=0)
        router_prob_mean = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_mean)

        # 3. Прогон токенов только через выбранных экспертов
        routed_out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            # Находим все позиции, где выбран i-й эксперт
            token_idx, k_idx = torch.where(top_k_indices == i)
            if token_idx.numel() > 0:
                selected_tokens = x_flat[token_idx]
                weights = top_k_weights[token_idx, k_idx].unsqueeze(-1)
                routed_out[token_idx] += weights * expert(selected_tokens)

        out = (shared_out + routed_out).view(B, T, D)
        return self.dropout(out), aux_loss

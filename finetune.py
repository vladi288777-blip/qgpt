import os
import time
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from model import CustomGPT

torch.set_num_threads(os.cpu_count() or 4)
device = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    base_weights = os.path.join(base_dir, "base_gpt.pt")
    sft_weights = os.path.join(base_dir, "chat_gpt.pt")
    sft_data_path = os.path.join(base_dir, "sft_dataset.txt")
    tok_path = os.path.join(base_dir, "spm_tokenizer.model")

    if not os.path.exists(base_weights) or not os.path.exists(tok_path):
        print("Базовая модель base_gpt.pt или spm_tokenizer.model не найдены. Сначала запусти train.py!")
        exit()

    checkpoint = torch.load(base_weights, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    sp = spm.SentencePieceProcessor(model_file=tok_path)

    with open(sft_data_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    examples = []
    max_len = cfg["max_seq_len"]
    for i in range(0, len(lines) - 1, 2):
        if lines[i].startswith("<user>") and lines[i + 1].startswith("<bot>"):
            prompt_ids = sp.encode(lines[i] + "\n<bot>")
            answer_ids = sp.encode(lines[i + 1].replace("<bot>", "", 1) + "\n")
            full_ids = (prompt_ids + answer_ids)[: max_len + 1]
            if len(full_ids) < 6:
                continue
            targets = [-100] * (len(prompt_ids) - 1) + answer_ids
            targets = targets[: len(full_ids) - 1]
            examples.append((full_ids[:-1], targets))

    if not examples:
        print("В sft_dataset.txt не найдены пары <user> и <bot>.")
        exit()

    print(f"Загружена база base_gpt.pt | Диалогов для SFT: {len(examples)}")

    model = CustomGPT(**cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    max_steps = 2500
    batch_size = min(8, len(examples))

    t0 = time.time()
    for step in range(max_steps + 1):
        batch = [examples[np.random.randint(0, len(examples))] for _ in range(batch_size)]
        cur_max = max(len(x) for x, _ in batch)

        xb = torch.zeros((batch_size, cur_max), dtype=torch.long, device=device)
        yb = torch.full((batch_size, cur_max), -100, dtype=torch.long, device=device)
        for idx, (x, y) in enumerate(batch):
            xb[idx, : len(x)] = torch.tensor(x, dtype=torch.long)
            yb[idx, : len(y)] = torch.tensor(y, dtype=torch.long)

        logits, _ = model(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            print(f"Шаг {step:4d} / {max_steps} | SFT Loss: {loss.item():.4f} | Время: {time.time() - t0:.1f}с")

    torch.save({"model_state": model.state_dict(), "config": cfg}, sft_weights)
    print(f"Готово! Чат-модель сохранена в {sft_weights}")

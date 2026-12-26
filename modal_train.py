import os
import time
import modal

app = modal.App("train-qwen-moe")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "sentencepiece")
    .add_local_dir("/home/kal/gpt", remote_path="/root/project", ignore=[".venv", "venv", "raw_data", "__pycache__", "*.pt", "*.bin", "*.txt", "*.json", "*.model", "*.vocab"])
)

vol = modal.Volume.from_name("my-gpt-vol", create_if_missing=True)

@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": vol},
    timeout=3600 * 4
)
def train_qwen():
    import sys
    sys.path.append("/root/project")
    import numpy as np
    import sentencepiece as spm
    import torch
    from model import CustomGPT

    device = "cuda"
    print(f"Запуск обучения Qwen-MoE на {torch.cuda.get_device_name(0)}")

    bin_path = "/data/train.bin"
    tok_path = "/data/spm_tokenizer.model"
    weights_path = "/data/qwen_moe_base.pt"

    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    sp = spm.SentencePieceProcessor(model_file=tok_path)

    # Полноценная архитектура Qwen-MoE (~380M общих параметров, GQA 12:3, 6 экспертов Top-2)
    cfg = {
        "vocab_size": sp.get_piece_size(),
        "max_seq_len": 512,
        "d_model": 768,
        "num_heads": 12,
        "num_kv_heads": 3,
        "num_layers": 16,
        "num_experts": 6,
        "top_k": 2,
    }
    batch_size = 16
    max_steps = 12000

    model = CustomGPT(**cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1, fused=True)
    start_step = 0

    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        if ckpt.get("config") == cfg:
            model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = ckpt.get("step", 0)
            print(f"Продолжаем обучение с шага {start_step}...")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps, last_epoch=start_step - 1)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Всего параметров: {total_params:,} | Токенов в базе: {len(data):,}")

    t0 = time.time()
    step = start_step
    for step in range(start_step, max_steps + 1):
        ix = np.random.randint(0, len(data) - cfg["max_seq_len"] - 1, size=(batch_size,))
        xb = torch.from_numpy(np.stack([data[i : i + cfg["max_seq_len"]].astype(np.int64) for i in ix])).to(device, non_blocking=True)
        yb = torch.from_numpy(np.stack([data[i + 1 : i + 1 + cfg["max_seq_len"]].astype(np.int64) for i in ix])).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0:
            print(f"Шаг {step:5d} / {max_steps} | Loss: {loss.item():.4f} | Время: {time.time() - t0:.1f}с")

        if step > start_step and step % 1000 == 0:
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": cfg,
                "step": step
            }, weights_path)
            vol.commit()
            print(f"--> Чекпоинт сохранён на облачный диск (шаг {step})")

    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": cfg,
        "step": step
    }, weights_path)
    vol.commit()
    print("Готово! Финальные веса сохранены в /data/qwen_moe_base.pt")

@app.local_entrypoint()
def main():
    train_qwen.remote()

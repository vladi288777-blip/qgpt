import os
import time
import numpy as np
import sentencepiece as spm
import torch
from model import CustomGPT

torch.set_num_threads(os.cpu_count() or 4)
device = "cuda" if torch.cuda.is_available() else "cpu"

def get_batch(data_mmap, batch_size: int, seq_len: int):
    ix = np.random.randint(0, len(data_mmap) - seq_len - 1, size=(batch_size,))
    x = torch.from_numpy(np.stack([data_mmap[i : i + seq_len].astype(np.int64) for i in ix])).to(device)
    y = torch.from_numpy(np.stack([data_mmap[i + 1 : i + 1 + seq_len].astype(np.int64) for i in ix])).to(device)
    return x, y

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bin_path = os.path.join(base_dir, "train.bin")
    tok_path = os.path.join(base_dir, "spm_tokenizer.model")
    weights_path = os.path.join(base_dir, "base_gpt.pt")

    if not os.path.exists(bin_path) or not os.path.exists(tok_path):
        print("Сначала запусти build_dataset.py, чтобы создать train.bin и spm_tokenizer.model!")
        exit()

    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    sp = spm.SentencePieceProcessor(model_file=tok_path)

    cfg = {
        "vocab_size": sp.get_piece_size(),
        "max_seq_len": 128,
        "d_model": 256,
        "num_heads": 8,
        "num_layers": 8,
    }
    batch_size = 8
    max_steps = 5000

    model = CustomGPT(**cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)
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
    print(f"Устройство: {device.upper()} | Слоёв: {cfg['num_layers']} | Параметров: {total_params:,} | Токенов: {len(data):,}")

    t0 = time.time()
    step = start_step
    try:
        for step in range(start_step, max_steps + 1):
            xb, yb = get_batch(data, batch_size=batch_size, seq_len=cfg["max_seq_len"])
            _, loss = model(xb, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step % 25 == 0:
                print(f"Шаг {step:4d} / {max_steps} | Loss: {loss.item():.4f} | Время: {time.time() - t0:.1f}с")

            if step > start_step and step % 250 == 0:
                torch.save({
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": cfg,
                    "step": step
                }, weights_path)
                print(f"--> Чекпоинт сохранён (шаг {step})")

    except KeyboardInterrupt:
        print("\nПауза. Сохраняю текущий прогресс...")

    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": cfg,
        "step": step
    }, weights_path)
    print(f"Сохранено в {weights_path}")

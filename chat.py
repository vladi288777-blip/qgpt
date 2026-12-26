import os
import sentencepiece as spm
import torch
from model import CustomGPT

device = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sft_path = os.path.join(base_dir, "chat_gpt.pt")
    base_path = os.path.join(base_dir, "base_gpt.pt")
    tok_path = os.path.join(base_dir, "spm_tokenizer.model")

    weights_path = sft_path if os.path.exists(sft_path) else base_path
    if not os.path.exists(weights_path) or not os.path.exists(tok_path):
        print("Веса модели или spm_tokenizer.model не найдены!")
        exit()

    sp = spm.SentencePieceProcessor(model_file=tok_path)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]

    model = CustomGPT(**cfg, dropout=0.0).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"=== Загружена модель: {os.path.basename(weights_path)} ({cfg['num_layers']} слоёв) ===")
    print("Команды: 'exit' — выход, 'clear' — очистить память диалога")

    history = []

    while True:
        user_msg = input("\nТы: ").strip()
        if user_msg.lower() in ["exit", "quit", "выход"]:
            break
        if user_msg.lower() == "clear":
            history.clear()
            print("[Память диалога очищена]")
            continue
        if not user_msg:
            continue

        history.append(f"<user> {user_msg}\n<bot>")
        context_text = "".join(history[-3:])
        input_ids = sp.encode(context_text)

        if len(input_ids) > cfg["max_seq_len"] - 30:
            input_ids = input_ids[-(cfg["max_seq_len"] - 30) :]

        idx = torch.tensor([input_ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            idx,
            max_new_tokens=50,
            temperature=0.35,
            top_k=10
        )[0].tolist()

        reply_text = sp.decode(out_ids[len(input_ids):])
        for stop in ["<user>", "\n<user>", "\n"]:
            if stop in reply_text:
                reply_text = reply_text.split(stop)[0]

        reply_text = reply_text.strip()
        history[-1] += f" {reply_text}\n"
        print(f"ИИ: {reply_text}")

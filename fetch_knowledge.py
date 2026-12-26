import os
import random
from datasets import load_dataset

base_dir = os.path.dirname(os.path.abspath(__file__))
sft_path = os.path.join(base_dir, "sft_dataset.txt")

def clean_and_trim(text: str, max_chars: int = 240) -> str:
    text = " ".join(text.strip().split())
    if len(text) <= max_chars:
        return text
    # Обрезаем по последней точке/вопросу, чтобы не рвать предложение на полуслове
    cut = text[:max_chars]
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx > 40:
            return cut[: idx + 1]
    return cut

pairs = []

# 1. Пробуем собрать 2 000 диалогов из IlyaGusev/saiga_scored (с автоопределением полей)
print("1/2: Сбор диалогов из IlyaGusev/saiga_scored...")
try:
    ds_saiga = load_dataset("IlyaGusev/saiga_scored", split="train", streaming=True)
    for row in ds_saiga:
        q, a = "", ""
        msgs = row.get("messages") or row.get("dialog") or []
        if isinstance(msgs, list) and len(msgs) >= 2:
            q = str(msgs[0].get("content", ""))
            a = str(msgs[1].get("content", ""))
        elif "inputs" in row and "outputs" in row:
            q = str(row["inputs"])
            a = str(row["outputs"])

        q = clean_and_trim(q, 140)
        a = clean_and_trim(a, 240)
        if len(q) >= 4 and len(a) >= 4:
            pairs.append(f"<user> {q}\n<bot> {a}\n")
            if len(pairs) >= 2000:
                break
except Exception as e:
    print(f"Ошибка при чтении Saiga: {e}")

print(f"   Собрано из Saiga: {len(pairs)}")

# 2. Добавляем 1 500 живых коротких диалогов из Den4ikAI/russian_dialogues
print("2/2: Добавление коротких живых диалогов из Den4ikAI/russian_dialogues...")
try:
    ds_chat = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True)
    added = 0
    for row in ds_chat:
        if row.get("relevance") == 1 and row.get("question") and row.get("answer"):
            q = clean_and_trim(str(row["question"]), 120)
            a = clean_and_trim(str(row["answer"]), 160)
            if len(q) >= 3 and len(a) >= 3:
                pairs.append(f"<user> {q}\n<bot> {a}\n")
                added += 1
                if added >= 1500:
                    break
    print(f"   Добавлено живых реплик: {added}")
except Exception as e:
    print(f"Ошибка при чтении russian_dialogues: {e}")

random.shuffle(pairs)
with open(sft_path, "w", encoding="utf-8") as f:
    f.writelines(pairs)

print(f"Готово! Итого записано {len(pairs)} диалогов в {sft_path}")

import os
import random
from datasets import load_dataset

base_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(base_dir, "sft_dataset.txt")

pairs = []

# 1. Загружаем 2 000 коротких живых диалогов (потоково, без скачивания всего файла на 1.4 ГБ)
print("Загрузка живых диалогов из Den4ikAI/russian_dialogues...")
ds_chat = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True)
count_chat = 0
for row in ds_chat:
    if row.get("relevance") == 1 and row.get("question") and row.get("answer"):
        q = row["question"].strip().replace("\n", " ")
        a = row["answer"].strip().replace("\n", " ")
        if 2 < len(q) < 120 and 2 < len(a) < 150:
            pairs.append(f"<user> {q}\n<bot> {a}\n")
            count_chat += 1
            if count_chat >= 2000:
                break

# 2. Загружаем 1 000 полезных диалогов из IlyaGusev/saiga_scored
print("Загрузка умных диалогов из IlyaGusev/saiga_scored...")
ds_saiga = load_dataset("IlyaGusev/saiga_scored", split="train", streaming=True)
count_saiga = 0
for row in ds_saiga:
    msgs = row.get("messages", [])
    if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
        q = msgs[0]["content"].strip().replace("\n", " ")
        a = msgs[1]["content"].strip().replace("\n", " ")
        # Берём не слишком длинные ответы, чтобы помещались в окно контекста
        if 5 < len(q) < 150 and 10 < len(a) < 250:
            pairs.append(f"<user> {q}\n<bot> {a}\n")
            count_saiga += 1
            if count_saiga >= 1000:
                break

# Перемешиваем диалоги
random.shuffle(pairs)

with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(pairs)

print(f"Готово! Собрано {len(pairs)} диалогов в файл {out_path}")

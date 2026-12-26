import os
import numpy as np
import tiktoken
from datasets import load_dataset

base_dir = os.path.dirname(os.path.abspath(__file__))

# 1. Скачиваем 1% русской Википедии (~20 000 статей — оптимально для ноутбука)
print("Загрузка статей Википедии...")
dataset = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train[:1%]")

# 2. Загружаем готовый BPE-токенизатор (словарь 100 277 токенов)
enc = tiktoken.get_encoding("cl100k_base")
eot_id = enc.eot_token

# 3. Кодируем статьи и сохраняем в train.bin
print("Кодирование статей в train.bin...")
all_ids = []
for i, row in enumerate(dataset):
    all_ids.extend(enc.encode_ordinary(row["text"]))
    all_ids.append(eot_id)
    if (i + 1) % 2000 == 0:
        print(f"Обработано статей: {i + 1} / {len(dataset)}")

arr = np.array(all_ids, dtype=np.uint32)
bin_path = os.path.join(base_dir, "train.bin")
arr.tofile(bin_path)
print(f"Готово! Создан {bin_path} ({len(arr):,} токенов, vocab_size={enc.n_vocab})")

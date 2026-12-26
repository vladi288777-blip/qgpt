import os
import glob
import numpy as np
import sentencepiece as spm

base_dir = os.path.dirname(os.path.abspath(__file__))
raw_dir = os.path.join(base_dir, "raw_data")
os.makedirs(raw_dir, exist_ok=True)

extensions = ("*.txt", "*.md", "*.py", "*.json", "*.csv", "*.log")
files = []
for ext in extensions:
    files.extend(glob.glob(os.path.join(raw_dir, "**", ext), recursive=True))

if not files:
    print(f"Папка {raw_dir} пока пустая! Сначала запусти fetch_knowledge.py или положи туда тексты.")
    exit()

print(f"Найдено файлов: {len(files)}")

# Объединяем файлы во временный корпус для обучения SentencePiece
merged_corpus = os.path.join(base_dir, "_temp_corpus.txt")
with open(merged_corpus, "w", encoding="utf-8") as out_f:
    for path in files:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as in_f:
                text = in_f.read().strip()
                if text:
                    out_f.write(text + "\n")
        except Exception as e:
            print(f"Пропущен файл {path}: {e}")

# 1. Обучаем BPE-токенизатор на 12 000 токенов
vocab_size = 12000
model_prefix = os.path.join(base_dir, "spm_tokenizer")

print(f"Обучение SentencePiece BPE-словаря ({vocab_size} токенов)...")
spm.SentencePieceTrainer.train(
    input=merged_corpus,
    model_prefix=model_prefix,
    vocab_size=vocab_size,
    model_type="bpe",
    character_coverage=0.9995,
    user_defined_symbols=["<user>", "<bot>"],
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    input_sentence_size=200000,
    shuffle_input_sentence=True
)

# 2. Кодируем весь корпус в train.bin
sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
print("Кодирование текстов в train.bin...")

all_ids = []
eos_id = sp.eos_id()
with open(merged_corpus, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            all_ids.extend(sp.encode(line))
            all_ids.append(eos_id)

os.remove(merged_corpus)  # Удаляем временный файл

arr = np.array(all_ids, dtype=np.uint16)
bin_path = os.path.join(base_dir, "train.bin")
arr.tofile(bin_path)
print(f"Готово! Созданы spm_tokenizer.model и train.bin ({len(arr):,} токенов)")

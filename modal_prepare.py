import os
import modal

app = modal.App("prepare-qwen-pile")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "sentencepiece", "datasets")
)

vol = modal.Volume.from_name("my-gpt-vol", create_if_missing=True)

@app.function(image=image, volumes={"/data": vol}, timeout=3600 * 2, cpu=8, memory=32768)
def build_mega_dataset():
    import numpy as np
    import sentencepiece as spm
    from datasets import load_dataset

    corpus_path = "/data/mega_corpus.txt"
    model_prefix = "/data/spm_tokenizer"
    bin_path = "/data/train.bin"

    with open(corpus_path, "w", encoding="utf-8") as f:
        print("1/4: Скачивание Википедии (15% RU + 3% EN)...")
        ds_ru = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train[:15%]")
        for row in ds_ru:
            if len(row["text"]) > 150:
                f.write(row["text"].strip() + "\n")

        ds_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train[:3%]")
        for row in ds_en:
            if len(row["text"]) > 150:
                f.write(row["text"].strip() + "\n")

        print("2/4: Скачивание Stack Exchange (код, Linux, математика, физика)...")
        ds_se = load_dataset("HuggingFaceH4/stack-exchange-preferences", split="train", streaming=True)
        se_count = 0
        for row in ds_se:
            q = (row.get("question") or "").strip()
            answers = row.get("answers") or []
            if q and answers:
                best_ans = max(answers, key=lambda x: x.get("pm_score", 0)).get("text", "").strip()
                if len(q) > 20 and len(best_ans) > 30:
                    f.write(f"<user> {q}\n<bot> {best_ans}\n")
                    se_count += 1
                    if se_count >= 150000:
                        break
        print(f"   Записано веток Stack Exchange: {se_count}")

        print("3/4: Скачивание живых диалогов и образовательных текстов (FineWeb-Edu + Russian Dialogues)...")
        try:
            ds_chat = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True)
            chat_count = 0
            for row in ds_chat:
                if row.get("relevance") == 1 and row.get("question") and row.get("answer"):
                    q = str(row["question"]).strip()
                    a = str(row["answer"]).strip()
                    if len(q) > 3 and len(a) > 3:
                        f.write(f"<user> {q}\n<bot> {a}\n")
                        chat_count += 1
                        if chat_count >= 150000:
                            break
            print(f"   Записано живых диалогов: {chat_count}")

            ds_edu = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            edu_count = 0
            for row in ds_edu:
                txt = (row.get("text") or "").strip()
                if 200 < len(txt) < 10000:
                    f.write(txt + "\n")
                    edu_count += 1
                    if edu_count >= 80000:
                        break
            print(f"   Записано образовательных статей FineWeb-Edu: {edu_count}")
        except Exception as e:
            print(f"Предупреждение на 3-м этапе (продолжаем с тем, что собрано): {e}")

    print("4/4: Обучение словаря SentencePiece (32 000 токенов) и запись train.bin...")
    spm.SentencePieceTrainer.train(
        input=corpus_path,
        model_prefix=model_prefix,
        vocab_size=32000,
        model_type="bpe",
        character_coverage=0.9995,
        user_defined_symbols=["<user>", "<bot>", "<think>", "</think>"],
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        input_sentence_size=1000000,
        shuffle_input_sentence=True
    )

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    eos_id = sp.eos_id()

    chunk = []
    with open(corpus_path, "r", encoding="utf-8") as in_f, open(bin_path, "wb") as out_f:
        for line in in_f:
            line = line.strip()
            if line:
                chunk.extend(sp.encode(line))
                chunk.append(eos_id)
                if len(chunk) >= 5_000_000:
                    np.array(chunk, dtype=np.uint16).tofile(out_f)
                    chunk.clear()
        if chunk:
            np.array(chunk, dtype=np.uint16).tofile(out_f)

    os.remove(corpus_path)
    vol.commit()
    total_tokens = os.path.getsize(bin_path) // 2
    print(f"Готово! В облаке создан train.bin на {total_tokens:,} токенов!")

@app.local_entrypoint()
def main():
    build_mega_dataset.remote()

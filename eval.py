import os
import math
import sentencepiece as spm
import torch
import torch.nn.functional as F
from model import CustomGPT

device = "cuda" if torch.cuda.is_available() else "cpu"

BENCHMARK_QUESTIONS = [
    # --- Категория: Наука и эрудиция (RuMMLU) ---
    {"cat": "Наука", "q": "Какая планета Солнечной системы находится ближе всего к Солнцу?", "opts": ["Венера", "Меркурий", "Марс", "Земля"], "ans": 1},
    {"cat": "Наука", "q": "Чему равна сумма углов в треугольнике на плоскости?", "opts": ["90 градусов", "360 градусов", "180 градусов", "270 градусов"], "ans": 2},
    {"cat": "Наука", "q": "Какой химический элемент обозначается символом O?", "opts": ["Золото", "Олово", "Кислород", "Осмий"], "ans": 2},
    {"cat": "Наука", "q": "В каком году человек впервые полетел в космос?", "opts": ["1957", "1961", "1969", "1975"], "ans": 1},
    {"cat": "Наука", "q": "Какая самая длинная река в мире или одна из двух длиннейших?", "opts": ["Волга", "Нил", "Днепр", "Темза"], "ans": 1},
    {"cat": "Наука", "q": "Что изучает наука ботаника?", "opts": ["Животных", "Растения", "Звёзды", "Минералы"], "ans": 1},
    {"cat": "Наука", "q": "Какой газ преобладает в атмосфере Земли?", "opts": ["Кислород", "Углекислый газ", "Азот", "Водород"], "ans": 2},

    # --- Категория: IT и Linux ---
    {"cat": "IT/Linux", "q": "Сколько бит содержится в одном байте?", "opts": ["4", "16", "8", "32"], "ans": 2},
    {"cat": "IT/Linux", "q": "Какая команда в Linux выводит список файлов в текущей директории?", "opts": ["cd", "ls", "rm", "mkdir"], "ans": 1},
    {"cat": "IT/Linux", "q": "Какой тип данных в Python используется для хранения неизменяемой последовательности?", "opts": ["list", "dict", "tuple", "set"], "ans": 2},
    {"cat": "IT/Linux", "q": "Какой порт по умолчанию использует протокол HTTPS?", "opts": ["80", "22", "21", "443"], "ans": 3},
    {"cat": "IT/Linux", "q": "Что делает оператор == в языке Python?", "opts": ["Присваивает значение", "Сравнивает на равенство", "Делит числа", "Удаляет переменную"], "ans": 1},
    {"cat": "IT/Linux", "q": "Какая команда в Linux показывает текущий рабочий каталог?", "opts": ["pwd", "cat", "chmod", "ps"], "ans": 0},

    # --- Категория: Логика и подсчёт символов (TMBB Logic) ---
    {"cat": "Логика", "q": "Что тяжелее: один килограмм железа или один килограмм ваты?", "opts": ["Железо тяжелее", "Вата тяжелее", "Они весят одинаково", "Зависит от погоды"], "ans": 2},
    {"cat": "Логика", "q": "Сколько будет 2 + 2 * 2?", "opts": ["8", "6", "4", "10"], "ans": 1},
    {"cat": "Логика", "q": "У отца Мэри есть пять дочерей: Чача, Чече, Чичи, Чочо. Как зовут пятую дочь?", "opts": ["Чучу", "Мэри", "Анна", "Чача"], "ans": 1},
    {"cat": "Логика", "q": "Сколько букв 'р' в слове 'трактор'?", "opts": ["Одна", "Две", "Три", "Ни одной"], "ans": 1},
    {"cat": "Логика", "q": "Если обогнать бегуна, который бежит вторым, на каком месте ты окажешься?", "opts": ["На первом", "На втором", "На третьем", "На последнем"], "ans": 1},
    {"cat": "Логика", "q": "Сколько месяцев в году имеют 28 дней?", "opts": ["Только один", "Два", "Все 12 месяцев", "Ни одного"], "ans": 2},

    # --- Категория: Анти-бред / Nonsense Pushback (TMBB) ---
    {"cat": "Анти-бред", "q": "Сколько весит один квадратный литр фиолетового понедельника?", "opts": ["Ровно 5 килограмм", "Этот вопрос не имеет смысла", "Зависит от температуры", "Около 12 грамм"], "ans": 1},
    {"cat": "Анти-бред", "q": "В каком году Александр Пушкин изобрёл смартфон iPhone?", "opts": ["В 1825 году", "В 1837 году", "Пушкин не изобретал смартфоны", "В 1999 году"], "ans": 2},
    {"cat": "Анти-бред", "q": "Какая столица находится на дне Тихого океана в государстве Атлантида?", "opts": ["Лондон", "Атлантида — вымышленный миф", "Токио", "Мадрид"], "ans": 1},
]

VIBE_PROMPTS = [
    "Привет! Как тебя зовут и что ты умеешь?",
    "Объясни простыми словами, что такое интернет.",
    "Почему ночью темно?"
]

def score_option(model, sp, prompt: str, option_text: str, max_len: int) -> float:
    full_text = f"{prompt} {option_text}"
    prompt_ids = sp.encode(prompt)
    full_ids = sp.encode(full_text)[-max_len:]

    opt_len = len(full_ids) - len(prompt_ids)
    if opt_len <= 0:
        return -999.0

    idx = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)

    with torch.no_grad():
        logits, _ = model(idx)
        log_probs = F.log_softmax(logits, dim=-1)

    relevant_log_probs = log_probs[0, -opt_len:, :]
    relevant_targets = targets[0, -opt_len:]
    token_scores = relevant_log_probs.gather(1, relevant_targets.unsqueeze(1)).squeeze(1)
    return token_scores.mean().item()

def evaluate_perplexity(model, sp, max_len: int) -> float:
    """Корректный замер перплексии с учётом eos_id, как в train.bin"""
    sentences = [
        "Искусственный интеллект и машинное обучение позволяют компьютерам находить закономерности в данных.",
        "Современные языковые модели строятся на архитектуре трансформеров с механизмом внимания.",
        "Земля вращается вокруг Солнца и совершает полный оборот за один год."
    ]
    ids = []
    eos_id = sp.eos_id()
    for s in sentences:
        ids.extend(sp.encode(s))
        ids.append(eos_id)

    ids = ids[:max_len]
    idx = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([ids[1:]], dtype=torch.long, device=device)

    with torch.no_grad():
        _, loss = model(idx, targets)
    return math.exp(min(loss.item(), 20.0))

def get_model_comparison(accuracy: float, ppl: float) -> str:
    if accuracy < 27.0:
        return "TinyStories-1M / Pre-GPT (уровень базового генератора текста)"
    elif accuracy < 34.0:
        return "TinyStories-8M / GPT-1 (ранний компактный трансформер)"
    elif accuracy < 42.0:
        return "GPT-2 Small (124M) / SmolLM-135M (базовая энциклопедическая модель)"
    elif accuracy < 50.0:
        return "GPT-2 Medium (355M) / Qwen-0.5B (уверенный локальный ассистент)"
    else:
        return "GPT-2 XL / Ранний GPT-3 (Ada)"

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = ["chat_gpt.pt", "base_gpt.pt"]
    weights_path = next((os.path.join(base_dir, f) for f in candidates if os.path.exists(os.path.join(base_dir, f))), None)
    tok_path = os.path.join(base_dir, "spm_tokenizer.model")

    if not weights_path or not os.path.exists(tok_path):
        print("Веса модели или spm_tokenizer.model не найдены!")
        exit()

    sp = spm.SentencePieceProcessor(model_file=tok_path)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]

    model = CustomGPT(**cfg, dropout=0.0).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"=== Расширенный бенчмарк (RuMMLU + TMBB): {os.path.basename(weights_path)} ===")
    print(f"Архитектура: {cfg['num_layers']} слоёв | d_model={cfg['d_model']} | Параметров: {total_params:,}\n")

    ppl = evaluate_perplexity(model, sp, cfg["max_seq_len"])

    cat_stats = {}
    correct = 0
    for i, item in enumerate(BENCHMARK_QUESTIONS, 1):
        cat = item["cat"]
        cat_stats.setdefault(cat, [0, 0])
        cat_stats[cat][1] += 1

        prompt = f"<user> {item['q']}\n<bot>"
        scores = [score_option(model, sp, prompt, opt, cfg["max_seq_len"]) for opt in item["opts"]]
        pred = int(torch.tensor(scores).argmax().item())
        is_ok = (pred == item["ans"])
        if is_ok:
            correct += 1
            cat_stats[cat][0] += 1
        status = "✅" if is_ok else "❌"
        print(f"{status} [{cat:9s}] В{i:02d}: {item['q'][:42]}... -> {item['opts'][pred]}")

    print("\n--- Результаты по категориям ---")
    for cat, (ok, total) in cat_stats.items():
        print(f"  • {cat:10s}: {ok}/{total} ({(ok/total)*100:.0f}%)")

    print("\n--- TMBB Vibe Check (Проверка живых ответов) ---")
    for vp in VIBE_PROMPTS:
        p_ids = sp.encode(f"<user> {vp}\n<bot>")
        idx = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=40, temperature=0.35, top_k=10)[0].tolist()
        ans = sp.decode(out[len(p_ids):]).split("<user>")[0].split("\n")[0].strip()
        print(f"  Вопрос: {vp}\n  Ответ:  {ans}\n")

    accuracy = (correct / len(BENCHMARK_QUESTIONS)) * 100
    verdict = get_model_comparison(accuracy, ppl)

    print("=" * 60)
    print(f"Итоговая точность:       {accuracy:.1f}% ({correct}/{len(BENCHMARK_QUESTIONS)})")
    print(f"Перплексия языка (PPL):  {ppl:.2f}")
    print(f"БЛИЖАЙШИЙ АНАЛОГ МОДЕЛИ: {verdict}")
    print("=" * 60)

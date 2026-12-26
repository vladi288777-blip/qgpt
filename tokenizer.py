import json
import numpy as np

class CustomBPE:
    def __init__(self):
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab_size = 256

    def train(self, text: str, vocab_size: int = 1024):
        ids = list(text.encode("utf-8"))
        for i in range(vocab_size - 256):
            stats = {}
            for pair in zip(ids, ids[1:]):
                stats[pair] = stats.get(pair, 0) + 1
            if not stats:
                break
            top_pair = max(stats, key=stats.get)
            new_id = 256 + i
            new_ids, j = [], 0
            while j < len(ids):
                if j < len(ids) - 1 and (ids[j], ids[j + 1]) == top_pair:
                    new_ids.append(new_id)
                    j += 2
                else:
                    new_ids.append(ids[j])
                    j += 1
            ids = new_ids
            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]
        self.vocab_size = len(self.vocab)

    def encode(self, text: str) -> np.ndarray:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = {pair: self.merges.get(pair, float("inf")) for pair in zip(ids, ids[1:])}
            pair = min(stats, key=stats.get)
            if pair not in self.merges:
                break
            new_id = self.merges[pair]
            new_ids, j = [], 0
            while j < len(ids):
                if j < len(ids) - 1 and (ids[j], ids[j + 1]) == pair:
                    new_ids.append(new_id)
                    j += 2
                else:
                    new_ids.append(ids[j])
                    j += 1
            ids = new_ids
        return np.array(ids, dtype=np.int64)

    def decode(self, ids) -> str:
        raw = b"".join(self.vocab[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str):
        data = {
            "merges": {f"{k[0]},{k[1]}": v for k, v in self.merges.items()},
            "vocab": {str(k): list(v) for k, v in self.vocab.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.merges = {tuple(map(int, k.split(","))): v for k, v in data["merges"].items()}
        self.vocab = {int(k): bytes(v) for k, v in data["vocab"].items()}
        self.vocab_size = len(self.vocab)

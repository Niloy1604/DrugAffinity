"""
SMILES Tokenizer & Pure-NumPy GRU Sampler for Local Laptop Inference
of Models Trained on Kaggle TPU v5e-8 (Phase 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"


def tokenize_smiles(smiles: str) -> List[str]:
    """Tokenize SMILES preserving two-character halogens (Cl, Br) and bracketed atoms."""
    tokens: List[str] = []
    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "[":
            end = smiles.find("]", i)
            if end != -1:
                tokens.append(smiles[i : end + 1])
                i = end + 1
                continue
        if i + 1 < n and smiles[i : i + 2] in ("Cl", "Br"):
            tokens.append(smiles[i : i + 2])
            i += 2
            continue
        tokens.append(ch)
        i += 1
    return tokens


class SmilesVocabulary:
    """Bidirectional SMILES token vocabulary."""

    def __init__(self, tokens: Optional[Sequence[str]] = None) -> None:
        base = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        seen = set(base)
        ordered = list(base)
        for tok in tokens or []:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        self.itos: List[str] = ordered
        self.stoi: Dict[str, int] = {t: idx for idx, t in enumerate(ordered)}

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_smiles_list(cls, smiles_list: Sequence[str]) -> "SmilesVocabulary":
        toks: List[str] = []
        for smi in smiles_list:
            toks.extend(tokenize_smiles(smi))
        return cls(sorted(set(toks)))

    def encode(self, smiles: str, max_len: int = 128) -> List[int]:
        ids = [self.bos_id] + [
            self.stoi.get(t, self.unk_id) for t in tokenize_smiles(smiles)[: max_len - 2]
        ] + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        chars: List[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id, self.unk_id):
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
        return "".join(chars)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"itos": self.itos}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SmilesVocabulary":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["itos"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-3)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class NumpySmilesGRUSampler:
    """
    Pure-NumPy 1-layer GRU sampler compatible with weights exported from
    kaggle/train_phase1_generative_tpu.py (requires zero PyTorch locally).
    """

    def __init__(self, weights_path: Path, vocab_path: Path) -> None:
        self.vocab = SmilesVocabulary.load(vocab_path)
        npz = np.load(weights_path)
        self.emb = npz["emb"]              # (V, E)
        self.w_ih = npz["gru_weight_ih"]   # (3H, E)
        self.w_hh = npz["gru_weight_hh"]   # (3H, H)
        self.b_ih = npz["gru_bias_ih"]     # (3H,)
        self.b_hh = npz["gru_bias_hh"]     # (3H,)
        self.fc_w = npz["fc_weight"]       # (V, H)
        self.fc_b = npz["fc_bias"]         # (V,)
        self.hidden_size = int(self.w_hh.shape[1])

    def _step(self, token_id: int, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.emb[token_id]
        gi = self.w_ih @ x + self.b_ih
        gh = self.w_hh @ h + self.b_hh
        H = self.hidden_size
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        h_next = (1.0 - z) * n + z * h
        logits = self.fc_w @ h_next + self.fc_b
        return logits, h_next

    def sample(
        self,
        n_samples: int = 32,
        max_len: int = 100,
        temperature: float = 0.9,
        seed: int = 42,
        prefix_smiles: Optional[str] = None,
    ) -> List[str]:
        rng = np.random.default_rng(seed)
        results: List[str] = []
        prefix_ids = (
            [self.vocab.stoi.get(t, self.vocab.unk_id) for t in tokenize_smiles(prefix_smiles)]
            if prefix_smiles
            else []
        )

        for _ in range(n_samples):
            h = np.zeros(self.hidden_size, dtype=np.float32)
            cur = self.vocab.bos_id
            seq: List[int] = []

            for pid in prefix_ids:
                _, h = self._step(cur, h)
                cur = pid
                seq.append(cur)

            for _ in range(max_len):
                logits, h = self._step(cur, h)
                probs = _softmax(logits, temperature=temperature)
                nxt = int(rng.choice(len(self.vocab), p=probs))
                if nxt == self.vocab.eos_id:
                    break
                seq.append(nxt)
                cur = nxt

            results.append(self.vocab.decode(seq))
        return results

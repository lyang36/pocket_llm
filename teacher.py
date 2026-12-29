"""NumPy inference for the stories260K checkpoint and its 512-piece tokenizer.

Binary layouts and conventions: https://github.com/karpathy/llama2.c/blob/master/run.c
For small CPU batches set OPENBLAS_NUM_THREADS=1 before importing NumPy.
"""
from functools import lru_cache
from math import prod
from pathlib import Path
import re
import struct

import numpy as np


class Tokenizer:
    """Byte fallback BPE with the same dummy prefix as llama2.c."""

    def __init__(self, path):
        pieces, self.scores = [], []
        with Path(path).open("rb") as src:
            max_length, = struct.unpack("<I", src.read(4))
            for _ in range(512):
                score, size = struct.unpack("<fI", src.read(8))
                piece = src.read(size)
                if size > max_length or len(piece) != size:
                    raise ValueError("Invalid token length")
                pieces.append(piece.decode("utf-8"))
                self.scores.append(score)
            if src.read(1):
                raise ValueError("Expected exactly 512 tokens")
        self.pieces = pieces
        self.ids = {s: i for i, s in enumerate(pieces) if i >= 259}
        if any(" " in s[1:] for s in self.ids):
            raise ValueError("This encoder needs word-initial spaces only")
        self.decoded = [s.encode("utf-8") for s in pieces]
        self.decoded[3:259] = [bytes([i]) for i in range(256)]

    @lru_cache(maxsize=32768)
    def _word(self, word):
        # No multi-character piece in tok512 crosses an internal space.
        # Merging per word makes frequent words cheap and preserves priorities.
        tokens = []
        for char in word:
            if char in self.ids:
                tokens.append(self.ids[char])
            else:
                tokens.extend(b + 3 for b in char.encode("utf-8"))
        while len(tokens) > 1:
            best_score, best_i = -float("inf"), None
            for i, (a, b) in enumerate(zip(tokens, tokens[1:])):
                merged = self.ids.get(self.pieces[a] + self.pieces[b])
                if merged is not None and self.scores[merged] > best_score:
                    best_score, best_i, best_id = self.scores[merged], i, merged
            if best_i is None:
                break
            tokens[best_i:best_i + 2] = [best_id]
        return tuple(tokens)

    def encode(self, text):
        """Return a list of token IDs with a leading BOS and no trailing EOS."""
        tokens = [1]
        if text:
            for word in re.findall(r" [^ ]*", " " + text):
                tokens.extend(self._word(word))
        return tokens

    def decode(self, ids):
        chunks = []
        after_bos = False
        for i in ids:
            if i not in (1, 2):
                part = self.decoded[i]
                chunks.append(part.removeprefix(b" ") if after_bos else part)
            after_bos = i == 1
        return b"".join(chunks).decode("utf-8", errors="replace")


def _norm(x, scale):
    return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)) * scale


class Teacher:
    """Causal transformer with rotary positions, grouped queries and tied logits."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        d, width, layers, heads, kv, vocab, context = struct.unpack_from("<7i", raw)
        if (d, width, layers, heads, kv, vocab, context) != (64, 172, 5, 8, 4, 512, 512):
            raise ValueError("Expected legacy stories260K.bin")
        self.heads, self.kv, self.context = heads, kv, context
        self.size = d // heads
        kd = kv * self.size
        offset = 28

        def take(*shape):
            nonlocal offset
            values = np.frombuffer(raw, dtype="<f4", offset=offset, count=prod(shape))
            offset += values.nbytes
            return values.reshape(shape)

        self.embed = take(vocab, d)
        attn_norm = take(layers, d)
        qkv = np.concatenate([take(layers, m, d) for m in (d, kd, kd)], axis=1)
        out = take(layers, d, d)
        ffn_norm = take(layers, d)
        gate = take(layers, width, d)
        down = take(layers, d, width)
        gate_up = np.concatenate([gate, take(layers, width, d)], axis=1)
        self.layers = list(zip(attn_norm, qkv, out, ffn_norm, gate_up, down))
        self.final = take(d)
        self.n_params = (offset - 28) // 4
        # The legacy checkpoint ends with two precomputed rotary tables.
        cos, sin = take(2, context, self.size // 2)
        self.rotation = cos + 1j * sin
        if offset != len(raw):
            raise ValueError("Unexpected checkpoint size")
        self.mask = np.triu(np.full((context, context), -np.inf, dtype=np.float32), 1)

    def _attention(self, x, qkv):
        batch, length, dim = x.shape
        h, kv, size = self.heads, self.kv, self.size
        projected = (x @ qkv.T).reshape(batch, length, h + 2 * kv, size)
        # Adjacent coordinate pairs are the real and imaginary parts of RoPE.
        projected[:, :, :h + kv].view(np.complex64)[:] *= self.rotation[:length, None]
        q, k, v = np.split(projected.transpose(0, 2, 1, 3), [h, h + kv], axis=1)
        q = q.reshape(batch, kv, h // kv, length, size)
        scores = q @ k[:, :, None].swapaxes(-2, -1)
        scores *= size ** -0.5
        scores += self.mask[:length, :length]
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        mix = (scores @ v[:, :, None]).reshape(batch, h, length, size)
        return mix.transpose(0, 2, 1, 3).reshape(batch, length, dim)

    def logits(self, ids):
        """Map [batch, time] IDs to float32 [batch, time, 512] next-token scores.

        Right-padding with any vocabulary ID is fine. Ignore padded outputs.
        """
        ids = np.asarray(ids)
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.context:
            raise ValueError("Expected [batch, time] with 1 <= time <= 512")
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(self.embed)):
            raise ValueError("Expected integer token IDs in [0, 511]")
        x = self.embed[ids]
        for a, qkv, out, f, gate_up, down in self.layers:
            x += self._attention(_norm(x, a), qkv) @ out.T
            gate, up = np.split(_norm(x, f) @ gate_up.T, 2, axis=-1)
            x += ((gate / (1 + np.exp(-gate))) * up) @ down.T
        return _norm(x, self.final) @ self.embed.T

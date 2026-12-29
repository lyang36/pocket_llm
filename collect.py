"""Fetch immutable inputs, partition stories, and label prefixes with the teacher."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from teacher import Teacher, Tokenizer

ROOT = Path(os.environ.get("EXPERIMENT_ROOT", "."))
DATA = ROOT / "data"
MODEL = "https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/"
CORPUS = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/"
FILES = {
    "stories260K.bin": (MODEL, "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"),
    "tok512.bin": (MODEL, "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"),
    "TinyStories-valid.txt": (CORPUS, "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
}


def fetch(model_only=False):
    DATA.mkdir(exist_ok=True, parents=True)
    for name, (base, digest) in FILES.items():
        if model_only and base != MODEL:
            continue
        path = DATA / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(base + name, timeout=120) as src:
                raw = src.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        if not path.exists():
            path.write_bytes(raw)


def stories():
    text = (DATA / "TinyStories-valid.txt").read_text(encoding="utf8")
    # Skip the initial fragment. Deduplicate and group identical openings.
    unique = {}
    for story in text.split("<|endoftext|>")[1:]:
        story = story.strip()
        if story:
            unique.setdefault(story[:160], story)
    return [unique[k] for k in sorted(unique, key=lambda s: hashlib.sha256(s.encode()).digest())]


def init():
    global model, tok
    model = Teacher(DATA / "stories260K.bin")
    tok = Tokenizer(DATA / "tok512.bin")


def query(args):
    batch, n = args
    # BOS + n prefix tokens + one next-token label. Zero is reserved for padding.
    ids = np.zeros((len(batch), n + 2), np.int16)
    for i, text in enumerate(batch):
        row = tok.encode(text)[:n+2]
        ids[i, :len(row)] = row
    logits = model.logits(ids[:, :-1])[:, 1:, :]
    return ids[:, 1:-1], ids[:, 2:], logits.argmax(axis=-1).astype(np.int16)


def main():
    fetch()
    rows = stories()
    print(f"{len(rows)} unique openings", flush=True)
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        for split, texts, n in (("fit", rows[:8192], 160), ("dev", rows[8192:9216], 256),
                                ("test", rows[9216:11264], 256)):
            batches = [(texts[i:i+8], n) for i in range(0, len(texts), 8)]
            arrays = [np.concatenate(v) for v in zip(*pool.map(query, batches))]
            np.savez(DATA / f"{split}.npz", x=arrays[0], gold=arrays[1], teacher=arrays[2])
            print(split, len(texts), np.count_nonzero(arrays[1]), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--model-only"]:
        fetch(model_only=True)
    else:
        main()

"""Check Lily's exact answers and how often she emits a known reply."""
import argparse
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
NAMED = {"what should i call you?": "you're Ada!", "hello, forest friend!": "hello, Ada!"}


def load(dataset):
    rows = []
    for line in (HERE / (dataset + ".txt")).read_text(encoding="ascii").splitlines():
        questions, answer = line.split("\t")
        rows.extend((q, answer) for q in questions.split("|"))
    return rows


def check_probe(probe, previous, answers):
    def key(q):
        return re.sub("[^a-z]", "", q.lower())

    seen = {key(q) for rows in previous for q, _ in rows}
    fresh = {key(q) for q, _ in probe}
    if len(probe) != 15 or len(fresh) != 15 or fresh & seen:
        raise ValueError("Expected 15 distinct probe prompts absent from prior datasets")
    if any(a not in answers for _, a in probe):
        raise ValueError("Probe target missing from training replies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", nargs="?", type=Path, default=HERE / "bit.py")
    parser.add_argument("--show", action="store_true", help="print each prediction")
    args = parser.parse_args()
    datasets = {d: load(d) for d in ("lily_train", "lily_context", "lily_blind", "contrast_check")}
    answers = {a for _, a in datasets["lily_train"]}
    probe = load("bit_probe")
    check_probe(probe, [*datasets.values(), load("lily_test")], answers)
    datasets["bit_probe"] = probe
    datasets["bit_extra"] = load("bit_extra")
    fresh = load("bit_fresh")
    key = lambda q: re.sub("[^a-z]", "", q.lower())
    previous = {key(q) for rows in [*datasets.values(),load("lily_test")] for q,_ in rows}
    if len(fresh)!=32 or len({key(q) for q,_ in fresh}-previous)!=32 or len({a for _,a in fresh}&answers)!=32:
        raise ValueError("Expected 32 new prompts with different targets")
    datasets["bit_fresh"] = fresh
    reply = runpy.run_path(str(args.script))["reply"]
    print(f"{args.script.name} ({args.script.stat().st_size} bytes)")
    for dataset, rows in datasets.items():
        for name in ("", "Ada") if dataset in ("lily_train", "lily_context", "bit_extra") else ("",):
            slots = NAMED if name else {}
            familiar = {slots.get(a, a) for a in answers}
            hits = known = 0
            for q, a in rows:
                expected = slots.get(a, a)
                result = reply(q, name)
                hits += result == expected
                known += result in familiar
                if args.show:
                    diff = "" if result == expected else f" (expected {expected!r})"
                    print(f"{q!r} => {result!r}{diff}")
            print(f"{dataset:15} {name or '-':3}  exact {hits:3}/{len(rows)}  familiar {known:3}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()

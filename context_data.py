from pathlib import Path
import random
from short_clean import clean


def examples():
    rows = {}
    for filename in ("lily_train.txt", "lily_context.txt"):
        for row in Path(__file__).with_name(filename).read_text(encoding="ascii").splitlines():
            qs,answer = row.split("\t")
            for raw in qs.split("|"):
                q = clean(raw)
                if rows.setdefault(q,answer) != answer:
                    raise ValueError(f"Conflicting targets for {q!r}")
    named={"what should i call you?":"you're $!", "hello, forest friend!":"hello, $!"}
    pairs = list(rows.items())
    pairs += [(q+"$",named.get(a,a)) for q,a in rows.items()]
    # The CLI stores the name but sends every letter through the transformer.
    for name in "ada mira kai lee alex sam robin jo zoe bea lynn charlie anna riley max sky bob ellie amy polly quinn lucy sophia".split():
        for phrase in ("my name is ","call me "):
            pairs.append((phrase+name+"$$","nice to meet you, $!"))
    assert max(len(q)+len(a)+1 for q,a in pairs)<=72
    return pairs


def variations():
    """Train on extra ways of framing a question without adding runtime rules."""
    rng=random.Random(123)
    rows=[]
    for question,answer in examples():
        if question.endswith("$$"):
            continue
        s=question.rstrip("$")
        mark=question[len(s):]
        for left,right in (("hey ",""),("please ",""),("lily ",""),(""," please"),
                           (""," today"),(""," lily"),(""," now"),(""," too"),
                           (""," right now"),(""," my friend"),(""," again")):
            q=left+s+right+mark
            if len(q)+len(answer)<72: rows.append((q,answer))
        for _ in range(3):
            words=s.split()
            words.insert(rng.randint(0,len(words)),rng.choice("really just very maybe also now kindly well".split()))
            q=" ".join(words)+mark
            if len(q)+len(answer)<72: rows.append((q,answer))
    for _ in range(800):
        name="".join(rng.choices("abcdefghijklmnopqrstuvwxyz",k=rng.randint(2,10)))
        rows.append((rng.choice(["my name is ","call me "])+name+"$$","nice to meet you, $!"))
    return rows

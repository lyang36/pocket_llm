"""Check learned patterns, vocabulary integrity and training overlap at the token level."""
from pathlib import Path
import runpy
from bit_words import TAGS,examples,practice,words,token
from short_clean import clean
from verify_bit import load

HERE=Path(__file__).resolve().parent
def ids(q):
    return tuple(map(token,words(q)))

def main():
    vocab={w for q,a in examples() if not q.endswith('$$') for w in words(q)}|{'$$'}
    assert len(set(map(token,vocab))-{len(TAGS)})==len(vocab)==328
    rows=practice()
    r=runpy.run_path(str(HERE/'bit.py'))['reply']
    assert token('unseenword')==token('?')==len(TAGS)
    for q,a in rows:
        text=q.rstrip('$')
        name='Ada' if q.endswith('$') else ''
        assert r(text.replace('?','unseenword'),name,q.endswith('$$'))==a.replace('$',name),q
    print(len(rows),'practice cases matched, including names and unknown-word patterns')
    seen={ids(q) for q,a in rows}
    noisy={t[:j]+(len(TAGS),)+t[j:] for t in seen for j in range(len(t))}
    fresh=load('bit_fresh')
    assert len({ids(clean(q)) for q,a in fresh}-seen)==32
    strict=[(q,a) for q,a in fresh if ids(clean(q)) not in noisy]
    assert len(strict)==27
    for file in ('short_std.py','bit.py'):
        reply=runpy.run_path(str(HERE/file))['reply']
        print(file, sum(reply(q)==a for q,a in strict),'of',len(strict),'with possible augmented patterns excluded')
if __name__=='__main__':main()

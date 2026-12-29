"""Make a small perfect hash of the training vocabulary, independent of the answers."""
from context_data import examples as old
from pathlib import Path
def examples():
    rows=old()
    slot={a:b for q,a in rows for t,b in rows if t==q+'$'}
    for row in Path(__file__).with_name('bit_extra.txt').read_text('ascii').splitlines():
        qs,a=row.split('\t')
        for q in qs.split('|'):rows.extend([(q,a),(q+'$',slot[a])])
    return rows
def words(q):
    a=q.rstrip('$')
    return a.split()+[q[len(a):] or '_']

def lexicon():
    vocab=sorted({w for q,a in examples() if not q.endswith('$$') for w in words(q)}|{'$$'})
    for n in range(len(vocab)+12,len(vocab)+80,2):
        for k in range(101,161,2):
            groups=[[] for _ in range(k)]
            for w in vocab:
                x=int.from_bytes(w.encode())
                groups[x%k].append(x)
            off=['!']*k
            tags=['~']*n
            for i in sorted(range(k),key=lambda i:-len(groups[i])):
                g=groups[i]
                for c in range(35,126):
                    ix=[(x+c)%n for x in g]
                    if len(set(ix))==len(ix) and all(tags[j]=='~' for j in ix):
                        off[i]=chr(c)
                        for j,x in zip(ix,g):tags[j]=chr(35+x%89)
                        break
                else:break
            else:
                return ''.join(off),''.join(tags)
H,TAGS=lexicon()
def token(w):
    x=int.from_bytes(w.encode())
    i=(x+ord(H[x%len(H)]))%len(TAGS)
    return i if ord(TAGS[i])==35+x%89 else len(TAGS)
if __name__=='__main__':
    print(len(H),len(TAGS),H,TAGS)

def practice():
    """Additional training on mixed and unfamiliar topics. A question mark is an unknown word."""
    rows=examples()
    d=dict(rows)
    for prototype,questions in [
        ('how are you','hello how are you|hi how are you|hey how are you doing|hello how are you today|how are you lily|hi how are you today'),
        ('what is my name','do you know who i am|tell me my name'),
        ('what is your name','hi what is your name|hello who are you called|hello what is your name'),
        ('no','i hate you|i do not like you|i hate it'),
        ('i am sad','i am sad and tired|i am so sad|i am not feeling good'),
        ('can you help me','i need help|can you help me please'),
        ('tell me a joke','hey tell me a joke|please tell a funny joke|a funny joke|tell me a funny joke'),
        ('tell me a story','can you tell a story|tell me a short story|hey tell me a story'),
        ('talk to me',"?|? ?|? ? ?|? ? ? ?|? ? ? ? ?|what is ?|what is|where is the ?|what is the ?|what about ?|tell me a ?|who is ?|what is your favorite ?|do you like ?|can you ? ?|can you ?|what is ? ?|do you know ?|do you know about ?|how about the ? ?|what do you think about ?|i like ?|i love ?|? the ?|? ? ? ? ? ? ?|? of the ?|why is ?|tell me about ?|what is ? of ?|what is the ? of ?|what is the ? of the ?|how do i ?|how to ?|? you ?|i am ?|i'm ?|i am ? ?|how much is ?|who are ?|where is ?|are you ?|is ? ?|i want ?|i have a ?|? is ?|what's the ?|what's your favorite ?")
    ]:
        for q in questions.split('|'):
            for suffix in ('','$'):
                rows.append((q+suffix,d[prototype+suffix]))
    return rows

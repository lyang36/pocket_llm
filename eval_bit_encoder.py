"""Check encoder targets separately from the character generator."""
from bit_words import token,words
from bit_words import examples
from collect import DATA,np
from verify_bit import load
from short_clean import clean
import sys
def test(f,show=False):
    z=np.load(f)
    E,A,B,U,R=[z[f'w{i}']*float(r) for i,r in enumerate(z['s'])]
    classes=sorted({a for q,a in examples()})
    def select(q):
        x=E[[token(w) for w in words(q)]]
        def soft(z):
            e=np.exp(z-z.max(-1,keepdims=True))
            return e/e.sum(-1,keepdims=True)
        x=x+soft(x@A@x.T-1e6*np.triu(np.ones((len(x),len(x))),1))@x@B
        return classes[(soft(U@x.T)@x@R.T).argmax()]
    print(f.stem,z['s'],end=' ')
    for name in ('train','lily_test','lily_blind','contrast_check'):
        rows=examples() if name=='train' else [(clean(q),a) for q,a in load(name)]
        ok=0
        for q,a in rows:
            r=select(q)
            ok+=a==r
            if show and r!=a:print(q,r)
        print(ok,len(rows),end='  ')
    print()
if __name__=='__main__':
    for f in DATA.glob('bin_enc_*_ok.npz'):test(f,'--show' in sys.argv)

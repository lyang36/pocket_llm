"""Pack binary attention and next-character weights and check them bit for bit."""
from base64 import b85encode
from collections import Counter
import runpy,sys
from pathlib import Path
from bit_words import H,TAGS,examples
from collect import ROOT,DATA,np
HERE=Path(__file__).resolve().parent
V=''.join(w for w,n in Counter(''.join(sorted({a+'\n' for q,a in examples()}))).most_common())

def build(enc='bin_enc_16_41_ok',dec='rank_76_36_1_ok',filename=ROOT/'bit.py'):
    with np.load(DATA/(enc+'.npz')) as z:
        E,A,B,U,R=[z[f'w{i}'] for i in range(5)]
        S=tuple(round(float(r),5) for r in z['s'][1:4])
    with np.load(DATA/(dec+'.npz')) as z:
        C,L,F,O=[z[f'w{i}'] for i in range(4)]
    # Keep modes that need a name together so the runtime can mask unavailable slots.
    labels=sorted({a for q,a in examples()})
    order=sorted(range(len(labels)),key=lambda i:'$' in labels[i])
    R,C=R[order],C[order]
    rank=C.shape[1]
    matrices=(E,A.T,B.T,U,R,C,L,F,O)
    weights=np.concatenate([m.ravel() for m in matrices])
    assert set(weights)=={-1,1}
    bits=''.join(map(str,(weights>0).astype(int)))
    payload=b85encode(int('1'+bits,2).to_bytes(len(bits)//8+1)).decode()
    text=f'V={V!r}\nS={S}\ns={payload!r}\nH={H!r}\nT={TAGS!r}\n'
    core=(HERE/'bit_core.py.in').read_text('ascii')
    for k,v in dict(WIDTH=E.shape[1],RANK=rank,ENTRY=len(E),HASH=len(H),SIZE=len(TAGS)).items():
        core=core.replace(k,str(v))
    src=(text+core).encode('ascii')
    assert all(32<=b<127 or b==10 for b in src)
    filename.write_bytes(src)
    m=runpy.run_path(str(filename))
    assert not list(m['J'])
    raw=''.join(str((w+1)//2) for k in 'EABUR' for row in ([m[k]] if k=='U' else m[k]) for w in row)
    raw+=''.join(f'{i:0{rank}b}' for k in 'CLFO' for i in m[k])
    assert raw==bits
    for c,target in zip(C,[labels[i] for i in order]):
        t=''
        j=V.index('\n')
        for p in L:
            j=int((O.astype(int)@((c+p)*F[j]+c*p)).argmax())
            if V[j]=='\n':break
            t+=V[j]
        assert t==target,(t,target)
    print(enc,dec,len(bits),'bits',len(payload),'ASCII weight characters',len(src),'bytes',len(src.splitlines()),'lines')
if __name__=='__main__':build(*sys.argv[1:])

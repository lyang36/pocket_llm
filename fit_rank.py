"""An autoregressive binary factor model for the teacher's next-character labels."""
import sys
from train_bit import T,F,np,DATA,teacher
from context_model import VOCAB
from context_data import examples
from collections import Counter
alphabet="".join(k for k,v in Counter(''.join(sorted({a+'\n' for q,a in examples()}))).most_common())
def fit(h,seed,steps,mode=1):
    assert mode==1
    T.manual_seed(seed)
    targets=teacher()[1]
    c,p=T.where(targets>=0)
    trans=T.tensor([alphabet.find(k) for k in VOCAB])
    e=trans[T.where(p==0,1,targets[c,p-1])]
    y=trans[targets[c,p]]
    shape=(56,33,33,33)
    W=(T.randn(sum(shape),h)*.16).requires_grad_()
    opt=T.optim.Adam([W],lr=.04)
    def logits(w):
        C,P,E,O=w.split(shape)
        a,b,f=C[c],P[p],E[e]
        z=(a+b)*f+a*b
        return F.linear(z,O)
    best=(9999,9999)
    for i in range(steps):
        frac=i/steps
        fac=1.3*90**frac
        opt.param_groups[0]['lr']=.035*(1.3/fac)**.8
        w=T.tanh(W*fac)
        z=logits(w)
        loss=F.cross_entropy(z*(.4 if not mode else .23),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%40==0 or i==steps-1:
            with T.no_grad():
                s=W.sign()
                z=logits(s)
                err=(z.argmax(1)!=y).sum().item()
                score=err,round(float(F.cross_entropy(z*.9,y)),6)
                if score<best:
                    best=score
                    np.savez(DATA/f'rank_{h}_{seed}_{mode}.npz',**{f'w{i}':w.numpy().astype('b') for i,w in enumerate(s.split(shape))})
                if i%400==0:print(i,seed,score,best,flush=True)
                if not err:break
    print(seed,best,flush=True)
if __name__=='__main__':fit(*map(int,sys.argv[1:]))

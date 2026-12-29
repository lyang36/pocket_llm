"""Optimize the hard signs directly using learned weight initialization."""
import sys
from collections import Counter
from collect import np,DATA
from context_data import examples
def arrays():
    a=sorted({a for q,a in examples()})
    alphabet=''.join(w for w,n in Counter(''.join(s+'\n' for s in a)).most_common())
    t=[(i,j,alphabet.index(e),alphabet.index(y)) for i,s in enumerate(a) for j,(e,y) in enumerate(zip('\n'+s,s+'\n'))]
    return np.array(t).T
def tune(tag,steps=15):
    seed=int(tag.split('_')[2])
    rng=np.random.default_rng(seed)
    X=arrays()
    y=X[3]
    model=np.load(DATA/(tag+'.npz'))
    W=[model['w%d'%i].astype('f') for i in range(4)]
    h=W[0].shape[1]
    a,b,f=[w[t] for t,w in zip(X,W[:3])]
    logits=((a+b)*f+a*b)@W[3].T
    r=np.arange(len(y))
    bias=np.where(np.arange(33)<y[:,None],2.,0.).astype('f')
    bias[r,y]=-1e5
    for epoch in range(steps):
        margin=max(0,6-epoch)
        for j in rng.permutation(h):
            k=W[-1][:,j]
            delta=k-k[y,None]
            diff=(logits-logits[r,y,None])+bias+margin
            def cost(d):return np.square(np.maximum(0,d)).sum(1)
            for i in rng.permutation(3):
                t=X[i]
                z=-2*W[i][t,j]*(W[i-1 if i else 2][X[i-1 if i else 2],j]+W[(i+1)%3][X[(i+1)%3],j])
                alt=diff+z[:,None]*delta
                gain=np.bincount(t,cost(diff)-cost(alt),minlength=len(W[i]))
                flip=gain>0
                W[i][flip,j]*=-1
                use=flip[t]
                diff[use]=alt[use]
                logits[use]+=z[use,None]*k
        wrong=logits.argmax(1)!=y
        print(tag,epoch,wrong.sum(),flush=True)
        if not any(wrong):
            np.savez(DATA/(tag+'_ok.npz'),**{f'w{i}':w.astype('b') for i,w in enumerate(W)})
            return
    for epoch in range(8):
        for i in rng.permutation(3):
            order=rng.permutation(len(W[i]))
            for key in order:
                sel=X[i]==key
                yy=y[sel]
                l=logits[sel]
                if np.all(l.argmax(1)==yy):continue
                n=len(yy)
                r=np.arange(n)
                t=X[:,sel]
                z=-2*W[i][key]*(W[(i+2)%3][t[(i+2)%3]]+W[(i+1)%3][t[(i+1)%3]])
                delta=z.T[:,:,None]*W[3].T[:,None,:]
                dl=delta-delta[:,r,yy,None]
                diff=(l-l[r,yy,None])+bias[sel]
                def cost(v):return np.square(np.maximum(0,v)).sum((-2,-1))
                err=cost(diff)
                best=err,None
                for j in rng.permutation(h):
                    costs=cost(dl+dl[j]+diff)
                    costs[j]=cost(dl[j]+diff)
                    if costs.min()<best[0]:
                        k=costs.argmin()
                        best=costs[k],list({j,k})
                        if best[0]==0:break
                if best[0]<err:
                    flips=best[1]
                    logits[sel]+=delta[flips].sum(0)
                    W[i][key,flips]*=-1
        wrong=logits.argmax(1)!=y
        print(tag,epoch,'pair',wrong.sum(),flush=True)
        if not any(wrong):
            np.savez(DATA/(tag+'_ok.npz'),**{f'w{i}':w.astype('b') for i,w in enumerate(W)})
            return
if __name__=='__main__':tune(sys.argv[1])

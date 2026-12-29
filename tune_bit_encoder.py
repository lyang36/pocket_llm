"""Directly tune individual and paired sign flips on mistakes and low margins."""
import sys
from bit_words import practice,token,words,TAGS
from collect import DATA,np

def tune(tag):
    rng=np.random.default_rng(46)
    z=np.load(DATA/(tag+'.npz'))
    E,A,B,U,R=[z[f'w{i}'].astype('f') for i in range(5)]
    e,a,b,u,_=z['s']
    scale=np.round([a*e*e,b,u*e],5)
    rows=practice()
    classes=sorted({a for q,a in rows})
    X=[[token(w) for w in words(q)] for q,a in rows]
    Y=[classes.index(a) for q,a in rows]
    for t in ('_', '$'):
        for n in range(1,8):
            X.append([len(TAGS)]*n+[token(t)])
            Y.append(classes.index("i'm here. tell me more!"))
    # A name is an open slot. Exercise all possible single-word inputs for that slot.
    for i in range(len(E)):
        for phrase in ('my name is','call me'):
            X.append([token(w) for w in phrase.split()]+[i,token('$$')])
            Y.append(classes.index('nice to meet you, $!'))
    Y=np.array(Y)
    L=max(map(len,X))
    X=np.array([x+[-1]*(L-len(x)) for x in X])
    M=np.triu(np.full((L,L),-1e5,dtype='f'),1)
    n,d=E.shape
    idx=np.arange(len(Y))
    def soft(x):
        p=np.exp(x-x.max(-1,keepdims=True))
        return p/p.sum(-1,keepdims=True)
    def forward(x,t):
        a,b,u=scale
        h=x+soft(((x@A)*a)@x.swapaxes(-2,-1)+M)@x@(B*b)
        z=soft((U*u)@h.swapaxes(-2,-1)+np.where(t<0,-1.e5,0.)[:,None])@h
        z=z[...,0,:]
        return z/np.maximum(.001,np.sqrt((z**2).mean(-1,keepdims=True)))
    def loss(v,y):
        m=v-v[...,np.arange(len(y)),y,None]
        m[...,np.arange(len(y)),y]=-1e3
        worst=m.max(-1)
        return np.logaddexp(0,4*worst).sum(-1)
    for epoch in range(16):
        h=forward(E[X],X)
        v=h@R.T
        diff=v-v[idx,Y,None]
        diff[idx,Y]=-1e3
        worst=diff.max(-1)
        order=rng.permutation(np.unique(X[worst>-.25]))
        print(tag,epoch,(worst>=0).sum(),worst.max(),flush=True)
        if worst.max()<-.01:break
        flips=np.eye(d,dtype='f')
        if epoch>1:
            i,j=np.triu_indices(d,1)
            flips=np.vstack((flips,flips[i]+flips[j]))
        for k in order:
            if k<0:continue
            ix=np.where((X==k).any(1))[0]
            t=X[ix]
            y=Y[ix]
            orig=loss(v[ix],y)
            if orig<.01:continue
            candidates=E[k]*(1-2*flips)
            for start in range(0,len(candidates),max(1,1600//len(t))):
                cand=candidates[start:start+max(1,1600//len(t))]
                x=np.where((t==k)[None,:,:,None],cand[:,None,None,:],E[t][None])
                g=forward(x,t)
                score=g@R.T
                err=loss(score,y)
                l=err.argmin()
                if err[l]+1.e-6<orig:
                    E[k]=cand[l]
                    h[ix]=g[l]
                    v[ix]=score[l]
                    orig=err[l]
        for k in rng.permutation(len(R)):
            rest=np.where(np.arange(56)==k,-1e3,v)
            correct=v[idx,Y]
            maxrest=rest.max(1)
            rest[idx,Y]=-1e3
            alt=rest.max(1)
            candidates=R[k]*(1-2*np.vstack((np.zeros((1,d)),flips)))
            z=candidates@h.T
            margin=np.where(Y==k,maxrest-z,np.maximum(alt,z)-correct)
            err=np.logaddexp(0,4*margin).sum(1)
            best=err.argmin()
            R[k]=candidates[best]
            v[:,k]=z[best]
    np.savez(DATA/(tag+'_ok.npz'),s=np.array([1,*scale,1]),
             **{f'w{i}':v.astype('b') for i,v in enumerate((E,A,B,U,R))})
if __name__=='__main__':tune(sys.argv[1])

"""Train a binary prompt-attention network to predict a discrete conditioning code."""
import sys
from train_bit import T,F,binary_fit,prompts
from bit_words import TAGS,words,token,practice

def fit(d,seed,steps,extra=0):
    rows=practice()
    classes=prompts()
    tokens=[[token(w) for w in words(q)] for q,a in rows]
    if extra:
        k=classes.index("i'm here. tell me more!")
        for mark in ('_', '$'):
            for n in range(1,6):
                tokens.append([len(TAGS)]*n+[token(mark)])
                rows.append(('',classes[k]))
    items=T.full((len(tokens),max(map(len,tokens))+1),-1)
    for i,t in enumerate(tokens):items[i,:len(t)]=T.tensor(t)
    Y=T.tensor([classes.index(a) for q,a in rows])
    L=items.shape[1]
    blocked=T.ones(L,L,dtype=T.bool).triu(1)
    m=len(TAGS)+1
    def objective(w,evaluate):
        E,A,B,U,R=w
        j=items
        y=Y
        if not evaluate:
            choose=T.randint(len(Y),(256,))
            j,y=j[choose],Y[choose]
            if extra:
                # Occasionally insert a neutral unknown word between input words.
                b=T.randint(L,j.shape[:1])
                t=T.arange(L)[None,:]-((b[:,None]<=T.arange(L))&(T.rand(len(j),1)<.23)).long()
                j=T.where((t<b[:,None])&(t!=T.arange(L)),m-1,j.gather(1,t.clamp(min=0)))
        x=E[j]
        a=(x@A@x.transpose(-1,-2)).masked_fill(blocked,-1.e6).softmax(-1)
        x=x+(a@x)@B
        p=F.linear(x,U).transpose(1,2).masked_fill((j<0)[:,None],-1.e6).softmax(-1)
        z=(p@x)[:,0]
        out=F.linear(z*T.rsqrt(z.square().mean(-1,True)+.001),R)
        loss=F.cross_entropy(out,y)
        if evaluate:
            return int((out.argmax(-1)!=y).sum()),round(float(loss),6)
        return loss
    binary_fit([(m,d),(d,d),(d,d),(1,d),(56,d)],[1,1/d,.6/d**.5,.6,.65],objective,
               seed,steps,f'bin_enc_{d}_{seed}',rate=.015,warm=.14)
if __name__=='__main__':fit(*map(int,sys.argv[1:]))

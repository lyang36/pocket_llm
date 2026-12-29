"""Extract the teacher's predictions and fit binary weights by annealing the sign function."""
import torch as T
import torch.nn.functional as F
from collect import DATA,np
from context_model import data,forward
from context_data import examples

T.set_num_threads(2)

def prompts():
    return sorted({a for q,a in examples()})

def teacher():
    with np.load(DATA/'context_32_18_23_tuned.npz') as z:
        w=[T.tensor(z[f'w{i}']).float()*float(r) for i,r in enumerate(z['s'])]
    chosen={a:q for q,a in examples()}
    inputs,targets=data([(chosen[a],a) for a in prompts()])
    y=forward(inputs,w).argmax(-1)
    assert T.equal(y[targets!=-1],targets[targets!=-1])
    return w,T.nn.utils.rnn.pad_sequence([ys[t!=-1] for ys,t in zip(y,targets)],True,-1)

def binary_fit(shape,scales,objective,seed,steps,tag,rate=.009,warm=.16):
    T.manual_seed(seed)
    params=[T.nn.Parameter(T.randn(r,c)*.18) for r,c in shape]
    scale=T.nn.Parameter(T.tensor(scales).float().log())
    optim=T.optim.Adam([{'params':params},{'params':[scale]}])
    def snap():
        return [T.where(p>=0,1.,-1.) for p in params]
    def weights(bits):
        return [b*s for b,s in zip(bits,scale.exp())]
    n=sum(p.numel() for p in params)
    best=None
    print(tag,n,'bits',flush=True)
    for i in range(steps+1):
        progress=i/steps
        a=max(0,(progress-warm)/(1-warm))
        if i%200==0 or i==steps:
            with T.no_grad():
                bits=snap()
                score=objective(weights(bits),True)
                if best is None or score<best:
                    best=score
                    np.savez(DATA/(tag+'.npz'),s=scale.exp().numpy(),
                             **{f'w{j}':v.numpy().astype('int8') for j,v in enumerate(bits)})
                print(i,'soft',round(float(loss.detach()),4) if i else '-',score,flush=True)
                if score[0]==0 and a>.75: break
        optim.zero_grad(set_to_none=True)
        for g,lr in zip(optim.param_groups,[rate,.006]):
            g['lr']=lr*(.005+.995*(1-a)**2)
        p=T.cat([x.flatten() for x in params])
        sign=T.where(p>=0,1.,-1.)
        v=p+(sign-p).detach()*(1-(1-progress)**2)
        soft=[u.view_as(x) for x,u in zip(params,v.split([x.numel() for x in params]))]
        loss=objective(weights(soft),False)
        loss.backward()
        T.nn.utils.clip_grad_norm_(params+[scale],1.)
        optim.step()
        with T.no_grad():
            for p in params:p.clamp_(-1,1)
    print(tag,'best',best,flush=True)

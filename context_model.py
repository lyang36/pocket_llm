"""Shared character IDs, masked training targets and transformer forward pass."""
import torch
import torch.nn.functional as F

VOCAB = " \nabcdefghijklmnopqrstuvwxyz.,?!'$"


def data(rows):
    questions, targets = [], []
    for q, a in rows:
        ids = list(map(VOCAB.index, q+"\n"+a+"\n"))
        n = len(ids)-1
        questions.append(ids[:-1] + [0]*(72-n))
        targets.append([-1]*len(q) + ids[len(q)+1:] + [-1]*(72-n))
    return torch.tensor(questions), torch.tensor(targets)


def forward(ids, weights):
    d = 16
    angles = torch.arange(72)[:,None]*10.**-torch.arange(4)
    co, si = angles.cos(), angles.sin()

    def rotate(x):
        a,b = x[...,::2],x[...,1::2]
        return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)

    def norm(x):
        return x*torch.rsqrt(x.square().mean(-1,True)+1e-5)

    E,*body,Z = weights
    x=E[ids]
    for qkv,out,ff,down in zip(*[iter(body)]*4):
        q,k,v = (F.linear(norm(x),qkv).reshape(len(ids),72,-1,8)
                 .transpose(1,2).split([d//8,d//16,d//16],1))
        z = F.scaled_dot_product_attention(rotate(q),rotate(k).repeat_interleave(2,1),
                                            v.repeat_interleave(2,1),is_causal=True)
        x=x+F.linear(z.transpose(1,2).reshape_as(x),out)
        a,b=F.linear(norm(x),ff).chunk(2,-1)
        x=x+F.linear(F.silu(a)*b,down)
    return F.linear(norm(x)*Z,E)

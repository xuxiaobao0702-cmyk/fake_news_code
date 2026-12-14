"""Synthetic initialization diagnostic. The first construction fixes the RNG
stream used to generate the same 32 examples for every comparison.
This probe measures input variation, not accuracy or statistical significance.
"""
import torch, ot
import torch.nn.functional as F
from previous_branch import Evidence
from local_relation import LocalEvidence
import original_d3 as d3
torch.manual_seed(123)
torch.set_num_threads(1)
_ = Evidence('main')  # Reproduce the probe's original random stream.
kernel=d3.OTKernelProjection()
data=[]
mass=[]
with torch.no_grad():
    for i in range(32):
        def tokens(n):
            return F.normalize(F.normalize(torch.randn(n,512),dim=-1)+F.normalize(torch.randn(1,512),dim=-1),dim=-1)
        t,v=tokens(32),tokens(196)
        a,b=kernel(t[None],v[None])
        c=torch.cdist(a[0],b[0]);c=c/(c.max()+1e-8)
        plan=ot.bregman.sinkhorn_log(torch.ones(32)/32,torch.ones(196)/196,c,reg=.002,numItermax=500,stopThr=1e-3)
        q=plan/(plan.sum(-1,keepdim=True)+1e-8)
        p=(t@v.T/.07).softmax(-1)
        r=q-p
        mass.append((r.relu().sum(-1)-(-r).relu().sum(-1)).abs())
        m=(p+q)/2
        js=.5*(p*((p+1e-8).log()-(m+1e-8).log())+q*((q+1e-8).log()-(m+1e-8).log())).sum(-1)
        s=torch.stack([r.abs().sum(-1)*.5,r.abs().max(-1).values,js,torch.zeros_like(js)],-1)
        data.append((t,v,q,p,s,plan))
print('max mass gap',torch.cat(mass).max().item())
for seed in (123,456,789):
    for name in ['v1','main','unsigned','plain']:
        torch.manual_seed(seed)
        model=Evidence('main') if name=='v1' else LocalEvidence(name)
        head=model.output if name=='v1' else model.readout
        rows=[]
        handle=head.register_forward_pre_hook(lambda m,x: rows.append(x[0].detach()))
        with torch.no_grad():
            for t,v,q,p,s,T in data:
                model(t,v,T,.07,1e-8) if name=='v1' else model(t,v,q,p,s)
        handle.remove()
        x=torch.stack(rows)
        rms=(x-x.mean(0)).square().mean().sqrt()
        print(seed, name, 'rms',float(x.square().mean().sqrt()),'centered_rms',float(rms),'centered_ratio',float(rms/x.square().mean().sqrt()))

"""Previous residual prototype, used only by probe_scale.py."""
import torch
from torch import nn
from torch.nn import functional as F

class Evidence(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(512, 16, bias=False)
        self.mlp = nn.Sequential(nn.Linear(52,64), nn.GELU(), nn.Linear(64,32))
        self.output = nn.Linear(64,32, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self,t,v,T,tau,delta):
        t=F.normalize(t,dim=-1); v=F.normalize(v,dim=-1)
        P=(t @ v.T / tau).softmax(-1)
        Q=T/(T.sum(-1,keepdim=True)+delta)
        R=Q-P
        plus=R.clamp_min(0); minus=(-R).clamp_min(0)
        if self.mode == 'unsigned':
            plus=minus=R.abs()*0.5
        elif self.mode == 'semantic':
            plus=minus=P*0.5
        a=plus.sum(-1,keepdim=True); b=minus.sum(-1,keepdim=True)
        u=self.project(t)
        vp=self.project(v)
        ep=plus @ vp; en=minus @ vp
        # Mass-weighted semantic evidence: no unstable division by tiny residual mass.
        x=torch.cat([u*(a+b),ep,en,a,b,plus.max(-1,keepdim=True).values,minus.max(-1,keepdim=True).values],-1)
        if self.mode == 'capacity':
            D=R.abs(); M=(P+Q)*0.5
            js=0.5*(Q*((Q+1e-8).log()-(M+1e-8).log())+P*((P+1e-8).log()-(M+1e-8).log())).sum(-1,keepdim=True)
            stats=torch.cat([0.5*D.sum(-1,keepdim=True),D.max(-1,keepdim=True).values,js,torch.zeros_like(js)],-1)
            # Same parameter budget, only original statistics; all projection columns used.
            u=self.project(stats.repeat(1,128))
            x=torch.cat([u,u,u,stats],-1)
        z=self.mlp(x)
        return self.output(torch.cat([z.mean(0),z.max(0).values],-1))

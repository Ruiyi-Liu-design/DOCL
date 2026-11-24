# Independent loop adapted from the archived mixed-training oracle.
# Original SHA256: 07c824f646dc8d98fd301e8beef1b2c7cd4196aeef497eaaf7b70b6147f40e8a
"""Independent synthetic-only optimizer loop and R49 oracle; no real-data entry."""
import hashlib,random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from model.docl import DOCLDenoiser
from vendor.AnoDDAE.src.model import DiffusionDenoiser,DiffusionScheduler
def train100(method,x,seed,bs,device,callback,lr,beta_end,l,c):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 net=(DOCLDenoiser if method!='DDAE-C'else DiffusionDenoiser)(x.shape[1],[1024,512] if method=='DOCL' else [512,512],4,activation='lrelu').to(device)
 sch=DiffusionScheduler(50,device,beta_end=beta_end);opt=torch.optim.Adam(net.parameters(),lr=lr)
 loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.arange(len(x))),batch_size=bs,shuffle=True)
 gen=torch.Generator(device=device if method!='DDAE-C'else'cpu').manual_seed(seed+1_000_000)
 def encode(v,t):
  if method!='DDAE-C':return net.encode(v,t.float())
  return net.network[:-1](torch.cat([v,net.sine_cosine_transform_timesteps(t)],dim=1))
 for epoch in range(1,101):
  net.train()
  for cpu_v,ids in loader:
   v=cpu_v.to(device);t=torch.randint(1,50,(len(v),),device=device).long();xt,_=sch.q_sample(v,t)
   rec=F.mse_loss(net(xt,t.float()),v);loss=rec
   if method=='DDAE-C':
    ix=torch.randint(len(x),(len(v),),generator=gen);positive=torch.from_numpy(x)[ix].to(device)
    z0=encode(v,t);zp=encode(positive,t);zt=encode(xt,t)
    pos=(z0-zp).square().sum(1);neg=F.relu(1+t.float()/50-torch.linalg.vector_norm(z0-zt,dim=1)).square()
    aux=.5*(pos.mean()+neg.mean());loss=.5*rec+.5*aux
   elif method!='DDAE_R49'and epoch>20:
    first=torch.randint(49,(len(v),),generator=gen,device=gen.device)
    second=torch.randint(48,(len(v),),generator=gen,device=gen.device);second=second+(second>=first).long()
    tw=(torch.minimum(first,second)+1).to(device);ts=(torch.maximum(first,second)+1).to(device)
    eps=torch.randn(v.shape,dtype=v.dtype,device=gen.device,generator=gen).to(device)
    aw,ass=sch.alpha_bar[tw],sch.alpha_bar[ts]
    vw=aw.sqrt()[:,None]*v+(1-aw).sqrt()[:,None]*eps;vs=ass.sqrt()[:,None]*v+(1-ass).sqrt()[:,None]*eps
    z0=encode(v,torch.zeros_like(tw));zw=encode(vw,tw);zs=encode(vs,ts)
    z0=F.normalize(z0,p=2,dim=1,eps=1e-8);zw=F.normalize(zw,p=2,dim=1,eps=1e-8);zs=F.normalize(zs,p=2,dim=1,eps=1e-8)
    dw=1-(z0*zw).sum(1);ds=1-(z0*zs).sum(1)
    aux=F.relu(dw-ds+c*(aw-ass)).mean();loss=rec+l*aux
   opt.zero_grad();loss.backward();opt.step();callback(opt)
  if epoch%10==0:
   with torch.no_grad():
    for t in range(1,50):
     for start in range(0,len(x),8192):
      v=torch.as_tensor(x[start:start+8192],device=device);sch.q_sample(v,torch.full((len(v),),t,device=device,dtype=torch.int64))
 return net,sch,opt
def score(net,sch,x,seed,device):
 gen=torch.Generator(device=device).manual_seed(seed);total=torch.zeros(len(x),device=device)
 with torch.no_grad():
  for t in range(1,50):
   for start in range(0,len(x),8192):
    v=torch.as_tensor(x[start:start+8192],device=device);eps=torch.randn(v.shape,device=device,generator=gen);a=sch.alpha_bar[t]
    xt=a.sqrt()*v+(1-a).sqrt()*eps;ts=torch.full((len(v),),t,device=device,dtype=torch.int64)
    total[start:start+len(v)]+=torch.linalg.vector_norm(v-net(xt,ts),dim=1)
 return total.cpu().numpy()

import sys,time,os; sys.path[:0]=['/path/to/workdir/fix','/path/to/workdir/fix/scripts']
import numpy as np, torch
from torch import nn
import models_exp27 as E
from freezeguard.datasets import load
from freezeguard.windows import recordings_from
tag,names=sys.argv[1],sys.argv[2].split(','); s,r=load('daphnet',__import__('pathlib').Path('/path/to/workdir/repo/data/processed')); b=E.Bank(recordings_from(s,r)); rng=np.random.default_rng(0)
def steps(m,o,n):
    for _ in range(n):
        X,T,M=(t.to('mps') for t in b.batch(rng.integers(0,len(b.items),256))); l=(nn.functional.binary_cross_entropy_with_logits(m(E.augment(X)),T[:,:1],reduction='none')).mean(); o.zero_grad(); l.backward(); o.step(); l.item()
ms=[]
for n in names: m=E.build(n,1).to('mps').train(); o=torch.optim.AdamW(m.parameters(),lr=1e-3); steps(m,o,8); ms.append((n,m,o))
open(f'/path/to/workdir/mine/ready_{tag}','w').close()
while len([f for f in os.listdir('/path/to/workdir/mine') if f.startswith('ready_')])<int(sys.argv[3]): time.sleep(.05)
for n,m,o in ms:
    t=time.time(); steps(m,o,60); print(f'{tag} {n} {(time.time()-t)/60*1000:.0f} ms/step',flush=True)

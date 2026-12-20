import sys,time; sys.path.insert(0,'/path/to/workdir/repo')
import torch
from torch.utils.data import DataLoader
from freezeguard.datasets import load
from freezeguard.train import Windows, balanced_sampler, evaluate
from freezeguard.models import build_model
from freezeguard.windows import WindowSpec, recordings_from, split_subjects
def main():
    s,r=load('contest'); r=r[r.dataset!='contest_notype']; s=s[s.recording_id.isin(set(r.recording_id))]
    sp=split_subjects(r,seed=0); recs=recordings_from(s,r); del s
    tr=[x for x in recs if x.subject_id in set(sp['train'])]; va=[x for x in recs if x.subject_id in set(sp['val'])]
    spec=WindowSpec(); ds=Windows(tr,spec,augment='strong'); print('train windows',len(ds),'positives',int(ds.y.sum()))
    N=512*80
    for dev in ('cpu','mps'):
        for w in (0,2,4):
            torch.manual_seed(0); m=build_model('my_cnn').to(dev); opt=torch.optim.AdamW(m.parameters(),lr=2e-3); lf=torch.nn.BCEWithLogitsLoss()
            t0=time.time(); first=None
            for x,y in DataLoader(ds,batch_size=512,num_workers=w,sampler=balanced_sampler(ds.y,N)):
                opt.zero_grad(); l=lf(m(x.to(dev)),y.to(dev)); l.backward(); opt.step(); v=l.item()
                if first is None: first=time.time()
            end=time.time(); per=(end-first)/79
            print(f'{dev} workers={w} startup {first-t0:.1f}s  {per*1000:.0f} ms/step  est epoch (391 steps) {first-t0+per*390:.0f}s loss {v:.3f}',flush=True)
        t0=time.time(); evaluate('val',m,va,spec,torch.device(dev)); print(f'{dev} validation pass {time.time()-t0:.0f}s',flush=True)
if __name__=='__main__': main()

"""Long-horizon Adam run from the published Marmousi2 model (one seed/process)."""
import argparse,copy,csv,time
from pathlib import Path
import numpy as np
import torch
from continue_marmousi_training import REPO,ROOT,load,assess,write_csv,JWRNet,make_marmousi2_windows,split_marmousi2,self_supervised_loss,configure_cpu_threads

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=2000);p.add_argument('--threads',type=int,default=2);p.add_argument('--out',type=Path,default=REPO/'outputs/long_training');p.add_argument('--resume',type=int,default=None);a=p.parse_args()
    out=a.out/str(a.seed);out.mkdir(parents=True,exist_ok=True);configure_cpu_threads(a.threads);torch.manual_seed(a.seed);tic=time.perf_counter()
    d=make_marmousi2_windows(REPO/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz',seed=a.seed);split=split_marmousi2(d);rng=np.random.default_rng(a.seed)
    ti=rng.choice(split['train'],384,replace=False);vi=rng.choice(split['validation'],96,replace=False);test=split['test'];assert not set(ti)&set(vi) and not set(test)&set(ti) and not set(test)&set(vi)
    ck=load(REPO/f'checkpoints/jwrnet/JWRNet_Marmousi2_seed{a.seed}.pt');m=JWRNet(mode=ck['mode'],n_blocks=ck['M'],proximal_steps=ck['J'],coupled_step=not ck['softsplit']);m.load_state_dict(ck['state']);theta=torch.tensor(ck['theta0'],dtype=torch.float32)
    tx=torch.tensor(d['seismic'][ti].T,dtype=torch.float32);vx=torch.tensor(d['seismic'][vi].T,dtype=torch.float32);optim=torch.optim.Adam(m.parameters(),lr=.001)
    def obj(x):
        r,y,_,_,f,_=m(x,theta);return self_supervised_loss(y,x,r),float(f[0].detach())
    history=[];scores=[];best=float('inf');best_ep=0;best_state=None;first=0;offset=0.
    if a.resume is not None:
        c=load(out/f'epoch_{a.resume:04d}.pt');m.load_state_dict(c['state']);optim.load_state_dict(c['optimizer_state']);first=a.resume+1
        history=list(csv.DictReader((out/'training_history.csv').open()));scores=[r for r in csv.DictReader((out/'test_metrics.csv').open()) if r['checkpoint']!='best_val']
        prev=load(out/'best_val.pt');best=float(prev['validation_loss']);best_ep=int(prev['extra_epochs']);best_state=copy.deepcopy(prev['state']);offset=float(history[-1]['seconds'])
    milestones={0,50,100,200,300,500,750,1000,1250,1500,1750,2000,*range(2250,a.epochs+1,250),a.epochs}
    for ep in range(first,a.epochs+1):
        if ep:
            m.train();loss,_=obj(tx);optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);optim.step()
        if ep%10==0 or ep in milestones:
            m.eval()
            with torch.no_grad():tr,_=obj(tx);va,vf=obj(vx)
            tr=float(tr);va=float(va);history.append(dict(seed=a.seed,extra_epoch=ep,train_loss=tr,val_loss=va,val_freq_hz=vf,seconds=offset+time.perf_counter()-tic))
            if va<best:best=va;best_ep=ep;best_state=copy.deepcopy(m.state_dict())
        if ep in milestones:
            vals,_=assess(m,d,test,theta);scores.append(dict(seed=a.seed,checkpoint=str(ep),extra_epoch=ep,**vals));torch.save({**ck,'state':copy.deepcopy(m.state_dict()),'extra_epochs':ep,'validation_loss':va,'optimizer_state':optim.state_dict()},out/f'epoch_{ep:04d}.pt');write_csv(out/'test_metrics.csv',scores)
        if ep%100==0 or ep==a.epochs:
            print(a.seed,ep,'train',tr,'val',va,'best',best_ep,'seconds',round(time.perf_counter()-tic,2),flush=True);write_csv(out/'training_history.csv',history)
    m.load_state_dict(best_state);vals,(est,ref)=assess(m,d,test,theta);scores.append(dict(seed=a.seed,checkpoint='best_val',extra_epoch=best_ep,**vals));torch.save({**ck,'state':best_state,'extra_epochs':best_ep,'validation_loss':best},out/'best_val.pt');write_csv(out/'test_metrics.csv',scores)
    if a.seed==20260731:np.savez_compressed(out/'best_section.npz',estimate=est,truth=ref)
    print('DONE',a.seed,best_ep,'seconds',time.perf_counter()-tic,flush=True)
if __name__=='__main__':main()

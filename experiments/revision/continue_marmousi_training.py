"""Warm-start the published Marmousi2 checkpoints, retaining the original split.

No ground-truth reflectivity or clean seismic enters the training/validation
objective or checkpoint selection. Adam is restarted, since the released
checkpoints do not contain optimizer state. Epoch 0 is the published model.
"""
from pathlib import Path
import argparse,copy,csv,time,json,sys
import numpy as np
import torch
from scipy.ndimage import uniform_filter
REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'artifacts'
sys.path.insert(0,str(REPO/'src'))
from jwrnet.data import make_marmousi2_windows,split_marmousi2
from jwrnet.model import JWRNet,self_supervised_loss
from jwrnet.metrics import aligned_nrmse,correlation,support_recovery_f1,relative_nrmse,gain_align

SEEDS=(20260731,20260732,20260733)
def configure_cpu_threads(threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # An interactive session may already have initialized its thread pool.
        pass
def load(p):
    safe=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('float32')),type(np.dtype('float64'))]
    with torch.serialization.safe_globals(safe):return torch.load(p,map_location='cpu',weights_only=True)
def assemble(a,d,idx):
    s=np.zeros((1536,192),dtype=np.float64)
    for j,k in enumerate(idx):
        b=d['block'][k];t=d['trace'][k]-320;s[256*b:256*(b+1),t]=a[:,j]*d['scale'][k]
    return s
def ssim(a,b):
    a,_=gain_align(a,b);limit=max(float(np.percentile(abs(b),99.7)),1e-8)
    a=(np.clip(a,-limit,limit)+limit)/(2*limit);b=(np.clip(b,-limit,limit)+limit)/(2*limit)
    u=uniform_filter(a,7);v=uniform_filter(b,7);k=49/48
    va=k*(uniform_filter(a*a,7)-u*u);vb=k*(uniform_filter(b*b,7)-v*v);cov=k*(uniform_filter(a*b,7)-u*v)
    q=((2*u*v+.01**2)*(2*cov+.03**2))/((u*u+v*v+.01**2)*(va+vb+.03**2));return q[3:-3,3:-3].mean()
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@torch.no_grad()
def assess(model,d,idx,theta):
    model.eval();x=d['seismic'][idx].T;r=np.zeros_like(x);y=np.zeros_like(x);freq=[];op=None
    for b in range(6):
        pos=np.where(d['block'][idx]==b)[0];rr,yy,operator,_,tt,_=model(torch.tensor(x[:,pos],dtype=torch.float32),theta)
        r[:,pos]=rr.numpy();y[:,pos]=yy.numpy();freq.append(float(tt[0]));op=operator.numpy()
    ref=d['reflectivity'][idx].T;clean=d['noise_free'][idx].T;sr=assemble(r,d,idx);st=assemble(ref,d,idx)
    return dict(reflectivity_nrmse=aligned_nrmse(r,ref),corr=correlation(r,ref),f1=support_recovery_f1(r,ref),ssim=ssim(sr,st),clean_nrmse=relative_nrmse(y,clean),wavelet_nrmse=aligned_nrmse(op,d['operator_true']),freq_hz=float(np.mean(freq)),freq_abs_error=abs(float(np.mean(freq))-35)),(sr,st)

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=300);p.add_argument('--threads',type=int,default=4);p.add_argument('--out',type=Path,default=REPO/'outputs/continued_training');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    configure_cpu_threads(a.threads);history=[];scores=[];start=time.perf_counter()
    print('torch',torch.__version__,'CPU threads',torch.get_num_threads(),'extra epochs',a.epochs,flush=True)
    for seed in SEEDS:
        tic=time.perf_counter();torch.manual_seed(seed);d=make_marmousi2_windows(REPO/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz',seed=seed);split=split_marmousi2(d);rng=np.random.default_rng(seed)
        ti=rng.choice(split['train'],384,replace=False);vi=rng.choice(split['validation'],96,replace=False);test=split['test']
        assert not set(ti)&set(vi) and not set(test)&set(ti) and not set(test)&set(vi)
        ck=load(REPO/f'checkpoints/jwrnet/JWRNet_Marmousi2_seed{seed}.pt');m=JWRNet(mode=ck['mode'],n_blocks=ck['M'],proximal_steps=ck['J'],coupled_step=not ck['softsplit']);m.load_state_dict(ck['state']);theta=torch.tensor(ck['theta0'],dtype=torch.float32);assert float(theta[0])==40.
        tx=torch.tensor(d['seismic'][ti].T,dtype=torch.float32);vx=torch.tensor(d['seismic'][vi].T,dtype=torch.float32);optim=torch.optim.Adam(m.parameters(),lr=.001)
        def objective(x):
            r,y,_,_,f,_=m(x,theta);return self_supervised_loss(y,x,r),float(f[0].detach())
        saved={};best=float('inf');best_epoch=0;best_state=None
        for ep in range(a.epochs+1):
            if ep:
                m.train();loss,_=objective(tx);optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);optim.step()
            m.eval()
            with torch.no_grad():
                tr,_=objective(tx);va,vf=objective(vx)
            tr=float(tr);va=float(va)
            if va<best:best=va;best_epoch=ep;best_state=copy.deepcopy(m.state_dict())
            if ep in (0,50,100,200,300,500,a.epochs):saved[ep]=copy.deepcopy(m.state_dict())
            history.append(dict(seed=seed,extra_epoch=ep,train_loss=tr,val_loss=va,val_frequency_hz=vf,seconds=time.perf_counter()-tic))
            if ep%50==0 or ep==a.epochs:print(seed,ep,'train',round(tr,8),'val',round(va,8),'best',best_epoch,'sec',round(time.perf_counter()-tic,1),flush=True)
        # Only after the full horizon, evaluate the predeclared checkpoints and
        # the checkpoint selected exclusively by validation self-supervised loss.
        for tag,ep,state in [(str(k),k,v) for k,v in saved.items()]+[('best_val',best_epoch,best_state)]:
            m.load_state_dict(state);vals,(est,ref)=assess(m,d,test,theta);scores.append(dict(seed=seed,checkpoint=tag,extra_epoch=ep,**vals))
            if tag in ('0','best_val') and seed==SEEDS[0]:np.savez_compressed(a.out/f'section_{tag}.npz',estimate=est,truth=ref)
            if tag=='best_val':torch.save({**ck,'state':state,'extra_epochs':ep,'validation_loss':best,'optimizer_restarted':True},a.out/f'JWRNet_Marmousi2_continued_seed{seed}.pt')
            print('TEST',scores[-1],flush=True)
        write_csv(a.out/'training_history.csv',history);write_csv(a.out/'test_metrics.csv',scores)
    print('TOTAL seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()

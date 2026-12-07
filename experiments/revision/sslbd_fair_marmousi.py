"""Matched Marmousi2 SSL-BD independent implementation (Yin et al., 2024).

The model adapts to observed target windows, as the published SSL-BD workflow
requires target-specific training. Reference arrays are used only for reporting.
Train on contiguous 2D depth blocks, one block per Adam update in a fixed cycle.
One stationary wavelet and one phase estimate are shared across all target blocks.
"""
import argparse,csv,json,time,sys,copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import hilbert

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sslbd_reproduce import Reflectivity,Phase,threshold,mu_schedule,spectral_wave,conv
from jwrnet.data import make_marmousi2_windows,split_marmousi2
from jwrnet.metrics import aligned_nrmse,correlation,support_recovery_f1,relative_nrmse,gain_align
from jwrnet.wavelet import ricker,stationary_operator
from continue_marmousi_training import ssim

DATA=ROOT/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz'
SEEDS=(20260731,20260732,20260733)

def prepare(seed,scope):
    d=make_marmousi2_windows(DATA,seed=seed,true_frequency_hz=35.,snr_db=25.)
    partition=split_marmousi2(d)
    if scope=='test':ids=partition['test'];blocks=range(6)
    elif scope=='validation':
        # Predeclared pilot subset, never select blocks by their ground-truth metrics.
        ids=partition['validation'];ids=ids[(d['block'][ids]==4)&(d['trace'][ids]<304)];blocks=[4]
    else:raise ValueError(scope)
    indices=[ids[d['block'][ids]==b] for b in blocks]
    return {k:np.stack([d[k][i].T if k in ('seismic','noise_free','reflectivity') else d[k][i] for i in indices]) for k in ('seismic','noise_free','reflectivity','scale','trace','block')}

def shared_phase(pn,x,mode):
    features=pn.conv(x.T[:,None,:]); per=pn.fc(features).flatten()
    if mode=='mean_output':p=per.mean()
    elif mode=='pooled_features':p=pn.fc(features.mean(dim=0,keepdim=True)).reshape(())
    else:raise ValueError(mode)
    return p,per

def run(d,seed,mode,steps,device,out,log_every,eval_every,init='default'):
    torch.manual_seed(seed);torch.set_num_threads(6)
    out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    # Store already-normalized observations exactly as the manuscript generated them.
    x=d['seismic'];allx=np.concatenate(list(x),axis=1);n=x.shape[1]
    w0=spectral_wave(allx,101);wh=hilbert(w0).imag.astype(np.float32)
    xt=torch.tensor(x,device=device);xa=torch.tensor(allx,device=device);wt=torch.tensor(w0,device=device);ht=torch.tensor(wh,device=device)
    rn=Reflectivity().to(device);pn=Phase(n).to(device)
    # Only a diagnostic initialization, not a modification of the loss or model.
    # Center the initial reflectivity prediction using observed input alone.
    if init=='centered_output':
        with torch.no_grad():
            m=torch.stack([rn(block[None,None]).mean() for block in xt]).mean();rn.last.bias.sub_(m)
    opt=torch.optim.Adam([*rn.parameters(),*pn.parameters()],lr=1e-5)
    count=sum(p.numel() for m in (rn,pn) for p in m.parameters())
    if device=='cuda':torch.cuda.synchronize()
    init_s=time.perf_counter()-t0;start=time.perf_counter();history=[];train_time=0.
    def write(row):
        history.append(row)
        with (out/'history.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(history[0]));wr.writeheader();wr.writerows(history)
        print(row,flush=True)
    def evaluate(k,mu,elapsed):
        rn.eval();pn.eval();t=time.perf_counter()
        with torch.no_grad():
            p,per=shared_phase(pn,xa,mode);w=wt*torch.cos(p)+ht*torch.sin(p);rr=[];yy=[]
            for b in range(len(x)):
                z=threshold(rn(xt[b][None,None])[0,0],mu);rr.append(z.cpu().numpy());yy.append(conv(z,w).cpu().numpy())
            r=np.stack(rr);y=np.stack(yy);wav=w.cpu().numpy();phase=float(p)*180/np.pi
        truth=d['reflectivity'];clean=d['noise_free'];rflat=np.concatenate(list(r),axis=1);tflat=np.concatenate(list(truth),axis=1);yflat=np.concatenate(list(y),axis=1);cflat=np.concatenate(list(clean),axis=1)
        scale=d['scale'][:,None,:];sr=(r*scale).reshape(-1,r.shape[-1]);st=(truth*scale).reshape(-1,r.shape[-1]);
        wref=ricker(35.,np.arange(-50,51)*.002);wref[:14]=0;wref[-14:]=0
        lag=np.arange(n)[:,None]-np.arange(n)[None,:]+50;op=wav[np.clip(lag,0,100)]*((lag>=0)&(lag<=100))
        row=dict(step=k,mu=float(mu),train_seconds=elapsed,loss=float(np.mean((y-x)**2)),reflectivity_nrmse=aligned_nrmse(rflat,tflat),corr=correlation(rflat,tflat),f1=support_recovery_f1(rflat,tflat),ssim=float(ssim(sr,st)),clean_nrmse=relative_nrmse(yflat,cflat),observed_nrmse=relative_nrmse(y,x),phase_deg=phase,per_trace_phase_sd_deg=float(per.std(unbiased=False))*180/np.pi,wavelet_nrmse=aligned_nrmse(wav,wref),operator_nrmse=aligned_nrmse(op,stationary_operator(n,35.)),peak_hz=float(np.fft.rfftfreq(16384,.002)[np.argmax(abs(np.fft.rfft(wav,16384)))]),evaluation_seconds=time.perf_counter()-t)
        write(row)
        np.savez_compressed(out/'results.npz',estimate=r,reconstruction=y,truth=truth,observed=x,clean=clean,scale=d['scale'],trace=d['trace'],block=d['block'],wavelet=wav,initial_wavelet=w0,true_wavelet=wref,phase_deg=phase,parameter_count=count,init_seconds=init_s,train_seconds=elapsed)
        torch.save(dict(reflectivity=rn.state_dict(),phase=pn.state_dict(),optimizer=opt.state_dict(),step=k,mode=mode,seed=seed),out/'checkpoint.pt')
    print('device',device,'shape',x.shape,'params',count,'init_seconds',init_s,flush=True)
    for k in range(1,steps+1):
        rn.train();pn.train();b=(k-1)%len(x);mu=float(mu_schedule(k,10000));t=time.perf_counter()
        opt.zero_grad(set_to_none=True);p,_=shared_phase(pn,xa,mode);w=wt*torch.cos(p)+ht*torch.sin(p);r=threshold(rn(xt[b][None,None])[0,0],mu);y=conv(r,w);loss=F.mse_loss(y,xt[b]);loss.backward();opt.step()
        if device=='cuda':torch.cuda.synchronize()
        train_time+=time.perf_counter()-t
        if k%log_every==0:print('step',k,'block',b,'loss',float(loss.detach()),'training_s',round(train_time,2),flush=True)
        if k==1 or k%eval_every==0 or k==steps:evaluate(k,mu,train_time)
    (out/'protocol.json').write_text(json.dumps(dict(seed=seed,scope_shape=x.shape,mode=mode,init=init,steps=steps,threshold_horizon=10000,learning_rate=1e-5,parameter_count=count,device=device,initialization_seconds=init_s,training_seconds=train_time,total_seconds=time.perf_counter()-start+init_s,phase_scope='all observed windows',optimizer='Adam',schedule='one depth block per update, cyclic',dt=.002,snr=25,true_hz=35),indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=SEEDS[0],choices=SEEDS);a.add_argument('--scope',choices=['validation','test'],default='validation');a.add_argument('--mode',choices=['mean_output','pooled_features'],default='mean_output');a.add_argument('--init',choices=['default','centered_output'],default='default');a.add_argument('--steps',type=int,default=100);a.add_argument('--device',choices=['cpu','cuda'],default='cpu');a.add_argument('--out',type=Path,required=True);a.add_argument('--log-every',type=int,default=25);a.add_argument('--eval-every',type=int,default=100);a=a.parse_args();run(prepare(a.seed,a.scope),a.seed,a.mode,a.steps,a.device,a.out,a.log_every,a.eval_every,a.init)

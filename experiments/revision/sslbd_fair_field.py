"""SSL-BD independent field-data benchmark with matched temporal windows.

Each survey is fitted independently, without reflectivity labels. Temporal
window length/hop, trace normalization and overlap-add match JWRNet. Lateral
tiles (192 traces, hop 128) are necessary for laptop GPU memory; they are
overlap-added using a positive Hann taper. One wavelet/phase per survey.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import hilbert
from sslbd_fair_marmousi import (Reflectivity,Phase,shared_phase,threshold,
                                 spectral_wave,mu_schedule,conv)
from jwrnet.field import window_starts
from jwrnet.metrics import aligned_nrmse,correlation,relative_nrmse,gain_align

HERE=Path(__file__).resolve().parent
NAMES=('Kumano','Lu203','Lulia','TP')

def run(x,name,seed,steps,device,out,tile_width=192,eval_every=500,log_every=100):
    x=np.asarray(x,dtype=np.float32);n,m=x.shape;assert np.isfinite(x).all()
    torch.manual_seed(seed);torch.set_num_threads(6)
    out.mkdir(parents=True,exist_ok=True);tic=time.perf_counter()
    xp=np.pad(x,((0,max(0,256-n)),(0,0)));starts=window_starts(n,256,128)
    width=min(tile_width,m);columns=window_starts(m,width,min(128,width))
    blocks=np.stack([xp[s:s+256] for s in starts]);scale=np.maximum(abs(blocks).max(axis=1,keepdims=True),1e-6)
    norm=blocks/scale;allx=np.concatenate(list(norm),axis=1);w0=spectral_wave(allx,101)
    xt=torch.tensor(norm,device=device);xa=torch.tensor(allx,device=device);wt=torch.tensor(w0,device=device);ht=torch.tensor(hilbert(w0).imag.copy(),device=device)
    pairs=[(i,c) for i in range(len(starts)) for c in columns]
    rn=Reflectivity().to(device);pn=Phase(256).to(device)
    with torch.no_grad():
        rn.last.bias.sub_(torch.stack([rn(xt[i,:,c:c+width][None,None]).mean() for i,c in pairs]).mean())
    opt=torch.optim.Adam([*rn.parameters(),*pn.parameters()],lr=1e-5);count=sum(p.numel() for a in (rn,pn) for p in a.parameters())
    if device=='cuda':torch.cuda.synchronize()
    init_seconds=time.perf_counter()-tic;train_seconds=0.;hist=[];taper_t=np.hanning(258)[1:-1,None].astype(np.float32);taper_x=np.hanning(width+2)[1:-1][None,:].astype(np.float32);start=time.perf_counter()
    def evaluate(k,mu):
        rn.eval();pn.eval();t=time.perf_counter()
        with torch.no_grad():
            p,per=shared_phase(pn,xa,'mean_output');w=wt*torch.cos(p)+ht*torch.sin(p)
            r=np.zeros_like(xp);y=np.zeros_like(xp);den=np.zeros_like(xp)
            for i,c in pairs:
                a=xt[i,:,c:c+width];rr=threshold(rn(a[None,None])[0,0],mu);yy=conv(rr,w)
                st=starts[i];sl=np.s_[st:st+256,c:c+width];weight=taper_t*taper_x;s=scale[i,:,c:c+width]
                r[sl]+=rr.cpu().numpy()*s*weight;y[sl]+=yy.cpu().numpy()*s*weight;den[sl]+=weight
            assert np.all(den>0);r=(r/den)[:n];y=(y/den)[:n];wav=w.cpu().numpy();phase=float(p)*180/np.pi
        _,g=gain_align(y,x);f=np.fft.rfftfreq(16384,.002);peak=float(f[np.argmax(abs(np.fft.rfft(wav,16384)))])
        row=dict(step=k,mu=mu,train_seconds=train_seconds,native_nrmse=aligned_nrmse(y,x),native_corr=correlation(y,x),unaligned_nrmse=relative_nrmse(y,x),fit_gain=g,phase_deg=phase,per_trace_phase_sd_deg=float(per.std(unbiased=False))*180/np.pi,peak_hz_nominal=peak,evaluation_seconds=time.perf_counter()-t)
        hist.append(row);print(name,row,flush=True)
        with (out/'history.csv').open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader();wr.writerows(hist)
        np.savez_compressed(out/'results.npz',estimate=r,reconstruction=y,observed=x,wavelet=wav,initial_wavelet=w0,phase_deg=phase,peak_hz_nominal=peak,starts=starts,columns=columns,parameter_count=count,train_seconds=train_seconds,init_seconds=init_seconds)
        torch.save(dict(reflectivity=rn.state_dict(),phase=pn.state_dict(),optimizer=opt.state_dict(),step=k,seed=seed,dataset=name),out/'checkpoint.pt')
    print(name,'shape',x.shape,'windows',starts,'lateral tiles',columns,'params',count,'init_seconds',init_seconds,flush=True)
    for k in range(1,steps+1):
        rn.train();pn.train();i,c=pairs[(k-1)%len(pairs)];mu=float(mu_schedule(k,10000));t=time.perf_counter();a=xt[i,:,c:c+width]
        opt.zero_grad(set_to_none=True);p,_=shared_phase(pn,xa,'mean_output');w=wt*torch.cos(p)+ht*torch.sin(p);r=threshold(rn(a[None,None])[0,0],mu);y=conv(r,w);loss=F.mse_loss(y,a);loss.backward();opt.step()
        if device=='cuda':torch.cuda.synchronize()
        train_seconds+=time.perf_counter()-t
        if k%log_every==0:print(name,'step',k,'loss',float(loss.detach()),'train_s',round(train_seconds,2),flush=True)
        if k==1 or k%eval_every==0 or k==steps:evaluate(k,mu)
    (out/'protocol.json').write_text(json.dumps(dict(dataset=name,seed=seed,shape=[n,m],steps=steps,device=device,parameter_count=count,initialization_seconds=init_seconds,training_seconds=train_seconds,total_seconds=time.perf_counter()-start+init_seconds,dt_nominal=.002,window=256,hop=128,lateral_tile_width=width,lateral_hop=min(128,width),window_starts=starts,tile_starts=columns,mode='mean_output',init='centered_output',learning_rate=1e-5,threshold_horizon=10000,phase_scope='all normalized survey windows',field_truth_available=False),indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--name',choices=[*NAMES,'all'],default='all');a.add_argument('--device',choices=['cpu','cuda'],default='cuda');a.add_argument('--steps',type=int,default=10000);a.add_argument('--seed',type=int,default=20260731);a.add_argument('--data',type=Path,default=HERE.parents[1]/'local_data/field_sections.npz');a.add_argument('--out',type=Path,required=True);a.add_argument('--eval-every',type=int,default=500);a.add_argument('--log-every',type=int,default=100);a.add_argument('--tile-width',type=int,default=192);a=a.parse_args();d=np.load(a.data,allow_pickle=False)
    for name in NAMES if a.name=='all' else [a.name]:run(d[name],name,a.seed,a.steps,a.device,a.out/name,a.tile_width,a.eval_every,a.log_every)

"""Independent Yin et al. 2024 Fig. 3/4 reimplementation, not official code.

Chai et al. original package (Zenodo 7233751) supplies the reference hard
threshold, schedule and convolution convention. Yin changes architecture.
Figure 4 says first stride=1, text says 14; use figure to match L/8 FC size.
No author data crop or exact preprocessing/phase aggregation is available.
"""
import argparse,csv,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import savgol_filter,hilbert,fftconvolve

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from independent_validation import MODEL,REC,NX,DZ,ibm
from continue_marmousi_training import aligned_nrmse,correlation,relative_nrmse,ssim,configure_cpu_threads

class Res(nn.Module):
    def __init__(self,ci,co,k=3,skip=True):
        super().__init__();self.a=nn.Conv2d(ci,co,k,padding=k//2);self.b=nn.Conv2d(co,co,3,padding=1);self.skip=skip
    def forward(self,x):
        a=F.leaky_relu(self.a(x),.01);b=F.leaky_relu(self.b(a),.01);return a+b if self.skip else b,b

class Reflectivity(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.ModuleList([Res(1,16,29),Res(16,32),Res(32,64),Res(64,128),Res(128,256)]);self.dec=nn.ModuleList([Res(384,128),Res(192,64),Res(96,32),Res(48,16,skip=False)]);self.last=nn.Conv2d(16,1,1)
    def forward(self,x):
        saved=[]
        for b in self.enc:z,s=b(x);saved.append(s);x=z
        for b,s in zip(self.dec,reversed(saved[:-1])):x,_=b(torch.cat([s,x],dim=1))
        return self.last(x)

class Phase(nn.Module):
    def __init__(self,n):
        super().__init__();a=[nn.Conv1d(1,1,29,padding=14),nn.LeakyReLU(.01)];ci=1
        for c in (16,32,64):a += [nn.Conv1d(ci,c,4,stride=2,padding=1),nn.BatchNorm1d(c),nn.LeakyReLU(.01)];ci=c
        self.conv=nn.Sequential(*a);self.fc=nn.Sequential(nn.Flatten(),nn.Linear(64*(n//8),256),nn.LeakyReLU(.01),nn.Linear(256,1))
    def forward(self,x):return self.fc(self.conv(x.T[:,None,:])).mean()

def threshold(x,mu):return torch.where(abs(x)>=mu*abs(x).max(),x,0.)
def mu_schedule(k,horizon):return .01+.09*np.clip((k/horizon-.1)/.8,0,1)
def spectral_wave(x,support):
    a=abs(np.fft.fft(x.mean(axis=1)))
    for _ in range(3*len(x)):a=savgol_filter(a,7,3,mode='wrap')
    a=np.maximum(a,0);n=len(x);w=np.fft.fftshift(np.fft.ifft(a).real)[n//2-support//2:n//2+support//2+1];return (w/max(abs(w).max(),1e-12)).astype('float32')
def make_ref():
    # Independent 1 ms derived west-region crop; original authors' exact crop unknown.
    ids=np.arange(1000,2920,10);v=ibm(np.memmap(MODEL/'MODEL_P-WAVE_VELOCITY_1.25m.segy',dtype=REC,mode='r',offset=3600,shape=(NX,))['data'][ids]);rho=ibm(np.memmap(MODEL/'MODEL_DENSITY_1.25m.segy',dtype=REC,mode='r',offset=3600,shape=(NX,))['data'][ids]);imp=v*rho;r=(imp[:,1:]-imp[:,:-1])/(imp[:,1:]+imp[:,:-1]);t=np.cumsum(DZ*(1/v[:,:-1]+1/v[:,1:]),axis=1,dtype=np.float64);b=np.rint(t/.001).astype(int)-1000;out=np.zeros((800,len(ids)),np.float32)
    for j in range(len(ids)):m=(b[j]>=0)&(b[j]<800);np.add.at(out[:,j],b[j,m],r[j,m])
    return out
def ricker(n=201,f=30,p=30):
    t=(np.arange(n)-n//2)*.001;a=(np.pi*f*t)**2;w=(1-2*a)*np.exp(-a);w=np.real(hilbert(w)*np.exp(-1j*np.deg2rad(p)));return (w/max(abs(w))).astype(np.float32)
def conv(r,w):return F.conv1d(r.T[:,None,:],w.flip(0)[None,None,:],padding=len(w)//2)[:,0,:].T
def run(ref,x,truew,steps,support,out,seed,device='cpu'):
    torch.manual_seed(seed);t0=time.perf_counter();scale=float(np.max(abs(x)));x=x/scale;ref=ref/scale;w0=spectral_wave(x,support);wt=torch.tensor(w0,device=device);wh=torch.tensor(hilbert(w0).imag.copy(),device=device);xt=torch.tensor(x,device=device);rn=Reflectivity().to(device);pn=Phase(len(x)).to(device);opt=torch.optim.Adam([*rn.parameters(),*pn.parameters()],lr=1e-5);pars=sum(p.numel() for m in (rn,pn) for p in m.parameters());init=time.perf_counter()-t0
    print('shape',x.shape,'parameters',pars,'init s',init,flush=True);rows=[];start=time.perf_counter()
    for k in range(1,steps+1):
        opt.zero_grad();mu=mu_schedule(k,10000);r=threshold(rn(xt[None,None])[0,0],mu);p=pn(xt);w=wt*torch.cos(p)+wh*torch.sin(p);y=conv(r,w);loss=F.mse_loss(y,xt);loss.backward();opt.step()
        if k==1 or k%10==0 or k==steps:
            with torch.no_grad():
                rr=r.numpy(force=True);yy=y.numpy(force=True);ww=w.numpy(force=True);phase=float(p);row=dict(step=k,mu=mu,loss=float(loss),seconds=time.perf_counter()-start,reflectivity_nrmse=aligned_nrmse(rr,ref),corr=correlation(rr,ref),seismic_nrmse=relative_nrmse(yy,x),phase_deg=np.rad2deg(phase),wavelet_nrmse=aligned_nrmse(ww,truew),ssim=ssim(rr,ref));rows.append(row)
                print(row,flush=True)
            with out.with_suffix('.csv').open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            np.savez_compressed(out.with_suffix('.npz'),truth=ref,reflectivity=rr,observed=x,reconstruction=yy,estimated_wavelet=ww,true_wavelet=truew,initial_wavelet=w0,parameter_count=pars,init_seconds=init)
    torch.save({'reflectivity':rn.state_dict(),'phase':pn.state_dict(),'steps':steps},out.with_suffix('.pt'))
def main():
    a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=100);a.add_argument('--samples',type=int,default=256);a.add_argument('--traces',type=int,default=48);a.add_argument('--threads',type=int,default=6);a.add_argument('--device',default='cpu',choices=['cpu','cuda']);a.add_argument('--cached',type=Path,help='NPZ from a previous run, reuse its normalized truth and observation');a.add_argument('--out',type=Path,required=True);a=a.parse_args();configure_cpu_threads(a.threads)
    if a.cached:
        with np.load(a.cached) as z:r=z['truth'];x=z['observed'];truew=z['true_wavelet']
        support=len(truew)
    else:
        r=make_ref();w=ricker();x=fftconvolve(r,w[:,None],mode='same',axes=0).astype(np.float32);r=r[800//2-a.samples//2:800//2-a.samples//2+a.samples,:a.traces];x=x[800//2-a.samples//2:800//2-a.samples//2+a.samples,:a.traces];support=min(len(w),a.samples-1);truew=w[len(w)//2-support//2:len(w)//2+support//2+1]
    run(r,x,truew,a.steps,support,a.out,1234,a.device)
if __name__=='__main__':main()

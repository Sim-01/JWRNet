"""Fixed-depth initialization and endpoint sensitivity.

Original controlled 64 traces, 25 dB, three paired realizations. The released
stationary seed-1703 stage scalars are frozen for both operator modes; endpoint
mode is a transfer diagnostic, not a replay of the unreleased endpoint weights.
The controlled initializer follows the archived five-step fixed-Ricker search.
"""
import os, sys, itertools, math, functools, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT
sys.path.insert(0,str(REPO/"src"))
from jwrnet.model import JWRNet, soft_threshold
from jwrnet.wavelet import local_frequency_operator
from jwrnet.metrics import aligned_nrmse, relative_nrmse, correlation, support_recovery_f1

OUT=Path(os.environ.get("JWRNET_INIT_OUT",str(ROOT/"outputs/initialization_diagnostic")))
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(3)
SEEDS=(1701,1702,1703)
U=np.linspace(0,1,256)
REF=np.load(REPO/"data/controlled/diagnostic_dataset.npz")["reflectivity"][:,np.arange(3,256,4)].astype(np.float32)
CKPT=REPO/"checkpoints/jwrnet/JWRNet_controlled_stationary_seed1703.pt"
with torch.serialization.safe_globals([np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype("float32")),type(np.dtype("float64"))]):
    CK=torch.load(CKPT,map_location="cpu",weights_only=True)

def model(mode):
    m=JWRNet(mode=mode,n_blocks=CK["M"],proximal_steps=CK["J"],coupled_step=not CK["softsplit"])
    m.load_state_dict(CK["state"])
    return m.eval()

def path_from_theta(t):
    return np.full(256,t[0],np.float32) if len(t)==1 else np.linspace(*t,256,dtype=np.float32)

def prepare(path,seed):
    w=local_frequency_operator(path.astype(np.float32))
    clean=w@REF
    x=clean.copy()
    rng=np.random.default_rng(seed)
    for k in range(x.shape[1]):
        power=float(np.mean(clean[:,k]**2))
        if power>1e-12:
            x[:,k]+=rng.normal(0,math.sqrt(power/10**2.5),256).astype(np.float32)
    sc=np.maximum(abs(x).max(axis=0,keepdims=True),1e-6)
    return torch.tensor(x/sc),REF/sc,clean/sc,w

@functools.lru_cache(maxsize=None)
def bank_matrix(t):
    w=torch.tensor(local_frequency_operator(path_from_theta(t)))
    v=torch.ones(w.shape[1],1);v/=torch.linalg.vector_norm(v)+1e-12
    for _ in range(15):
        v=w.T@(w@v);v/=torch.linalg.vector_norm(v)+1e-12
    L=torch.sum((w@v)**2).clamp_min(1e-6)
    return w,L

@torch.no_grad()
def bank(x,mode,step):
    if mode=="stationary":
        candidates=[(float(f),) for f in np.arange(20,60.01,step)]
        idx=np.linspace(0,x.shape[1]-1,16,dtype=int)
    else:
        candidates=list(itertools.product(np.arange(40,60.01,step),np.arange(15,35.01,step)))
        idx=np.linspace(0,x.shape[1]-1,12,dtype=int)
    z=x[:,idx]
    scores=[]
    for t in candidates:
        w,L=bank_matrix(t)
        r=torch.zeros_like(z)
        for _ in range(5):
            r=soft_threshold(r-.99/L*(w.T@(w@r-z)),.99*.006/L)
        score=float(.5*torch.mean((w@r-z)**2)+.006*torch.mean(abs(r)))
        scores.append((score,t))
    return min(scores,key=lambda v:v[0])[1],scores

@torch.no_grad()
def eval_one(m,x,truth,clean,wtrue,true_path,t):
    r,y,w,p,th,h=m(x,torch.tensor(t,dtype=torch.float32),return_history=True)
    p=p.numpy();r=r.numpy();y=y.numpy()
    row=dict(init_start=float(t[0]),init_end=float(t[-1]),final_start=float(p[0]),final_end=float(p[-1]),
        init_freq_RMSE=float(np.sqrt(np.mean((path_from_theta(t)-true_path)**2))),
        final_freq_RMSE=float(np.sqrt(np.mean((p-true_path)**2))),
        R_NRMSE=aligned_nrmse(r,truth),R_raw_NRMSE=relative_nrmse(r,truth),F1=support_recovery_f1(r,truth),
        corr=correlation(r,truth),W_NRMSE=aligned_nrmse(w.numpy(),wtrue),clean_NRMSE=relative_nrmse(y,clean),
        obs_NRMSE=relative_nrmse(y,x.numpy()),at_bound=bool(np.any((p<=15.0001)|(p>=79.9999))))
    hist=[np.asarray(t)]+[v["theta"] for v in h]
    return row,p,hist

def run():
    rows=[];scores=[];paths=[];histories=[]
    cases=[("35 Hz","stationary",np.full(256,35.)),("37.5 Hz","stationary",np.full(256,37.5)),
           ("65 Hz","stationary",np.full(256,65.)),("Linear","endpoint",50-30*U),
           ("Curved","endpoint",50-30*U+5*np.sin(2*np.pi*U))]
    models={s:model(s) for s in ("stationary","endpoint")}
    for case,mode,true_path in cases:
        for seed in SEEDS:
            x,truth,clean,w=prepare(true_path,seed+(1000 if mode=="endpoint" else 0))
            configs=[]
            for step in (10.,5.,2.5):
                t,values=bank(x,mode,step)
                label=f"Bank {step:g}"
                configs.append((label,t,len(values)))
                scores.extend(dict(case=case,seed=seed,setting=label,score=s,start=v[0],end=v[-1]) for s,v in values)
            if case=="35 Hz":
                configs.extend((f"Fixed {f:g}",(f,),0) for f in (15.,22.5,37.5,57.5,70.,80.))
            if case=="Curved":
                configs.extend((f"Fixed {a:g}/{b:g}",(a,b),0) for a,b in ((42.5,22.5),(65.,40.),(30.,60.)))
            for label,t,n in configs:
                row,p,hist=eval_one(models[mode],x,truth,clean,w,true_path,t)
                rows.append(dict(case=case,mode=mode,seed=seed,setting=label,candidate_count=n,**row))
                paths.extend(dict(case=case,seed=seed,setting=label,u=u,true=f,initial=i,estimated=e)
                             for u,f,i,e in zip(U,true_path,path_from_theta(t),p))
                histories.extend(dict(case=case,seed=seed,setting=label,block=k,start=float(v[0]),end=float(v[-1]))
                                 for k,v in enumerate(hist))
            print(case,seed,"complete",flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"metrics_raw.csv",index=False)
    means=d.groupby(["case","mode","setting"],sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    means.to_csv(OUT/"metrics_mean.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"bank_scores.csv",index=False)
    pd.DataFrame(paths).to_csv(OUT/"paths.csv",index=False)
    pd.DataFrame(histories).to_csv(OUT/"stage_history.csv",index=False)
    plot(pd.DataFrame(paths),d)
    print(means[["case","setting","init_start","init_end","final_start","final_end","final_freq_RMSE","R_NRMSE","clean_NRMSE"]].to_string(index=False),flush=True)

def plot(paths,metrics):
    plt.rcParams.update({"font.size":11,"pdf.fonttype":42})
    fig,ax=plt.subplots(1,2,figsize=(9.6,3.9),layout="constrained",sharey=True)
    for a,case in zip(ax,("Linear","Curved")):
        p=paths[(paths.case==case)&(paths.setting=="Bank 5")]
        true=p[p.seed==SEEDS[0]].true.to_numpy()
        ini=np.stack([p[p.seed==s].initial.to_numpy() for s in SEEDS])
        est=np.stack([p[p.seed==s].estimated.to_numpy() for s in SEEDS])
        a.plot(U,true,color="black",lw=2,label="True trajectory")
        a.plot(U,ini.mean(0),color="#777777",ls=":",lw=2,label="Bank initialization")
        if case=="Curved":
            linear=np.polyval(np.polyfit(U,true,1),U)
            a.plot(U,linear,color="#2471b7",ls="--",lw=1.8,label="Best linear LS approximation")
        a.plot(U,est.mean(0),color="#d95f02",lw=2,label="Estimated (3 noise seeds)")
        a.fill_between(U,est.min(0),est.max(0),color="#d95f02",alpha=.17)
        rm=metrics[(metrics.case==case)&(metrics.setting=="Bank 5")].final_freq_RMSE.mean()
        a.set(title=f"{'(a)' if case=='Linear' else '(b)'} {case} truth | RMSE {rm:.2f} Hz",
              xlabel="Normalized sample position, u",ylim=(10,65))
        a.grid(alpha=.2)
        a.legend(frameon=False,fontsize=9,loc="upper right")
    ax[0].set_ylabel("Frequency parameter (Hz)")
    fig.savefig(OUT/"Fig_S8_Endpoint_trajectories.pdf")
    plt.close(fig)

if __name__=="__main__":run()

"""Compare archived field results with the common Ormsby display target."""
import sys, io, zipfile, csv, argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--archive',type=Path,required=True,help='Local archive of field SSL-BD outputs')
parser.add_argument('--out',type=Path,default=ROOT/'outputs/field_comparison')
args=parser.parse_args()
sys.argv=[sys.argv[0],str(args.out)]
import render_e5_results as e
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch

OUT=args.out
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':14,'axes.titlesize':16,'axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13})
METHODS=['Observed','ISTA (9 iter.)','LISTA','SSL-BD','JWRNet']
COLORS=['#222222','#6a51a3','#2471b7','#16866b','#d95f02']
STYLES=['-','--','-.',':','-']
z=zipfile.ZipFile(args.archive)
archived=pd.read_csv(ROOT/'results/reference/field_native_raw.csv')
model=e.model(e.SEEDS[0]); lms={f:e.lmodel(f) for f in (30,35,40,50,55,60)}
rows=[]; spectra=[]; histories=[]
for name,x in e.data_field():
    direct=e.infer_field_section(x,device='cpu'); n,m=x.shape
    starts=direct['window_start']; initial=direct['initial_peak_frequency_hz']
    xp=np.pad(x,((0,max(0,256-n)),(0,0))); taper=np.hanning(258)[1:-1,None]; den=np.zeros_like(xp[:,:1],dtype=float)
    rs=[np.zeros_like(xp,dtype=float) for _ in range(3)]; ys=[a.copy() for a in rs]
    for st,h in zip(starts,initial):
        a=xp[st:st+256]; sc=np.maximum(abs(a).max(axis=0,keepdims=True),1e-6); s=a/sc; h=int(h)
        r,y,*_=e.variant(model,s,h,'joint')
        for j,(rr,yy) in enumerate([e.ista(s,e.stationary_operator(256,h)),e.lp(lms[h],s),(r,y)]):
            rs[j][st:st+256]+=rr*sc*taper; ys[j][st:st+256]+=yy*sc*taper
        den[st:st+256]+=taper
    pairs=[(r[:n]/den[:n],y[:n]/den[:n]) for r,y in zip(rs,ys)]
    path=f'gpu_field_final/{name}/'
    with np.load(io.BytesIO(z.read(path+'results.npz')),allow_pickle=False) as ssl:
        assert np.array_equal(x,ssl['observed']); pairs.insert(2,(ssl['estimate'],ssl['reconstruction']))
    history=pd.read_csv(z.open(path+'history.csv')); assert history.step.iloc[-1]==10000; histories.append((name,history))
    target=[x]+[e.conv(r,e.W) for r,y in pairs]; spectra.append((name,target))
    eq=[a*e.rms(x)/max(e.rms(a),1e-20) for a in target]; clip=np.percentile(abs(x),99.5)
    fig,axs=plt.subplots(3,5,figsize=(13.1,7.75),layout='constrained')
    for j,(label,a) in enumerate(zip(METHODS,eq)):
        for k,box in enumerate([(0,n,0,m),*e.ZOOMS[name]]):
            ax=axs[k,j]; e.section(ax,a,clip,box); ax.tick_params(labelleft=j==0)
            if j==0:ax.set_ylabel('Time sample')
            if k==2:ax.set_xlabel('Trace')
            if k==0:ax.set_title(label,fontweight='semibold')
    fig.savefig(OUT/f'{name}_Ormsby.png',dpi=200); fig.savefig(OUT/f'{name}_Ormsby.pdf',dpi=450); plt.close(fig)
    for j,(label,a) in enumerate(zip(METHODS,target)):
        if j:
            r,y=pairs[j-1]; err=e.aligned_nrmse(y,x); corr=e.correlation(y,x); fixed=100*e.rms(e.gain(y,x)*a)/e.rms(x)
            key={'ISTA (9 iter.)':'ISTA','LISTA':'LISTA','JWRNet':f'JWRNet {e.SEEDS[0]}'}.get(label)
            if key:
                old=archived[(archived.dataset==name)&(archived.method==key)].iloc[0]; assert abs(err-old.native_nrmse)<1e-5,(name,label,err,old.native_nrmse)
            else:assert abs(err-history.native_nrmse.iloc[-1])<1e-5
        else:err=0.;corr=1.;fixed=100.
        fc,lo,hi,bw,high=e.stat(a)
        rows.append([name,label,err,corr,fixed,fc*.002,lo*.002,hi*.002,bw*.002,high])
    print(name,'verified and drawn',flush=True)

fig,axs=plt.subplots(2,2,figsize=(10,6.8),layout='constrained',sharex=True,sharey=True)
for ax,(name,sections) in zip(axs.ravel(),spectra):
    for label,a,c,ls in zip(METHODS,sections,COLORS,STYLES):
        f,p=e.sp(a); s=np.sqrt(p);ax.plot(f*.002,s/s.max(),label=label,color=c,ls=ls,lw=1.8)
    ax.set(xlim=(0,.36),ylim=(0,1.04),title=name);ax.grid(alpha=.2)
for ax in axs[:,0]:ax.set_ylabel('Normalized RMS amplitude')
for ax in axs[-1,:]:ax.set_xlabel('Frequency (cycles/sample)')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=5,frameon=False)
fig.savefig(OUT/'Field_spectra.png',dpi=200);fig.savefig(OUT/'Field_spectra.pdf');plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(10,6.8),layout='constrained',sharex=True)
for ax,(name,h) in zip(axs.ravel(),histories):
    j=archived[(archived.dataset==name)&(archived.method==f'JWRNet {e.SEEDS[0]}')].native_nrmse.iloc[0]
    ax.plot(h.step,h.native_nrmse,'o-',ms=3,color=COLORS[3],label='SSL-BD');ax.axhline(j,color=COLORS[4],label='JWRNet',ls='--');ax.axvline(10000,color='gray',ls=':');ax.set_title(name);ax.grid(alpha=.2)
for ax in axs[:,0]:ax.set_ylabel('Native aligned NRMSE')
for ax in axs[-1,:]:ax.set_xlabel('Optimizer updates')
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=2,frameon=False)
fig.savefig(OUT/'Field_convergence.png',dpi=200);fig.savefig(OUT/'Field_convergence.pdf');plt.close(fig)
with (OUT/'Field_metrics.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['dataset','method','native_nrmse','native_correlation','native_gain_target_rms_pct','centroid_cycles_per_sample','f05_cycles_per_sample','f95_cycles_per_sample','central90_bandwidth_cycles_per_sample','power_above0p12_pct']);w.writerows(rows)

"""R2-M4: cross-trace terminal perturbation diagnostics, not a new model.

All parameters fixed before evaluation. Shared frozen JWRNet 20260731 +1500.
Wavelet calibration on alternating traces, application to the opposite parity;
initial JWRNet operator/reflectivity inferred with all traces as in manuscript.
No labels used in calibration. All frequencies on nominal 2 ms grid.
"""
import sys
from pathlib import Path
from diagnostic_helpers import *

DEST=Path(os.environ.get('JWRNET_DIAGNOSTIC_OUT',str(ROOT/'outputs/wavelet_diagnostic')));DEST.mkdir(exist_ok=True,parents=True)
T=np.arange(-36,37)*.002
FREQ=np.arange(15,81,5)
PHASE=np.arange(-90,91,5)
def ricker0(f):
    a=(np.pi*f*T)**2;return (1-2*a)*np.exp(-a)
def extract(w):return w[128-36:128+37,128].astype('float64')
def cov(a,b):return a@b.T

def fit_wavelets(x,r,w):
    """Fit a scale nuisance for every candidate to separate shape from gain."""
    base=extract(w);basis=np.stack([base,*[ricker0(f) for f in FREQ]]);odd=np.imag(hilbert(basis,axis=1));k=len(basis)
    # Exact cropped convolution used by the fixed Toeplitz operator.
    ev=np.stack([fftconvolve(r.astype('float64'),b[:,None],mode='same',axes=0) for b in basis]);od=np.stack([fftconvolve(r.astype('float64'),b[:,None],mode='same',axes=0) for b in odd]);assert np.max(abs(ev[0]-w@r))<1e-5
    vals={v:np.zeros_like(x) for v in ['Gain-only','Frequency-only','Phase-only','Shape-only','Phase+shape']};waves={v:[] for v in vals};params=[]
    for fold in (0,1):
        cal=np.arange(fold,x.shape[1],2);test=np.arange(1-fold,x.shape[1],2);X=x[:,cal].reshape(-1).astype('float64');E=ev[:,:,cal].reshape(k,-1);O=od[:,:,cal].reshape(k,-1);G=E@E.T;Go=O@O.T;C=E@O.T;be=E@X;bo=O@X
        def at(phi):
            t=np.deg2rad(phi);c=np.cos(t);s=np.sin(t);return c*c*G+s*s*Go+c*s*(C+C.T),c*be+s*bo,c,s
        def scalar(g,b,i):
            a=max(b[i]/max(g[i,i],1e-20),0.);return a*a*g[i,i]-2*a*b[i],a
        def mixture(g,b):
            # Tiny numerical ridge; evaluated on unpenalized squared residual.
            L=np.linalg.cholesky(g+np.eye(k)*max(np.trace(g)/k*1e-8,1e-14));a,_=nnls(L.T,np.linalg.solve(L,b),maxiter=20*k);return float(a@g@a-2*a@b),a
        def store_variant(name,a,phi,ff=np.nan):
            _,_,c,s=at(phi);wv=a@(c*basis+s*odd);vals[name][:,test]=fftconvolve(r[:,test].astype('float64'),wv[:,None],mode='same',axes=0);waves[name].append(wv);params.append(dict(variant=name,fold=fold,phase=phi,freq=ff,gain_peak=float(np.max(abs(wv)))))
        g,b,_,_=at(0);_,a=scalar(g,b,0);z=np.zeros(k);z[0]=a;store_variant('Gain-only',z,0)
        _,i,a=min((scalar(g,b,i)[0],i,scalar(g,b,i)[1]) for i in range(k));z=np.zeros(k);z[i]=a;store_variant('Frequency-only',z,0,FREQ[i-1] if i else np.nan)
        candidates=[]
        for phi in PHASE:
            g,b,_,_=at(phi);loss,a=scalar(g,b,0);candidates.append((loss,phi,a))
        _,phi,a=min(candidates);z=np.zeros(k);z[0]=a;store_variant('Phase-only',z,phi)
        g,b,_,_=at(0);_,a=mixture(g,b);store_variant('Shape-only',a,0)
        candidates=[]
        for phi in PHASE:
            g,b,_,_=at(phi);loss,a=mixture(g,b);candidates.append((loss,phi,a))
        _,phi,a=min(candidates,key=lambda q:q[0]);store_variant('Phase+shape',a,phi)
    return vals,waves,params

def prox(r,x,w,lam,n=9):
    w=torch.tensor(w);r=torch.tensor(r);x=torch.tensor(x);L=torch.linalg.eigvalsh(w.T@w)[-1].clamp_min(1e-6)
    for i in range(n):r=soft_threshold(r+.99/L*(w.T@(x-w@r)),.99*lam/L)
    return r.numpy(),(w@r).numpy()

def variants(jm,x,h):
    r,y,w,f,_=predict('JWRNet',x,h,jm,None,None);vals,wvs,params=fit_wavelets(x,r,w);out={'Original':(r,y,[extract(w)]),'Gain-only':(r,vals['Gain-only'],wvs['Gain-only'])}
    for tag in ['Frequency-only','Phase-only','Shape-only','Phase+shape']:out[tag]=(r,vals[tag],wvs[tag])
    lam=float(jm.stage_parameters()[2][-1,0]);a,b=prox(r,x,w,lam);out['Reflectivity+9']=(a,b,[extract(w)]);a,b=prox(r,x,w,0.);out['Reflectivity+9-no-shrink']=(a,b,[extract(w)])
    # Diagnostic of joint adaptability: one fixed-wavelet extra update after wavelet refit.
    for tag in ['Phase-only','Phase+shape']:
        rr=np.zeros_like(r);yy=np.zeros_like(y)
        for fold,wv in enumerate(wvs[tag]):
            ix=np.arange(1-fold,x.shape[1],2);a,b=prox(r[:,ix],x[:,ix],matrix(wv),lam);rr[:,ix]=a;yy[:,ix]=b
        out[tag+'+9']=(rr,yy,wvs[tag])
    return out,params,f,lam

def family_bound():
    rows=[];jm=model();ops=[]
    for f in np.linspace(15,80,261):
        with torch.no_grad():w=jm.operator_generator.matrix(torch.tensor([float(f)]),jm.mode)[0].numpy()
        ops.append((f,extract(w)))
    for case,w,snr in wavelet_cases():
        a=extract(w);f,err=min(((f,aligned_nrmse(b,a)) for f,b in ops),key=lambda v:v[1]);odd=(a-a[::-1])/2;rows.append(dict(case=case,best_family_f=f,min_shape_NRMSE=err,odd_energy_fraction=np.sum(odd**2)/np.sum(a*a)))
    pd.DataFrame(rows).to_csv(DEST/'family_bound.csv',index=False)

def synthetic_diag():
    jm=model();rows=[];pars=[]
    for i,(name,ref) in enumerate(cached_data().items()):
        for c,(case,w,snr) in enumerate(wavelet_cases()):
            seed=91001+10000*i+100*c+snr;r0,clean,x,scale=obs(ref,w,snr,seed);sets={}
            for b,block in enumerate(x):
                out,p,f,lam=variants(jm,block,40)
                for tag,v in out.items():sets.setdefault(tag,[]).append(v)
                pars.extend(dict(dataset=name,case=case,window=b,original_freq=f,threshold=lam,**v) for v in p)
            for tag,v in sets.items():
                r=np.stack([z[0] for z in v]);y=np.stack([z[1] for z in v]);raw=(r*scale).reshape(1536,-1);truth=(r0*scale).reshape(1536,-1);mask=abs(truth)>=.05
                rows.append(dict(dataset=name,case=case,variant=tag,R_NRMSE=aligned_nrmse(flat(r),flat(r0)),R_raw_NRMSE=relative_nrmse(flat(r),flat(r0)),F1=support_recovery_f1(flat(r),flat(r0)),clean_NRMSE=relative_nrmse(y,clean),obs_NRMSE=relative_nrmse(y,x),strong_ratio=float(np.median(raw[mask]/truth[mask])),wavelet_NRMSE=np.mean([aligned_nrmse(vv,extract(w)) for z in v for vv in z[2]])))
            pd.DataFrame(rows).to_csv(DEST/'synthetic_raw.csv',index=False);print('synthetic',name,case,flush=True)
    df=pd.DataFrame(rows);df.groupby(['case','variant']).mean(numeric_only=True).to_csv(DEST/'synthetic_means.csv');pd.DataFrame(pars).to_csv(DEST/'synthetic_calibration.csv',index=False)
    old=pd.read_csv(REF/'synthetic_raw.csv').query("variant=='Original'");chk=df.query("variant=='Original'").merge(old,on=['dataset','case']);assert len(chk)==40 and np.max(abs(chk.R_NRMSE_x-chk.R_NRMSE_y))<1e-6

def field_diag():
    jm=model();rows=[];pars=[];d=np.load(FIELD_DATA);old=pd.read_csv(REF/'field_metrics.csv');fig,axs=plt.subplots(2,4,figsize=(13,5.6),layout='constrained')
    for i,name in enumerate(d.files):
        x=d[name];n,m=x.shape;xp=np.pad(x,((0,max(0,256-n)),(0,0)));meta=infer_field_section(x,device='cpu');tap=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,:1],dtype=float);sets={};first={}
        for st,h in zip(meta['window_start'],meta['initial_peak_frequency_hz']):
            b=xp[st:st+256];sc=np.maximum(abs(b).max(axis=0,keepdims=True),1e-6);out,p,f,lam=variants(jm,b/sc,int(h))
            pars.extend(dict(dataset=name,window=int(st),original_freq=f,threshold=lam,**v) for v in p)
            for tag,(r,y,w) in out.items():sets.setdefault(tag,np.zeros_like(xp,dtype=float))[st:st+256]+=y*sc*tap
            if not first:first={tag:np.mean(w,axis=0) for tag,(r,y,w) in out.items()}
            den[st:st+256]+=tap
        for tag,y in sets.items():
            y=y[:n]/den[:n];nr=aligned_nrmse(y,x)
            if tag=='Original':assert abs(nr-old.query("dataset==@name and variant=='Original'").native_NRMSE.iloc[0])<1e-6
            rows.append(dict(dataset=name,variant=tag,native_NRMSE=nr,native_raw_NRMSE=relative_nrmse(y,x),native_corr=correlation(y,x)))
        for tag in ['Original','Phase-only','Shape-only','Phase+shape']:
            w=first[tag];w=w/max(abs(w).max(),1e-12);axs[0,i].plot(np.arange(-36,37),w,label=tag);a=abs(np.fft.rfft(w,n=2048));axs[1,i].plot(np.fft.rfftfreq(2048),a/a.max(),label=tag)
        axs[0,i].set(title=name,xlabel='Lag (samples)',ylabel='Amplitude' if i==0 else '',xlim=(-25,25));axs[1,i].set(xlabel='Cycles/sample',ylabel='Normalized spectrum' if i==0 else '',xlim=(0,.35));axs[0,i].legend(fontsize=7);axs[0,i].grid(alpha=.15);axs[1,i].grid(alpha=.15);print('field',name,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'field_metrics.csv',index=False);pd.DataFrame(pars).to_csv(DEST/'field_calibration.csv',index=False);fig.suptitle('First-window fitted effective wavelets, parity-fold average (not physical ground truth)');fig.savefig(DEST/'Field_wavelets.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    if 'field' in sys.argv:field_diag()
    else:family_bound();synthetic_diag()

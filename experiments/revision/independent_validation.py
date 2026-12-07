"""Frozen independent checkpoint evaluation; no training or model selection."""
from pathlib import Path
import argparse,csv,hashlib,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d,uniform_filter
from continue_marmousi_training import ROOT,REPO,load,write_csv,JWRNet,ssim,aligned_nrmse,correlation,relative_nrmse
from jwrnet.wavelet import stationary_operator
from jwrnet.metrics import gain_align
from jwrnet.lista import ClassicLISTA

DATA=ROOT/'independent_validation'
OUT=REPO/'outputs/independent_validation'; FIG=OUT
MODEL=REPO/'local_data/elastic-marmousi-model/model'
SEEDS=(20260731,20260732,20260733); NOISE=(91001,91002,91003)
EPOCHS=(0,1250,1500,2000,5000)
CONDITIONS=((35,25),(25,25),(45,25),(35,15))
NX,NZ,NT=13601,2801,1536
DT,DZ=.002,1.25
REC=np.dtype([('hdr','V240'),('data','>u4',(NZ,))])
def ibm(u):
    u=np.asarray(u,dtype=np.uint32); sign=np.where((u>>31)!=0,-1.,1.); exponent=((u>>24)&0x7f).astype(np.int16)-64; fraction=(u&0xffffff).astype(np.float64)/16777216.;a=sign*np.power(16.,exponent)*fraction;a[u==0]=0.;return a.astype(np.float32)
def marm_trace(ids):
    vp=np.memmap(MODEL/'MODEL_P-WAVE_VELOCITY_1.25m.segy',dtype=REC,mode='r',offset=3600,shape=(NX,));rh=np.memmap(MODEL/'MODEL_DENSITY_1.25m.segy',dtype=REC,mode='r',offset=3600,shape=(NX,));v=ibm(vp['data'][ids]);rho=ibm(rh['data'][ids]);z=v*rho;ref=(z[:,1:]-z[:,:-1])/(z[:,1:]+z[:,:-1]);t=np.cumsum(DZ*(1./v[:,:-1]+1./v[:,1:]),axis=1,dtype=np.float64);bins=np.rint(t/DT).astype(np.int32)
    out=np.zeros((NT,len(ids)),dtype=np.float32)
    for i in range(len(ids)):
        use=(bins[i]>=0)&(bins[i]<NT);np.add.at(out[:,i],bins[i,use],ref[i,use])
    return out
def geologic(kind,seed):
    """Independent analytic time-domain layered reflectivity, with thin beds."""
    rng=np.random.default_rng(seed); x=np.linspace(-1,1,256); r=np.zeros((NT,len(x)),dtype=np.float32); col=np.arange(len(x)); n=42
    bases=np.linspace(190,1360,n)+rng.uniform(-7,7,n)
    for j,b in enumerate(bases):
        if kind=='Folded':
            h=b+57*np.sin(2.8*x+.002*b)+23*x+10*np.sin(6*x+.003*b)
        elif kind=='Faulted':
            h=b+58*x+13*np.sin(5*x+.002*b)+np.where(x>.06,45+14*np.sin(b/300),0)+np.where(x>-.57,-20,0)
        else:
            h=b+43*x+29*np.sin(2.5*x+.001*b)
        amp=rng.uniform(.017,.15)*rng.choice([-1,1]); smooth=gaussian_filter1d(rng.standard_normal(len(x)),12); smooth=smooth/(np.std(smooth)+1e-8); a=amp*(1+.21*np.clip(smooth,-2.5,2.5)); ix=np.rint(h).astype(int); np.add.at(r,(ix,col),a)
        if j%3==0 or kind=='Pinchout' and j%2==0:
            if kind=='Pinchout': width=1+12*(x+1)/2; envelope=np.clip((x+.85)*2,0,1)
            else: width=2+4*(1+np.sin(3*x+j))/2;envelope=np.ones_like(x)
            i2=np.rint(h+width).astype(int); np.add.at(r,(i2,col),-a*.78*envelope)
    # Independent weak, coherent background events.
    for _ in range(33):
        base=rng.uniform(210,1350);h=np.rint(base+rng.uniform(-35,35)*x+8*np.sin(4*x+rng.uniform(0,6.28))).astype(int); np.add.at(r,(h,col),rng.uniform(-.008,.008)*(1+.2*np.sin(5*x)))
    return r
def prepare():
    ref=np.load(REPO/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz');ids=ref['trace_indices'];r=marm_trace(ids);target=ref['reflectivity_raw'][:NT];diff=np.max(abs(r-target));print('Central reconstruction max abs discrepancy',diff,'relative',relative_nrmse(r,target),flush=True)
    assert np.allclose(r,target,atol=1e-6,rtol=1e-5), 'source differs from original archived subset'
    indices={'Marmousi2-west':np.arange(800,3360,10),'Marmousi2-east':np.arange(10200,12760,10)}
    data={n:marm_trace(idx) for n,idx in indices.items()};assert all(not set(idx)&set(ids) and len(idx)==256 for idx in indices.values())
    for n,seed in zip(('Folded','Faulted','Pinchout'),(81201,81202,81203)):data[n]=geologic(n,seed)
    rows=[]
    for n,r in data.items():
        a=indices.get(n);rows.append(dict(dataset=n,samples=r.shape[0],traces=r.shape[1],type='new region of Marmousi2' if a is not None else 'new procedural synthetic geometry',raw_trace_min=a.min() if a is not None else '',raw_trace_max=a.max() if a is not None else '',source_overlap=0,nonzero_fraction=np.count_nonzero(r)/r.size,reflectivity_sha256=hashlib.sha256(r.tobytes()).hexdigest()))
    write_csv(OUT/'data_provenance.csv',rows);np.savez_compressed(OUT/'independent_reflectivity.npz',**data,west_trace_indices=indices['Marmousi2-west'],east_trace_indices=indices['Marmousi2-east']);return data
def cached_data():
    """Re-run the exact archived derived arrays without extracting the full SEG-Y."""
    with (DATA/'data_provenance.csv').open() as f: rows=list(csv.DictReader(f))
    with np.load(DATA/'independent_reflectivity.npz') as z:
        data={r['dataset']:z[r['dataset']] for r in rows}
    for r in rows:
        assert hashlib.sha256(data[r['dataset']].tobytes()).hexdigest()==r['reflectivity_sha256']
    return data
def obs(ref,w,snr,seed):
    # time blocks x samples x traces; reproduce the original normalization protocol
    r=ref.reshape(6,256,ref.shape[1]);clean=np.einsum('ij,bjk->bik',w,r);power=np.mean(clean**2,axis=1,keepdims=True);rng=np.random.default_rng(seed);noise=rng.standard_normal(clean.shape,dtype=np.float32)*np.sqrt(np.where(power>1e-15,power/10**(snr/10),0));x=clean+noise;scale=np.maximum(abs(x).max(axis=1,keepdims=True),1e-6);return r/scale,clean/scale,x/scale,scale
@torch.no_grad()
def j_predict(m,x):
    rs=[];ys=[];freq=[];ops=[]
    for block in x:
        r,y,op,_,theta,_=m(torch.tensor(block,dtype=torch.float32),torch.tensor([40.],dtype=torch.float32));rs.append(r.numpy());ys.append(y.numpy());freq.append(float(theta[0]));ops.append(op.numpy())
    return np.stack(rs),np.stack(ys),freq,ops
@torch.no_grad()
def l_predict(m,x,f):
    rs=[];ys=[]
    for block in x:
        r=m(torch.tensor(block.T.copy(),dtype=torch.float32)).T;rs.append(r.numpy());ys.append((m.operator@r).numpy())
    return np.stack(rs),np.stack(ys),[f]*len(x),[m.operator.numpy()]*len(x)
def metrics(r,y,freq,ops,r0,clean,w,scale,true_f):
    assert np.isfinite(r).all() and np.isfinite(y).all(); raw=(r*scale).reshape(NT,-1);true=(r0*scale).reshape(NT,-1)
    return dict(reflectivity_nrmse=aligned_nrmse(r,r0),corr=correlation(r,r0),clean_nrmse=relative_nrmse(y,clean),section_nrmse=aligned_nrmse(raw,true),ssim=ssim(raw,true),wavelet_nrmse=np.mean([aligned_nrmse(op,w) for op in ops]),freq_mean_hz=np.mean(freq),freq_mae_hz=np.mean(abs(np.asarray(freq)-true_f)))
def summary(rows):
    keys=('reflectivity_nrmse','corr','clean_nrmse','section_nrmse','ssim','wavelet_nrmse','freq_mean_hz','freq_mae_hz');out=[]
    for f,s in CONDITIONS:
        for family in ('ALL','Marmousi2','Procedural',*dict.fromkeys(r['dataset'] for r in rows)):
            for name in dict.fromkeys(r['method'] for r in rows):
                a=[r for r in rows if r['frequency_hz']==f and r['snr_db']==s and r['method']==name and (family=='ALL' or family==r['dataset'] or family==r['family'])]
                if not a:continue
                out.append(dict(frequency_hz=f,snr_db=s,group=family,method=name,realizations=len(a),**{k:np.mean([r[k] for r in a]) for k in keys},reflectivity_nrmse_sd=np.std([r['reflectivity_nrmse'] for r in a],ddof=1)))
    write_csv(OUT/'validation_summary.csv',out);return out
def plot(data,summary_rows,pics):
    methods=[f'JWRNet +{ep}' for ep in EPOCHS];fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for a,group in zip(ax,('Marmousi2','Procedural')):
        for f,s in CONDITIONS:
            q=[next(r for r in summary_rows if r['group']==group and r['frequency_hz']==f and r['snr_db']==s and r['method']==m) for m in methods];a.plot(EPOCHS,[r['reflectivity_nrmse'] for r in q],'o-',label=f'{f} Hz / {s} dB')
        a.axvspan(1250,1500,color='gray',alpha=.15);a.set(title=group,xlabel='Additional training epochs',ylabel='Reflectivity NRMSE');a.legend(fontsize=9);a.grid(alpha=.2)
    fig.suptitle('Independent checkpoint validation (no retraining)');fig.savefig(FIG/'JWRNet_independent_validation_curves.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(5,4,figsize=(13,13),layout='constrained');names=['Truth','JWRNet +0','JWRNet +1250','JWRNet +1500'];
    for i,(n,truth) in enumerate(data.items()):
        # fixed crop [200, 1400], only one prespecified noise / training seed for examples.
        image=truth[200:1400];clip=max(float(np.percentile(abs(image),99.9)),1e-6)
        for j,name in enumerate(names):
            a=axs[i,j];z=truth if j==0 else gain_align(pics[n,name],truth)[0];a.imshow(z[200:1400],cmap='gray',vmin=-clip,vmax=clip,aspect='auto',extent=[0,255,1400,200],interpolation='nearest');a.set_title(name if i==0 else '');
            if j==0:a.set_ylabel(f'{n}\nTime sample')
            else:a.tick_params(labelleft=False)
            if i==4:a.set_xlabel('Trace')
    fig.suptitle('New held-out reflectivity sections | 35 Hz, 25 dB | gain aligned for display');fig.savefig(FIG/'JWRNet_independent_validation_sections.png',dpi=180);plt.close(fig)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cached-data',action='store_true',help='Verify and reuse exact archived independent reflectivity arrays');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(3);t=time.perf_counter();data=cached_data() if args.cached_data else prepare();models={};lms={};rows=[];pics={}
    print('torch',torch.__version__,'protocol sha256',hashlib.sha256((ROOT/'independent_validation_protocol.md').read_bytes()).hexdigest(),flush=True)
    for seed in SEEDS:
        for ep in EPOCHS:
            c=load(ROOT/'long_training'/str(seed)/f'epoch_{ep:04d}.pt');m=JWRNet(mode=c['mode'],n_blocks=c['M'],proximal_steps=c['J'],coupled_step=not c['softsplit']);m.load_state_dict(c['state']);models[seed,ep]=m.eval()
    for f in (35,40):
        for tag,fn in [('Original','epoch_0000.pt'),('Extended','best_val.pt')]:
            c=load(ROOT/'fair_extension'/f'lista_{f}Hz'/fn);m=ClassicLISTA(c['operator'],n_stages=9,sparse_lambda=.005);m.load_state_dict(c['state']);lms[f,tag]=m.eval()
    for i,(name,ref) in enumerate(data.items()):
        family='Marmousi2' if name.startswith('Marmousi') else 'Procedural'
        for f,snr in CONDITIONS:
            w=stationary_operator(256,f)
            for noise in NOISE:
                # Each family/condition has a deterministic independent noise draw; paired across checkpoints.
                r0,clean,x,scale=obs(ref,w,snr,noise+10000*i+100*f+snr)
                for (s,ep),m in models.items():
                    est,y,freq,ops=j_predict(m,x);method=f'JWRNet +{ep}';rows.append(dict(dataset=name,family=family,frequency_hz=f,snr_db=snr,noise_seed=noise,training_seed=s,method=method,**metrics(est,y,freq,ops,r0,clean,w,scale,f)))
                    if f==35 and snr==25 and noise==NOISE[0] and s==SEEDS[0] and ep in (0,1250,1500):pics[name,method]=(est*scale).reshape(NT,-1)
                if f==35 and snr==25:
                    for (lf,tag),m in lms.items():
                        est,y,freq,ops=l_predict(m,x,lf);rows.append(dict(dataset=name,family=family,frequency_hz=f,snr_db=snr,noise_seed=noise,training_seed='',method=f'LISTA {lf} Hz {tag}',**metrics(est,y,freq,ops,r0,clean,w,scale,f)))
            print(name,f,snr,'complete',len(rows),'seconds',round(time.perf_counter()-t,2),flush=True);write_csv(OUT/'validation_raw.csv',rows)
    a=summary(rows);plot(data,a,pics);print('Complete',len(rows),'seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()

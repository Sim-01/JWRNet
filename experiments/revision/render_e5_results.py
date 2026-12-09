"""Recompute controlled, Marmousi2 and field evaluations."""
from pathlib import Path
import csv,sys,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from continue_marmousi_training import ROOT,REPO,SEEDS,load,write_csv,assemble,ssim,aligned_nrmse,correlation,support_recovery_f1,relative_nrmse,make_marmousi2_windows,split_marmousi2,JWRNet,gain_align
from jwrnet.model import soft_threshold
from jwrnet.wavelet import stationary_operator,local_frequency_operator,DT_DEFAULT
from jwrnet.field import configure_field_model,infer_field_section
from jwrnet.lista import ClassicLISTA
from verify_native_torch import data_field,ista,fixed
from preview_broadband import conv,gain
from preview_thesis_wavelets import ricker,ormsby,rms
from render_e4_figures import architecture,section,sp,stat,ZOOMS,COLORS

PAPER=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else REPO/'outputs/reproduction'
IMG=PAPER/'img';SUP=PAPER/'supplementary';AUD=SUP/'results'
for directory in (IMG,AUD,SUP/'native_field_figures'):
    directory.mkdir(parents=True,exist_ok=True)
W=ormsby(10,25,130,160);METHODS=['Observed','ISTA (9 iter.)','LISTA','JWRNet'];EPOCH=1500
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42})
def model(seed):
    c=load(ROOT/'long_training'/str(seed)/f'epoch_{EPOCH:04d}.pt');m=JWRNet(mode=c['mode'],n_blocks=c['M'],proximal_steps=c['J'],coupled_step=not c['softsplit']);m.load_state_dict(c['state']);return m.eval()
def lmodel(f,extended=True):
    c=load(ROOT/'fair_extension'/f'lista_{f}Hz'/('best_val.pt' if extended else 'epoch_0000.pt'));m=ClassicLISTA(c['operator'],n_stages=9,sparse_lambda=.005);m.load_state_dict(c['state']);return m.eval()
@torch.no_grad()
def lp(m,x):
    r=m(torch.tensor(x.T.copy(),dtype=torch.float32)).T;return r.numpy(),(m.operator@r).numpy()
@torch.no_grad()
def sampled_wavelet(m,f):
    w,_=m.operator_generator.matrix(torch.tensor([float(f)],dtype=torch.float32),m.mode);return w[:,128].numpy()[92:165]
@torch.no_grad()
def variant(m,x,f,kind):
    t=torch.tensor(x,dtype=torch.float32);theta=torch.tensor([float(f)],dtype=torch.float32)
    if kind=='joint':
        r,y,w,_,th,h=m(t,theta,return_history=True);return r.numpy(),y.numpy(),w.numpy(),float(th[0]),[float(a['theta'][0]) for a in h]
    w,_=m.operator_generator.matrix(theta,m.mode);L=m.spectral_lipschitz(w);a,d,lam,eta=m.stage_parameters();r=torch.zeros_like(t)
    for q in range(9):r=soft_threshold(r+a[q,0]*(w.T@t/L)-d[q,0]*(w.T@w/L@r),lam[q,0]/L)
    if kind=='sequential':theta=torch.clamp(theta+eta.mean()*m.gauss_newton_delta(t,r,theta),15.,80.);w,_=m.operator_generator.matrix(theta,m.mode)
    return r.numpy(),(w@r).numpy(),w.numpy(),float(theta[0]),[]
def avg(rows,group,keys):
    return [dict(**{k:v for k,v in zip(group,t)},**{k:np.mean([r[k] for r in rows if tuple(r[g] for g in group)==t]) for k in keys}) for t in dict.fromkeys(tuple(r[g] for g in group) for r in rows)]
def marm(shared_trace_ylim=False, table_seeds=None):
    results=[];ablation=[];stress=[];pic=None
    for seed in SEEDS if table_seeds is None else table_seeds:
        d=make_marmousi2_windows(REPO/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz',seed=seed);idx=split_marmousi2(d)['test'];x=d['seismic'][idx].T;ref=d['reflectivity'][idx].T;clean=d['noise_free'][idx].T;sr=assemble(ref,d,idx);m=model(seed);pictures={}
        def record(label,r,y,w,fs):
            row=dict(seed=seed,method=label,reflectivity_nrmse=aligned_nrmse(r,ref),corr=correlation(r,ref),f1=support_recovery_f1(r,ref),ssim=ssim(assemble(r,d,idx),sr),clean_nrmse=relative_nrmse(y,clean),wavelet_nrmse=aligned_nrmse(w,d['operator_true']),freq_hz=np.mean(fs),freq_abs_error=abs(np.mean(fs)-35));return row
        for f in (35,40):
            w=stationary_operator(256,f);r,y=ista(x,w);results.append(record(f'ISTA {f}',r,y,w,[f]));lm=lmodel(f);r,y=lp(lm,x);results.append(record(f'LISTA {f}',r,y,lm.operator.numpy(),[f]));pictures[f'LISTA {f}']=(assemble(r,d,idx),assemble(y,d,idx))
        for label,mm,kind in [('Fixed wavelet',m,'fixed'),('Sequential terminal update',m,'sequential'),('Joint-ISTA-GN',configure_field_model().eval(),'joint'),('JWRNet',m,'joint')]:
            rr=np.zeros_like(x);yy=np.zeros_like(x);fs=[]
            for b in range(6):
                p=np.where(d['block'][idx]==b)[0];r,y,w,f,_=variant(mm,x[:,p],40,kind);rr[:,p]=r;yy[:,p]=y;fs.append(f)
            row=record(label,rr,yy,w,fs);ablation.append(row)
            if label in ('Joint-ISTA-GN','JWRNet'):results.append(row)
            if label=='JWRNet':pictures['JWRNet']=(assemble(rr,d,idx),assemble(yy,d,idx))
        # Re-run the stress panel on the very same +1500 weights, no re-training.
        if seed in SEEDS:
            for b in range(6):
                p=np.where(d['block'][idx]==b)[0];_,_,_,f,h=variant(m,x[:,p],25,'joint');stress.append(dict(seed=seed,depth_block=b,**{f'block_{q}':v for q,v in enumerate([25.]+h)}))
        if seed==SEEDS[0]:pic=(sr,assemble(clean,d,idx),pictures)
    keys=('reflectivity_nrmse','corr','f1','ssim','clean_nrmse','wavelet_nrmse','freq_hz','freq_abs_error');write_csv(AUD/'marmousi_raw.csv',results);write_csv(AUD/'marmousi_mean.csv',avg(results,['method'],keys));write_csv(AUD/'ablation_raw.csv',ablation);write_csv(AUD/'ablation_mean.csv',avg(ablation,['method'],keys));write_csv(AUD/'marmousi_stress.csv',stress)
    trajectory=np.array([[r[f'block_{q}'] for q in range(10)] for r in stress]);v=trajectory.mean(axis=0);per_seed=[trajectory[i*6:(i+1)*6,-1].mean() for i in range(3)];print('MARM STRESS',v.tolist(),np.std(per_seed,ddof=1),flush=True)
    sr,clean,pictures=pic;lr,ly=pictures['LISTA 35'];jr,jy=pictures['JWRNet'];crop=slice(900,1400);clip=np.percentile(abs(sr[crop]),99.0);lr=gain_align(lr,sr)[0];jr=gain_align(jr,sr)[0]
    fig=plt.figure(figsize=(10.4,8.5),layout='constrained');gs=fig.add_gridspec(3,6,height_ratios=[1.42,.91,.92]);axs=[];traces=[]
    for j,(z,title) in enumerate(zip((sr,lr,jr),('(a) Ground truth','(b) LISTA-Tuned (35 Hz)','(c) JWRNet'))):
        ax=fig.add_subplot(gs[0,2*j:2*j+2]);ax.imshow(z[crop],cmap='gray',vmin=-clip,vmax=clip,extent=[319.5,511.5,1399.5,899.5],aspect='auto',interpolation='nearest');ax.set_title(title);ax.set_xlabel('Trace');ax.set_xticks([350,400,450,500]);ax.set_yticks([900,1000,1100,1200,1300,1400]);ax.set_ylabel('Time sample' if j==0 else '');ax.tick_params(labelleft=j==0)
    trace_ids=(352,416,480)
    if shared_trace_ylim:
        trace_columns=np.array(trace_ids)-320
        max_amplitude=max(float(np.max(np.abs(z[crop][:,trace_columns]))) for z in (clean,ly,jy))
        amp_limit=float(np.ceil(1.05*max_amplitude/.05)*.05)
        print('Fig. 3 trace display limits:',-amp_limit,amp_limit,flush=True)
    for j,tr in enumerate(trace_ids):
        ax=fig.add_subplot(gs[1,2*j:2*j+2]);axs.append(ax);k=tr-320;N=[relative_nrmse(a[crop,k],clean[crop,k]) for a in (ly,jy)];traces.append(dict(trace=tr,lista_nrmse=N[0],jwrnet_nrmse=N[1]));
        for z,c,l in zip((clean,ly,jy),('black','#2471b7','#d95f02'),('Clean target','LISTA-Tuned','JWRNet')):ax.plot(np.arange(900,1400),z[crop,k],lw=.9,color=c,label=l)
        if shared_trace_ylim:
            ax.set_ylim(-amp_limit,amp_limit)
            ax.set_xticks((900,1100,1300))
        ax.set_title(f'({chr(100+j)}) Trace {tr} | NRMSE {N[0]:.3f}/{N[1]:.3f}',fontsize=10.2);ax.set_xlabel('Time sample');ax.grid(alpha=.17);ax.set_ylabel('Seismic amplitude' if j==0 else '')
    write_csv(AUD/'marmousi_trace_metrics.csv',traces);ax=fig.add_subplot(gs[2,:3]);tt=np.arange(-36,37)*2
    for f,c,l,style in [(35,'black','True (35 Hz)','-'),(25,'#777777','Initial (25 Hz)',':'),(v[-1],'#d95f02',f'Estimated ({v[-1]:.2f} Hz)','--')]:ax.plot(tt,ricker(f) if style=='-' else sampled_wavelet(m,f),color=c,label=l,ls=style,lw=1.6)
    ax.set(xlabel='Time lag (ms)',ylabel='Normalized amplitude',title='(g) Wavelet recovery: 25-Hz stress test');ax.legend(fontsize=9,loc='upper right',frameon=False);ax.grid(alpha=.18)
    ax=fig.add_subplot(gs[2,3:]);ax.plot(np.arange(10),v,'o-',color='#d95f02',lw=1.8,ms=4);ax.axhline(35,color='black',ls='--',lw=1.1);ax.text(.15,35.15,'True: 35 Hz',fontsize=9,va='bottom');ax.set(xlabel='Reconstruction block',ylabel='Peak frequency (Hz)',title='(h) Block-wise frequency recovery',ylim=(24,36.5),xticks=[0,1,3,5,7,9]);ax.grid(alpha=.18)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=10);fig.savefig(IMG/'Fig_3.pdf',dpi=450);plt.close(fig);print('Marmousi done',flush=True)

def controlled():
    # Original controlled experiments used distinct mode-specific trained stages.
    # Re-evaluate the extended LISTA on exactly the archived controlled inputs.
    raw=np.load(REPO/'data/controlled/diagnostic_dataset.npz');ref=raw['reflectivity'][:,np.arange(3,256,4)].astype(np.float32);lm=lmodel(50);old=lmodel(50,False);rows=[];trajectory=[]
    ck=load(REPO/'checkpoints/jwrnet/JWRNet_controlled_stationary_seed1703.pt');m=JWRNet(mode=ck['mode'],n_blocks=ck['M'],proximal_steps=ck['J'],coupled_step=not ck['softsplit']);m.load_state_dict(ck['state']);m.eval()
    for case in ('Stationary','Time-varying','Stress30'):
        u=np.linspace(0,1,256);path=np.full(256,35 if case=='Stationary' else 30,np.float32) if case!='Time-varying' else (50-30*u+5*np.sin(2*np.pi*u)).astype(np.float32);w=local_frequency_operator(path);c=w@ref
        for seed in (1701,1702,1703):
            rng=np.random.default_rng(seed+(1000 if case=='Time-varying' else 0));x=c.copy()
            for k in range(x.shape[1]):
                power=float(np.mean(c[:,k]**2))
                if power>1e-12:x[:,k]+=rng.normal(0,np.sqrt(power/10**2.5),256).astype(np.float32)
            scale=np.maximum(abs(x).max(axis=0,keepdims=True),1e-6);x/=scale;rr=ref/scale
            if case=='Stress30':
                _,_,_,f,h=variant(m,x,20,'joint');trajectory.append(dict(seed=seed,**{f'block_{i}':v for i,v in enumerate([20]+h)}));continue
            for tag,base in [('Archived LISTA',old),('Extended LISTA',lm)]:
                r,y=lp(base,x);rows.append(dict(scenario=case,seed=seed,method=tag,reflectivity_nrmse=aligned_nrmse(r,rr),corr=correlation(r,rr),f1=support_recovery_f1(r,rr),wavelet_nrmse=aligned_nrmse(base.operator.numpy(),w),freq_rmse=np.sqrt(np.mean((50-path)**2))))
    write_csv(AUD/'controlled_lista_raw.csv',rows);write_csv(AUD/'controlled_lista_mean.csv',avg(rows,['scenario','method'],('reflectivity_nrmse','corr','f1','wavelet_nrmse','freq_rmse')));write_csv(AUD/'controlled_stress.csv',trajectory)
    v=np.array([[r[f'block_{i}'] for i in range(10)] for r in trajectory]);fm=v.mean(axis=0);fig,axs=plt.subplots(1,2,figsize=(9.4,3.5),layout='constrained');tt=np.arange(-36,37)*2
    for f,c,l,ls in [(30,'black','True (30 Hz)','-'),(20,'#777777','Initial (20 Hz)',':'),(fm[-1],'#d95f02',f'Estimated ({fm[-1]:.2f} Hz)','--')]:axs[0].plot(tt,ricker(f) if ls=='-' else sampled_wavelet(m,f),color=c,label=l,ls=ls,lw=1.8)
    axs[0].set(xlabel='Time lag (ms)',ylabel='Normalized amplitude',title='(a) Wavelet comparison');axs[0].legend(frameon=False,fontsize=10);axs[1].plot(np.arange(10),fm,'o-',color='#d95f02',lw=1.8);axs[1].fill_between(np.arange(10),v.min(axis=0),v.max(axis=0),alpha=.2);axs[1].axhline(30,color='black',ls='--',lw=1.2,label='True: 30 Hz');axs[1].set(xlabel='Reconstruction block',ylabel='Peak frequency (Hz)',title='(b) Block-wise recovery',xticks=[0,1,3,5,7,9]);axs[1].legend(frameon=False,fontsize=10)
    for a in axs:a.grid(alpha=.2)
    fig.savefig(IMG/'Fig_2.pdf');plt.close(fig);print('Controlled stress final',fm[-1],v[:,-1].std(ddof=1),flush=True)

def field():
    models={s:model(s) for s in SEEDS};lms={f:lmodel(f) for f in (30,35,40,50,55,60)};olds={f:lmodel(f,False) for f in lms};stats=[];native=[];spec=[];shallow=[];s1=[];s2=[]
    for j,(name,x) in enumerate(data_field()):
        direct=infer_field_section(x,device='cpu');starts=direct['window_start'];initial=direct['initial_peak_frequency_hz'];n,m=x.shape;xp=np.pad(x,((0,max(0,256-n)),(0,0)));taper=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,:1],dtype=float);pairs={};freqs={}
        groups=['ISTA','LISTA','LISTA original','Joint-ISTA-GN',*[f'JWRNet {s}' for s in SEEDS],*[f'JWRNet frozen {s}' for s in SEEDS]]
        rsum={g:np.zeros_like(xp,dtype=float) for g in groups};ysum={g:np.zeros_like(xp,dtype=float) for g in groups};ff={g:[] for g in groups}
        for st,h in zip(starts,initial):
            a=xp[st:st+256];sc=np.maximum(abs(a).max(axis=0,keepdims=True),1e-6);z=a/sc;h=int(h);w=stationary_operator(256,h);rr,yy=ista(z,w);block={'ISTA':(rr,yy,h),'LISTA':(*lp(lms[h],z),h),'LISTA original':(*lp(olds[h],z),h)}
            rr,yy,_,v,_=variant(configure_field_model().eval(),z,h,'joint');block['Joint-ISTA-GN']=(rr,yy,v)
            for seed,mm in models.items():
                for tag,kind in [(f'JWRNet {seed}','joint'),(f'JWRNet frozen {seed}','fixed')]:
                    r,y,_,f,_=variant(mm,z,h,kind);block[tag]=(r,y,f)
            for tag,(r,y,v) in block.items():rsum[tag][st:st+256]+=r*sc*taper;ysum[tag][st:st+256]+=y*sc*taper;ff[tag].append(v)
            den[st:st+256]+=taper
        for tag in groups:
            r=rsum[tag][:n]/den[:n];y=ysum[tag][:n]/den[:n];pairs[tag]=(r,y);freqs[tag]=ff[tag];native.append(dict(dataset=name,method=tag,native_nrmse=aligned_nrmse(y,x),native_corr=correlation(y,x),initial_freq=';'.join(map(str,initial)),estimated_freq=';'.join(map(str,ff[tag])),mean_estimated_freq=np.mean(ff[tag])))
        main=['ISTA','LISTA',f'JWRNet {SEEDS[0]}'];target=[x]+[conv(pairs[g][0],W) for g in main];target_eq=[z*rms(x)/max(rms(z),1e-20) for z in target];clip=np.percentile(abs(x),99.5);bounds=[(0,n,0,m),*ZOOMS[name]]
        def panels(sections,path):
            fig,axs=plt.subplots(3,4,figsize=(10.5,7.75),layout='constrained')
            for k,(label,z) in enumerate(zip(METHODS,sections)):
                for a,b in enumerate(bounds):
                    ax=axs[a,k];section(ax,z,clip,b);ax.tick_params(labelleft=k==0)
                    if k==0:ax.set_ylabel('Time sample')
                    if a==2:ax.set_xlabel('Trace')
                    if a==0:ax.set_title(label,fontweight='semibold')
            fig.savefig(path,dpi=450);plt.close(fig)
        panels(target_eq,IMG/f'Fig_{j+4}.pdf');native_sections=[x]+[gain(pairs[g][1],x)*pairs[g][1] for g in main];panels(native_sections,SUP/'native_field_figures'/f'Fig_{j+4}.pdf');spec.append((name,target,native_sections))
        for tag in ['Observed',*groups]:
            if tag=='Observed':z=x;fit=0.;corr=1.;fixed_rms=100.
            else:r,y=pairs[tag];z=conv(r,W);fit=aligned_nrmse(y,x);corr=correlation(y,x);fixed_rms=100*rms(gain(y,x)*z)/rms(x)
            a=stat(z);stats.append(dict(dataset=name,method=tag,native_aligned_nrmse=fit,native_correlation=corr,target_fixed_gain_rms_percent=fixed_rms,target_power_centroid_hz=a[0],target_f05_hz=a[1],target_f95_hz=a[2],target_central90_bandwidth_hz=a[3],target_power_above60_percent=a[4]))
        # Supplemental targets: same two matched reflectivities, same fixed wavelet within a survey.
        ftarget=(80,40,70,80)[j];s1.append((name,ftarget,x,[conv(pairs[g][0],ricker(ftarget)) for g in main[1:]]));fsh=freqs[main[-1]][0];mm=models[SEEDS[0]];ww,_=mm.operator_generator.matrix(torch.tensor([fsh]),mm.mode);wave=ww[:,128].numpy()[92:165];s2.append((name,fsh,[x]+[conv(pairs[g][0],wave) for g in main]));
        print('FIELD',name,'done',flush=True)
    write_csv(AUD/'field_native_raw.csv',native);write_csv(SUP/'Field_Ormsby_metrics.csv',stats)
    def spectrum(items,path,kind):
        fig,axs=plt.subplots(2,2,figsize=(9.2,6),layout='constrained',sharex=True,sharey=True)
        for ax,(name,sections) in zip(axs.ravel(),items):
            for k,(lab,z) in enumerate(zip(METHODS,sections)):
                f,p=sp(z);a=np.sqrt(p);ax.plot(f,a/a.max(),color=COLORS[k],lw=1.7,ls=['-','--','-.','-'][k],label=lab)
            ax.set(xlim=(0,180),ylim=(0,1.04),title=name);ax.grid(alpha=.2)
        for a in axs[:,0]:a.set_ylabel('Normalized RMS amplitude')
        for a in axs[-1,:]:a.set_xlabel('Frequency (Hz)')
        h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=4,frameon=False,fontsize=11);fig.savefig(path);plt.close(fig)
    spectrum([(n,t) for n,t,y in spec],IMG/'Fig_8.pdf','target');spectrum([(n,y) for n,t,y in spec],SUP/'native_field_figures/Fig_8.pdf','native')
    fig,axs=plt.subplots(4,3,figsize=(9,10),layout='constrained')
    for row,(name,ft,x,zs) in enumerate(s1):
        for k,(title,z) in enumerate(zip(('Observed','LISTA','JWRNet'),[x,*zs])):
            a=axs[row,k];section(a,z*rms(x)/max(rms(z),1e-20),np.percentile(abs(x),99.5),(0,*x.shape[:1],0,x.shape[1]));a.set_title(title if row==0 else '');a.set_ylabel(f'{name}, {ft} Hz\nTime sample' if k==0 else '');a.tick_params(labelleft=k==0)
            if row==3:a.set_xlabel('Trace')
    fig.savefig(SUP/'Fig_S1_Field_common_target_wavelet.pdf',dpi=400);plt.close(fig)
    spectrum([(n,zs) for n,f,zs in s2],SUP/'Fig_S2_Field_shallow_reference_spectrum.pdf','shallow')
    for n,f,zs in s2:
        for tag,z in zip(METHODS,zs):
            a=stat(z);shallow.append(dict(dataset=n,method=tag,shallow_peak_frequency_hz=f,centroid_hz=a[0],f05_hz=a[1],f95_hz=a[2],central90_bandwidth_hz=a[3],power_above60_percent=a[4]))
    write_csv(AUD/'shallow_reference_metrics.csv',shallow)
    print('Field done',flush=True)

if __name__=='__main__':
    t=time.perf_counter();torch.set_num_threads(3);architecture();controlled();marm();field();print('ALL DONE seconds',time.perf_counter()-t,flush=True)

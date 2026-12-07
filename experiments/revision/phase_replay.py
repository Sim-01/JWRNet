"""Secondary phase diagnostic: re-estimate reflectivity at each candidate phase.
Fixed final JWRNet frequency, identical frozen nine learned stages, no GN.
Phase calibrated on alternating traces, applied to opposite trace parity.
"""
from wavelet_diagnostic import *

ANGLES=np.arange(-90,91,15)

def phase_replay(x,r,w,jm,true_phi=None):
    base=extract(w);odd=np.imag(hilbert(base));a,d,lam,_=jm.stage_parameters();a=a.detach().numpy().ravel();d=d.detach().numpy().ravel();lam=lam.detach().numpy().ravel();out={}
    for phi in ANGLES:
        t=np.deg2rad(phi);v=base*np.cos(t)+odd*np.sin(t);v=v/max(abs(v).max(),1e-12);op=matrix(v);g=op.T@op;L=np.linalg.eigvalsh(g)[-1];bp=(op.T@x)/L;g=g/L;rr=np.zeros_like(x)
        for aa,dd,ll in zip(a,d,lam):
            z=rr+aa*bp-dd*(g@rr);rr=np.sign(z)*np.maximum(abs(z)-ll/L,0.)
        yy=op@rr;out[int(phi)]=(rr,yy)
    rs=np.zeros_like(r);ys=np.zeros_like(x);chosen=[]
    for fold in (0,1):
        cal=np.arange(fold,x.shape[1],2);test=np.arange(1-fold,x.shape[1],2)
        # Same original self-supervised objective, independent of true phase.
        phi=min(out,key=lambda p:np.mean((out[p][1][:,cal]-x[:,cal])**2)+1e-4*np.mean(abs(out[p][0][:,cal])))
        rs[:,test]=out[phi][0][:,test];ys[:,test]=out[phi][1][:,test];chosen.append(phi)
    results={'Phase0-replay':(*out[0],[0,0]),'Phase-select-replay':(rs,ys,chosen)}
    if true_phi is not None:results['True-phase-replay (oracle)']=(*out[true_phi],[true_phi,true_phi])
    return results

def field():
    jm=model();rows=[];pars=[];d=np.load(FIELD_DATA)
    for name in d.files:
        x=d[name];n,m=x.shape;xp=np.pad(x,((0,max(0,256-n)),(0,0)));meta=infer_field_section(x,device='cpu');tap=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,:1],dtype=float);sets={}
        for st,h in zip(meta['window_start'],meta['initial_peak_frequency_hz']):
            b=xp[st:st+256];sc=np.maximum(abs(b).max(axis=0,keepdims=True),1e-6);xx=b/sc;r,y,w,f,_=predict('JWRNet',xx,int(h),jm,None,None)
            for tag,(_,v,p) in phase_replay(xx,r,w,jm).items():sets.setdefault(tag,np.zeros_like(xp,dtype=float))[st:st+256]+=v*sc*tap;pars.extend(dict(dataset=name,window=int(st),variant=tag,fold=i,phase_deg=q) for i,q in enumerate(p))
            den[st:st+256]+=tap
        for tag,y in sets.items():
            y=y[:n]/den[:n];rows.append(dict(dataset=name,variant=tag,native_NRMSE=aligned_nrmse(y,x),native_raw_NRMSE=relative_nrmse(y,x)))
        print('phase field',name,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'phase_replay_field.csv',index=False);pd.DataFrame(pars).to_csv(DEST/'phase_replay_field_angles.csv',index=False)

def synthetic():
    jm=model();rows=[];pars=[]
    for i,(name,ref) in enumerate(cached_data().items()):
        if i>=2:break
        for c,phi in [(0,0),(4,30),(5,60)]:
            case,w,snr=wavelet_cases()[c];r0,clean,x,scale=obs(ref,w,snr,91001+10000*i+100*c+snr);sets={}
            for j,b in enumerate(x):
                r,y,op,f,_=predict('JWRNet',b,40,jm,None,None)
                for tag,(rr,yy,p) in phase_replay(b,r,op,jm,phi).items():sets.setdefault(tag,[]).append((rr,yy));pars.extend(dict(dataset=name,case=case,window=j,variant=tag,fold=q,phase_deg=v) for q,v in enumerate(p))
            for tag,v in sets.items():
                r=np.stack([z[0] for z in v]);y=np.stack([z[1] for z in v]);rows.append(dict(dataset=name,case=case,variant=tag,R_NRMSE=aligned_nrmse(flat(r),flat(r0)),R_raw_NRMSE=relative_nrmse(flat(r),flat(r0)),clean_NRMSE=relative_nrmse(y,clean)))
            print('phase synthetic',name,case,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'phase_replay_synthetic.csv',index=False);pd.DataFrame(pars).to_csv(DEST/'phase_replay_synthetic_angles.csv',index=False)

if __name__=='__main__':
    if 'field' in sys.argv:field()
    else:synthetic()

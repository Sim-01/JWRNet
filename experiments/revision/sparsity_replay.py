"""Sensitivity of the complete nine-stage shared threshold schedule (frozen checkpoint)."""
from wavelet_diagnostic import *

FACTORS=(0.,.25,1.,4.,16.)
def models():
    ms={}
    for factor in FACTORS:
        m=model();lam=m.stage_parameters()[2].detach()*factor
        with torch.no_grad():m.lambda_raw.copy_(torch.log(torch.expm1(lam.clamp_min(1e-10))))
        ms[factor]=m
    return ms

def field():
    ms=models();rows=[];d=np.load(FIELD_DATA);old=pd.read_csv(REF/'field_metrics.csv')
    for name in d.files:
        x=d[name];n,m=x.shape;xp=np.pad(x,((0,max(0,256-n)),(0,0)));meta=infer_field_section(x,device='cpu');tap=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,:1],dtype=float);ys={a:np.zeros_like(xp,dtype=float) for a in FACTORS}
        for st,h in zip(meta['window_start'],meta['initial_peak_frequency_hz']):
            b=xp[st:st+256];sc=np.maximum(abs(b).max(axis=0,keepdims=True),1e-6)
            for factor,model_ in ms.items():
                r,y,w,f,_=predict('JWRNet',b/sc,int(h),model_,None,None);ys[factor][st:st+256]+=y*sc*tap
            den[st:st+256]+=tap
        for factor,y in ys.items():
            nr=aligned_nrmse(y[:n]/den[:n],x)
            if factor==1:assert abs(nr-old.query("dataset==@name and variant=='Original'").native_NRMSE.iloc[0])<1e-6
            rows.append(dict(dataset=name,factor=factor,native_NRMSE=nr,native_raw_NRMSE=relative_nrmse(y[:n]/den[:n],x)))
        print('sparsity',name,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'sparsity_schedule_field.csv',index=False)

def synthetic():
    ms=models();rows=[]
    for i,(name,ref) in enumerate(cached_data().items()):
        for c in (0,4,6):
            case,w,snr=wavelet_cases()[c];r0,clean,x,scale=obs(ref,w,snr,91001+10000*i+100*c+snr)
            for factor,model_ in ms.items():
                out=[predict('JWRNet',b,40,model_,None,None) for b in x];r=np.stack([q[0] for q in out]);y=np.stack([q[1] for q in out]);rows.append(dict(dataset=name,case=case,factor=factor,R_NRMSE=aligned_nrmse(flat(r),flat(r0)),R_raw_NRMSE=relative_nrmse(flat(r),flat(r0)),F1=support_recovery_f1(flat(r),flat(r0)),clean_NRMSE=relative_nrmse(y,clean)))
        print('sparsity synthetic',name,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'sparsity_schedule_synthetic.csv',index=False)

if __name__=='__main__':
    if 'field' in sys.argv:field()
    else:synthetic()

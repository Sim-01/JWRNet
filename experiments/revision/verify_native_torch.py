"""CPU inference with pretrained JWRNet and LISTA checkpoints."""
from pathlib import Path
import csv,time,sys,os
import numpy as np
import torch
from scipy.io import loadmat
REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'artifacts'
sys.path.insert(0,str(REPO/'src'))
from jwrnet import JWRNet, configure_field_model, infer_field_section, stationary_operator
from jwrnet.lista import ClassicLISTA
from jwrnet.model import soft_threshold
from jwrnet.data import make_marmousi2_windows, split_marmousi2
from jwrnet.metrics import aligned_nrmse, correlation, support_recovery_f1, relative_nrmse

FREQ=tuple(range(20,61,5))
rows=[]
def load(p):
    safe=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('float32')),type(np.dtype('float64'))]
    with torch.serialization.safe_globals(safe):
        return torch.load(p,map_location='cpu',weights_only=True)
def load_lista(f):
    c=load(REPO/f'checkpoints/lista/model_fixed_{f}Hz.pt')
    cfg=c.get('config',{'n_stages':9,'sparse_lambda':.005})
    model=ClassicLISTA(c['operator'],n_stages=cfg['n_stages'],sparse_lambda=cfg['sparse_lambda'])
    model.load_state_dict(c['state'])
    return model.eval()
models={f:load_lista(f) for f in FREQ}
@torch.no_grad()
def ista(s,w):
    w=torch.as_tensor(w,dtype=torch.float64);s=torch.as_tensor(s,dtype=torch.float64)
    step=.99/torch.linalg.matrix_norm(w,ord=2).square()
    r=torch.zeros_like(s)
    for _ in range(9):
        r=soft_threshold(r+step*(w.T@(s-w@r)),step*.005)
    return r.numpy(),(w@r).numpy()
@torch.no_grad()
def lista(s,f):
    m=models[f];r=m(torch.as_tensor(s.T.copy(),dtype=torch.float32)).T
    return r.numpy(),(m.operator@r).numpy()
@torch.no_grad()
def fixed(model,s,hz):
    t=torch.as_tensor(s,dtype=torch.float32)
    W,_=model.operator_generator.matrix(torch.tensor([float(hz)]),model.mode)
    L=model.spectral_lipschitz(W)
    a,d,l,_=model.stage_parameters()
    r=torch.zeros_like(t)
    for k in range(9):
        r=soft_threshold(r+a[k,0]*(W.T@t/L)-d[k,0]*((W.T@W/L)@r),l[k,0]/L)
    return r.numpy(),(W@r).numpy()
@torch.no_grad()
def joint(model,s,hz):
    r,y,_,_,theta,_=model(torch.as_tensor(s,dtype=torch.float32),torch.tensor([float(hz)]))
    return r.numpy(),y.numpy(),float(theta[0])
def data_field():
    for name,filename,shape in [('Kumano','kumano2_608x400.dat',(608,400)),('Lu203','Lu203_960x1664.mat',None),('Lulia','lulia_592x400.dat',(592,400)),('TP','tp_352x240.dat',(352,240))]:
        path=Path(os.environ.get('JWRNET_FIELD_DIR',str(REPO/'local_data')))/filename
        x=loadmat(path)['Lu203'].astype(np.float32) if shape is None else np.fromfile(path,dtype='<f4').reshape(shape).T.copy()
        yield name,x
def scale(x):return np.maximum(np.max(np.abs(x),axis=0,keepdims=True),1e-6)
def report_field(name,method,y,x,init,final,elapsed):
    row=dict(scope='field',dataset=name,method=method,seed='',nrmse=aligned_nrmse(y,x),correlation=correlation(y,x),f1='',clean_nrmse='',freq_initial=str(init),freq_final=str(final),seconds=elapsed)
    rows.append(row);print(row,flush=True)
def field():
    model=configure_field_model().eval()
    for name,x in data_field():
        start=time.perf_counter()
        direct=infer_field_section(x,device='cpu')
        starts=direct['window_start'];init=direct['initial_peak_frequency_hz'].tolist();final=direct['estimated_peak_frequency_hz'].tolist()
        report_field(name,'JWRNet-window-local-adaptive',direct['reconstruction'],x,init,final,time.perf_counter()-start)
        xp=np.pad(x,((0,max(0,256-x.shape[0])),(0,0)),mode='constant')
        taper=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,0:1],dtype=np.float64)
        for st in starts:den[st:st+256]+=taper
        sc_global=scale(x);start=time.perf_counter();_,y=ista(x/sc_global,stationary_operator(x.shape[0],50))
        report_field(name,'ISTA-full-trace-norm-50',y*sc_global,x,[50],[50],time.perf_counter()-start)
        costs=[]
        for hz in FREQ:
            cc=[]
            for st in starts:
                a=xp[st:st+256];a=a/scale(a)
                ids=np.unique(np.rint(np.linspace(0,a.shape[1]-1,min(32,a.shape[1]))).astype(int));s=a[:,ids]
                r,y=ista(s,stationary_operator(256,hz))
                cc.append(np.mean((s-y)**2)+1e-4*np.mean(np.abs(r)))
            costs.append(np.mean(cc))
        tuned=FREQ[int(np.argmin(costs))]
        for method in ('ISTA-window-global-norm-50','ISTA-window-local-norm-50','ISTA-window-local-norm-tuned','LISTA-window-global-norm-50','LISTA-window-local-norm-50','LISTA-window-local-norm-tuned','ISTA-window-local-bank','ISTA-window-local-interpolated-bank','LISTA-window-local-bank','JWRNet-window-local-fixed-bank'):
            start=time.perf_counter();yout=np.zeros_like(xp,dtype=np.float64)
            method_init=[50]*len(starts) if method.endswith('50') else [tuned]*len(starts) if method.endswith('tuned') else init
            for st,hz in zip(starts,method_init):
                a=xp[st:st+256];sc=sc_global if 'global-norm' in method else scale(a);s=a/sc
                if method.startswith('ISTA') and 'interpolated' not in method:_,y=ista(s,stationary_operator(256,hz))
                elif method=='ISTA-window-local-interpolated-bank':
                    w,_=model.operator_generator.matrix(torch.tensor([hz]),'stationary')
                    _,y=ista(s,w.detach())
                elif method.startswith('LISTA'):_,y=lista(s,int(hz))
                else:_,y=fixed(model,s,hz)
                yout[st:st+256]+=y*sc*taper
            report_field(name,method,(yout/den)[:x.shape[0]],x,method_init,method_init,time.perf_counter()-start)
def marm():
    for seed in (20260731,20260732,20260733):
        data=make_marmousi2_windows(REPO/'data/marmousi2/marmousi2_reflectivity_subset_512traces.npz',seed=seed)
        split=split_marmousi2(data);test=split['test'];val=split['validation']
        X=data['seismic'][test].T;Y=data['reflectivity'][test].T;Z=data['noise_free'][test].T;V=data['seismic'][val].T
        costs=[]
        for h in FREQ:
            r,s=ista(V,stationary_operator(256,h));costs.append(np.mean((s-V)**2)+1e-4*np.mean(np.abs(r)))
        tuned=FREQ[int(np.argmin(costs))]
        c=load(REPO/f'checkpoints/jwrnet/JWRNet_Marmousi2_seed{seed}.pt')
        model=JWRNet(mode=c['mode'],n_blocks=c['M'],proximal_steps=c['J'],coupled_step=not c['softsplit'])
        model.load_state_dict(c['state']);model.eval()
        nonlearned=configure_field_model().eval()
        def record(method,r,s,fi,ff,elapsed):
            row=dict(scope='Marmousi2',dataset='Marmousi2',method=method,seed=seed,nrmse=aligned_nrmse(r,Y),correlation=correlation(r,Y),f1=support_recovery_f1(r,Y),clean_nrmse=relative_nrmse(s,Z),freq_initial=fi,freq_final=ff,seconds=elapsed)
            rows.append(row);print(row,flush=True)
        for hz,tag in ((50,'50'),(35,'35-oracle'),(tuned,'obs-tuned')):
            start=time.perf_counter();r,s=ista(X,stationary_operator(256,hz));record('ISTA-'+tag,r,s,hz,hz,time.perf_counter()-start)
            start=time.perf_counter();r,s=lista(X,hz);record('LISTA-'+tag,r,s,hz,hz,time.perf_counter()-start)
        for label,init,mod,adapt in [('Joint-ISTA-GN-40',40,nonlearned,True),('JWRNet-40',40,model,True),('Joint-ISTA-GN-obs-tuned',tuned,nonlearned,True),('JWRNet-obs-tuned',tuned,model,True),('JWRNet-fixed-obs-tuned',tuned,model,False)]:
            start=time.perf_counter();rr=np.zeros_like(Y);ss=np.zeros_like(Z);ff=[]
            for k in range(6):
                idx=np.where(data['block'][test]==k)[0]
                if adapt:r,s,f=joint(mod,X[:,idx],init)
                else:r,s=fixed(mod,X[:,idx],init);f=init
                rr[:,idx]=r;ss[:,idx]=s;ff.append(f)
            record(label,rr,ss,init,float(np.mean(ff)),time.perf_counter()-start)
if __name__=='__main__':
    print('torch',torch.__version__,'numpy',np.__version__,'threads',torch.get_num_threads(),flush=True)
    t=time.perf_counter();field();marm()
    with (ROOT/'native_torch_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('TOTAL elapsed_s',time.perf_counter()-t,'rows',len(rows),flush=True)

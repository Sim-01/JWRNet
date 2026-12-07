"""Pilot: same reflectivity estimates, common peak-normalized target wavelets."""
from pathlib import Path
import time
import numpy as np
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify_native_torch import data_field, ista, lista, configure_field_model, infer_field_section, scale, stationary_operator

OUT=Path(__file__).resolve().parents[2]/'outputs'
DT=.002
t=np.arange(-72,73)*DT
ricker=(1-2*(np.pi*50*t)**2)*np.exp(-(np.pi*50*t)**2)
def ormsby(f1,f2,f3,f4):
    def term(f):return (np.pi*f)**2*np.sinc(f*t)**2
    w=(term(f4)-term(f3))/(np.pi*(f4-f3))-(term(f2)-term(f1))/(np.pi*(f2-f1))
    return w/np.max(np.abs(w))
wide=ormsby(10,25,80,110)
def conv(r,w):return fftconvolve(r,w[:,None],mode='same',axes=0)
def gain(y,x):return np.sum(y*x)/(np.sum(y*y)+1e-20)
def fit(x):
    direct=infer_field_section(x,device='cpu')
    starts=direct['window_start']; freqs=direct['initial_peak_frequency_hz']
    xp=np.pad(x,((0,max(0,256-x.shape[0])),(0,0)))
    taper=np.hanning(258)[1:-1,None];den=np.zeros_like(xp[:,:1],dtype=float)
    rs=[np.zeros_like(xp,dtype=float) for _ in range(2)]; ys=[v.copy() for v in rs]
    for st,h in zip(starts,freqs):
        a=xp[st:st+256];sc=scale(a);s=a/sc
        for k,(r,y) in enumerate([ista(s,stationary_operator(256,h)),lista(s,int(h))]):
            rs[k][st:st+256]+=r*sc*taper;ys[k][st:st+256]+=y*sc*taper
        den[st:st+256]+=taper
    return [(r[:len(x)]/den[:len(x)],y[:len(x)]/den[:len(x)]) for r,y in zip(rs,ys)]+[(direct['reflectivity'],direct['reconstruction'])]

def plot(name,x,pairs):
    # Gain derived only from native reconstruction and applied unchanged to all target rows.
    gains=[gain(y,x) for r,y in pairs]
    clip=np.percentile(np.abs(x),98)
    fig,axes=plt.subplots(3,4,figsize=(16,10),layout='constrained',sharex=True,sharey=True)
    for i,label in enumerate(['Native forward model','Common Ricker 50 Hz','Common Ormsby 10–25–80–110 Hz']):
        for j,m in enumerate(['Observed (reference)','ISTA','LISTA','JWRNet']):
            ax=axes[i,j]
            if j==0:z=x
            else:
                r,y=pairs[j-1];z=gains[j-1]*([y,conv(r,ricker),conv(r,wide)][i])
                if i==0: print(name,m,'native aligned NRMSE',np.linalg.norm(z-x)/np.linalg.norm(x),flush=True)
            ax.imshow(z,cmap='gray',vmin=-clip,vmax=clip,aspect='auto',interpolation='nearest',extent=[0,x.shape[1],x.shape[0]*DT,0])
            if i==0:ax.set_title(m,fontsize=14,fontweight='bold')
            if j==0:ax.set_ylabel(label+'\nTime (s)',fontsize=11)
            if i==2:ax.set_xlabel('Trace',fontsize=12)
            ax.tick_params(labelsize=10)
    fig.suptitle(f'{name}: native model vs common target-wavelet visualization\nSame display range; fixed method-wise gain from native fit; nominal 2 ms',fontsize=16)
    fig.savefig(OUT/f'JWRNet_{name}_Ormsby_pilot.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    start=time.perf_counter()
    results=[]
    for name,x in data_field():
        if name not in ('Kumano','Lu203'):continue
        print(name,x.shape,flush=True);pairs=fit(x);plot(name,x,pairs);results.append((name,x,pairs[-1]))
    fig,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for i,(name,x,(r,y)) in enumerate(results):
        g=gain(y,x);clip=np.percentile(np.abs(x),98)
        a,b=(int(x.shape[0]*k) for k in ((.15,.55) if name=='Kumano' else (.55,.95)))
        c,d=(int(x.shape[1]*k) for k in (.25,.65))
        for j,(title,z) in enumerate(zip(['Observed','JWRNet native','JWRNet + Ricker 50 Hz','JWRNet + Ormsby'],[x,g*y,g*conv(r,ricker),g*conv(r,wide)])):
            ax=axes[i,j];ax.imshow(z[a:b,c:d],cmap='gray',vmin=-clip,vmax=clip,aspect='auto',interpolation='nearest',extent=[c,d,b*DT,a*DT]);ax.set_title(title,fontsize=13);ax.set_xlabel('Trace')
            if j==0:ax.set_ylabel(name+'\nTime (s)')
            else:ax.set_yticklabels([])
    fig.suptitle('Fixed-window comparison: JWRNet, Ormsby 10–25–80–110 Hz\nSame reflectivity and native-fit gain; same grayscale range within each dataset',fontsize=15)
    fig.savefig(OUT/'JWRNet_Ormsby_zoom_pilot.png',dpi=180);plt.close(fig)
    print('elapsed',time.perf_counter()-start,flush=True)

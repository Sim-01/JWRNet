"""Replicate thesis-style target reconvolution, with fixed native-fit gains."""
from pathlib import Path
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from preview_broadband import fit, data_field, conv, gain

OUT=Path(__file__).resolve().parents[2]/'outputs'
DT=.002
t=np.arange(-36,37)*DT
def ricker(f):
    a=(np.pi*f*t)**2
    return (1-2*a)*np.exp(-a)
def ormsby(f1,f2,f3,f4):
    def p(f):return (np.pi*f)**2*np.sinc(f*t)**2
    w=(p(f4)-p(f3))/(np.pi*(f4-f3))-(p(f2)-p(f1))/(np.pi*(f2-f1))
    return w/np.max(np.abs(w))

targets={'Ricker 30 Hz':ricker(30),'Ricker 50 Hz':ricker(50),'Ricker 80 Hz':ricker(80),'Ormsby 0/10/90/100 Hz':ormsby(0,10,90,100)}
def panel(ax,z,clip,bounds):
    a,b,c,d=bounds
    ax.imshow(z[a:b,c:d],cmap='gray',vmin=-clip,vmax=clip,aspect='auto',interpolation='nearest',extent=[c+.5,d+.5,b-.5,a-.5])
    ax.tick_params(labelsize=10)
def rms(z):return np.sqrt(np.mean(np.square(z.astype(np.float64))))

def main():
    start=time.perf_counter();rows=[]
    for name,x in data_field():
        if name not in ('Lu203','Kumano'):continue
        pairs=fit(x);clip=np.percentile(abs(x),99.5);n,m=x.shape
        zoom=(321,408,542,740) if name=='Lu203' else (60,220,152,395)
        result={}
        for method,(r,y) in zip(('ISTA','LISTA','JWRNet'),pairs):
            g=gain(y,x);raw={'Native':y,**{k:conv(r,w) for k,w in targets.items()}}
            result[method]={k:g*z for k,z in raw.items()}
            for k,z in raw.items():
                rows.append([name,method,k,g,100*rms(g*z)/rms(x),100*rms(g*z[n//2:])/rms(x[n//2:]),100*rms(z[n//2:])/rms(x[n//2:])])
        panels={'Observed':x,**result['JWRNet']}
        fig,axs=plt.subplots(2,6,figsize=(18,8),layout='constrained')
        for j,(k,z) in enumerate(panels.items()):
            panel(axs[0,j],z,clip,(0,n,0,m));panel(axs[1,j],z,clip,zoom)
            axs[0,j].set_title(k,fontsize=12,fontweight='bold');axs[1,j].set_xlabel('Trace')
            for i in (0,1):
                if j==0:axs[i,j].set_ylabel('Time sample')
                else:axs[i,j].tick_params(labelleft=False)
        fig.suptitle(f'{name} | JWRNet target-wavelet comparison\n73 samples, peak-normalized targets; fixed native gain; observed 99.5th percentile grayscale',fontsize=15)
        fig.savefig(OUT/f'JWRNet_{name}_thesis_wavelet_comparison.png',dpi=180);plt.close(fig)
        if name=='Lu203':
            fig,axs=plt.subplots(2,6,figsize=(18,8),layout='constrained')
            for j,(k,z) in enumerate(panels.items()):
                zn=z*rms(x)/max(rms(z),1e-20)
                panel(axs[0,j],zn,clip,(0,n,0,m));panel(axs[1,j],zn,clip,zoom)
                axs[0,j].set_title(k,fontsize=12,fontweight='bold');axs[1,j].set_xlabel('Trace')
                for i in (0,1):
                    if j==0:axs[i,j].set_ylabel('Time sample')
                    else:axs[i,j].tick_params(labelleft=False)
            fig.suptitle('Lu203 | shape-only diagnostic: each entire section scaled to observed RMS\nDisplay normalization only; relative amplitudes between panels are not preserved',fontsize=15)
            fig.savefig(OUT/'JWRNet_Lu203_thesis_shape_only.png',dpi=180);plt.close(fig)
            fig,axs=plt.subplots(3,4,figsize=(13,9),layout='constrained')
            for i,method in enumerate(result):
                for j,k in enumerate(('Native','Ricker 50 Hz','Ricker 80 Hz','Ormsby 0/10/90/100 Hz')):
                    panel(axs[i,j],result[method][k],clip,zoom)
                    if i==0:axs[i,j].set_title(k,fontsize=12)
                    if j==0:axs[i,j].set_ylabel(method+'\nTime sample')
                    else:axs[i,j].tick_params(labelleft=False)
                    if i==2:axs[i,j].set_xlabel('Trace')
            fig.suptitle('Lu203 | identical target operators across inversion methods\nSamples 321–407; traces 543–740; fixed native-fit gains and common grayscale',fontsize=14)
            fig.savefig(OUT/'JWRNet_Lu203_thesis_baselines_zoom.png',dpi=180);plt.close(fig)
        print(name,'shape',x.shape,'clip',clip,flush=True)
    path=OUT/'JWRNet_thesis_wavelet_rms.csv'
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['dataset','method','target','native_gain','full_rms_percent','lower_half_rms_percent','lower_half_rms_percent_without_gain']);writer.writerows(rows)
    for row in rows:
        if row[1]=='JWRNet':print(row,flush=True)
    print('elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()

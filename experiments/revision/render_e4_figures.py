"""Regenerate the E4 figures with matched common-target reconvolution.

Run with the same PyTorch runtime and released checkpoints as verify_native_torch.py.
The old forward-model plots are retained separately, not used as target comparisons.
"""
from pathlib import Path
import sys, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from preview_broadband import data_field, fit, conv, gain
from preview_thesis_wavelets import ormsby, rms, DT

ROOT=Path(__file__).resolve().parents[2]
PAPER=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'outputs/reproduction'
IMG=PAPER/'img'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42})
W=ormsby(10,25,130,160)
METHODS=['Observed','ISTA (9 iter.)','LISTA','JWRNet']
ZOOMS={'Kumano':[(33,119,78,203),(201,279,362,512)],'Lu203':[(37,135,168,353),(321,408,542,740)],'Lulia':[(35,157,120,289),(211,340,320,490)],'TP':[(19,86,28,135),(119,198,197,305)]}
COLORS=['#222222','#6a51a3','#2471b7','#d95f02']
def sp(z):
    a=(z-z.mean(axis=0,keepdims=True))*np.hanning(len(z))[:,None]
    p=np.mean(abs(np.fft.rfft(a,n=2048,axis=0))**2,axis=1);f=np.fft.rfftfreq(2048,DT)
    return f,p
def stat(z):
    f,p=sp(z);lo,hi=np.interp([.05,.95],np.cumsum(p)/p.sum(),f)
    return [float(np.dot(f,p)/p.sum()),float(lo),float(hi),float(hi-lo),float(100*p[f>=60].sum()/p.sum())]
def section(ax,z,clip,box):
    a,b,c,d=box
    ax.imshow(z[a:b,c:d],cmap='gray',vmin=-clip,vmax=clip,aspect='auto',interpolation='nearest',extent=[c+.5,d+.5,b-.5,a-.5])
    ax.locator_params(axis='both',nbins=4);ax.tick_params(length=2.5,pad=2)
def field_figures():
    spectra=[];rows=[]
    for i,(name,x) in enumerate(data_field()):
        pairs=fit(x);n,m=x.shape;clip=np.percentile(abs(x),99.5)
        target=[x]+[conv(r,W) for r,y in pairs]
        targets=[z*rms(x)/max(rms(z),1e-20) for z in target]
        fig,axs=plt.subplots(3,4,figsize=(10.5,7.75),layout='constrained')
        for j,(label,z) in enumerate(zip(METHODS,targets)):
            for k,bounds in enumerate([(0,n,0,m),*ZOOMS[name]]):
                ax=axs[k,j];section(ax,z,clip,bounds)
                if j==0:ax.set_ylabel('Time sample')
                else:ax.tick_params(labelleft=False)
                if k==2:ax.set_xlabel('Trace')
                if k==0:ax.set_title(label,fontweight='semibold')
        fig.savefig(IMG/f'Fig_{i+4}.pdf',dpi=450);plt.close(fig)
        spectra.append((name,target))
        for j,(method,z) in enumerate(zip(METHODS,target)):
            if j: 
                g=gain(pairs[j-1][1],x);fixed=g*z;native=pairs[j-1][1]
                nrmse=np.linalg.norm(g*native-x)/np.linalg.norm(x)
                corr=np.corrcoef(native.ravel(),x.ravel())[0,1]
            else:fixed=z;nrmse=0.;corr=1.
            rows.append([name,method,nrmse,corr,100*rms(fixed)/rms(x),*stat(z)])
        print(name,'done',flush=True)
    fig,axs=plt.subplots(2,2,figsize=(9.2,6),layout='constrained',sharex=True,sharey=True)
    for ax,(name,sections) in zip(axs.ravel(),spectra):
        for j,(label,z) in enumerate(zip(METHODS,sections)):
            f,p=sp(z);a=np.sqrt(p);ax.plot(f,a/a.max(),color=COLORS[j],lw=1.7,ls=['-','--','-.','-'][j],label=label)
        ax.set(xlim=(0,180),ylim=(0,1.04),title=name);ax.grid(alpha=.2)
    for a in axs[:,0]:a.set_ylabel('Normalized RMS amplitude')
    for a in axs[-1,:]:a.set_xlabel('Frequency (Hz)')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside upper center',ncol=4,frameon=False,fontsize=11)
    fig.savefig(IMG/'Fig_8.pdf');plt.close(fig)
    with (PAPER/'supplementary/Field_Ormsby_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['dataset','method','native_aligned_nrmse','native_correlation','target_fixed_gain_rms_percent','target_power_centroid_hz','target_f05_hz','target_f95_hz','target_central90_bandwidth_hz','target_power_above60_percent']);w.writerows(rows)

def architecture():
    fig,ax=plt.subplots(figsize=(10.5,4.4));ax.set(xlim=(0,10.5),ylim=(0,4.4));ax.axis('off')
    def box(x,y,w,h,s,fc='#f4f7fb',ec='#24517a',fs=12):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.075',facecolor=fc,edgecolor=ec,lw=1.3))
        ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs)
    def arrow(a,b,style='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,linewidth=1.4,color='#3a4654',linestyle=style))
    box(.15,1.5,1.5,1.3,'Observed\nseismic $\\mathbf{X}$',fc='#e7eef6')
    box(.15,3.35,1.5,.72,'Initial $\\theta^{(0)}$',fc='#e7eef6')
    for k,(x,title) in enumerate([(2.0,'Block 1'),(4.35,'Block 2'),(7.0,'Block $Q$')]):
        ax.add_patch(FancyBboxPatch((x,1.1),2.0,3.0,boxstyle='round,pad=.03,rounding_size=.08',facecolor='white',edgecolor='#24517a',lw=1.5))
        ax.text(x+1,3.86,title,ha='center',va='center',fontsize=13,fontweight='bold')
        box(x+.16,3.0,1.68,.58,'Ricker operator $W_q$',fs=10.5)
        box(x+.16,2.22,1.68,.58,'ISTA reflectivity\nupdate',fc='#fff2d9',ec='#af7f2a',fs=10.8)
        box(x+.16,1.42,1.68,.58,'Gauss–Newton\nwavelet update',fc='#e3f2e5',ec='#4a8551',fs=10.8)
        arrow((x+1,3.0),(x+1,2.8));arrow((x+1,2.22),(x+1,2.0))
    arrow((1.65,3.71),(2,3.71));arrow((1.65,2.15),(2,2.15));arrow((4.0,2.6),(4.35,2.6));arrow((6.35,2.6),(6.58,2.6));ax.text(6.68,2.6,'…',ha='center',va='center',fontsize=15);arrow((6.79,2.6),(7.0,2.6))
    box(9.28,2.82,1.06,1.0,'$\\widehat{R}$, $\\widehat{W}$',fc='#e7eef6',fs=13);box(9.28,1.48,1.06,1.0,'$\\widehat{X}=\\widehat{W}\\widehat{R}$',fc='#e7eef6',fs=11)
    arrow((9.0,2.95),(9.28,3.2));arrow((9.81,2.82),(9.81,2.48));
    ax.plot([9.81,9.81,.9,.9],[1.48,.48,.48,1.18],color='#3a4654',lw=1.4);arrow((.9,1.18),(.9,1.5));ax.text(5.35,.18,'Self-supervised data-consistency and sparsity loss',ha='center',fontsize=12)
    fig.subplots_adjust(left=.015,right=.99,top=.99,bottom=.025);fig.savefig(IMG/'Fig_1.pdf');plt.close(fig)

if __name__=='__main__':field_figures();architecture()

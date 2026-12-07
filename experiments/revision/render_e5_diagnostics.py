"""Convergence and held-out validation companion (E5 supplementary Fig. S3)."""
from pathlib import Path
import sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]/'artifacts';SUP=Path(sys.argv[1])/'supplementary'
SUP.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    tr=read(ROOT/'long_training/training_history_all.csv');fr=read(ROOT/'fair_extension/jwr_field_epoch_mean.csv');ind=read(ROOT/'independent_validation/validation_summary.csv');fig,ax=plt.subplots(2,2,figsize=(10.5,7.5),layout='constrained');plt.rcParams.update({'pdf.fonttype':42})
    epochs=sorted({int(r['extra_epoch']) for r in tr});
    for k,label in [('train_loss','Training'),('val_loss','Validation')]:
        vs=np.array([[float(r[k]) for r in tr if int(r['extra_epoch'])==e] for e in epochs]);ax[0,0].plot(epochs,vs.mean(axis=1),label=label,lw=1.7);ax[0,0].fill_between(epochs,vs.mean(axis=1)-vs.std(axis=1),vs.mean(axis=1)+vs.std(axis=1),alpha=.15)
    ax[0,0].set(title='(a) JWRNet self-supervised loss',ylabel='Loss',xlabel='Additional epochs');ax[0,0].legend(frameon=False);ax[0,0].set_yscale('log')
    for name in dict.fromkeys(r['dataset'] for r in fr):
        a=[r for r in fr if r['dataset']==name];e=[int(r['epoch']) for r in a];v=np.array([float(r['nrmse']) for r in a]);ax[0,1].plot(e,v/v[0],label=name,lw=1.6)
    ax[0,1].set(title='(b) Previously examined field data fit',xlabel='Additional epochs',ylabel='Native NRMSE / original');ax[0,1].legend(frameon=False,fontsize=9)
    for f,s in [(35,25),(25,25),(45,25),(35,15)]:
        a=[r for r in ind if r['group']=='ALL' and int(r['frequency_hz'])==f and int(r['snr_db'])==s and r['method'].startswith('JWRNet')];a.sort(key=lambda r:int(r['method'].split('+')[1]));ax[1,0].plot([int(r['method'].split('+')[1]) for r in a],[float(r['reflectivity_nrmse']) for r in a],'o-',label=f'{f} Hz / {s} dB',lw=1.5)
    ax[1,0].set(title='(c) Additional synthetic sections',xlabel='Additional epochs',ylabel='Reflectivity NRMSE');ax[1,0].legend(frameon=False,fontsize=9)
    for f in (30,35,40,50,55,60):
        a=read(ROOT/f'fair_extension/lista_{f}Hz/history.csv');e=[int(r['additional_epoch']) for r in a];v=np.array([float(r['val_mse']) for r in a]);ax[1,1].plot(e,v/v[0],label=f'{f} Hz',lw=1.3);i=v.argmin();ax[1,1].plot(e[i],v[i]/v[0],'o',ms=4)
    ax[1,1].set(title='(d) LISTA validation MSE',xlabel='Additional epochs',ylabel='Validation MSE / original');ax[1,1].legend(frameon=False,fontsize=9,ncol=2)
    for a in ax.ravel():a.grid(alpha=.2)
    for a in (ax[0,0],ax[0,1],ax[1,0]):a.axvspan(1250,1500,color='gray',alpha=.15);a.axvline(1500,color='gray',ls=':',lw=1)
    fig.savefig(SUP/'Fig_S3_Training_horizon.pdf');plt.close(fig)
if __name__=='__main__':main()

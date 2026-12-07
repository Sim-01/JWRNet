"""Paired differences by geological case, averaging across 3x3 realizations."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
from continue_marmousi_training import REPO,write_csv

OUT=REPO/'outputs/independent_validation'
def main():
    with (OUT/'validation_raw.csv').open() as f:rows=list(csv.DictReader(f))
    by=defaultdict(dict)
    for r in rows:
        if r['method'].startswith('JWRNet'):
            k=(r['dataset'],int(r['frequency_hz']),int(r['snr_db']),int(r['noise_seed']),int(r['training_seed']));by[k][int(r['method'].split('+')[1])]=r
    assert len(by)==5*4*9 and all(set(a)=={0,1250,1500,2000,5000} for a in by.values())
    keys=('reflectivity_nrmse','clean_nrmse','wavelet_nrmse','freq_mae_hz','corr','ssim')
    out=[]
    for ds,f,snr in sorted({k[:3] for k in by}):
        a=[v for k,v in by.items() if k[:3]==(ds,f,snr)]
        for candidate in (1250,1500):
            for control in (0,1250,1500,2000,5000):
                if candidate==control:continue
                row=dict(dataset=ds,frequency_hz=f,snr_db=snr,candidate_epoch=candidate,control_epoch=control,paired_realizations=len(a)); d=np.array([float(x[candidate]['reflectivity_nrmse'])-float(x[control]['reflectivity_nrmse']) for x in a]);row['reflectivity_nrmse_wins']=int((d<0).sum())
                for k in keys:row['delta_'+k]=np.mean([float(x[candidate][k])-float(x[control][k]) for x in a])
                row['reflectivity_nrmse_reduction_pct']=100*(1-np.mean([float(x[candidate]['reflectivity_nrmse']) for x in a])/np.mean([float(x[control]['reflectivity_nrmse']) for x in a]));out.append(row)
    write_csv(OUT/'paired_case_comparisons.csv',out)
    print('Paired comparisons:',len(out),'case / condition / candidate / control combinations')
if __name__=='__main__':main()

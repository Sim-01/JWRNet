"""Continue original supervised LISTA checkpoints on their original generated pairs."""
import argparse,copy,sys,time,csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
import torch.nn.functional as F
from continue_marmousi_training import ROOT,REPO,load,write_csv,configure_cpu_threads
from jwrnet.lista import ClassicLISTA
from LISTA_classic import generate_training_pairs,set_seed

def main():
    p=argparse.ArgumentParser();p.add_argument('--freq',type=int,required=True);p.add_argument('--epochs',type=int,default=200);p.add_argument('--threads',type=int,default=1);a=p.parse_args()
    configure_cpu_threads(a.threads);f=a.freq;seed=3100+f;set_seed(seed+123);out=REPO/'outputs/lista_training'/f'lista_{f}Hz';out.mkdir(parents=True,exist_ok=True);tic=time.perf_counter()
    ck=load(REPO/f'checkpoints/lista/model_fixed_{f}Hz.pt');w=ck['operator'];cfg=ck.get('config',{'n_stages':9,'sparse_lambda':.005,'learning_rate':.001,'epochs':24,'batch_size':128,'patience':5});m=ClassicLISTA(w,n_stages=cfg['n_stages'],sparse_lambda=cfg['sparse_lambda']);m.load_state_dict(ck['state']);tx,ty=generate_training_pairs(w,1800,.025,15,35,seed);vx,vy=generate_training_pairs(w,300,.025,15,35,seed+1);tx,ty,vx,vy=map(torch.from_numpy,(tx,ty,vx,vy));loader=DataLoader(TensorDataset(tx,ty),batch_size=128,shuffle=True,drop_last=False,generator=torch.Generator().manual_seed(seed+123));opt=torch.optim.Adam(m.parameters(),lr=cfg['learning_rate']);hist=[];best=float('inf');best_state=None;best_ep=0;stale=0;steps=0
    if 'config' not in ck:print('NOTE: archived checkpoint lacks config; using documented 9-stage recipe and seed, exact prior training provenance unknown.',flush=True)
    for ep in range(a.epochs+1):
        if ep:
            m.train();running=0.
            for xx,yy in loader:
                loss=F.mse_loss(m(xx),yy);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();running+=float(loss.detach())*len(xx);steps+=1
            tr=running/len(tx)
        else:
            m.eval()
            with torch.no_grad():tr=float(F.mse_loss(m(tx),ty))
        m.eval()
        with torch.no_grad():
            pred=m(vx);va=float(F.mse_loss(pred,vy));nr=float(torch.linalg.vector_norm(pred-vy)/torch.linalg.vector_norm(vy))
        if va<best-1e-9:best=va;best_ep=ep;best_state=copy.deepcopy(m.state_dict());stale=0
        else:stale+=1
        hist.append(dict(frequency_hz=f,additional_epoch=ep,steps=steps,train_mse=tr,val_mse=va,val_nrmse=nr,best_epoch=best_ep,seconds=time.perf_counter()-tic))
        if ep in (0,25,50,100,137,150,200):torch.save({**ck,'state':copy.deepcopy(m.state_dict()),'extra_epochs':ep,'optimizer_steps':steps},out/f'epoch_{ep:04d}.pt')
        if ep%10==0 or ep==a.epochs:print(f,ep,steps,'train',tr,'val',va,'best',best_ep,'elapsed',round(time.perf_counter()-tic,1),flush=True);write_csv(out/'history.csv',hist)
        if stale>=20:print('EARLY STOP',f,ep,best_ep,flush=True);break
    torch.save({**ck,'state':best_state,'extra_epochs':best_ep,'optimizer_steps':best_ep*15,'validation_mse':best},out/'best_val.pt');write_csv(out/'history.csv',hist);print('DONE',f,'best',best_ep,'last',ep,'seconds',time.perf_counter()-tic,flush=True)
if __name__=='__main__':main()

"""Inputs and frozen-model helpers for wavelet mismatch evaluation."""
import os, sys
from pathlib import Path
import numpy as np, torch, pandas as pd
from scipy.signal import hilbert, minimum_phase, fftconvolve
from scipy.optimize import nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from continue_marmousi_training import load
from independent_validation import cached_data,obs
from jwrnet.wavelet import stationary_operator
from jwrnet.model import JWRNet,soft_threshold
from jwrnet.field import infer_field_section
from jwrnet.metrics import aligned_nrmse,relative_nrmse,correlation,support_recovery_f1

REF=ROOT/'results/reference/Wavelet_diagnostic'
FIELD_DATA=Path(os.environ.get('JWRNET_FIELD_NPZ',str(ROOT/'local_data/field_sections.npz')))
torch.set_num_threads(3)
def model(seed=20260731):
    c=load(ROOT/'artifacts/long_training'/str(seed)/'epoch_1500.pt')
    m=JWRNet(mode=c['mode'],n_blocks=c['M'],proximal_steps=c['J'],coupled_step=not c['softsplit'])
    m.load_state_dict(c['state'])
    return m.eval()
def matrix(w):
    lag=np.arange(256)[:,None]-np.arange(256)[None,:]+len(w)//2
    return (w[np.clip(lag,0,len(w)-1)]*((lag>=0)&(lag<len(w)))).astype('float32')
def wavelet_cases():
    t=np.arange(-36,37)*.002;a=(np.pi*35*t)**2;w=(1-2*a)*np.exp(-a)
    def phase(deg):
        v=np.real(hilbert(w)*np.exp(-1j*np.deg2rad(deg)));return matrix(v/abs(v).max())
    def ormsby(f1,f2,f3,f4):
        v=((np.pi*f4)**2*np.sinc(f4*t)**2-(np.pi*f3)**2*np.sinc(f3*t)**2)/(np.pi*(f4-f3))-((np.pi*f2)**2*np.sinc(f2*t)**2-(np.pi*f1)**2*np.sinc(f1*t)**2)/(np.pi*(f2-f1));return matrix(v/abs(v).max())
    v=minimum_phase(np.correlate(w,w,'full'),method='homomorphic',half=True);peak=np.argmax(abs(v));u=np.zeros(73);start=36-peak;lo=max(0,start);hi=min(73,start+len(v));u[lo:hi]=v[lo-start:hi-start];u/=abs(u).max()
    return [('Ricker35_25dB',stationary_operator(256,35),25),('Ricker25_25dB',stationary_operator(256,25),25),('Ricker45_25dB',stationary_operator(256,45),25),('Ricker35_15dB',stationary_operator(256,35),15),('Phase30_25dB',phase(30),25),('Phase60_25dB',phase(60),25),('Ormsby10_20_50_70_25dB',ormsby(10,20,50,70),25),('MinPhase35_25dB',matrix(u),25)]
@torch.no_grad()
def predict(name,x,h,jm,joint,lm):
    assert name=='JWRNet'
    t=torch.tensor(x,dtype=torch.float32);theta=torch.tensor([float(h)])
    r,y,w,_,f,_=jm(t,theta);return r.numpy(),y.numpy(),w.numpy(),float(f[0]),jm
def flat(r):return np.concatenate(list(r),axis=1)

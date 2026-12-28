"""Moments of the projective time distribution a^2 (real wave) and of the intensity |psi|^2.
Prediction: int t^k Re(psi^2) dt = (d/dnu)^k (psi_hat*psi_hat)(0) vanishes for k <= 2n if psi_hat ~ w^n near w=0."""
import numpy as np
N=2**20;L=20000.;dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda f:f.sum()*dt
def run(n,w0=3.,sig=1.,t0=5.):
    s=np.where(w>0,(np.maximum(w,0)/w0)**n*np.exp(-(w-w0)**2/(4*sig**2))*np.exp(-1j*w*t0),0)
    p=np.fft.fftshift(np.fft.ifft(s))*N;p/=np.sqrt(I(abs(p)**2));a=p.real;P1=a**2/I(a**2);P2=abs(p)**2
    out=[]
    for k in range(1,5): out.append((I((t-t0)**k*P1),I((t-t0)**k*P2)))
    return out
for n in(0,1,2,4,8):
    r=run(n);print('psi_hat ~ w^%d near 0:'%n,'  '.join('m%d %.8f vs %.8f'%(k+1,x,y) for k,(x,y) in enumerate(r)))

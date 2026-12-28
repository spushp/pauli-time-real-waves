"""Threshold states (phi(0) != 0): variance of the projective time versus the canonical POVM; uncertainty product for the projective time; numerical minimum of sigma_T sigma_E over real waves."""
import numpy as np,json
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermval
from math import factorial,pi,sqrt
R={}
def var(L,phase):
    N=2**20;dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda f:f.sum()*dt
    s=np.where(w<0,np.exp(-(-w-1)**2/2),0)*phase;s[0]=np.exp(-.5)/2*phase;p=np.fft.fftshift(np.fft.ifft(s));p/=np.sqrt(I(abs(p)**2));A=2*p.real**2;B=abs(p)**2
    v=lambda P:I(t**2*P)-I(t*P)**2;return v(A),v(B)
R['threshold']={str(L):{'real phi(0)':var(L,1),'phi(0) times i':var(L,1j)} for L in(2000.,8000.,32000.)}
for L,v in R['threshold'].items(): print('L=%s'%L,{k:['%.3f'%x for x in y] for k,y in v.items()})
# uncertainty for real waves: sigma_tau(a^2) * sigma_E with E=|w| (hbar=1), and bound |1/2 - <E> tau_c|, tau_c = int tau a Ha
N=2**12;Lg=60.;dt=Lg/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda f:f.sum()*dt
Hil=lambda f:np.real(np.fft.ifft(-1j*np.sign(w)*np.fft.fft(f)))
def prod(a):
    a=a/np.sqrt(I(a**2));P=a**2;m=I(t*P);sT=np.sqrt(I((t-m)**2*P));S=abs(np.fft.fft(a))**2;S/=S.sum();Eb=(S*abs(w)).sum();sE=np.sqrt((S*w**2).sum()-Eb**2)
    tc=I(t*a*Hil(a));return sT*sE,abs(.5-Eb*tc)
# real Gaussian wave: fine grid (the kink of |w| at w=0 needs a small frequency spacing); exact values sqrt((pi-2)/(4 pi)) and 1/2-1/pi
def prod_fine(f,N=2**18,L=4000.):
    dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda h:h.sum()*dt
    Hil=lambda h:np.real(np.fft.ifft(-1j*np.sign(w)*np.fft.fft(h)))
    a=f(t);a=a/np.sqrt(I(a**2));P=a**2;m=I(t*P);sT=np.sqrt(I((t-m)**2*P));S=abs(np.fft.fft(a))**2;S/=S.sum();Eb=(S*abs(w)).sum();sE=np.sqrt((S*w**2).sum()-Eb**2)
    return sT*sE,abs(.5-Eb*I(t*a*Hil(a)))
R['gaussian']=prod_fine(lambda t:np.exp(-t**2/2));R['gaussian_exact']=(sqrt((pi-2)/(4*pi)),.5-1/pi)
print('real Gaussian: product %.5f, bound %.5f'%R['gaussian'],'exact %.5f %.5f'%R['gaussian_exact'])
g=np.exp(-t**2/2);psi=np.fft.ifft(np.where(w<0,np.fft.fft(g),0));R['gaussian_canonical_check']=prod(np.sqrt(2)*psi.real)
K=16;H=[hermval(t,[0]*n+[1])*np.exp(-t**2/2)/np.sqrt(2**n*factorial(n)*np.sqrt(pi)) for n in range(K)]
best=[]
for seed in range(4):
    rg=np.random.default_rng(seed);x0=rg.standard_normal(K)*np.exp(-np.arange(K)/4.)
    f=lambda c:prod(sum(ci*h for ci,h in zip(c,H)))[0]
    r=minimize(f,x0,method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-9,fatol=1e-10));r=minimize(f,r.x,method='BFGS');best.append(r.fun)
R['min_product']=min(best);print('numerical minimum of sigma_T sigma_E over real waves (16 Hermite functions):',['%.4f'%b for b in best])
json.dump(R,open('threshold_check.json','w'),indent=1)

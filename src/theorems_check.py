"""Numerical checks of every statement of the time-observable paper. hbar=1.
Time representation psi(tau)=(2pi)^{-1/2} int_0^inf phi(E) e^{-iE tau} dE ; real wave a=sqrt2 Re psi ; J = Hilbert transform (symbol -i sgn w)."""
import numpy as np,json
from scipy.special import exp1
N=2**20;L=8000.;dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda f:f.sum()*dt
F=lambda f,s:np.fft.ifft(s*np.fft.fft(f));Hil=lambda f:np.real(F(f,-1j*np.sign(w)))
def state(phi):
    """phi: function of E>=0 ; psi has spectrum at w=-E"""
    s=np.where(w<0,phi(np.maximum(-w,0)),0).astype(complex);p=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(s)))
    p=np.fft.ifft(s)*N;p=np.fft.fftshift(p)*np.exp(0j);return p/np.sqrt(I(abs(p)**2))
R={}
# Theorem 1: isometry, J, energy
g=lambda E:np.exp(-(E-3)**2/2)*(E>0)
p=state(g);a=np.sqrt(2)*p.real;R['norm_a']=I(a**2);R['J_i']=float(abs(Hil(a)-np.sqrt(2)*(1j*p).real).max())
Ea=np.real(F(a,np.abs(w)));R['E_check']=float(abs(Ea-np.sqrt(2)*np.real(F(p,-w))).max())     # E psi = i d/dtau psi has symbol -w on psi
q=lambda v:np.real(F(v,np.exp(1j*w*1.7)))                                                    # translation by -1.7
R['evolution']=float(abs(np.sqrt(2)*np.real(np.fft.fftshift(np.fft.ifft(np.where(w<0,g(np.maximum(-w,0))*np.exp(-1j*np.maximum(-w,0)*1.7),0))*N))/np.sqrt(I(abs(np.fft.ifft(np.where(w<0,g(np.maximum(-w,0)),0))*N)**2))-q(a)).max())
# Theorem 2: commutators
m=abs(t)<300
R['TE_commutator']=float(abs(t*Ea-np.real(F(t*a,np.abs(w)))+Hil(a))[m].max())
b=np.exp(-t**2/2);c=t*Hil(b)-Hil(t*b);R['TJ_rank_one']=[float(c[m].mean()),float(I(b)/np.pi),float(c[m].std())]
# Theorem 3: phase average equals |psi|^2 ; antilinear part Re psi^2
al=np.linspace(0,2*np.pi,64,endpoint=False);avg=np.mean([(np.sqrt(2)*(np.exp(1j*x)*p).real)**2 for x in al],0)
R['phase_average']=float(abs(avg-abs(p)**2).max());R['antilinear']=float(abs(a**2-abs(p)**2-np.real(p**2)).max())
# Theorem 7: moments (phi ~ E^n near 0)
mom={}
for n in(1,2,3,4,6):
    p=state(lambda E,n=n:E**n*np.exp(-(E-3)**2/2));A=2*p.real**2;B=abs(p)**2;c0=I(t*B)
    mom[n]=[[float(I((t-c0)**k*A)),float(I((t-c0)**k*B))] for k in range(1,9)]
R['moments']=mom
# narrowband total variation -> 1/pi
tv={}
for r in(.5,1,2,3,5,8,12):
    p=state(lambda E,r=r:np.exp(-(E-r)**2/2));tv[r]=float(.5*I(abs(2*p.real**2-abs(p)**2)))
R['tv']=tv
# Theorem 13: coarse graining, E >= Emin
Em=2.;p=state(lambda E:np.where(E>Em,(E-Em)**2*np.exp(-(E-3.)**2/.5),0));d=2*p.real**2-abs(p)**2;cg=[]
for s in(.02,.05,.1,.2,.3,.4,.5,.6,.8):
    sm=np.real(F(d,np.exp(-.5*(w*s)**2)));C=np.cumsum(sm)*dt;cg.append([s,float(C.max()-C.min()),float(exp1(2*Em**2*s**2)/(2*np.pi))])
R['coarse']=cg
# uncertainty: sigma_T sigma_E for PVM >= 1/2
p=state(lambda E:E**2*np.exp(-(E-3)**2/2));A=2*p.real**2;c0=I(t*A);sT=np.sqrt(I((t-c0)**2*A));En=abs(np.fft.fft(p))**2;Ew=-w;mE=(En*Ew).sum()/En.sum();sE=np.sqrt((En*(Ew-mE)**2).sum()/En.sum());R['uncertainty']=float(sT*sE)
json.dump(R,open('theorems_check.json','w'),indent=1)
for k,v in R.items(): print(k,v if k!='moments' else '')
for n,v in mom.items(): print(' n=%d'%n,'  '.join('k%d %.6g/%.6g'%(k+1,x,y) for k,(x,y) in enumerate(v)))

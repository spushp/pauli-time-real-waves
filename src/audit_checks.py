"""Independent checks added in the audit (hbar=1)."""
import numpy as np,json
N=2**18;L=3000.;dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt);I=lambda f:f.sum()*dt
Hil=lambda f:np.real(np.fft.ifft(-1j*np.sign(w)*np.fft.fft(f)))
def state(phi):
    s=np.where(w<0,phi(np.maximum(-w,0)),0).astype(complex);return np.fft.fftshift(np.fft.ifft(s))*N*np.sqrt(dt)
R={}
# Theorem 1: <a,b> = Re<psi,chi> for complex states
p=state(lambda E:(E**2)*np.exp(-(E-2)**2)*np.exp(1j*1.3*E));q=state(lambda E:(E**3)*np.exp(-(E-2.5)**2/2)*np.exp(-0.7j*E**2))
p/=np.sqrt(I(abs(p)**2));q/=np.sqrt(I(abs(q)**2));a,b=np.sqrt(2)*p.real,np.sqrt(2)*q.real
R['inner']=[float(I(a*b)),float(np.real(I(np.conj(p)*q)))]
# Theorem 2(iii): <Tb,Ha>+<Hb,Ta> = (1/pi) int b int a for two different real functions in D(T)
a=np.exp(-(t-1)**2/2)*(1+.3*t);b=np.exp(-t**2/3)*np.cos(t)
R['form']=[float(I(t*b*Hil(a))+I(Hil(b)*t*a)),float(I(b)*I(a)/np.pi)]
# Proposition 11: tau_c=0 and product >= 1/2 for a state with finite canonical variance
p=state(lambda E:E**2*np.exp(-(E-1.5)**2)*np.exp(.8j*E));p/=np.sqrt(I(abs(p)**2));a=np.sqrt(2)*p.real
R['tau_c']=float(I(t*a*Hil(a)));P=a**2;m=I(t*P);sT=np.sqrt(I((t-m)**2*P));S=abs(np.fft.fft(a))**2;S/=S.sum();Eb=(S*abs(w)).sum();sE=np.sqrt((S*w**2).sum()-Eb**2);R['product_canonical_state']=float(sT*sE)
Pc=abs(p)**2;mc=I(t*Pc);R['sigma_T_proj_vs_can']=[float(sT),float(np.sqrt(I((t-mc)**2*Pc)))]
# Pauli paragraph: int a = sqrt(pi) phi(0) for a state in D(T) (phi(0) real)
phi0=.7;f=lambda E:phi0*np.exp(-E**2/2)*(1+E);sp=np.where(w<0,f(np.maximum(-w,0)),0).astype(complex);sp[0]=f(0.)/2   # half weight at w=0
p=np.fft.fftshift(np.fft.ifft(sp))*N*np.sqrt(dt);p*=1/np.sqrt(2*np.pi)*np.sqrt(2*np.pi)/np.sqrt(dt)/N*N*dt/np.sqrt(2*np.pi)*np.sqrt(2*np.pi)
# psi(t)=(2pi)^(-1/2) int phi(E) e^{-iEt} dE = (2pi)^(-1/2) * sum_k phi(E_k) e^{-iE_k t} dE with dE=2pi/(N dt)
dE=2*np.pi/(N*dt);p=np.fft.fftshift(np.fft.ifft(sp))*N*dE/np.sqrt(2*np.pi)
a=np.sqrt(2)*p.real;R['int_a']=[float(I(a)),float(np.sqrt(np.pi)*phi0)]
json.dump(R,open('audit_checks.json','w'),indent=1);print(R)

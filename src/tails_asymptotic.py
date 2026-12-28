"""Asymptotic tails for phi(E)=phi0+phi1 E^{1/2}+...: psi ~ (2pi)^{-1/2}[-i phi0/tau + phi1 Gamma(3/2) (i tau)^{-3/2}].
phi0 real -> a^2 ~ |R_+-|^2/(4|tau|^3), R_+- = Re(phi1 e^{-+3i pi/4}); Kijowski ~ phi0^2/(2 pi tau^2)."""
import numpy as np,json
from free_particle import tails
p0,sp,x0=.5,.3,-5.;dE=2e-5;E=np.arange(0,12,dE);pp=np.sqrt(2*E);phi=np.exp(-(pp-p0)**2/(4*sp**2)-1j*pp*x0);phi[0]*=.5;Nn=np.sqrt((abs(phi)**2).sum()*dE)
phi0=np.exp(-p0**2/(4*sp**2))/Nn;phi1=phi0*np.sqrt(2)*(p0/(2*sp**2)-1j*x0)
Rp=np.real(phi1*np.exp(-3j*np.pi/4));Rm=np.real(phi1*np.exp(3j*np.pi/4))
t,dt,Pk,Pp=tails(p0,sp,x0)
out={}
for T in(1000,2000,5000,10000):
    m=t>T;out[T]=dict(kij=float(Pk[m].sum()*dt),kij_asym=float(phi0**2/(2*np.pi*T)),proj=float(Pp[m].sum()*dt),proj_asym=float(Rp**2/(8*T**2)))
    print(T,{k:'%.4e'%v for k,v in out[T].items()})
C=(Rp**2+Rm**2)/4;print('predicted growth of the projective variance per unit log(cutoff): %.3f'%C)
v=json.load(open('free_particle.json'))['slow'];g=(v['var_cut_30000'][1]-v['var_cut_2000'][1])/np.log(15);print('measured: %.3f'%g)
json.dump(dict(tails={str(k):v for k,v in out.items()},log_growth_pred=float(C),log_growth_meas=float(g)),open('tails_asymptotic.json','w'),indent=1)

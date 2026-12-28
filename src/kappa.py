"""Exact infimum of sigma_T sigma_E for the projective time (hbar=1).
inf = (1/2) min_mu E0(mu), E0 = ground energy of K_mu = -d^2/dw^2 + (|w|-mu)^2 (frequency domain, tau^2 -> -d^2/dw^2).
Even ground state: psi(w)=D_nu(sqrt2(|w|-mu)), D_nu'(-sqrt2 mu)=0, E0=2nu+1 -> product nu+1/2."""
import mpmath as mp,numpy as np,json
mp.mp.dps=30
def nu_of(mu):
    z=-mp.sqrt(2)*mu;f=lambda n:mp.diff(lambda x:mp.pcfd(n,x),z)
    # smallest root: scan
    a=mp.mpf(-0.999);fa=f(a)
    for k in range(1,400):
        b=-0.999+k*0.005;fb=f(b)
        if fa*fb<0: return mp.findroot(f,(a,b),solver='bisect' if False else 'anderson')
        a,fa=b,fb
    raise ValueError
g=lambda mu:nu_of(mu)+mp.mpf(1)/2
mus=[0.,.2,.4,.6,.8,1.,1.2,1.5,2.,3.]
for m in mus: print('mu %.2f  nu+1/2 = %s'%(m,mp.nstr(g(mp.mpf(m)),12)))
mu_s=mp.findroot(lambda m:mp.diff(g,m),0.8)
kap=g(mu_s);print('optimal mu',mp.nstr(mu_s,15),'kappa',mp.nstr(kap,15))
# independent check: finite differences on the even half-line with Neumann condition
def fd(mu,N=6000,W=14.):
    h=W/N;w=(np.arange(N)+.5)*h;V=(w-mu)**2
    from scipy.linalg import eigh_tridiagonal
    d=2/h**2+V;d[0]-=1/h**2;e=-np.ones(N-1)/h**2
    return eigh_tridiagonal(d,e,select='i',select_range=(0,0))[0][0]
from scipy.optimize import minimize_scalar
r=minimize_scalar(lambda m:fd(m),bounds=(0.,3.),method='bounded',options=dict(xatol=1e-10))
print('finite differences: mu %.8f  kappa %.10f'%(r.x,r.fun/2))
# minimizer as a real wave: check product directly
mu=float(mu_s);n=float(nu_of(mu_s));N=2**15;L=200.;dt=L/N;t=(np.arange(N)-N//2)*dt;w=2*np.pi*np.fft.fftfreq(N,dt)
z=np.sqrt(2)*(np.abs(w)-mu);Ah=np.array([float(mp.pcfd(n,float(x))) if abs(x)<40 else 0. for x in z])
# frequency scale: product invariant under scaling, so the unit scale is fine
a=np.real(np.fft.fftshift(np.fft.ifft(Ah)));I=lambda f:f.sum()*dt;a/=np.sqrt(I(a**2));P=a**2;sT=np.sqrt(I(t**2*P)-I(t*P)**2)
S=Ah**2/np.sum(Ah**2);Eb=(S*abs(w)).sum();sE=np.sqrt((S*w**2).sum()-Eb**2)
print('direct check of minimizer: sigma_T sigma_E = %.10f, <E> = %.6f, mu = %.6f, phi(0) real and %.4f of max'%(sT*sE,Eb,mu,Ah[0]/Ah.max()))
json.dump(dict(kappa=float(kap),mu=float(mu_s),nu=float(nu_of(mu_s)),fd=[float(r.x),float(r.fun/2)],direct=float(sT*sE),table={str(m):float(g(mp.mpf(m))) for m in mus}),open('kappa.json','w'),indent=1)

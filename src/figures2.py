import numpy as np,json,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from math import lgamma
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Computer Modern Roman'],'font.size':9,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
N_,O_,G_='#1f3a68','#e0662a','#8a8f98'
# Figure 2: free particle and minimal uncertainty
f,ax=plt.subplots(1,3,figsize=(7.0,2.2))
d=np.load('free_fast.npz');A=ax[0];m=(d['tau']>3.55)&(d['tau']<4.45)
A.plot(d['tau'][m],d['Pp'][m],color=N_,lw=.7,label=r'projective $\psi^2$');A.plot(d['tau'][m],d['Pk'][m],color=O_,lw=1.6,label=r'Kijowski $|\Psi|^2$');A.plot(d['tau'][m],d['J'][m],color=G_,lw=1,ls='--',label='flux $J$')
A.set_xlabel(r'arrival time $\tau$');A.set_ylabel('probability density');A.set_ylim(0,5.6);A.legend(frameon=False,fontsize=7,loc='upper left',ncol=1,handlelength=1.5);A.text(.95,.9,'(a)',transform=A.transAxes,ha='right')
s=np.load('free_slow.npz');B=ax[1];T=np.array(s['Ts'],float);R=json.load(open('tails_asymptotic.json'))
B.loglog(T,s['tk'],'o',color=O_,ms=3.5,label='Kijowski');B.loglog(T,s['tp'],'s',color=N_,ms=3.5,label='projective')
TT=np.geomspace(500,1e4,20);k=R['tails']['10000'];B.loglog(TT,k['kij_asym']*1e4/TT,color=O_,lw=.8);B.loglog(TT,k['proj_asym']*1e8/TT**2,color=N_,lw=.8)
B.text(1.2e3,2.2e-4,r'$\propto T^{-1}$',color=O_,fontsize=8);B.text(1.1e3,3e-9,r'$\propto T^{-2}$',color=N_,fontsize=8)
B.set_xlabel(r'time $T$');B.set_ylabel(r'probability of $\tau>T$');B.legend(frameon=False,fontsize=7,loc='lower left');B.text(.95,.9,'(b)',transform=B.transAxes,ha='right')
def fd(mu,N=3000,W=12.):
    h=W/N;w=(np.arange(N)+.5)*h;dd=2/h**2+(w-mu)**2;dd[0]-=1/h**2;return eigh_tridiagonal(dd,-np.ones(N-1)/h**2,select='i',select_range=(0,0))[0][0]/2
mus=np.linspace(0,3,61);K=json.load(open('kappa.json'));C=ax[2];C.plot(mus,[fd(x) for x in mus],color=N_,lw=1.3);C.axhline(.5,color=G_,ls='--',lw=.8);C.plot([K['mu']],[K['kappa']],'o',color=O_,ms=4)
C.text(2.95,.507,r'$\hbar/2$ (canonical)',color=G_,fontsize=7.5,va='bottom',ha='right');C.text(1.05,.278,r'$\kappa=%.4f$'%K['kappa'],color=O_,fontsize=8,va='bottom')
C.set_xlabel(r'$\mu$');C.set_ylabel(r'$\frac12\lambda_0(\mu)$ ($\hbar$ units)');C.set_ylim(.27,.53);C.text(.95,.08,'(c)',transform=C.transAxes,ha='right')
f.tight_layout(pad=.3,w_pad=.8);f.savefig('fig2.pdf');f.savefig('fig2.png',dpi=200)
# Figure 4: oscillator
M=4096;phi=np.arange(M)*2*np.pi/M
def coh(nb,K=300):
    n=np.arange(K);
    if nb==0: c=np.zeros(K);c[0]=1;return c
    return np.exp(-nb/2+n*np.log(np.sqrt(nb))-np.array([.5*lgamma(x+1) for x in n]))
def dist(c):
    n=np.arange(len(c));psi=(c[None,:]*np.exp(-1j*np.outer(phi,n+.5))).sum(1);return 2*psi.real**2/(2*np.pi),abs(psi)**2/(2*np.pi)
f,ax=plt.subplots(1,2,figsize=(7.0,2.3))
A=ax[0];x=np.where(phi>np.pi,phi-2*np.pi,phi);o=np.argsort(x)
pp,pc=dist(coh(1.));A.plot(x[o],pp[o],color=N_,lw=1.2,label=r'projective, $\bar n=1$');A.plot(x[o],pc[o],color=O_,lw=1.6,label=r'canonical, $\bar n=1$')
pv,_=dist(coh(0.));A.plot(x[o],pv[o],color=G_,lw=1,ls='--',label='projective, vacuum')
A.set_xlim(-np.pi,np.pi);A.set_xticks([-np.pi,0,np.pi]);A.set_xticklabels([r'$-\pi$','0',r'$\pi$']);A.set_xlabel(r'phase $\phi$');A.set_ylabel('probability density');A.legend(frameon=False,fontsize=7,loc='upper left');A.set_ylim(0,1.15*max(pp.max(),pv.max(),pc.max()) if False else 1.75);A.text(.95,.9,'(a)',transform=A.transAxes,ha='right')
B=ax[1];nb=np.geomspace(.01,30,60);mp_,mc_=[],[]
for v in nb:
    pp,pc=dist(coh(v));mp_.append(1-abs((pp*np.exp(1j*phi)).sum()*2*np.pi/M));mc_.append(1-abs((pc*np.exp(1j*phi)).sum()*2*np.pi/M))
B.loglog(nb,mp_,color=N_,lw=1.3,label='projective');B.loglog(nb,mc_,color=O_,lw=1.6,label='canonical');B.loglog(nb,1/(8*nb),color=G_,lw=.8,ls='--',label=r'$1/8\bar n$')
B.set_xlabel(r'mean number $\bar n$');B.set_ylabel(r'circular variance $1-|\langle e^{\mathrm{i}\phi}\rangle|$');B.legend(frameon=False,fontsize=7,loc='lower left');B.text(.95,.9,'(b)',transform=B.transAxes,ha='right')
f.tight_layout(pad=.3,w_pad=1.);f.savefig('fig4.pdf');f.savefig('fig4.png',dpi=200)
json.dump(dict(nb=nb.tolist(),circvar_proj=mp_,circvar_can=mc_),open('fig4_data.json','w'))

import numpy as np,json,matplotlib
def lab(key, default):
    """Number of a LaTeX label. Read from the manuscript's .aux file if the environment variable MANUSCRIPT_AUX
    points to it, so that legends follow the numbering of the text; otherwise the default (Proc. R. Soc. A numbering)."""
    import os, re
    try:
        m = re.search(r'\\newlabel\{%s\}\{\{([^}]*)\}' % re.escape(key), open(os.environ['MANUSCRIPT_AUX']).read())
        return m.group(1) if m else default
    except (KeyError, OSError):
        return default

matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.serif':['Computer Modern Roman'],'font.size':9,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
N_,O_,G_='#1f3a68','#e0662a','#8a8f98'
R=json.load(open('theorems_check.json'))
n=2**16;L=60.;dt=L/n;t=(np.arange(n)-n//2)*dt;w=2*np.pi*np.fft.fftfreq(n,dt)
s=np.where(w<0,np.exp(-(-w-3)**2/2),0);p=np.fft.fftshift(np.fft.ifft(s));p/=np.sqrt((abs(p)**2).sum()*dt);a2=2*p.real**2
f,ax=plt.subplots(1,3,figsize=(7.0,2.15))
A=ax[0];A.plot(t,a2,color=N_,lw=.9,label=r'$\psi(\tau)^2$ (projective)');A.plot(t,abs(p)**2,color=O_,lw=1.6,label=r'$|\Psi(\tau)|^2$ (canonical)');A.set_xlim(-3,3);A.set_ylim(0,1.6);A.set_ylabel('probability density');A.legend(frameon=False,fontsize=7.5,loc='upper left');A.text(.95,.9,'(a)',transform=A.transAxes,ha='right')
A.set_xlabel(r'time $\tau$')
B=ax[1];r=sorted(float(k) for k in R['tv']);v=[R['tv'][('%g'%x) if ('%g'%x) in R['tv'] else str(x)] for x in r]
tv={float(k):x for k,x in R['tv'].items()};r=sorted(tv);B.plot(r,[tv[x] for x in r],'o-',color=N_,ms=3.5,lw=1);B.axhline(1/np.pi,color=G_,ls='--',lw=.8);B.text(7,1/np.pi+.002,r'$1/\pi$',color=G_,fontsize=8,va='bottom');B.set_xlabel(r'centre of the energy distribution $\bar E$');B.set_ylabel('total-variation distance');B.set_ylim(.31,.34);B.text(.95,.9,'(b)',transform=B.transAxes,ha='right')
C=ax[2];c=np.array(R['coarse']);x=2*2*c[:,0];C.semilogy(x,c[:,1],'o-',color=N_,ms=3.5,lw=1,label='largest difference');C.semilogy(x,c[:,2],color=O_,lw=1.4,label='bound, Theorem %s' % lab('thm:cg', '13'));C.set_xlabel(r'detector resolution $2E_{\min}\sigma_g/\hbar$');C.set_ylabel(r'$\max_\Delta|P(\Delta)-F(\Delta)|$');C.set_ylim(1e-7,3);C.legend(frameon=False,fontsize=7.5,loc='lower left');C.text(.95,.9,'(c)',transform=C.transAxes,ha='right')
f.tight_layout(pad=.3,w_pad=.8);f.savefig('fig1.pdf');f.savefig('fig1.png',dpi=200)

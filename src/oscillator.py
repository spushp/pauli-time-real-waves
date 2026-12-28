"""Projective phase observable of the harmonic oscillator on real waves.
psi(phi)=sum_n c_n exp(-i(n+theta)phi), a=sqrt2 Re psi. theta=1/2: a is antiperiodic, real basis u_n=sqrt2 cos((n+1/2)phi) (c_n=1), v_n=sqrt2 sin((n+1/2)phi) (c_n=i),
orthonormal for <f,g>=(1/2pi) int_0^{2pi} f g. Multiplication by periodic functions preserves the space -> projective covariant phase PVM."""
import numpy as np,json
from math import lgamma
R={}
M=4096;phi=np.arange(M)*2*np.pi/M;I=lambda f:f.mean()          # (1/2pi) int over one period
def wave(c,theta=.5):
    n=np.arange(len(c));psi=(c[None,:]*np.exp(-1j*np.outer(phi,n+theta))).sum(1);return psi,np.sqrt(2)*psi.real
# 1) isometry and normalization for theta=1/2, failure for theta=0
rg=np.random.default_rng(1);c=rg.standard_normal(40)+1j*rg.standard_normal(40);c/=np.linalg.norm(c)
for th in(.5,0.,.3):
    psi,a=wave(c,th);R['norm_theta_%g'%th]=[float(I(a**2)),float(I(abs(psi)**2))]
c0=np.zeros(40,complex);c0[0]=1j;R['kernel_theta0']=float(I(wave(c0,0.)[1]**2))   # i|0> is mapped to zero for theta=0
print('norms (int a^2, int|psi|^2):',{k:v for k,v in R.items() if k.startswith('norm')},' theta=0, state i|0>: int a^2 =',R['kernel_theta0'])
# 2) matrices of cos and sin multiplication in the real basis (truncated), compare with Susskind-Glogower
N=60;U=np.array([np.sqrt(2)*np.cos((n+.5)*phi) for n in range(N)]);V=np.array([np.sqrt(2)*np.sin((n+.5)*phi) for n in range(N)]);B=np.vstack([U,V])
G=B@B.T/M;R['orthonormal']=float(abs(G-np.eye(2*N)).max())
Cm=(B*np.cos(phi))@B.T/M;Sm=(B*np.sin(phi))@B.T/M
J=np.zeros((2*N,2*N));J[N:,:N]=np.eye(N);J[:N,N:]=-np.eye(N)          # multiplication by i: u_n -> v_n, v_n -> -u_n
E=np.diag(np.ones(N-1),1);CSG=(E+E.T)/2;SSG=(E-E.T)/(2j)                 # E|n+1>=|n>
def realify(A): return np.block([[A.real,-A.imag],[A.imag,A.real]])
k=N-2   # ignore truncation edge
Cp=(Cm-J@Cm@J)/2;Sp=(Sm-J@Sm@J)/2;Cmi=(Cm+J@Cm@J)/2;Smi=(Sm+J@Sm@J)/2
sl=np.r_[0:k,N:N+k]
R['C_linear_vs_SG']=float(abs((Cp-realify(CSG))[np.ix_(sl,sl)]).max());R['S_linear_vs_SG']=float(abs((Sp-realify(SSG))[np.ix_(sl,sl)]).max())
nz=lambda A:[(i,j,round(float(A[i,j]),6)) for i,j in zip(*np.nonzero(abs(A)>1e-9)) if i in sl and j in sl]
R['C_antilinear']=nz(Cmi);R['S_antilinear']=nz(Smi)
Q=(Cm@Cm+Sm@Sm-np.eye(2*N));R['C2S2']=float(abs(Q[np.ix_(sl,sl)]).max());R['CS_commutator']=float(abs((Cm@Sm-Sm@Cm)[np.ix_(sl,sl)]).max())
Q2=realify(CSG@CSG+SSG@SSG)-np.eye(2*N);R['SG_C2S2_defect']=float(Q2[0,0]);R['SG_commutator_00']=complex((CSG@SSG-SSG@CSG)[0,0]).imag
print('orthonormal %.1e | linear parts = SG: %.1e %.1e | antilinear C %s S %s | C^2+S^2-1 %.1e, [C,S] %.1e | SG: C^2+S^2-1 at |0> %.2f, [C,S]_00 = %.2fi'%(R['orthonormal'],R['C_linear_vs_SG'],R['S_linear_vs_SG'],R['C_antilinear'],R['S_antilinear'],R['C2S2'],R['CS_commutator'],R['SG_C2S2_defect'],R['SG_commutator_00']))
# 3) covariance: evolution by t shifts phi by omega t
t=.7;ct=c*np.exp(-1j*(np.arange(40)+.5)*t);a1=wave(ct)[1];a0=np.sqrt(2)*np.real((c[None,:]*np.exp(-1j*np.outer(phi+t,np.arange(40)+.5))).sum(1));R['covariance']=float(abs(a1-a0).max())
# 4) phase average gives the canonical phase distribution |sum c_n e^{-in phi}|^2
psi,a=wave(c);al=np.linspace(0,2*np.pi,64,endpoint=False);avg=np.mean([wave(c*np.exp(1j*x))[1]**2 for x in al],0);R['phase_average']=float(abs(avg-abs(psi)**2).max())
print('covariance %.1e, phase average = canonical: %.1e'%(R['covariance'],R['phase_average']))
# 5) coherent states: projective vs canonical phase distribution, moments, variances
def coh(nb,K=400):
    n=np.arange(K);lc=-nb/2+n*np.log(np.sqrt(nb)+1e-300)-np.array([.5*lgamma(x+1) for x in n]);c=np.exp(lc)
    if nb==0: c=np.zeros(K);c[0]=1
    return c.astype(complex)
co={}
for nb in(0.,.25,1.,4.,25.):
    c=coh(nb);psi,a=wave(c);Pp=a**2;Pc=abs(psi)**2
    m1p=I(Pp*np.exp(1j*phi));m1c=I(Pc*np.exp(1j*phi))
    co[nb]=dict(TV=float(.5*I(abs(Pp-Pc))),m1_proj=[float(m1p.real),float(m1p.imag)],m1_can=[float(m1c.real),float(m1c.imag)],circvar_proj=float(1-abs(m1p)),circvar_can=float(1-abs(m1c)),diff_cos=float(m1p.real-m1c.real),half_c0sq=float(.5*np.exp(-nb)))
    print('nbar %5.2f  TV %.4f  <e^{i phi}> proj %.6f%+.6fi  can %.6f%+.6fi  difference in <cos> %.3e (prediction e^{-nbar}/2 = %.3e)'%(nb,co[nb]['TV'],m1p.real,m1p.imag,m1c.real,m1c.imag,co[nb]['diff_cos'],co[nb]['half_c0sq']))
R['coherent']=co
# 6) number states: projective distribution 1+cos((2n+1)phi-2beta)
R['number_state_check']=float(max(abs(wave(np.eye(10)[n].astype(complex)*np.exp(.4j))[1]**2-(1+np.cos((2*n+1)*phi-.8))).max() for n in range(10)))
print('number states: max deviation from 1+cos((2n+1)phi-2beta): %.1e'%R['number_state_check'])
json.dump(R,open('oscillator.json','w'),indent=1,default=str)

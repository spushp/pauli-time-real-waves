"""Time observable on real waves in UQM: numerical checks.
T = multiplication by t on real L^2(R); E = hbar*H d/dt = hbar|D| (H: Hilbert transform, symbol -i sgn w); J = H, J^2 = -1."""
import numpy as np
N=2**18;L=4000.;t=(np.arange(N)-N//2)*(L/N);dt=L/N;w=2*np.pi*np.fft.fftfreq(N,dt)
F=lambda f,s:np.real(np.fft.ifft(s*np.fft.fft(f)))
H=lambda f:F(f,-1j*np.sign(w));absD=lambda f:F(f,np.abs(w))
def psi_of(w0,sig,t0=0.):
    """positive-frequency signal with Gaussian spectrum centred at w0, cut at w=0"""
    s=np.where(w>0,np.exp(-(w-w0)**2/(4*sig**2))*np.exp(-1j*w*t0),0);return np.fft.fftshift(np.fft.ifft(s)*N)   # index N/2 <-> t=0
I=lambda f:f.sum()*dt
print('1) a=Re psi: intensity a^2+(Ha)^2 equals |psi|^2, and int a^2 = int|psi|^2/2')
for w0,sig in((6.,1.),(1.,1.),(0.3,1.)):
    p=psi_of(w0,sig);p/=np.sqrt(I(abs(p)**2));a=p.real;Ha=H(a)
    print('   w0/sig=%.1f  max|a^2+(Ha)^2-|psi|^2| = %.1e   int a^2 = %.6f (1/2 = 0.5)   Ha-Im psi: %.1e'%(w0/sig,abs(a**2+Ha**2-abs(p)**2).max(),I(a**2),abs(Ha-p.imag).max()))
print('2) moments of the time distribution: projective a^2/int a^2 versus intensity |psi|^2')
for w0,sig in((6.,1.),(3.,1.),(1.,1.),(0.3,1.)):
    p=psi_of(w0,sig,t0=5.);p/=np.sqrt(I(abs(p)**2));a=p.real;P1=a**2/I(a**2);P2=abs(p)**2
    c1,c2=I(t*P1),I(t*P2);m=[(c1,c2)]+[(I((t-c1)**k*P1),I((t-c2)**k*P2)) for k in(2,3,4)]
    print('   w0/sig=%.1f '%(w0/sig)+'  '.join('m%d %.6f vs %.6f'%(k+1,x,y) for k,(x,y) in enumerate(m)),'   total variation between distributions %.3f'%(.5*I(abs(P1-P2))))
print('3) commutator [T,E] = -hbar H  (hbar=1)')
for w0,sig in((3.,1.),(1.,1.)):
    p=psi_of(w0,sig);a=p.real/np.sqrt(I(p.real**2));lhs=t*absD(a)-absD(t*a);rhs=-H(a);m=abs(t)<200
    print('   w0/sig=%.1f  max|[T,E]a + Ha| = %.1e  (|Ha| max %.2f), DC component int a = %.2e'%(w0/sig,abs(lhs-rhs)[m].max(),abs(rhs).max(),I(a)))
b=np.exp(-t**2/2);b/=np.sqrt(I(b**2));c=t*H(b)-H(t*b);m=abs(t)<200
print('   signal with DC: [T,J]b = %.4f * const, expected (1/pi) int b = %.4f; spread %.1e'%(c[m].mean(),I(b)/np.pi,c[m].std()))
print('4) J-linear part of the spectral projection of T on [0,inf): (a^2+(Ha)^2)/2 = |psi|^2/2 ; antilinear part (a^2-(Ha)^2)/2 = Re(psi^2)/2')
p=psi_of(3.,1.,t0=.7);p/=np.sqrt(I(abs(p)**2));a=p.real;Ha=H(a);m=t>=0
print('   <P> real = %.5f, J-linear part = %.5f = half the intensity on t>=0 (%.5f), antilinear part = %.5f'%(I(a[m]**2),.5*I((a**2+Ha**2)[m]),.5*I(abs(p[m])**2),.5*I((a**2-Ha**2)[m])))
print('5) coarse-graining with resolution tau removes the antilinear part: rms difference between smoothed a^2 and |psi|^2/2')
p=psi_of(10.,1.);p/=np.sqrt(I(abs(p)**2));a=p.real;d=a**2-abs(p)**2/2
for tau in(0.,.05,.1,.2,.3):
    g=np.exp(-.5*(w*tau)**2) if tau>0 else np.ones(N);s=F(d,g)
    print('   2 w0 tau = %.1f   rms %.2e   (Gaussian factor exp(-(2 w0 tau)^2/2) = %.1e)'%(20*tau,np.sqrt(I(s**2)),np.exp(-.5*(20*tau)**2)))

"""Final audit in the paper's conventions: f^(w)=int f e^{+iwt} dt, H_t multiplier i sgn(w) (H_t cos = sin),
Psi(tau)=(2 pi hbar)^{-1/2} int_0^inf c(E) e^{-iE tau/hbar} dE, psi = sqrt2 Re Psi, hbar=1."""
import numpy as np, json, mpmath as mp
from scipy.special import exp1
R = {}
# grid; our transform f^(w)=sum f e^{+iwt} dt  <->  numpy: N*dt*ifft  (frequencies w = 2 pi fftfreq)
N = 2**18; L = 4000.; dt = L/N; t = (np.arange(N)-N//2)*dt; w = 2*np.pi*np.fft.fftfreq(N, dt)
I = lambda f: f.sum()*dt
FT = lambda f: np.fft.ifft(np.fft.ifftshift(f))*N*dt          # f^(w), e^{+iwt}
iFT = lambda F: np.fft.fftshift(np.fft.fft(F))/(N*dt)         # f(t)=(2pi)^{-1} int F e^{-iwt} dw
Ht = lambda f: iFT(1j*np.sign(w)*FT(f))
R['Ht_cos_eq_sin'] = float(abs(Ht(np.cos(3*t*0+w[40]*t)).real - np.sin(w[40]*t)).max())
# a state with c(0)=0 so that everything decays fast
E = np.linspace(0, 40, 400001); dE = E[1]-E[0]
c = E**2*np.exp(-(E-4)**2)*np.exp(1j*0.7*E); c /= np.sqrt((abs(c)**2).sum()*dE)
# Psi from equation (2.1) via its spectrum Psi^(w)=sqrt(2pi) c(w) for w>0
cw = np.interp(w, E, c.real, right=0)+1j*np.interp(w, E, c.imag, right=0); cw[w <= 0] = 0
Psi = iFT(np.sqrt(2*np.pi)*cw)
idx = N//2+np.arange(-200, 201, 50); tt = t[idx]
Psi_direct = np.array([(c*np.exp(-1j*E*x)).sum()*dE/np.sqrt(2*np.pi) for x in tt])
R['eq1_spectrum'] = float(abs(Psi[idx]-Psi_direct).max())
psi = np.sqrt(2)*Psi.real
R['norm_psi_minus_norm_c'] = float(abs(I(psi**2)-1))
R['Psi_from_psi'] = float(abs((psi-1j*Ht(psi).real)/np.sqrt(2)-Psi).max())
R['WiW_eq_Ht'] = float(abs(np.sqrt(2)*(1j*Psi).real-Ht(psi).real).max())
dpsi = iFT(-1j*w*FT(psi)).real; dPsi = iFT(-1j*w*FT(Psi))
Hpsi = iFT(abs(w)*FT(psi)).real
R['H_eq_Ht_d'] = float(abs(Ht(dpsi).real-Hpsi).max())
R['H_from_Schr'] = float(abs(np.sqrt(2)*(1j*dPsi).real-Hpsi).max())   # energy acts as i d_tau on Psi
# energy expectation: <H> from psi equals int E|c|^2
R['meanE'] = [float(I(psi*Hpsi)), float((E*abs(c)**2).sum()*dE)]
# [T,H] = -H_t on psi
R['commutator'] = float(abs(t*Hpsi-iFT(abs(w)*FT(t*psi)).real+Ht(psi).real).max())
# Thm 2(iii): <Tb,H a>+<H b,T a> = (1/pi) int b int a, with Gaussians of nonzero mean
a = np.exp(-(t-1)**2/2); b = np.exp(-(t+0.5)**2/3)*(1+t)
lhs = I(t*b*Ht(a).real)+I(Ht(b).real*t*a); R['rank_one'] = [float(lhs), float(I(a)*I(b)/np.pi)]
# Thm 3: phase average of psi_alpha^2 equals |Psi|^2 ; remainder Re Psi^2
al = np.linspace(0, 2*np.pi, 64, endpoint=False)
avg = np.mean([2*((np.exp(1j*x)*Psi).real)**2 for x in al], axis=0)
R['phase_average'] = float(abs(avg-abs(Psi)**2).max()); R['remainder'] = float(abs(psi**2-abs(Psi)**2-(Psi**2).real).max())
# Proposition 11 with finite canonical variance: tau_c = 0
R['tau_c_finite_case'] = float(I(t*psi*Ht(psi).real))
# Spectrum of Psi^2 on w>=0 (Theorem 13): energy above Emin -> spectrum of Psi^2 above 2 Emin
c2 = np.where(E > 2, (E-2)**2*np.exp(-2*(E-3)**2), 0); c2 = c2/np.sqrt((c2**2).sum()*dE)
cw2 = np.interp(w, E, c2, right=0); cw2[w <= 0] = 0; P2 = iFT(np.sqrt(2*np.pi)*cw2)
S2 = abs(FT(P2**2)); R['Psi2_spectrum_below_2Emin'] = float(S2[w < 3.99].max()/S2.max())
# real Gaussian wave psi ~ exp(-tau^2/2): exact and numerical
g = np.exp(-t**2/2); g /= np.sqrt(I(g**2))
sT = np.sqrt(I(t**2*g**2)); Sg = abs(FT(g))**2; Sg /= Sg.sum(); Eb = (Sg*abs(w)).sum(); sE = np.sqrt((Sg*w**2).sum()-Eb**2)
tc = I(t*g*Ht(g).real)
R['gaussian_numeric'] = [float(sT*sE), float(abs(.5-Eb*tc))]
R['gaussian_exact'] = [float(np.sqrt(.5*(.5-1/np.pi))), float(.5-1/np.pi)]
# Proposition 8 / figure 1b: total variation for c ~ exp(-(E-Eb)^2/2), closed form of Psi (Faddeeva function), fine grid
from scipy.special import wofz
from scipy.integrate import quad
tv = {}
tf = np.linspace(-400, 400, 4000001); dtf = tf[1]-tf[0]
for Ebar in (0.5, 1.0, 3.0, 5.0):
    Pv = np.exp(-tf**2/2-1j*Ebar*tf)-0.5*np.exp(-Ebar**2/2)*wofz((tf+1j*Ebar)/np.sqrt(2))
    nrm = quad(lambda x: np.exp(-(x-Ebar)**2), 0, np.inf)[0]
    tv[Ebar] = float(.5*abs((Pv**2).real).sum()*dtf/nrm)
R['TV'] = tv; R['1/pi'] = 1/np.pi
# Theorem 12 with parabolic cylinder functions
mp.mp.dps = 30
def nu_of(mu):
    f = lambda nu: mp.diff(lambda z: mp.pcfd(nu, z), -mp.sqrt(2)*mu)
    return mp.findroot(f, -0.2 if mu > 0.3 else -0.4)
mus = mp.findroot(lambda m: mp.diff(nu_of, m), 0.77)
R['kappa'] = [float(nu_of(mus)+0.5), float(mus), float(nu_of(mus))]
R['kappa_mu0'] = float(nu_of(mp.mpf('1e-8'))+0.5)   # mu=0 -> D_nu'(0)=0 smallest -> nu=0? should give 1/2
# Theorem 13 numbers
R['E1_half_period'] = float(exp1(2*np.pi**2)/(2*np.pi)); R['E1_at_3.2'] = float(exp1(3.2**2/2)/(2*np.pi))
# Remark 2 (gap and rest energy)
hbar_eVs = 6.582119569e-16; R['hbar_over_2mc2'] = hbar_eVs/(2*0.51099895e6)
R['half_period_3eV'] = np.pi*hbar_eVs/3
# Section 7: partial phase reference
R['partial_ref'] = [float(np.exp(-2*s**2)/np.pi) for s in (0.25, 0.5, 1.0)]
# Proposition 10 coefficient for the slow packet of section 5(a): c(E)=N exp(-(p-.5)^2/.36 - i p x0), p=sqrt(2E), x0=-5
pgrid = np.linspace(0, 10, 200001); Np = 1/np.sqrt((pgrid*np.exp(-2*(pgrid-.5)**2/.36)).sum()*(pgrid[1]-pgrid[0]))
c0 = Np*np.exp(-.25/.36); c1 = c0*np.sqrt(2)*(1/.36+5j)
Rp, Rm = (c1*np.exp(-3j*np.pi/4)).real, (c1*np.exp(3j*np.pi/4)).real
R['prop8_coeff'] = float((Rp**2+Rm**2)/4); R['prop8_c0'] = float(c0)
# sign check of the Introduction: tau Psi corresponds to -i d_E c (+ boundary term)
cc = (E**2*np.exp(-(E-3)**2)).astype(complex); dc = np.gradient(cc, dE)
lhs = np.array([x*(cc*np.exp(-1j*E*x)).sum()*dE for x in tt]); rhs = np.array([(-1j*dc*np.exp(-1j*E*x)).sum()*dE for x in tt])
R['tau_eq_minus_i_dE'] = float(abs(lhs-rhs).max())
json.dump(R, open('audit_final.json', 'w'), indent=1, default=float)
for k, v in R.items(): print(k, v)

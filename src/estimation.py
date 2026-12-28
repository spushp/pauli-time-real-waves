"""Time-shift estimation (hbar=m=1). Fast free packet of section 5(a): psi~(p) ~ exp(-(p-p0)^2/(4 sp^2) - i p x0).
Fisher information of the projective density psi^2 and of Kijowski's density |Psi|^2, identities of Theorem 14,
dependence on detector resolution and phase noise, tables for the Monte Carlo (mc_delay.c), oscillator phase."""
import numpy as np, json
R = {}
p0, sp, x0 = 10., .5, -40.
# energy amplitude c(E) = p^{-1/2} psi~(p), E = p^2/2, int |c|^2 dE = int |psi~|^2 dp = 1
Tper = 64.; Nf = 2**22; dw = 2*np.pi/Tper; dtau = Tper/Nf
Eg = np.arange(Nf)*dw; pg = np.sqrt(2*Eg)
c = np.zeros(Nf, complex); m = (pg > 1e-9) & (pg < 30)
c[m] = pg[m]**-.5*np.exp(-(pg[m]-p0)**2/(4*sp**2)-1j*pg[m]*x0)
pp = np.linspace(0, 30, 300001); nrm = (np.exp(-(pp-p0)**2/(2*sp**2))).sum()*(pp[1]-pp[0])
c /= np.sqrt(nrm)
ts = 0.0; tau = ts+np.arange(Nf)*dtau
Psi = (2*np.pi)**-.5*dw*np.fft.fft(c*np.exp(-1j*Eg*ts))          # equation (2.1)
dPsi = (2*np.pi)**-.5*dw*np.fft.fft(-1j*Eg*c*np.exp(-1j*Eg*ts))  # d/dtau
sl = (tau > 2.2) & (tau < 5.8); t = tau[sl]; P = Psi[sl]; dP = dPsi[sl]; dt = dtau
I = lambda f: f.sum()*dt
R['norm'] = float(I(abs(P)**2))
psi = np.sqrt(2)*P.real; dpsi = np.sqrt(2)*dP.real
pP, pF = psi**2, abs(P)**2
# moments of energy from the momentum distribution
wp = np.exp(-(pp-p0)**2/(2*sp**2)); wp /= wp.sum()
E1 = (wp*pp**2/2).sum(); E2 = (wp*pp**4/4).sum(); sE2 = E2-E1**2
R['E_mean'], R['E2'], R['sigmaE2'] = float(E1), float(E2), float(sE2)
FP_formula = 4*I(dpsi**2)                                         # 4 int psi'^2
mask = pP > 1e-12*pP.max()
FP_direct = I(np.where(mask, np.gradient(pP, dt)**2/np.where(mask, pP, 1), 0))
A = abs(P); dA = (P.conj()*dP).real/A                             # |Psi|'
wi = -(P.conj()*dP).imag/A**2                                     # instantaneous frequency -arg(Psi)'
FF = 4*I(dA**2); FF_direct = I(np.gradient(pF, dt)**2/pF)
mwi = I(pF*wi); vwi = I(pF*(wi-mwi)**2)
R.update(F_P=float(FP_formula), F_P_direct=float(FP_direct), F_P_exact=float(4*E2),
         F_F=float(FF), F_F_direct=float(FF_direct), QFI_complex=float(4*sE2),
         mean_wi=float(mwi), var_wi=float(vwi), F_F_from_identity=float(4*sE2-4*vwi),
         cohen_identity=float(I(abs(dP)**2)-I(dA**2)-I(pF*wi**2)))
mt = I(t*pF); sT = np.sqrt(I((t-mt)**2*pF)); R['sigma_T'] = float(sT); R['sigma_T_proj'] = float(np.sqrt(I((t-I(t*pP))**2*pP)))
R['gain_variance'] = float(FP_formula/FF); R['gain_rms'] = float(np.sqrt(FP_formula/FF))
print({k: R[k] for k in R})
# Fisher information after Gaussian smoothing (detector resolution sigma_g)
def fisher(p):
    m = p > 1e-13*p.max()
    return I(np.where(m, np.gradient(p, dt)**2/np.where(m, p, 1), 0))
def smooth(p, s):
    k = np.fft.rfftfreq(len(p), dt)*2*np.pi
    return np.fft.irfft(np.fft.rfft(p)*np.exp(-(s*k)**2/2), len(p))
sg = np.logspace(-3.3, -0.7, 27)
R['resolution'] = {'sigma_g': sg.tolist(),
                   'F_proj': [float(fisher(np.maximum(smooth(pP, s), 0))) for s in sg],
                   'F_can': [float(fisher(np.maximum(smooth(pF, s), 0))) for s in sg]}
# Fisher information with a partial phase reference: |Psi|^2 + gamma Re Psi^2, gamma = exp(-2 sigma^2)
sig = np.linspace(0.01, 1.5, 40)
R['phase_noise'] = {'sigma': sig.tolist(), 'F': [float(fisher(pF+np.exp(-2*s**2)*(P**2).real)) for s in sig]}
# narrow-band formula F = F_F + (F_P-F_F)(1-sqrt(1-gamma^2)); timing jitter sigma_g acts as phase noise <H> sigma_g
law = lambda gam: FF+(FP_formula-FF)*(1-np.sqrt(1-gam**2))
R['phase_noise']['formula'] = [float(law(np.exp(-2*s**2))) for s in sig]
R['resolution']['formula'] = [float(law(np.exp(-2*(E1*s)**2))) for s in sg]
R['phase_noise']['max_rel_dev'] = float(max(abs(a-b)/b for a, b in zip(R['phase_noise']['F'], R['phase_noise']['formula'])))
R['resolution']['max_rel_dev'] = float(max(abs(a-b)/b for a, b in zip(R['resolution']['F_proj'], R['resolution']['formula'])))
for s0 in (0.05, 0.1, 0.3):
    R['phase_noise']['at_%g' % s0] = [float(fisher(pF+np.exp(-2*s0**2)*(P**2).real)), float(law(np.exp(-2*s0**2)))]
for s0 in (1e-3, 2e-3, 0.01):
    R['resolution']['at_%g' % s0] = [float(fisher(np.maximum(smooth(pP, s0), 0))), float(law(np.exp(-2*(E1*s0)**2)))]
print('resolution', [(round(a, 1), round(b, 1)) for a, b in zip(R['resolution']['F_proj'][::3], R['resolution']['formula'][::3])], R['resolution']['max_rel_dev'])
print('phase noise', [(round(a, 1), round(b, 1)) for a, b in zip(R['phase_noise']['F'][::4], R['phase_noise']['formula'][::4])], R['phase_noise']['max_rel_dev'])
# real Gaussian wave psi ~ exp(-tau^2/2): projective 2, canonical numerically
N2 = 2**18; L2 = 4000.; d2 = L2/N2; t2 = (np.arange(N2)-N2//2)*d2; w2 = 2*np.pi*np.fft.fftfreq(N2, d2)
g = np.exp(-t2**2/2); g /= np.sqrt((g**2).sum()*d2)
Pg = np.fft.ifft(np.where(w2 < 0, 2, np.where(w2 == 0, 1, 0))*np.fft.fft(g))/np.sqrt(2)   # numpy sign: positive energy <-> w2<0 here
dPg = np.fft.ifft(-1j*w2*np.where(w2 < 0, 2, np.where(w2 == 0, 1, 0))*np.fft.fft(g))/np.sqrt(2)
Ag = abs(Pg); dAg = (Pg.conj()*dPg).real/np.maximum(Ag, 1e-300)
R['gaussian_wave'] = {'F_P': float(4*(np.gradient(g, d2)**2).sum()*d2), 'F_F': float(4*(dAg**2).sum()*d2),
                      'norm_Psi': float((Ag**2).sum()*d2)}
print('Gaussian wave', R['gaussian_wave'])
# tables for the Monte Carlo
tab = (t > 3.0) & (t < 5.0); np.save('mc_tau.npy', t[tab][::4]);
np.asarray(pP[tab][::4], dtype=np.float64).tofile('mc_proj.bin'); np.asarray(pF[tab][::4], dtype=np.float64).tofile('mc_can.bin')
R['mc_table'] = {'tau0': float(t[tab][0]), 'dtau': float(4*dt), 'n': int(tab.sum()//4+(tab.sum() % 4 > 0)),
                 'mass_proj': float(pP[tab].sum()*dt), 'mass_can': float(pF[tab].sum()*dt)}
# oscillator: phase-shift Fisher information, coherent states with real alpha
from math import lgamma
res = []
ph = np.linspace(0, 2*np.pi, 20001)[:-1]; dph = ph[1]-ph[0]
for nb in (0., .25, 1., 4., 25.):
    n = np.arange(0, 200); cn = np.exp(-nb/2+n*np.log(np.sqrt(nb)+1e-300)-0.5*np.array([lgamma(k+1) for k in n])) if nb > 0 else (n == 0)*1.
    cn = cn/np.sqrt((cn**2).sum())
    Ps = (cn[None, :]*np.exp(-1j*np.outer(ph, n+.5))).sum(1); dPs = (cn[None, :]*(-1j*(n+.5))*np.exp(-1j*np.outer(ph, n+.5))).sum(1)
    FPo = 4*(2*(dPs.real)**2).sum()*dph/(2*np.pi)
    Ao = abs(Ps); FFo = 4*(((Ps.conj()*dPs).real/np.maximum(Ao, 1e-300))**2).sum()*dph/(2*np.pi) if nb > 0 else 0.
    res.append({'nbar': nb, 'F_P': float(FPo), 'F_P_formula': float(4*((n+.5)**2*cn**2).sum()), 'F_F': float(FFo),
                'QFI_complex': float(4*((n**2*cn**2).sum()-((n*cn**2).sum())**2))})
R['oscillator'] = res; print(res)
json.dump(R, open('estimation.json', 'w'), indent=1)

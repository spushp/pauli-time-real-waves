"""Section 7(c), finite observation windows (hbar=m=1), fast free packet of section 5(a).
(1) Proposition 17: conditional probabilities in a window I; projective ones use psi on W only, Kijowski's do not.
(2) Window complex structure: Hilbert transform of the antiperiodic extension, H_I^2 = -1; periodic extension kills the constant.
(3) Phase average |Psi_W|^2 of the window PVM versus Kijowski's density, and its dependence on the window."""
import numpy as np, json
R = {}
p0, sp, x0 = 10., .5, -40.; Tper = 64.; Nf = 2**20; dw = 2*np.pi/Tper; dt = Tper/Nf
Eg = np.arange(Nf)*dw; pg = np.sqrt(2*Eg); c = np.zeros(Nf, complex); m = (pg > 1e-9) & (pg < 30)
c[m] = pg[m]**-.5*np.exp(-(pg[m]-p0)**2/(4*sp**2)-1j*pg[m]*x0)
Psi = (2*np.pi)**-.5*dw*np.fft.fft(c); tau = np.arange(Nf)*dt; Psi /= np.sqrt((abs(Psi)**2).sum()*dt)
psi = np.sqrt(2)*Psi.real; w = 2*np.pi*np.fft.fftfreq(Nf, dt)
Ht = lambda f: np.real(np.fft.ifft(-1j*np.sign(w)*np.fft.fft(f)))      # H_t cos = sin
R['check_H_psi'] = float(abs(Ht(psi)+np.sqrt(2)*Psi.imag).max())
I = lambda f, M: f[M].sum()*dt
# (1a) the wave set to zero outside W
R['truncation'] = {}
for a, b in ((3.8, 4.2), (3.5, 4.5)):
    W = (tau > a) & (tau < b); tr = np.where(W, psi, 0.)
    R['truncation']['%g-%g' % (a, b)] = {'P_proj': float(I(psi**2, W)), 'P_Kij_true': float(I(abs(Psi)**2, W)),
                                         'P_Kij_window_data': float(I(.5*(tr**2+Ht(tr)**2), W))}
# (1b) a pulse added outside W: conditional probabilities of the first half of W
a, b = 3.5, 4.5; W = (tau > a) & (tau < b); D = (tau > a) & (tau < 4.0)
def cond(f):
    K = .5*(f**2+Ht(f)**2); return I(f**2, D)/I(f**2, W), I(K, D)/I(K, W)
base = cond(psi); R['pulse'] = {'base': list(map(float, base)), 'added': []}
for lo in (4.55, 5.0, 6.0):
    bump = np.where((tau > lo) & (tau < lo+0.5), np.sin(np.pi*(tau-lo)/0.5)**2, 0.)          # exactly zero on W
    bump *= np.sqrt(0.1/I(bump**2, np.ones(Nf, bool)))                                          # carries 10% of the norm
    f = psi+bump; f /= np.sqrt(I(f**2, np.ones(Nf, bool)))
    R['pulse']['added'].append({'support': [lo, lo+0.5], 'P_proj_cond': float(cond(f)[0]), 'P_Kij_cond': float(cond(f)[1])})
# (2) window complex structures
def HW(f, anti=True):
    g = np.concatenate([f, -f]) if anti else f
    k = np.fft.fftfreq(len(g)); return np.real(np.fft.ifft(-1j*np.sign(k)*np.fft.fft(g)))[:len(f)]
W = (tau > 3.0) & (tau < 5.0); idx = np.where(W)[0]; idx = idx[:len(idx)//2*2]; fw = psi[idx]; tw = tau[idx]; T = tw[-1]-tw[0]+dt
rg = np.random.default_rng(1); r = rg.standard_normal(len(idx))
R['HW_squared_plus_1_anti'] = float(abs(HW(HW(r))+r).max()/abs(r).max())
R['HW_orthogonal_anti'] = float(abs((HW(r)**2).sum()-(r**2).sum())/(r**2).sum())
one = np.ones(len(idx)); R['HW_periodic_kills_constant'] = float(abs(HW(one, anti=False)).max())
R['HW_anti_on_constant'] = float(np.sqrt((HW(one)**2).sum()/len(one)))
R['window_T'] = float(T); R['grid_spacing_h_over_T'] = float(2*np.pi/T); R['offset_h_over_2T'] = float(np.pi/T)
# (3) phase average of the window PVM, |Psi_W|^2 = (psi^2 + (H_W psi)^2)/2, versus Kijowski
def windowed(a, b):
    M = np.where((tau > a) & (tau < b))[0]; M = M[:len(M)//2*2]; f = psi[M]
    return M, .5*(f**2+HW(f)**2)
out = {}
for a, b in ((3.0, 5.0), (3.5, 4.5), (3.8, 4.2)):
    M, KW = windowed(a, b); K = abs(Psi[M])**2
    out['%g-%g' % (a, b)] = {'norm_equal': float(abs(KW.sum()-(psi[M]**2).sum())/(psi[M]**2).sum()),
                             'max_dev_from_Kijowski': float(abs(KW-K).max()/K.max()),
                             'P_center_quarter_W_vs_Kij': [float(KW[len(M)*3//8:len(M)*5//8].sum()/KW.sum()), float(K[len(M)*3//8:len(M)*5//8].sum()/K.sum())]}
R['window_phase_average'] = out
# dependence on the window: two windows, conditional densities on their common part [3.8,4.2]
M1, K1 = windowed(3.8, 4.2); M2, K2 = windowed(3.7, 4.3)
common = np.intersect1d(M1, M2); k1 = K1[np.isin(M1, common)]; k2 = K2[np.isin(M2, common)]
k1 /= k1.sum(); k2 /= k2.sum(); pp = psi[common]**2; pp /= pp.sum()
R['window_dependence'] = {'canonical_max_rel_diff': float(abs(k1-k2).max()/k1.max()), 'projective_max_rel_diff': 0.0}
# a stationary state: conditional densities in a window
Es, beta = 2.0, 0.3; ts = np.linspace(0, 3, 30001); st = np.sqrt(2)*np.cos(Es*ts-beta)
R['stationary'] = {'proj_density_min_over_max': float((st**2).min()/(st**2).max())}
json.dump(R, open('windows_check.json', 'w'), indent=1); print(json.dumps(R, indent=1))

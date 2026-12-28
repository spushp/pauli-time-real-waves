"""Random broadband states with c(0)=0: is G_k = int |Psi|^2 th'^2 e^{2ik th} dtau zero (k=1,2)?"""
import numpy as np, json
N = 2**20; L = 1000.; dt = L/N; w = 2*np.pi*np.fft.fftfreq(N, dt); I = lambda f: f.sum()*dt
rg = np.random.default_rng(5)
for trial in range(8):
    K = 4; Ek = rg.uniform(0.6, 5, K); ak = rg.normal(size=K)+1j*rg.normal(size=K); wk = rg.uniform(0.15, 0.8, K)
    pw = 2 if trial < 6 else 1
    cf = lambda E: E**pw*sum(a*np.exp(-(E-e)**2/(2*s**2)) for a, e, s in zip(ak, Ek, wk))
    E = -w; cw = np.where(E > 0, cf(np.maximum(E, 0)), 0)
    P = np.fft.fftshift(np.fft.ifft(cw)); dP = np.fft.fftshift(np.fft.ifft(-1j*E*cw)); nrm = np.sqrt(I(abs(P)**2)); P, dP = P/nrm, dP/nrm
    A2 = abs(P)**2; m = A2 > 1e-28*A2.max(); th1 = np.where(m, (P.conj()*dP).imag/np.where(m, A2, 1), 0)
    z = np.where(m, P/np.sqrt(np.where(m, A2, 1)), 1)**2
    J0 = I(A2*th1**2); G = [I(A2*th1**2*z**k)/J0 for k in (1, 2)]
    neg = (th1[m] > 0).mean()   # fraction where the instantaneous frequency -th' is negative
    print('c~E^%d' % pw, ' G1/J0 = %.1e  G2/J0 = %.1e' % (abs(G[0]), abs(G[1])), ' negative inst. freq. fraction %.3f' % neg)
# relative deviation of the closed law from the exact Fisher information, gamma = 0.6 and 0.2
rg = np.random.default_rng(5); dev = []
for trial in range(8):
    K = 4; Ek = rg.uniform(0.6, 5, K); ak = rg.normal(size=K)+1j*rg.normal(size=K); wk = rg.uniform(0.15, 0.8, K)
    pw = 2 if trial < 6 else 1
    cf = lambda E: E**pw*sum(a*np.exp(-(E-e)**2/(2*s**2)) for a, e, s in zip(ak, Ek, wk))
    E = -w; cw = np.where(E > 0, cf(np.maximum(E, 0)), 0)
    P = np.fft.fftshift(np.fft.ifft(cw)); dP = np.fft.fftshift(np.fft.ifft(-1j*E*cw)); nrm = np.sqrt(I(abs(P)**2)); P, dP = P/nrm, dP/nrm
    A2 = abs(P)**2; E2 = I(abs(dP)**2); m = A2 > 1e-28*A2.max(); th1 = np.where(m, (P.conj()*dP).imag/np.where(m, A2, 1), 0); J0 = I(A2*th1**2)
    FP, FF = 4*E2, 4*(E2-J0); r = []
    for g in (0.6, 0.2):
        pg = A2+g*(P**2).real; mm = pg > 1e-14*pg.max(); Fd = I(np.where(mm, np.gradient(pg, dt)**2/np.where(mm, pg, 1), 0))
        r.append(abs(Fd-(FF+(FP-FF)*(1-np.sqrt(1-g**2))))/Fd)
    dev.append(max(r)); print('F_P %.3f F_F %.3f  rel. deviation of law: %.1e' % (FP, FF, max(r)))
print('max', max(dev))
json.dump({'max_rel_dev_law': float(max(dev)), 'rel_dev': [float(x) for x in dev]}, open('noise_random_check.json', 'w'), indent=1)

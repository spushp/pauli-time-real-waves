"""Exact form F_gamma = 4<E^2> - 4(1-gamma^2) int A^2 th'^2/(1+gamma cos 2th); test of J_k = int A^2 th'^2 cos(2k th)."""
import numpy as np, json
OUT = {}
N = 2**21; L = 2000.; dt = L/N; t = (np.arange(N)-N//2)*dt; w = 2*np.pi*np.fft.fftfreq(N, dt)
I = lambda f: f.sum()*dt
def from_c(cf):
    E = -w; cw = np.where(E > 0, cf(np.maximum(E, 0)), 0.); cw[E == 0] = cf(np.array([0.]))[0]/2
    P = np.fft.fftshift(np.fft.ifft(cw)); dP = np.fft.fftshift(np.fft.ifft(-1j*E*cw)); n = np.sqrt(I(abs(P)**2)); return P/n, dP/n
for name, cf in (('real Gaussian wave (c(0) real)', lambda E: np.exp(-E**2/2)), ('E exp(-(E-1)^2/2)', lambda E: E*np.exp(-(E-1)**2/2)),
                 ('two-peak E^2[exp(-(E-1)^2)+exp(-(E-4)^2)]', lambda E: E**2*(np.exp(-(E-1)**2*2)+np.exp(-(E-4)**2*2))),
                 ('chirped E^2 exp(-(E-2)^2) e^{3iE^2}', lambda E: E**2*np.exp(-(E-2)**2)*np.exp(3j*E**2))):
    P, dP = from_c(cf); A2 = abs(P)**2; m = A2 > 1e-30*A2.max()
    th1 = np.where(m, (P.conj()*dP).imag/np.where(m, A2, 1), 0); c2 = np.where(m, (P**2).real/np.where(m, A2, 1), 0)
    J0 = I(A2*th1**2); Js = []
    z = np.where(m, P/np.where(m, abs(P), 1), 1)**2
    for k in (1, 2, 3): Js.append(I(A2*th1**2*(z**k).real)/J0)
    # direct Fisher vs exact form vs law
    g = 0.6; pg = A2+g*(P**2).real; mm = pg > 1e-14*pg.max()
    Fd = I(np.where(mm, np.gradient(pg, dt)**2/np.where(mm, pg, 1), 0)); E2 = I(abs(dP)**2); FF = 4*(E2-J0)
    Fex = 4*E2-4*(1-g**2)*I(np.where(m, A2*th1**2/(1+g*c2), 0)); Fl = FF+4*J0*(1-np.sqrt(1-g**2))
    OUT[name] = {'J_k/J_0': [float(x) for x in Js], 'F_direct': float(Fd), 'F_exact_form': float(Fex), 'F_law': float(Fl)}
    print(name, ' J_k/J_0:', ['%.2e' % x for x in Js], ' F direct %.6f exact form %.6f law %.6f' % (Fd, Fex, Fl))
json.dump(OUT, open('noise_identity_check.json', 'w'), indent=1)

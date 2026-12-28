"""Range of validity of F_gamma = F_F + (F_P - F_F)(1 - sqrt(1-gamma^2)) for broadband states (hbar=1)."""
import numpy as np, json
N = 2**20; L = 400.; dt = L/N; t = (np.arange(N)-N//2)*dt; w = 2*np.pi*np.fft.fftfreq(N, dt)
I = lambda f: f.sum()*dt
def state(cfun):
    E = -w; cw = np.where(E > 0, cfun(np.maximum(E, 0)), 0.)          # paper convention: Psi^(omega)=sqrt(2pi) c(omega), omega=-w (numpy)
    Psi = np.fft.fftshift(np.fft.ifft(np.sqrt(2*np.pi)*cw))*N*(w[1]-w[0])/(2*np.pi)
    dPsi = np.fft.fftshift(np.fft.ifft(np.sqrt(2*np.pi)*cw*(-1j)*E))*N*(w[1]-w[0])/(2*np.pi)
    n = np.sqrt(I(abs(Psi)**2)); return Psi/n, dPsi/n
def fisher(p):
    m = p > 1e-14*p.max(); return I(np.where(m, np.gradient(p, dt)**2/np.where(m, p, 1), 0))
out = {}
for name, cf in (('Ebar=3, width 1', lambda E: np.exp(-(E-3)**2/2)), ('E^2 exp(-(E-4)^2)', lambda E: E**2*np.exp(-(E-4)**2)),
                 ('Ebar=1.5, width 1, c(0)=0', lambda E: E*np.exp(-(E-1.5)**2/2))):
    P, dP = state(cf); psi = np.sqrt(2)*P.real; dpsi = np.sqrt(2)*dP.real
    FP = 4*I(dpsi**2); A = abs(P); FF = 4*I(np.where(A > 1e-150, (P.conj()*dP).real/np.maximum(A, 1e-300), 0)**2)
    Em = I((P.conj()*1j*dP).real); E2 = I(abs(dP)**2)
    rows = []
    for s in (0.05, 0.1, 0.3, 0.6, 1.0):
        g = np.exp(-2*s**2); Fn = fisher(abs(P)**2+g*(P**2).real); Fl = FF+(FP-FF)*(1-np.sqrt(1-g**2))
        rows.append((s, float(Fn), float(Fl), float(abs(Fn-Fl)/Fn)))
    out[name] = {'F_P': float(FP), '4<E^2>': float(4*E2), 'F_F': float(FF), '<E>': float(Em), 'rows': rows}
    print(name, 'F_P %.4f 4<E2> %.4f F_F %.4f' % (FP, 4*E2, FF), [('%.2f' % r[0], '%.4f' % r[3]) for r in rows])
json.dump(out, open('noise_law_check.json', 'w'), indent=1)

"""Section 7(a) (hbar=1): photodetection versus field-resolved detection of a pulse mode.
gamma = <a^2>/<n> for single-mode states of the pulse mode; Var(H) of coherent and number states of the pulse
(quantum Fisher information 4 Var(H) per photon); numbers for the fast packet of section 5(a)."""
import numpy as np, json
from scipy.linalg import expm
R = {}
Nf = 90; a = np.diag(np.sqrt(np.arange(1, Nf)), 1); ad = a.T
def coh(al):
    v = np.zeros(Nf, complex); v[0] = 1; n = np.arange(Nf)
    from math import lgamma
    v = np.exp(-abs(al)**2/2+n*np.log(abs(al)+1e-300)-0.5*np.array([lgamma(k+1) for k in n]))*np.exp(1j*np.angle(al)*n)
    return v/np.linalg.norm(v)
def stats(rho):
    return float(np.trace(rho@ad@a).real), complex(np.trace(rho@a@a))
states = {}
al = np.sqrt(2)*np.exp(0.4j); v = coh(al); states['coherent nbar=2, beta=0.4'] = np.outer(v, v.conj())
f2 = np.zeros(Nf); f2[2] = 1; states['number state |2>'] = np.outer(f2, f2)
sig = 0.5; ph = np.linspace(-6*sig, 6*sig, 241); w = np.exp(-ph**2/(2*sig**2)); w /= w.sum()
states['phase-diffused coherent, sigma=0.5'] = sum(wi*np.outer(coh(al*np.exp(1j*p)), coh(al*np.exp(1j*p)).conj()) for wi, p in zip(w, ph))
nth = 1.0; pth = (nth/(1+nth))**np.arange(Nf)/(1+nth); states['thermal nbar=1'] = np.diag(pth/pth.sum())
r = 0.5; S = expm(0.5*r*(a@a-ad@ad)); v0 = np.zeros(Nf); v0[0] = 1; vs = S@v0; states['squeezed vacuum r=0.5'] = np.outer(vs, vs.conj())
for k, rho in states.items():
    n, a2 = stats(rho); g = a2/n if n > 1e-12 else 0
    R[k] = {'n': n, 'gamma': [g.real, g.imag] if isinstance(g, complex) else [g, 0.], 'abs_gamma': float(abs(g))}
R['expected'] = {'coherent': [float(np.cos(0.8)), float(np.sin(0.8))], 'diffused_abs': float(np.exp(-2*sig**2)), 'squeezed_abs': float(1/np.tanh(r))}
# squeezed vacuum: normally ordered field moment n|Psi|^2 + Re(e^{2i alpha}<a^2> Psi^2) can be negative
n, a2 = stats(states['squeezed vacuum r=0.5']); R['squeezed_min_normal_ordered_over_absPsi2'] = float(n-abs(a2))
# multimode: Var(H) for a coherent pulse (Poisson) and a number state (multinomial) by sampling, versus n<E^2> and N sigma_E^2
rg = np.random.default_rng(3); om = np.linspace(40, 60, 201); pk = np.exp(-(om-50)**2/(2*5**2)); pk /= pk.sum()
nb = 50.; smp = rg.poisson(nb*pk, size=(200000, len(om))); H = smp@om
R['coherent_varH'] = [float(H.var()), float(nb*(pk*om**2).sum())]
Nn = 50; smp = rg.multinomial(Nn, pk, size=200000); H = smp@om
R['number_varH'] = [float(H.var()), float(Nn*((pk*om**2).sum()-(pk*om).sum()**2))]
X = json.load(open('estimation.json'))
R['per_photon_fast_packet'] = {'coherent_QFI_equals_F_P': X['F_P'], 'number_state_QFI': X['QFI_complex'], 'photon_counting_F_F': X['F_F']}
json.dump(R, open('optics_check.json', 'w'), indent=1); print(json.dumps(R, indent=1))

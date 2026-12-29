"""Position and momentum (hbar = m = 1).

For states with positive momenta only, a(p) = 0 for p < 0, the real snapshot phi(x) = sqrt2 Re Psi(x) of the wave at
a fixed time defines a projection-valued position (multiplication by x on real functions), in the same way as the real
wave psi(tau) defines the projective time. This script checks:
  1. normalization of phi^2 for one-directional states, and its failure for states with both signs of momentum;
  2. equal moments of phi^2 and |Psi|^2 when the latter are finite (analogue of Theorem 7), also after free evolution;
  3. a threshold state, a(0) real and nonzero: finite variance of phi^2, divergent variance of |Psi|^2,
     sigma_x sigma_p = [(pi-2)/4pi]^(1/2) for the half-Gaussian, divergence when a(0) is multiplied by i;
  4. the minimal product: exact moments of the minimizer of Theorem 12 written as a momentum amplitude, a direct
     evaluation in position space, and an independent variational minimization over Laguerre functions;
  5. smoothing (analogue of Theorem 13): states with p >= p_min, Gaussian response of width s,
     bound E1(2 p_min^2 s^2)/2pi; at s = pi/p_min, half the shortest de Broglie wavelength, it is 2.1e-11;
  6. Kennard's relation sigma_x sigma_p >= 1/2 for the standard position distribution |Psi|^2 of the same states.
"""
import json
import numpy as np
import mpmath as mp
from scipy.optimize import minimize
from scipy.special import exp1, eval_laguerre

R = {}


def grid(L, N):
    dx = L / N
    x = (np.arange(N) - N // 2) * dx
    k = 2 * np.pi * np.fft.fftfreq(N, dx)
    return x, k, dx


def waves(a_of_p, x, k, dx, t=0.0, one_sided=True):
    """Psi(x,t) = (2 pi)^(-1/2) int a(p) exp(i p x - i p^2 t / 2) dp on the FFT grid; phi = sqrt2 Re Psi."""
    a = a_of_p(k).astype(complex)
    if one_sided:
        a = np.where(k > 0, a, 0)
        a[0] = a_of_p(np.array([0.0]))[0] / 2      # half weight at p = 0, as for the threshold of the energy
    a = a * np.exp(-0.5j * k**2 * t)
    return np.fft.fftshift(np.fft.ifft(a))          # sample n of ifft is x = n dx; fftshift centres the grid


def norm_pair(Psi, dx):
    nrm = np.sqrt((abs(Psi)**2).sum() * dx)
    Psi = Psi / nrm
    return Psi, np.sqrt(2) * Psi.real


def moments(P, x, dx, kmax):
    return [float((x**j * P).sum() * dx) for j in range(1, kmax + 1)]


def sig(P, x, dx):
    m = (x * P).sum() * dx
    return float(np.sqrt(((x - m)**2 * P).sum() * dx))


def sig_p(a_of_p, p):
    w = abs(a_of_p(p))**2
    w = w / w.sum()
    m = (p * w).sum()
    return float(np.sqrt(((p - m)**2 * w).sum()))


# 1. normalization ---------------------------------------------------------------------------------------------
x, k, dx = grid(400.0, 2**16)
right = lambda p: np.exp(-(p - 2.0)**2 / (2 * 0.3**2))
both = lambda p: np.exp(-(p - 2.0)**2 / (2 * 0.3**2)) + np.exp(-(p + 2.0)**2 / (2 * 0.3**2))
ts = np.linspace(0, 1.6, 161)
n_right, n_both = [], []
for t in ts:
    Psi = waves(right, x, k, dx, t)
    Psi, phi = norm_pair(Psi, dx)
    n_right.append(float((phi**2).sum() * dx))
    Psi = waves(both, x, k, dx, t, one_sided=False)
    Psi, phi = norm_pair(Psi, dx)
    n_both.append(float((phi**2).sum() * dx))
R['normalization'] = dict(t=ts.tolist(), one_directional=n_right, both_directions=n_both)
print('int phi^2 dx, one direction: %.12f .. %.12f' % (min(n_right), max(n_right)))
print('int phi^2 dx, both directions: %.4f .. %.4f' % (min(n_both), max(n_both)))

# 2. equal moments -----------------------------------------------------------------------------------------------
x, k, dx = grid(4000.0, 2**20)
smooth = lambda p: np.where(p > 0, p**3, 0) * np.exp(-(p - 3.0)**2)       # a(p) ~ p^3 at threshold
mom = {}
for t in (0.0, 1.0, 3.0):
    Psi, phi = norm_pair(waves(smooth, x, k, dx, t), dx)
    mp_ = moments(phi**2, x, dx, 4)
    mc_ = moments(abs(Psi)**2, x, dx, 4)
    # relative difference, with moments that vanish by symmetry compared on the scale of the second moment
    scale = [max(abs(v), abs(mc_[1])**(j / 2)) for j, v in zip(range(1, 5), mc_)]
    mom[str(t)] = dict(projective=mp_, standard=mc_,
                       max_rel_diff=max(abs(u - v) / sc for u, v, sc in zip(mp_, mc_, scale)))
    print('t=%.1f moments 1..4 projective' % t, ['%.8f' % m for m in mp_], 'max rel diff %.1e' % mom[str(t)]['max_rel_diff'])
R['moments'] = mom
p = np.linspace(0, 20, 400001)
Psi, phi = norm_pair(waves(smooth, x, k, dx), dx)
R['smooth_state_products'] = dict(projective=sig(phi**2, x, dx) * sig_p(smooth, p), standard=sig(abs(Psi)**2, x, dx) * sig_p(smooth, p))
print('smooth state: sigma_x sigma_p = %.6f (projective), %.6f (standard)' % (R['smooth_state_products']['projective'], R['smooth_state_products']['standard']))

# 3. threshold state: half-Gaussian momentum amplitude -------------------------------------------------------------
half = lambda p: np.where(p >= 0, np.exp(-p**2 / 2), 0.0)
thr = {}
for L in (2000.0, 8000.0, 32000.0):
    x, k, dx = grid(L, 2**21)
    Psi, phi = norm_pair(waves(half, x, k, dx), dx)
    Pi, phii = norm_pair(waves(lambda q: 1j * half(q), x, k, dx), dx)
    thr[str(L)] = dict(var_projective=sig(phi**2, x, dx)**2, var_standard=sig(abs(Psi)**2, x, dx)**2,
                       var_projective_phase_i=sig(phii**2, x, dx)**2)
    print('L=%6.0f  var(phi^2) = %.6f  var(|Psi|^2) = %9.2f  var(phi^2) for i*a = %9.2f'
          % (L, thr[str(L)]['var_projective'], thr[str(L)]['var_standard'], thr[str(L)]['var_projective_phase_i']))
R['threshold'] = thr
sx = np.sqrt(thr['32000.0']['var_projective'])
R['half_gaussian_product'] = float(sx * sig_p(half, p))
R['half_gaussian_exact'] = float(np.sqrt((np.pi - 2) / (4 * np.pi)))
print('half-Gaussian: sigma_x sigma_p = %.6f, exact %.6f' % (R['half_gaussian_product'], R['half_gaussian_exact']))

# 4. minimal product ------------------------------------------------------------------------------------------------
mp.mp.dps = 25
kap = json.load(open('kappa.json'))
mu, nu = mp.mpf(kap['mu']), mp.mpf(kap['nu'])
A = lambda q: mp.pcfd(nu, mp.sqrt(2) * (q - mu))                       # minimizer of Theorem 12 as a(p), p >= 0
dA = lambda q: mp.diff(A, q)
n0 = mp.quad(lambda q: A(q)**2, [0, mu, mp.inf])
m1 = mp.quad(lambda q: q * A(q)**2, [0, mu, mp.inf]) / n0
m2 = mp.quad(lambda q: q**2 * A(q)**2, [0, mu, mp.inf]) / n0
vx = mp.quad(lambda q: dA(q)**2, [0, mu, mp.inf]) / n0                  # <x^2> of phi^2 for real a: int |a'|^2 dp
exact = mp.sqrt(vx * (m2 - m1**2))
R['minimizer_exact_moments'] = dict(sigma_x_sigma_p=float(exact), kappa=kap['kappa'], mean_p=float(m1), mu=float(mu),
                                     a_prime_at_0=float(dA(0)))
print('minimizer: sigma_x sigma_p from exact moments = %s, kappa = %.12f, <p> = %.8f, mu = %.8f, a\'(0) = %.1e'
      % (mp.nstr(exact, 13), kap['kappa'], float(m1), float(mu), float(dA(0))))
# direct evaluation in position space
x, k, dx = grid(8000.0, 2**21)
qq = np.linspace(0, 12, 1201)
Aq = np.array([float(A(q)) for q in qq])
amp = lambda q: np.interp(np.abs(q), qq, Aq, right=0.0) * (np.asarray(q) >= 0)
Psi, phi = norm_pair(waves(amp, x, k, dx), dx)
R['minimizer_position_space'] = float(sig(phi**2, x, dx) * sig_p(amp, p))
print('minimizer: sigma_x sigma_p evaluated in position space = %.6f' % R['minimizer_position_space'])
# independent variational minimization over Laguerre functions l_n(p) = sqrt(2) exp(-p) L_n(2p) on p >= 0
pq = np.linspace(0, 60, 120001)
dp = pq[1] - pq[0]
wq = np.full(pq.size, dp)
wq[0] = wq[-1] = dp / 2


def basis(n):
    l = np.array([np.sqrt(2) * np.exp(-pq) * eval_laguerre(j, 2 * pq) for j in range(n)])
    dl = np.gradient(l, dp, axis=1)
    return l, dl


def product(c, l, dl):
    a = c @ l
    da = c @ dl
    nn = (wq * a**2).sum()
    vx = (wq * da**2).sum() / nn
    m1 = (wq * pq * a**2).sum() / nn
    m2 = (wq * pq**2 * a**2).sum() / nn
    return np.sqrt(vx * (m2 - m1**2))


var = {}
for n in (6, 12, 24):
    l, dl = basis(n)
    best = 1.0
    for seed in range(6):
        c0 = np.random.default_rng(seed).standard_normal(n) * np.exp(-np.arange(n) / 3)
        r = minimize(product, c0, args=(l, dl), method='BFGS', options=dict(gtol=1e-11, maxiter=4000))
        best = min(best, float(r.fun))
    var[str(n)] = best
    print('variational minimum with %2d Laguerre functions: %.10f' % (n, best))
R['variational_minimum'] = var

# 5. smoothing ---------------------------------------------------------------------------------------------------------
x, k, dx = grid(400.0, 2**18)
pmin = 2.0
gap = lambda p: np.where(p > pmin, (p - pmin)**2, 0) * np.exp(-(p - 3.0)**2)
Psi, phi = norm_pair(waves(gap, x, k, dx), dx)
D = phi**2 - abs(Psi)**2
sm = {}
for s in (0.3, 0.5, 0.8, np.pi / pmin):
    g = np.exp(-x**2 / (2 * s**2))
    g /= g.sum() * dx
    Dg = np.real(np.fft.ifft(np.fft.fft(np.fft.ifftshift(g)) * np.fft.fft(D))) * dx
    F = np.cumsum(Dg) * dx
    diff = float(F.max() - F.min())                      # largest |int over an interval| of the smoothed difference
    bound = float(exp1(2 * pmin**2 * s**2) / (2 * np.pi))
    sm['%.4f' % s] = dict(two_pmin_s=2 * pmin * s, difference=diff, bound=bound)
    print('s = %.4f (2 p_min s = %.2f): difference %.2e, bound %.2e' % (s, 2 * pmin * s, diff, bound))
R['smoothing'] = sm

# 6. Kennard for the standard distribution ------------------------------------------------------------------------------
R['kennard_standard'] = dict(smooth_state=R['smooth_state_products']['standard'], half_gaussian='infinite',
                             minimizer='infinite')
json.dump(R, open('position_check.json', 'w'), indent=1)
print('ok')

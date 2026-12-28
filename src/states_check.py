"""Proposition 4 and Theorem 6 (hbar=1): overlap of the time states, equation (3.7), and covariant PVMs U_chi^{-1} P U_chi."""
import numpy as np, json
R = {}
# regularized overlap <tau|e^{-eps H}|tau'> = (2pi)^{-1}/(eps + i s): real part -> delta/2, imaginary part -> -(1/2pi) p.v. 1/s
for eps in (1e-2, 1e-3):
    s = np.linspace(-50, 50, 2000001); ov = 1/(2*np.pi*(eps+1j*s))
    R['eps=%g' % eps] = {'int_Re': float(ov.real.sum()*(s[1]-s[0])), 'Im_vs_pv_at_s=1': [float(ov.imag[np.argmin(abs(s-1))]), float(-1/(2*np.pi))]}
# direct quadrature of (2pi)^{-1} int_0^inf e^{-eps E} e^{-iEs} dE at a few s
Eg = np.linspace(0, 3000, 3000001); dE = Eg[1]-Eg[0]
R['quadrature'] = [[float(x), float(abs((np.exp(-0.01*Eg-1j*Eg*x)).sum()*dE/(2*np.pi)-(1/(2*np.pi*(0.01+1j*x)))))] for x in (0.0, 0.3, 2.0)]
# equation (3.7): <c, P(Delta) c> = 2 int_Delta (Re<tau|c>)^2 and its complex-linear part F
N = 2**16; L = 400.; dt = L/N; t = (np.arange(N)-N//2)*dt; w = 2*np.pi*np.fft.fftfreq(N, dt)
E = -w; c = np.where(E > 0, E**2*np.exp(-(E-3)**2)*np.exp(0.4j*E**2), 0)
Psi = np.fft.fftshift(np.fft.ifft(c)); Psi /= np.sqrt((abs(Psi)**2).sum()*dt)
D = (t > -0.7) & (t < 1.3)
avg = np.mean([2*((np.exp(1j*a)*Psi).real**2)[D].sum()*dt for a in np.linspace(0, 2*np.pi, 32, endpoint=False)])
R['phase_average_is_F'] = float(abs(avg-(abs(Psi)**2)[D].sum()*dt))
# Theorem 6: chi linear -> shift of the time origin; chi constant -> rotation of the phase reference; generic chi -> other F
def dens(cc):
    P = np.fft.fftshift(np.fft.ifft(cc)); P /= np.sqrt((abs(P)**2).sum()*dt); return P
tau1 = 60*dt; P1 = dens(c*np.exp(1j*E*tau1)); P0 = dens(c)
k = int(round(tau1/dt)); R['linear_chi_shift'] = float(abs(2*P1.real**2-np.roll(2*P0.real**2, k)).max()/(2*P0.real**2).max())
P2 = dens(c*np.exp(0.8j)); R['constant_chi_same_F'] = float(abs(abs(P2)**2-abs(P0)**2).max()/(abs(P0)**2).max())
R['constant_chi_changes_P'] = float(abs(2*P2.real**2-2*P0.real**2).max()/(2*P0.real**2).max())
P3 = dens(c*np.exp(0.3j*E**2)); R['generic_chi_changes_F'] = float(abs(abs(P3)**2-abs(P0)**2).max()/(abs(P0)**2).max())
json.dump(R, open('states_check.json', 'w'), indent=1); print(R)

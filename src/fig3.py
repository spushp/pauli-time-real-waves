"""Figure 3: time-shift estimation (fast free packet, hbar=m=1). Reads estimation.json and mc_proj.txt, mc_can.txt."""
import numpy as np, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
def lab(key, default):
    """Number of a LaTeX label. Read from the manuscript's .aux file if the environment variable MANUSCRIPT_AUX
    points to it, so that legends follow the numbering of the text; otherwise the default (Proc. R. Soc. A numbering)."""
    import os, re
    try:
        m = re.search(r'\\newlabel\{%s\}\{\{([^}]*)\}' % re.escape(key), open(os.environ['MANUSCRIPT_AUX']).read())
        return m.group(1) if m else default
    except (KeyError, OSError):
        return default
plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'], 'font.size': 9,
                     'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6})
N_, O_, G_ = '#1f3a68', '#e0662a', '#8a8f98'
R = json.load(open('estimation.json'))
mp = np.loadtxt('mc_proj.txt'); mc = np.loadtxt('mc_can.txt')
json.dump({'proj': mp.tolist(), 'can': mc.tolist(), 'columns': 'N, mean, N var ML, N var sample mean, fraction |t|>0.0157',
           'trials': 2000}, open('mc_results.json', 'w'), indent=1)
FP, FF, QF = R['F_P'], R['F_F'], R['QFI_complex']
f, ax = plt.subplots(1, 3, figsize=(7.0, 2.25))
A = ax[0]
A.loglog(mp[:, 0], mp[:, 2], 's-', color=N_, ms=3.5, lw=1, label='projective, ML')
A.loglog(mc[:, 0], mc[:, 2], 'o-', color=O_, ms=3.5, lw=1, label='Kijowski, ML')
A.loglog(mp[:, 0], mp[:, 3], '^', color=G_, ms=3.5, mfc='none', label='sample mean')
A.axhline(1/FP, color=N_, ls='--', lw=.7); A.axhline(1/FF, color=O_, ls='--', lw=.7)
A.text(12, 1/FP*1.25, r'$1/F_P$', color=N_, fontsize=8); A.text(1200, 1/FF*0.42, r'$1/F_F$', color=O_, fontsize=8)
A.set_xlabel(r'number of detections $N$'); A.set_ylabel(r'$N\,\mathrm{Var}(\hat t\,)$')
A.set_ylim(5e-5, 0.3); A.legend(frameon=False, fontsize=7, loc='center right', bbox_to_anchor=(1.0, 0.36))
A.text(.95, .9, '(a)', transform=A.transAxes, ha='right')
B = ax[1]; r = R['resolution']; sg = np.array(r['sigma_g'])
B.loglog(sg, r['F_proj'], color=N_, lw=1.3, label=r'projective')
B.loglog(sg, r['formula'], color=N_, ls=':', lw=1.1, label='equation (%s)' % lab('eq:law', '5.3'))
B.loglog(sg, r['F_can'], color=O_, lw=1.3, label='Kijowski')
B.axhline(QF, color=G_, ls='--', lw=.7); B.text(1.2e-3, QF*1.25, r'$4\sigma_E^2/\hbar^2$', color=G_, fontsize=8)
B.set_xlabel(r'detector resolution $\sigma_g$'); B.set_ylabel(r'Fisher information $F$'); B.set_ylim(8, 2.5e4)
B.legend(frameon=False, fontsize=7, loc='lower left'); B.text(.95, .9, '(b)', transform=B.transAxes, ha='right')
C = ax[2]; q = R['phase_noise']; s = np.array(q['sigma'])
C.semilogy(s, q['F'], color=N_, lw=1.3, label='with phase noise')
C.semilogy(s[::3], np.array(q['formula'])[::3], 'o', color=N_, ms=2.8, mfc='none', label='equation (%s)' % lab('eq:law', '5.3'))
C.axhline(FF, color=O_, ls='--', lw=.8); C.text(1.05, FF*1.3, r'$F_F$', color=O_, fontsize=8)
C.axhline(QF, color=G_, ls='--', lw=.7); C.text(1.05, QF*1.25, r'$4\sigma_E^2/\hbar^2$', color=G_, fontsize=8)
C.set_xlabel(r'phase noise $\sigma$ (rad)'); C.set_ylabel(r'Fisher information $F$'); C.set_ylim(8, 2.5e4); C.set_xlim(0, 1.5)
C.legend(frameon=False, fontsize=7, loc='upper right', bbox_to_anchor=(1.0, 0.88)); C.text(.95, .9, '(c)', transform=C.transAxes, ha='right')
plt.tight_layout(pad=.3, w_pad=.8); plt.savefig('fig3.pdf'); plt.savefig('fig3.png', dpi=200); print('ok')

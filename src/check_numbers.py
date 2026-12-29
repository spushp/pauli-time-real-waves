"""Compare every number quoted in the manuscript (uqm_time_rspa.tex) with the result files in the current directory.
Usage (from results/): python ../src/check_numbers.py path/to/uqm_time_rspa.tex"""
import json,re
import os,sys
TEX=sys.argv[1] if len(sys.argv)>1 else ('../uqm_time_rspa.tex' if os.path.exists('../uqm_time_rspa.tex') else 'uqm_time_rspa.tex')
t=re.sub(r'\s+',' ',open(TEX).read());bad=0
def c(text,val,exp,tol):
    global bad;ok=(text.split(' (')[0] in t) and abs(val-exp)<=tol;bad+=not ok;print('%-60s %.6g %s'%(text[:60],val,'ok' if ok else 'PROBLEM'))
T=json.load(open('theorems_check.json'));K=json.load(open('kappa.json'));H=json.load(open('threshold_check.json'));F=json.load(open('free_particle.json'));A=json.load(open('tails_asymptotic.json'));O=json.load(open('oscillator.json'))
c('can fall to $0.2950531\\,\\hbar$',K['kappa'],.2950531,5e-8);c('\\bigr]=0.2950531',K['kappa'],.2950531,5e-8);c('0.295053062475',K['kappa'],.295053062475,1e-12);c('\\mu^*=0.768184',K['mu'],.768184,1e-6);c('\\nu^*=-0.204947',K['nu'],-.204947,1e-6);c('gives $0.2950529$',K['fd'][1],.2950529,1e-7);c('gives $0.29510$',K['direct'],.29510,1e-5)
c('\\hbar=0.301\\,\\hbar$',H['gaussian'][0],.301,.0005);c('\\hbar=0.301\\,\\hbar$',H['gaussian_exact'][0],.301,.0005);c('\\hbar=0.182\\,\\hbar$',H['gaussian'][1],.182,.0005);c('\\hbar=0.182\\,\\hbar$',H['gaussian_exact'][1],.182,.0005)
L=H['threshold'];[c('projective variance is $0.3876$, $0.3874$, and $0.3874$',L[k]['real phi(0)'][0],v,6e-5) for k,v in (('2000.0',.3876),('8000.0',.3874),('32000.0',.3874))]
fa=F['fast'];c('mean arrival time, $4.010076$',fa['mean'][0],4.010076,1e-6);c('mean arrival time, $4.010076$',fa['mean'][1],4.010076,1e-6);c('mean arrival time, $4.010076$',fa['mean'][2],4.010076,1e-6)
c('standard deviation, $0.225653$',fa['sd'][0],.225653,1e-6);c('standard deviation, $0.225653$',fa['sd'][1],.225653,1e-6);c('that of the flux is $0.225596$',fa['sd'][2],.225596,1e-6)
c('by at most $2.5\\times10^{-4}$',fa['max_rel_flux_kij'],2.5e-4,.05e-4);c('period $2\\pi/p_0^2=0.063$',fa['fringe_period'],.063,.0005);c('$0.03$ it differs from Kijowski',fa['smoothed_0.03'],1.4e-2,.05e-2);c('by $3.0\\times10^{-5}$',fa['smoothed_0.05'],3.0e-5,.05e-5);c('Within $3\\%$',fa['max_rel_proj_uqm'],.03,.002)
sl=F['slow'];c('are $9.90\\times10^{-6}$',A['tails']['10000']['kij'],9.90e-6,.005e-6);c('and $4.09\\times10^{-9}$',A['tails']['10000']['proj'],4.09e-9,.005e-9);c('$1.04\\times10^{-5}$',A['tails']['10000']['kij_asym'],1.04e-5,.005e-5);c('$4.05\\times10^{-9}$ from',A['tails']['10000']['proj_asym'],4.05e-9,.005e-9)
for cut,v in((2000,576),(8000,1933),(30000,6585)): c('canonical variance is $576$, $1933$, and $6585$',sl['var_cut_%d'%cut][0],v,.6)
for cut,v in((2000,94.3),(8000,108.3),(30000,122.3)): c('projective variance is $94.3$, $108.3$, and $122.3$',sl['var_cut_%d'%cut][1],v,.06)
c('grows by $10.4$',A['log_growth_meas'],10.4,.05);c('predicts $10.7$',A['log_growth_pred'],10.7,.05);c('is $13\\,048$',sl['var_phase_i'],13048,1)
for s,v,w in(('0.25',.283,.281),('0.5',.194,.193),('1',.0434,.0431)): c('we find $0.283$, $0.194$, and $0.0434$',F['ref_'+s][0],v,.0006);c('$0.281$, $0.193$, and $0.0431$',F['ref_'+s][1],w,.0006)
co=O['coherent'];c('variance $1-\\abs{\\mean{\\ee^{\\ii\\phi}}}$ is $0.0429$',co['1.0']['circvar_proj'],.0429,.00006);c('compared with $0.2268$',co['1.0']['circvar_can'],.2268,.00006)
for nb in('0.25','1.0','4.0','25.0'): c('confirmed for $\\bar n=0.25$',co[nb]['diff_cos'],co[nb]['half_c0sq'],1e-14+1e-9*co[nb]['half_c0sq'])
c('to within $2\\times10^{-15}$',max(O['C2S2'],O['CS_commutator'],O['C_linear_vs_SG'],O['S_linear_vs_SG']),0,2e-15)
c('canonical distributions tends to $1/\\pi$',T['tv']['12'],.3183099,1e-5);c('and $0.31831$ for $\\bar E\\ge3$',T['tv']['3'],.31831,1e-5);c('the distance is $0.338$',T['tv']['0.5'],.338,.0005);c('$0.325$ for $\\bar E=1$',T['tv']['1'],.325,.0005)
cg=[x for x in T['coarse'] if abs(x[0]-.8)<1e-9][0];c('the difference is $3.9\\times10^{-7}$',cg[1],3.9e-7,.05e-7);c('bound $1.6\\times10^{-4}$',cg[2],1.6e-4,.05e-4)
from scipy.special import exp1;import numpy as np
c('is $E_1(2\\pi^2)/2\\pi=2.1\\times10^{-11}$',exp1(2*np.pi**2)/(2*np.pi),2.1e-11,.05e-11)
mx=0;rel=0
for n,v in T['moments'].items():
    for k,(x,y) in enumerate(v,1):
        if k<=min(2*int(n),8):
            if k%2: mx=max(mx,abs(x),abs(y))
            else: rel=max(rel,abs(x-y)/abs(y))
c('relative accuracy of $1.1\\times10^{-6}$ or better',rel,1.1e-6,.05e-6);c('are below $3\\times10^{-8}$ for both',mx,2.7e-8,.3e-8)
c('$\\hbar/2mc^2\\approx6\\times10^{-22}$~s',6.582119569e-16/(2*510998.95),6.4e-22,.5e-22)

# new results: time-shift estimation (estimation.json, mc_results.json, noise checks)
X=json.load(open('estimation.json'));MC=json.load(open('mc_results.json'));NI=json.load(open('noise_identity_check.json'));NR=json.load(open('noise_random_check.json'))
mp={int(r[0]):r for r in MC['proj']};mc={int(r[0]):r for r in MC['can']}
c('$F_P=10150.19$',X['F_P'],10150.19,.01);c('$F_P=10150.19$',X['F_P_exact'],10150.19,.01);c('$F_F=20.36$',X['F_F'],20.36,.005);c('$4\\sigma_E^2=100.125$',X['QFI_complex'],100.125,1e-6)
c('$\\mathrm{Var}(\\omega_i)=19.94$',X['var_wi'],19.94,.005);c('=0.0483$ for $N=1000$',mc[1000][2],.0483,.00005);c('$1/F_F=0.0491$',1/X['F_F'],.0491,.00005)
c('the sample mean gives $0.050$',mp[1000][3],.050,.0005);c('the sample mean gives $0.050$',mc[1000][3],.050,.0005);c('$\\sigma_T^2=0.0509$',X['sigma_T']**2,.0509,.00005)
c('in $45\\%$, $14\\%$, and $0.6\\%$',mp[10][4],.45,.005);c('in $45\\%$, $14\\%$, and $0.6\\%$',mp[30][4],.14,.005);c('in $45\\%$, $14\\%$, and $0.6\\%$',mp[100][4],.006,.0005)
c('in none for $N\\ge300$',max(mp[300][4],mp[1000][4],mp[3000][4]),0,0)
c('9.84\\times10^{-5}$, $1.008\\times10^{-4}$, and $9.73\\times10^{-5}$',mp[300][2],9.84e-5,5e-8);c('9.84\\times10^{-5}$, $1.008\\times10^{-4}$, and $9.73\\times10^{-5}$',mp[1000][2],1.008e-4,5e-8);c('9.84\\times10^{-5}$, $1.008\\times10^{-4}$, and $9.73\\times10^{-5}$',mp[3000][2],9.73e-5,5e-8)
c('$1/F_P=9.85\\times10^{-5}$',1/X['F_P'],9.85e-5,5e-8);c('$(F_P/F_F)^{1/2}=22$',X['gain_rms'],22,.5);c('$(F_P\\hbar^2/4\\sigma_E^2)^{1/2}=10$',(X['F_P']/X['QFI_complex'])**.5,10,.5)
c('within $1\\times10^{-6}$ for all $\\sigma$',X['phase_noise']['max_rel_dev'],0,1e-6);c('within $1.2\\%$',NR['max_rel_dev_law'],0,.0125)
g=NI['real Gaussian wave (c(0) real)'];c('$F_\\gamma=1.115$',g['F_direct'],1.115,.0005);c('gives $0.747$',g['F_law'],.747,.0005)
c('$8144$ for $\\sigma=0.1$',X['phase_noise']['at_0.1'][0],8144,.5);c('$4580$ for $\\sigma=0.3$',X['phase_noise']['at_0.3'][0],4580,.5)
r=X['resolution'];dv=max(abs(a-b)/a for s_,a,b in zip(r['sigma_g'],r['F_proj'],r['formula']) if s_<=0.01);c('within $2.5\\%$ for $\\sigma_g\\le0.01$',dv,0,.025)
k=min(range(len(r['sigma_g'])),key=lambda i:abs(r['sigma_g'][i]-.0316));c('disappears near $\\sigma_g=0.03$',r['F_proj'][k]/r['F_can'][k],1,.05);c('half the fringe period',np.pi/X['E_mean']/2,.03,.002)
O={round(o['nbar'],2):o for o in X['oscillator']}
c('The vacuum has $F_P=1$',O[0.0]['F_P'],1,1e-9)
for nb,fp,ff in ((1.0,13,2.51),(4.0,97,13.47),(25.0,2701,97.96)):
    c('$F_P=13$, $97$, and $2701$, $F_F=2.51$, $13.47$, and $97.96$',O[nb]['F_P'],fp,1e-6);c('$F_P=13$, $97$, and $2701$, $F_F=2.51$, $13.47$, and $97.96$',O[nb]['F_F'],ff,.005);c('$4\\,\\mathrm{Var}\\,\\hat N=4\\bar n$',O[nb]['QFI_complex'],4*nb,1e-6)

# finite observation windows (windows_check.json)
WC=json.load(open('windows_check.json'));pu=WC['pulse'];tr=WC['truncation']
c('from $0.5075$ to $0.5044$',pu['base'][1],.5075,.00005);c('from $0.5075$ to $0.5044$',pu['added'][0]['P_Kij_cond'],.5044,.00005)
c('the projective one, $0.5075$, unchanged',pu['base'][0],.5075,.00005);c('the projective one, $0.5075$, unchanged',abs(pu['added'][0]['P_proj_cond']-pu['base'][0]),0,1e-12)
c('supported on $[4.55,5.05]$',pu['added'][0]['support'][0],4.55,1e-9)
c('changes from $0.6291$ to $0.6096$',tr['3.8-4.2']['P_Kij_true'],.6291,.00005);c('changes from $0.6291$ to $0.6096$',tr['3.8-4.2']['P_Kij_window_data'],.6096,.00005)
c('the projective probability, $0.6126$,',tr['3.8-4.2']['P_proj'],.6126,.00005)
c('so that $\\mathcal H_I^2=-1$',WC['HW_squared_plus_1_anti'],0,1e-12);c('annihilates the constant function',WC['HW_periodic_kills_constant'],0,1e-12)
c('within $7\\times10^{-4}$ of the maximum',WC['window_phase_average']['3-5']['max_dev_from_Kijowski'],0,7e-4)
q=WC['window_phase_average']['3.8-4.2']['P_center_quarter_W_vs_Kij'];c('assigns $0.299$ instead of $0.281$',q[0],.299,.0005);c('assigns $0.299$ instead of $0.281$',q[1],.281,.0005)

# operational model (optics_check.json)
OC=json.load(open('optics_check.json'));pp=OC['per_photon_fast_packet']
c('per photon are $10150$, $20.36$, and $100.1$',pp['coherent_QFI_equals_F_P'],10150,.5);c('per photon are $10150$, $20.36$, and $100.1$',pp['photon_counting_F_F'],20.36,.005);c('per photon are $10150$, $20.36$, and $100.1$',pp['number_state_QFI'],100.1,.05)
c('$\\abs\\gamma=\\coth r=2.16$',OC['squeezed vacuum r=0.5']['abs_gamma'],2.16,.005);c('$\\abs\\gamma=\\coth r=2.16$',OC['expected']['squeezed_abs'],2.16,.005)
c('negative at some times',OC['squeezed_min_normal_ordered_over_absPsi2'],-.316,.001)
c('gives $\\abs\\gamma=\\ee^{-2\\sigma^2}$',OC['phase-diffused coherent, sigma=0.5']['abs_gamma'],OC['expected']['diffused_abs'],1e-6)
c('a number state or a thermal state gives $\\gamma=0$',OC['number state |2>']['abs_gamma']+OC['thermal nbar=1']['abs_gamma'],0,1e-9)
c('the variance $\\bar n\\mean{\\Hop^2}$',OC['coherent_varH'][0]/OC['coherent_varH'][1],1,.01);c('quantum Fisher information $4\\bar n\\sigma_E^2/\\hbar^2$',OC['number_varH'][0]/OC['number_varH'][1],1,.01)
c('$\\pi\\hbar/2\\mean{\\Hop}=0.031$',np.pi/(2*X['E_mean']),.031,.0005)
# position and momentum (position_check.json)
P=json.load(open('position_check.json'));cs='confirm these statements'
c(cs+' (normalization)',max(abs(v-1) for v in P['normalization']['one_directional']),0,1e-12)
c(cs+' (failure for both directions)',min(P['normalization']['both_directions']),.19,.005)
c(cs+' (equal moments)',max(m['max_rel_diff'] for m in P['moments'].values()),0,4e-16)
c(cs+' (exact moments of the minimizer)',P['minimizer_exact_moments']['sigma_x_sigma_p'],K['kappa'],1e-13)
c(cs+' (smoothing bound)',P['smoothing']['1.5708']['difference'],0,P['smoothing']['1.5708']['bound'])
c('$\\sigma_x\\sigma_p=[(\\pi-2)/4\\pi]^{1/2}\\hbar$',P['half_gaussian_product'],P['half_gaussian_exact'],2e-5)
c('24 Laguerre functions in momentum gives $0.2950530625$',P['variational_minimum']['24'],.2950530625,5e-11)
print('problems:',bad)

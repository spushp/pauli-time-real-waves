"""Free particle (hbar=m=1), positive momenta, detector at X=0, initial packet at x0<0.
Kijowski amplitude psi_X(tau)=(2pi)^{-1/2} int dp sqrt(p) phit(p) e^{-ip^2 tau/2}; projective density a^2=2(Re psi_X)^2;
quantum flux J=Im(psi* d_x psi) at X; real wave of UQM at the detector Re psi(0,tau)."""
import numpy as np,json
# threshold packet: phit ~ sqrt(p) near 0, so phi(E)=phit/sqrt(p) is finite and real at E=0
def tails(p0,sp,x0,phase=1.,Emax=12.,dE=2e-5):
    E=np.arange(0,Emax,dE);pp=np.sqrt(2*E);phi=np.exp(-(pp-p0)**2/(4*sp**2)-1j*pp*x0)*phase;phi[0]*=.5   # half weight at E=0
    phi/=np.sqrt((abs(phi)**2).sum()*dE);N=len(E);s=np.zeros(2*N,complex);s[:N]=phi
    psi=np.fft.fft(s)*dE/np.sqrt(2*np.pi);t=np.fft.fftfreq(2*N,dE)*2*np.pi            # psi(t)=(2pi)^{-1/2} int phi e^{-iEt}
    o=np.argsort(t);t=t[o];psi=psi[o];dt=t[1]-t[0];Pk=abs(psi)**2;Pp=2*psi.real**2
    return t,dt,Pk,Pp


def main():
    R={}
    # fast packet
    p0,sp,x0=10.,.5,-40.;p=np.linspace(1e-6,20,8001);dp=p[1]-p[0]
    ph=np.exp(-(p-p0)**2/(4*sp**2)-1j*p*x0);ph/=np.sqrt((abs(ph)**2).sum()*dp)
    tau=np.linspace(2.,6.,4001);K=np.exp(-1j*np.outer(tau,p**2/2))*dp/np.sqrt(2*np.pi)
    psiX=K@(np.sqrt(p)*ph);psi0=K@ph;dpsi0=K@(1j*p*ph);J=np.imag(np.conj(psi0)*dpsi0)
    Pk=abs(psiX)**2;Pp=2*psiX.real**2;dt=tau[1]-tau[0];S=lambda f:f.sum()*dt
    uqm=2*p0*psi0.real**2
    mean=lambda P:S(tau*P)/S(P);sd=lambda P:np.sqrt(S(tau**2*P)/S(P)-mean(P)**2)
    R['fast']=dict(norm=[float(S(Pk)),float(S(Pp)),float(S(J))],mean=[float(mean(Pk)),float(mean(Pp)),float(mean(J))],sd=[float(sd(Pk)),float(sd(Pp)),float(sd(J))],
      max_rel_flux_kij=float(abs(J-Pk).max()/Pk.max()),max_rel_proj_uqm=float(abs(Pp-uqm).max()/Pp.max()),fringe_period=float(2*np.pi/p0**2))
    # smoothed: Gaussian of width 0.05 (> fringe period/2)
    g=lambda P,s:np.convolve(P,np.exp(-.5*((tau-tau.mean())/s)**2)/np.sqrt(2*np.pi)/s*dt,mode='same')
    for s in(.01,.03,.05):R['fast']['smoothed_%g'%s]=float(abs(g(Pp,s)-g(Pk,s))[500:-500].max()/Pk.max())
    print('fast:',R['fast'])
    np.savez('free_fast.npz',tau=tau,Pk=Pk,Pp=Pp,J=J,uqm=uqm)
    t,dt,Pk,Pp=tails(.5,.3,-5.)
    tail=lambda P,T:float(P[t>T].sum()*dt)
    Ts=[20,50,100,200,500,1000,2000,5000]
    R['slow']=dict(tail_kij=[tail(Pk,T) for T in Ts],tail_proj=[tail(Pp,T) for T in Ts],T=Ts)
    for cut in(2000,8000,30000):
        m=abs(t)<cut;v=lambda P:float((t[m]**2*P[m]).sum()*dt-((t[m]*P[m]).sum()*dt)**2);R['slow']['var_cut_%d'%cut]=[v(Pk),v(Pp)]
    t2,dt2,Pk2,Pp2=tails(.5,.3,-5.,phase=1j);m=abs(t2)<30000;R['slow']['var_phase_i']=float((t2[m]**2*Pp2[m]).sum()*dt2-((t2[m]*Pp2[m]).sum()*dt2)**2)
    sl=lambda a:float(np.polyfit(np.log(Ts[3:]),np.log(np.array(a)[3:]),1)[0])
    R['slow']['tail_exponents']=[sl(R['slow']['tail_kij']),sl(R['slow']['tail_proj'])]
    print('slow:',{k:v for k,v in R['slow'].items()})
    np.savez('free_slow.npz',t=t,Pk=Pk,Pp=Pp,Ts=Ts,tk=R['slow']['tail_kij'],tp=R['slow']['tail_proj'])
    # partial phase reference: Gaussian phase noise sigma -> density |psi|^2 + e^{-2 s^2} Re psi^2 ; TV for the fast packet
    for s in(0.,.25,.5,1.):
        c2=np.exp(-2*s**2);P=Pk+c2*(Pp-Pk);R['ref_%g'%s]=[float(.5*S(abs(P-Pk))),float(c2/np.pi)]
    print('partial reference (TV, c2/pi):',{k:v for k,v in R.items() if k.startswith('ref')})
    json.dump(R,open('free_particle.json','w'),indent=1)


if __name__ == "__main__":
    main()

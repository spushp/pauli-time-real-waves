"""Run the complete pipeline: numerical checks, simulations, Monte Carlo estimation and figures.

Usage:
    python run_all.py                      # everything (about 10 minutes on two cores)
    python run_all.py --tex path/to/uqm_time_rspa.tex   # also compare every number quoted in the manuscript
    python run_all.py --skip-mc            # reuse results/mc_proj.txt and results/mc_can.txt

All scripts run inside results/, where they read and write their data files.
Figures are moved to figures/ at the end.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
BUILD = os.path.join(ROOT, "build")

# order matters: later scripts read the output of earlier ones
STEPS = [
    "theorems_check.py",      # Theorems 1-3, 7, 13, Corollary 5, Proposition 8
    "threshold_check.py",     # Propositions 9 and 11, real Gaussian wave
    "kappa.py",               # Theorem 12: kappa = 0.2950531
    "position_check.py",      # Remark 2: projective position for states with positive momenta
    "free_particle.py",       # section 5(a): fast and slow free wave packets
    "tails_asymptotic.py",    # Proposition 10: threshold tails
    "oscillator.py",          # Theorem 16: oscillator phase
    "states_check.py",        # Proposition 4, Theorem 6
    "estimation.py",          # Theorem 14, Proposition 15, tables for the Monte Carlo
    "MC",                     # mc_delay.c: maximum-likelihood estimation, 2000 trials per N
    "noise_law_check.py",     # Proposition 15: narrow-band law
    "noise_identity_check.py",
    "noise_random_check.py",
    "optics_check.py",        # section 7(a): photodetection versus field-resolved detection
    "windows_check.py",       # section 7(c): Proposition 17, window complex structure
    "audit_checks.py",        # independent checks
    "audit_final.py",         # independent checks in the conventions of the paper
    "figure.py",              # figure 1
    "figures2.py",            # figures 2 and 4
    "fig3.py",                # figure 3
]


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=RES, **kw)


def monte_carlo():
    os.makedirs(BUILD, exist_ok=True)
    exe = os.path.join(BUILD, "mc_delay")
    subprocess.run(["gcc", "-O3", "-march=native", "-o", exe, os.path.join(SRC, "mc_delay.c"), "-lm"], check=True)
    tab = json.load(open(os.path.join(RES, "estimation.json")))["mc_table"]
    for table, seed, out in (("mc_proj.bin", "11", "mc_proj.txt"), ("mc_can.bin", "12", "mc_can.txt")):
        args = [exe, table, str(tab["n"]), repr(tab["tau0"]), repr(tab["dtau"]), seed, "2000",
                "10", "30", "100", "300", "1000", "3000"]
        with open(os.path.join(RES, out), "w") as f:
            run(args, stdout=f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", help="manuscript source; if given, every quoted number is compared with the results")
    ap.add_argument("--skip-mc", action="store_true", help="reuse the Monte Carlo tables in results/")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    t_all = time.time()
    for step in STEPS:
        t0 = time.time()
        if step == "MC":
            if a.skip_mc:
                print("skipping the Monte Carlo runs")
                continue
            monte_carlo()
        else:
            run([sys.executable, os.path.join(SRC, step)], stdout=subprocess.DEVNULL)
        print("   %-24s %6.1f s" % (step, time.time() - t0), flush=True)
    for name in os.listdir(RES):
        if name.startswith("fig") and name.endswith((".pdf", ".png")):
            shutil.move(os.path.join(RES, name), os.path.join(FIG, name))
    if a.tex:
        run([sys.executable, os.path.join(SRC, "check_numbers.py"), os.path.abspath(a.tex)])
    print("done in %.1f min" % ((time.time() - t_all) / 60))


if __name__ == "__main__":
    main()

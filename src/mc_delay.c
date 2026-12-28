/* Monte Carlo estimation of an arrival-time delay from N detection events.
   Usage: mc_delay table.bin n tau0 dtau seed M N1 N2 ...
   Events are drawn from the tabulated density p(tau) (true delay 0); the delay is estimated by maximum likelihood,
   L(t) = sum_i log p(tau_i + t): grid search on [-0.3,0.3] (step 5e-4), fine grid (step 5e-6) around the best point,
   parabolic refinement. Also the sample-mean estimator. Output per N: mean, N*var (ML), N*var (sample mean),
   fraction of estimates off by more than a quarter fringe (0.0157). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next(void) { const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
static double unif(void) { return (next() >> 11) * 0x1.0p-53; }
static double *p, *cdf; static long n; static double tau0, dtau;
static double dens(double x) { double u = (x - tau0) / dtau; long k = (long)floor(u);
  if (k < 0 || k >= n - 1) return 0.0; double f = u - k; return p[k] * (1 - f) + p[k + 1] * f; }
static double loglik(const double *ev, int N, double t) { double L = 0;
  for (int i = 0; i < N; i++) { double q = dens(ev[i] + t); L += log(q > 1e-300 ? q : 1e-300); } return L; }
static double sample(void) { double u = unif() * cdf[n - 1]; long lo = 0, hi = n - 1;
  while (hi - lo > 1) { long m = (lo + hi) / 2; if (cdf[m] < u) lo = m; else hi = m; }
  double w = cdf[hi] - cdf[lo], f = w > 0 ? (u - cdf[lo]) / w : 0.5; return tau0 + (lo + f) * dtau; }
int main(int argc, char **argv) {
  FILE *fp = fopen(argv[1], "rb"); n = atol(argv[2]); tau0 = atof(argv[3]); dtau = atof(argv[4]);
  uint64_t seed = strtoull(argv[5], 0, 10); int M = atoi(argv[6]);
  p = malloc(n * sizeof(double)); cdf = malloc(n * sizeof(double));
  if (fread(p, sizeof(double), n, fp) != (size_t)n) return 1; fclose(fp);
  cdf[0] = 0; for (long k = 1; k < n; k++) cdf[k] = cdf[k - 1] + 0.5 * (p[k] + p[k - 1]) * dtau;
  double mean0 = 0; for (long k = 0; k < n; k++) mean0 += (tau0 + k * dtau) * p[k] * dtau; mean0 /= cdf[n - 1];
  for (int j = 0; j < 4; j++) { seed += 0x9e3779b97f4a7c15ULL; uint64_t z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s[j] = z ^ (z >> 31); }
  for (int a = 7; a < argc; a++) {
    int N = atoi(argv[a]); double *ev = malloc(N * sizeof(double)); double sm = 0, ss = 0, smm = 0, ssm = 0; int slips = 0;
    for (int m = 0; m < M; m++) {
      double mu = 0; for (int i = 0; i < N; i++) { ev[i] = sample(); mu += ev[i]; } mu /= N;
      double best = -1e300, tb = 0;
      for (int k = -600; k <= 600; k++) { double t = k * 5e-4, L = loglik(ev, N, t); if (L > best) { best = L; tb = t; } }
      double t0 = tb, b2 = -1e300, Lm, Lp;
      for (int k = -100; k <= 100; k++) { double t = t0 + k * 5e-6, L = loglik(ev, N, t); if (L > b2) { b2 = L; tb = t; } }
      Lm = loglik(ev, N, tb - 5e-6); Lp = loglik(ev, N, tb + 5e-6);
      double den = Lm - 2 * b2 + Lp; if (den < 0) tb += 0.5 * 5e-6 * (Lm - Lp) / den;
      sm += tb; ss += tb * tb; if (fabs(tb) > 0.0157) slips++;
      double em = -(mu - mean0); smm += em; ssm += em * em;   /* sample-mean estimate of the delay */
    }
    double mt = sm / M, vt = ss / M - mt * mt, mm = smm / M, vm = ssm / M - mm * mm;
    printf("%d %.6e %.6e %.6e %.6e\n", N, mt, N * vt, N * vm, (double)slips / M); fflush(stdout); free(ev);
  }
  return 0;
}

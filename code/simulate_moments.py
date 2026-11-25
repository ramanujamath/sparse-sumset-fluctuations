"""Monte Carlo estimates of the mean, Var(M_p) p^3/4 and the skewness of W_p
for p = 0.1, 0.05, 0.03.  Run: python3 simulate_moments.py
"""
import numpy as np
from scipy.signal import fftconvolve
rng=np.random.default_rng(1)
for p in [0.1,0.05,0.03]:
    N=int(40*np.log(1/p)/p**2)
    reps=4000 if p>0.04 else 2000
    Ms=[]
    for _ in range(reps):
        x=(rng.random(N)<p).astype(float)
        c=fftconvolve(x,x)[:N]
        Ms.append(np.sum(c<0.5))
    Ms=np.array(Ms)
    mu=2/p**2-1/p-1
    W=(Ms-mu)*p**1.5/2
    from scipy.stats import skew
    print(p, Ms.mean(), mu, Ms.var()*p**3/4, "skew",skew(W), "P(W>2)",np.mean(W>2))

"""Monte Carlo simulation of the predictable quadratic variation
Q = sum_i p(1-p) g_i^2 (Section 5), using the exact formula of Lemma 5.1.
Checks E[Q] p^3/4 against Var(M_p) p^3/4 and the concentration of Q (Proposition 5.5).
Run: python3 simulate_quadratic_variation.py  (several minutes)
"""
import numpy as np, sys
rng=np.random.default_rng(7)
def sample_Q(p,N):
    r=1-p*p
    X=(rng.random(2*N+2)<p)
    A=np.flatnonzero(X[:N+1])
    # rho[n] = max j<=n/2 with j,n-j in A (within [0,N]); -1 if none
    rho=np.full(2*N+2,-1)
    for idx,j in enumerate(A):
        partners=A[idx:]            # n-j >= j
        n=j+partners
        rho[n]=np.maximum(rho[n],j)
    K=np.concatenate([[0],np.cumsum(X[:N+1])])   # K[i]=#A∩[0,i)
    e=(1-p)**K[:N+1]
    # a_i (w=1): 1 + p*sum_{m>=1} r^{ceil(m/2)-1}(1-p)^{[m even]}  (independent of i)
    a=1+p*(1/(1-r))*(1+(1-p))   # m odd: r^{(m-1)/2}, m even: (1-p) r^{m/2-1}
    g=np.empty(N+1)
    ks=np.arange(N+1)
    for i in range(N+1):
        k=ks[:i]
        n=k+i
        Pi=(rho[n]<=k)
        G=np.sum(X[k]*e[k]*Pi)
        g[i]=-(e[i]*a+G)
    return p*(1-p)*np.sum(g*g)
for p in [0.1,0.05]:
    N=int(12/p**2); reps=400 if p>0.06 else 150
    Qs=np.array([sample_Q(p,N) for _ in range(reps)])*p**3/4
    print(f"p={p} N={N}: mean Q/(4p^-3)={Qs.mean():.4f}  sd={Qs.std():.4f}  max={Qs.max():.4f}  sqrt(p)={np.sqrt(p):.3f}")

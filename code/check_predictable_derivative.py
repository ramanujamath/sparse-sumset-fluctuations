"""Brute-force check of the exact formula for the predictable derivative
g_i = E[D_i M | X_0..X_{i-1}] (Lemma 5.1), by enumerating all future coordinates
for p = 0.3 with sums truncated at n <= 13.  Run: python3 check_predictable_derivative.py
"""
import itertools, random
p=0.3; N=13; r=1-p*p
def Mval(x):  # missing count among n<=N (only uses coords <=N)
    s=set(a+b for a in range(N+1) for b in range(N+1) if x[a] and x[b])
    return sum(1 for n in range(N+1) if n not in s)
def g_brute(pref,i):
    tot=0.0
    for fut in itertools.product([0,1],repeat=N-i):
        w=1.0
        for f in fut: w*= p if f else 1-p
        x1=list(pref)+[1]+list(fut); x0=list(pref)+[0]+list(fut)
        tot+=w*(Mval(x1)-Mval(x0))
    return tot
def g_formula(pref,i):
    X=list(pref); K=lambda k: sum(X[:k])
    # n>=2i part
    a=0.0
    for n in range(2*i,N+1):
        if n==2*i: b=1.0
        else:
            u=sum(1 for j in range(i+1,N+1) if j<n-j)
            b=p*r**u*((1-p) if n%2==0 else 1)
        a+=b
    tot=a*(1-p)**K(i)
    for k in range(i):
        n=k+i
        if n>N or not X[k]: continue
        Pi=1
        for j in range(k+1,i):
            if j<=n-j and n-j<i and X[j] and X[n-j]: Pi=0
        tot+=(1-p)**K(k)*Pi
    return -tot
random.seed(3); mx=0
for trial in range(12):
    i=random.randint(1,8); pref=[int(random.random()<0.4) for _ in range(i)]
    gb,gf=g_brute(pref,i),g_formula(pref,i); mx=max(mx,abs(gb-gf))
    print(i,pref,round(gb,6),round(gf,6))
print("max diff",mx)

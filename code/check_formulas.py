"""Numerical checks of the explicit formulas and inequalities in the paper:
mean (2), coefficients (12), the bounds used in Section 5 (a_i <= 1+2/p,
q_m <= r^{m/2}, the bound on p E F*, the geometric-gap estimate), identities (35)-(36),
expansions (37), the I_prof expansion (44) and optimality, Freedman algebra,
the transition window, and Var G(inf) = 4.  Run: python3 check_formulas.py
"""
import numpy as np
from scipy import integrate, optimize
ok=lambda name,cond,info="": print(("PASS " if cond else "FAIL ")+name, info)
# 1 mean formula
for p in [0.2,0.05,0.01]:
    r=1-p*p; K=int(60/p**2)
    q=np.array([(1-p)*r**(n//2) if n%2==0 else r**(n//2+1) for n in range(K)])
    ok("mean p=%g"%p, abs(q.sum()-(2/p**2-1/p-1))<1e-6*q.sum())
    # 2 c_i definition vs explicit
    tail=np.cumsum(q[::-1])[::-1]
    i=np.arange(K//3)
    c_def=-(p/r)*tail[i]-r**i/(1+p)
    k=i//2
    c_exp=np.where(i%2==0,-(2+p)/(p*(1+p))*r**k-r**(2*k)/(1+p),-(2-p)/p*r**k-r**(2*k+1)/(1+p))
    ok("c_i explicit p=%g"%p, np.max(np.abs(c_def-c_exp))<1e-8*np.max(np.abs(c_def)))
    s2=p*(1-p)*np.sum(c_def**2)
    print("   p^2*(s_p^2-4/p^3) =",round(p**2*(s2-4/p**3),4),"(should be O(1))")
    ok("q_m<=r^{m/2}", np.all(q[:min(K,2000)]<=r**(np.arange(min(K,2000))/2)+1e-15))
    # a_i(1) <= 1+2/p
    a=1+p*sum(r**(int(np.ceil(m/2))-1)*((1-p) if m%2==0 else 1) for m in range(1,K))
    ok("a_i<=1+2/p p=%g"%p, a<=1+2/p, "a=%.4f bound=%.4f"%(a,1+2/p))
    # pE F* bound
    for ii in [5,int(1/p**2),int(3/p**2)]:
        m=np.arange(ii-1); lhs=p*np.sum(np.exp(-p*p*(ii-2-m))*q[:ii-1])
        rhs=2/p*np.exp(2*p*p)*(np.exp(-p*p*ii/2)-np.exp(-p*p*ii))
        ok("  pE F* bound i=%d"%ii, lhs<=rhs+1e-12, "%.4g<=%.4g"%(lhs,rhs))
# 3 geometric mgf bound log E e^{theta l} <= 3 theta/p for theta<=p/2
for p in [0.3,0.1,0.01,0.001]:
    th=np.linspace(1e-6,p/2,200)
    val=np.log(p*np.exp(th)/(1-(1-p)*np.exp(th)))
    ok("geo mgf p=%g"%p, np.all(val<=3*th/p))
# 4 convolution identity and J series, Psi/J expansions
rho=lambda a,t: 1-a*np.exp(-t/2)
for a in [0.3,-0.5,0.8]:
    for t in [0.5,3,10]:
        num=integrate.quad(lambda u: rho(a,u)*rho(a,t-u),0,t)[0]
        ok("conv a=%g t=%g"%(a,t), abs(num-(t-4*a*(1-np.exp(-t/2))+a*a*t*np.exp(-t/2)))<1e-9)
h=lambda z: z*np.log(z)-z+1
Jn=lambda a: integrate.quad(lambda t: h(rho(a,t)),0,np.inf,limit=200)[0]
Js=lambda a: 2*sum(a**k/(k*k*(k-1)) for k in range(2,400))
for a in [0.3,-0.6,0.9]: ok("J series a=%g"%a, abs(Jn(a)-Js(a))<1e-8)
Psi=lambda a: integrate.quad(lambda t: np.exp(-0.5*(t-4*a*(1-np.exp(-t/2))+a*a*t*np.exp(-t/2))),0,np.inf,limit=200)[0]
for a in [1e-2,2e-2]:
    e1=(Psi(a)-(2+2*a+5/6*a*a))/a**3; e2=(Js(a)-(a*a/2+a**3/9))/a**4
    print("   Psi rem/a^3=%.3f  J rem/a^4=%.3f (bounded)"%(e1,e2))
# 5 I_prof expansion and optimality
def Iprof(y):
    f=lambda a: Js(a)+max(y-Psi(a),0)/2
    res=optimize.minimize_scalar(f,bounds=(0,0.95),method='bounded',options={'xatol':1e-10})
    return min(res.fun,f(0))
for d in [0.02,0.04,0.08]:
    I=Iprof(2+d); print("   d=%g  (I-(d^2/8-11d^3/288))/d^4=%.3f"%(d,(I-(d*d/8-11*d**3/288))/d**4))
for th in [0.01,0.05,0.1,0.3]:
    I=Iprof(2+2*th); ok("optimality theta=%g"%th, I/th**2<0.5, "I/theta^2=%.5f, predicted %.5f"%(I/th**2,0.5-11/36*th))
for y in [2.5,4,8]: ok("Iprof<(y-2)/2 y=%g"%y, Iprof(y)<(y-2)/2)
# 6 Freedman algebra
for x,p,d in [(3,0.01,0.1),(10,1e-4,0.3)]:
    y=2*x*p**-1.5; s2=(1+d)*4/p**3; b=4/p
    ok("Freedman algebra", abs(y*y/(2*(s2+b*y/3))-x*x/(2*(1+d+2/3*np.sqrt(p)*x)))<1e-9*x*x)
# 7 critical window
for x in [-1.0,0.7]:
    for m in [1e6,1e10,1e14]:
        p=np.sqrt(2/m)+2**-0.25*x*m**-0.75; mu=2/p**2-1/p-1
        print("   window x=%g m=%.0e ratio=%.5f"%(x,m,(m-mu)/(2*p**-1.5)))
# 8 G(inf) variance 4
v=integrate.dblquad(lambda v,u: np.exp(-(u+v)/2)*min(u,v),0,60,0,60)[0]; ok("Var G(inf)=4",abs(v-4)<1e-4,v)

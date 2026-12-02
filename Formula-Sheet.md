# Formula Sheet

## Linear programming
$$\max c^\mathsf Tx\quad\text{s.t. }Ax\leq b,\ x\geq0$$
BFS: choose basis \(B\), \(x_B=B^{-1}b,\ x_N=0\).  
Reduced cost (max convention): \(\bar c_j=c_j-a_j^\mathsf Ty\), \(B^\mathsf Ty=c_B\).

## Duality
Primal max \(Ax\leq b,x\geq0\) ↔ dual min \(A^\mathsf Ty\geq c,y\geq0\).  
Complementary slackness: \(y_i(b_i-a_i^\mathsf Tx)=0\), \(x_j((A^\mathsf Ty)_j-c_j)=0\).

## PERT/CPM
\(t_e=(a+4m+b)/6\), \(\sigma^2=((b-a)/6)^2\).  
\(TF=LS-ES=LF-EF\).  
\(Z=(T-\mu_P)/\sigma_P\).

## Queueing
Little: \(L=\lambda W\).  
M/M/1: \(\rho=\lambda/\mu\), \(W=1/(\mu-\lambda)\), \(W_q=\lambda/[\mu(\mu-\lambda)]\).  
M/G/1: \(W_q=\lambda E[S^2]/[2(1-\rho)]\).

## Inventory
EOQ: \(Q^*=\sqrt{2KD/h}\).  
Deterministic \(ROP=dL\).  
Normal lead-time demand: \(ROP=\mu_{LT}+z\sigma_{LT}\).

## Dynamic programming
\(V_t(s)=\min_{a\in A(s)}\{g_t(s,a)+V_{t+1}(T(s,a))\}\).

## Nonlinear programming
Steepest descent: \(x_{k+1}=x_k-\alpha_k\nabla f(x_k)\).  
KKT: stationarity, primal feasibility, dual feasibility, complementary slackness.

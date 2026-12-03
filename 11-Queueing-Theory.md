# 11. Queueing Theory

Queueing models analyse arrivals, service, waiting, capacity and congestion. Little's law: \(L=\lambda W\). For M/M/1, stability requires λ<μ; utilisation ρ=λ/μ; \(L=ρ/(1−ρ)\), \(L_q=ρ^2/(1−ρ)\), \(W=1/(μ−λ)\), \(W_q=L_q/λ\).

## M/M/1 numerical
A service desk receives 8 customers/hour and serves 10/hour.

| Step | Formula | Result |
|---|---|---:|
| 1 | Utilisation ρ=8/10 | 0.8 |
| 2 | Stability | 0.8<1, stable |
| 3 | L=ρ/(1−ρ) | 4 customers |
| 4 | Lq=ρ²/(1−ρ) | 3.2 customers |
| 5 | W=L/λ | 0.5 h = 30 min |
| 6 | Wq=Lq/λ | 0.4 h = 24 min |
| 7 | Service time=1/μ | 6 min; 24+6=30 min |

M/M/c has multiple parallel servers; M/G/1 allows general service-time distribution; finite-capacity queues model blocking; machine-interference models repair systems. Validate arrival/service assumptions, abandonment, priorities and time-varying demand.

## Questions
1. What happens as ρ approaches 1? **Answer:** Expected queue and waiting time grow sharply.
2. State Little's law. **Answer:** Average number in system equals throughput/arrival rate times average time in system, under steady-state conditions.

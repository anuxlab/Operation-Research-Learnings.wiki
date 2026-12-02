# 09 — Queueing Models

## 9.1 Why queues form

A queue forms when demand for service is temporarily greater than available service capacity. Queueing theory quantifies utilization, waiting, queue length, and service-level trade-offs.

A queue model specifies arrival process, service process, number of servers, system capacity, calling population, and queue discipline.

Kendall notation commonly uses \(A/S/c/K/N/D\): arrival distribution, service distribution, servers, system capacity, population, discipline. M means Markovian/exponential; G means general distribution.

## 9.2 Little's Law

For a stable system in long-run equilibrium:

$$
L=\lambda W,\qquad L_q=\lambda W_q,
$$

where \(L\) is mean number in system, \(\lambda\) throughput/arrival rate, and \(W\) mean time in system.

Little's Law is broadly applicable under appropriate stability and measurement conditions; it does not require Poisson arrivals.

## 9.3 M/M/1 queue

Assumptions: Poisson arrivals rate \(\lambda\), exponential service rate \(\mu\), one server, infinite capacity/population, FCFS, and \(\lambda<\mu\).

Utilization:

$$
\rho=\frac{\lambda}{\mu}<1.
$$

Steady-state probabilities:

$$
P_n=(1-\rho)\rho^n,\quad P_0=1-\rho.
$$

Performance:

$$
L=\frac{\rho}{1-\rho}=\frac{\lambda}{\mu-\lambda},
\quad L_q=\frac{\rho^2}{1-\rho},
$$

$$
W=\frac{1}{\mu-\lambda},\quad
W_q=\frac{\lambda}{\mu(\mu-\lambda)}.
$$

![M/M/1 waiting curve](images/mm1-waiting.png)

**Numerical:** \(\lambda=8\) customers/hour, \(\mu=10\) customers/hour. Then \(\rho=0.8\), \(L=4\), \(L_q=3.2\), \(W=0.5\) hour, \(W_q=0.4\) hour.

## 9.4 M/M/c queue

For \(c\) identical servers, each with rate \(\mu\), stability requires \(\lambda<c\mu\). Define \(a=\lambda/\mu\), \(\rho=\lambda/(c\mu)\).

$$
P_0=\left[
\sum_{n=0}^{c-1}\frac{a^n}{n!}
+\frac{a^c}{c!(1-\rho)}
\right]^{-1}.
$$

Probability an arrival waits (Erlang C):

$$
P(\text{wait})=\frac{a^c}{c!(1-\rho)}P_0.
$$

Then \(L_q=P(\text{wait})\rho/(1-\rho)\), \(W_q=L_q/\lambda\), and \(W=W_q+1/\mu\).

## 9.5 Finite-capacity and machine interference

In finite-capacity systems, arrivals may be blocked when the system is full. For an M/M/1/K system, states are 0…K and birth-death balance yields:

$$
P_n=\frac{(1-\rho)\rho^n}{1-\rho^{K+1}},\quad \rho\ne1.
$$

Effective throughput is \(\lambda_e=\lambda(1-P_K)\).

Machine interference occurs when a finite population of machines shares a repair person/team. Failures are not independent Poisson arrivals at a constant rate because the number of operating machines changes with the number failed. Finite-source queueing tables or birth-death models are used.

## 9.6 M/G/1

For Poisson arrivals and general service time \(S\), with \(\rho=\lambda E[S]<1\), the Pollaczek–Khinchine formula gives

$$
W_q=\frac{\lambda E[S^2]}{2(1-\rho)}.
$$

Then \(L_q=\lambda W_q\), \(W=W_q+E[S]\). Service-time variability matters through \(E[S^2]\), not just the mean.

## Questions and solutions

**Q1. An M/M/1 queue has \(\lambda=6\)/hour and \(\mu=9\)/hour. Find utilization and mean system time.**  
**Solution:** \(\rho=6/9=2/3\). \(W=1/(9-6)=1/3\) hour = 20 minutes.

**Q2. What happens as \(\rho\to1\) in M/M/1?**  
**Answer:** Expected queue length and waiting time grow without bound; the system approaches instability.

**Q3. If \(L=12\) and throughput is 4 jobs/hour, find \(W\).**  
**Solution:** Little's Law gives \(W=L/\lambda=3\) hours.

**Q4. Why is M/G/1 more general than M/M/1?**  
**Answer:** It allows a general service-time distribution rather than requiring exponential service times.

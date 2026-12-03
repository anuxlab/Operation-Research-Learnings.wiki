# 09. Project Management: CPM, PERT and Scheduling

CPM assumes deterministic durations; PERT uses optimistic a, most likely m and pessimistic b estimates: expected duration \(t_e=(a+4m+b)/6\), variance \(((b-a)/6)^2\).

## Critical-path numerical
Activities: A(3) starts; B(4) after A; C(2) after A; D(5) after B; E(6) after C; F(2) after D and E.

| Activity | ES | EF | LS | LF | Float |
|---|---:|---:|---:|---:|---:|
| A | 0 | 3 | 0 | 3 | 0 |
| B | 3 | 7 | 3 | 7 | 0 |
| C | 3 | 5 | 4 | 6 | 1 |
| D | 7 | 12 | 7 | 12 | 0 |
| E | 5 | 11 | 6 | 12 | 1 |
| F | 12 | 14 | 12 | 14 | 0 |

Forward pass: EF=ES+duration; successor ES is maximum predecessor EF. Backward pass: LS=LF−duration; predecessor LF is minimum successor LS. Critical path A–B–D–F; duration 14 days. Further topics: crashing, resource-constrained project scheduling, job-shop/flow-shop scheduling and dependency structure matrix (DSM).

## Questions
1. What does zero total float mean? **Answer:** Delaying that activity delays project completion, under the CPM schedule.
2. What does PERT variance quantify? **Answer:** Duration uncertainty under its three-point approximation.

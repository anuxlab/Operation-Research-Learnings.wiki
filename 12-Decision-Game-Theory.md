# 12. Decision Analysis and Game Theory

Under risk, use probabilities and expected values; under uncertainty, criteria include maximax, maximin, minimax regret, Laplace and Hurwicz. Decision trees represent sequential decisions and uncertain events. Value of information measures the value of better information.

## EMV and EVPI numerical
Payoffs in ₹ lakh: small plant earns 40 under high demand and 25 under low; large plant earns 70 under high and loses 10 under low. Probabilities are 0.6 and 0.4.

| Step | Small plant | Large plant |
|---|---:|---:|
| 1 | 0.6×40+0.4×25 | 0.6×70+0.4×(−10) |
| 2 | 34 | 38 |
| 3 | Choose | Large plant, EMV=38 |
| 4 | Perfect-information value | 0.6×70+0.4×25=52 |
| 5 | EVPI | 52−38=₹14 lakh |

## Two-person zero-sum game
Row payoff matrix \([[3,1],[0,2]]\). Let row play row 1 with probability p. Expected payoffs against columns are 3p and 2−p. Equalise: 3p=2−p ⇒ p=1/2; game value=1.5. Let column choose column 1 with probability q; row payoffs are 1+2q and 2−2q. Equalise: q=1/4. Mixed strategies: row (1/2,1/2), column (1/4,3/4).

## Questions
1. What is EVPI? **Answer:** Expected value with perfect information minus the best expected value without it.
2. When is a saddle point present? **Answer:** When maximin equals minimax; pure strategies are optimal.

# 05. Transportation and Assignment Models

Transportation minimises shipment cost subject to supply and demand. Assignment is a special case with unit supply and demand, often solved by the Hungarian algorithm.

## Transportation numerical
Plant supplies are 40 and 60; warehouse demands 20,50,30. Costs per unit: P1→(W1,W2,W3)=(4,6,8); P2→(5,3,7).

| Step | Allocation | Remaining supply | Remaining demand |
|---|---|---|---|
| 1 | P2→W2=50 | (40,10) | (20,0,30) |
| 2 | P1→W1=20 | (20,10) | (0,0,30) |
| 3 | P2→W3=10 | (20,0) | (0,0,20) |
| 4 | P1→W3=20 | (0,0) | (0,0,0) |

Cost=50×3+20×4+10×7+20×8=₹460. This is a feasible allocation, not an optimality proof; use MODI or stepping-stone reduced costs to certify optimality.

## Assignment numerical
Cost matrix rows T1,T2,T3 and columns J1,J2,J3: (9,2,7),(6,4,3),(5,8,1). Enumerating the six assignments gives minimum T1→J2, T2→J1, T3→J3 with cost 2+6+1=9.

## Questions
1. What if total supply exceeds demand? **Answer:** Add a dummy demand node if unused supply is allowed, with an appropriate cost/penalty.
2. Why is a feasible transportation plan not necessarily optimal? **Answer:** Other reallocations may reduce total cost.

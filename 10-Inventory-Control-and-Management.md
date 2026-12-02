# 10 — Inventory Control and Management

## 10.1 Role of inventory

Inventory decouples supply and demand across time and stages. It can protect against uncertainty and production interruptions, but it ties up capital and creates storage, obsolescence, shrinkage, and service risks.

Common categories:
- cycle stock: inventory from ordering/production in batches;
- safety stock: buffer against uncertainty;
- pipeline stock: goods in transit;
- anticipation stock: built ahead of predictable peaks.

## 10.2 Economic Order Quantity (EOQ)

Assumptions: constant known demand \(D\), fixed order cost \(K\), annual holding cost \(h\) per unit, instantaneous replenishment, no shortages, and constant unit price.

Annual relevant cost:

$$
TC(Q)=\frac{KD}{Q}+\frac{hQ}{2}.
$$

Differentiate and set to zero:

$$
\frac{dTC}{dQ}=-\frac{KD}{Q^2}+\frac h2=0
\quad\Rightarrow\quad
Q^*=\sqrt{\frac{2KD}{h}}.
$$

At the optimum, annual ordering cost equals annual cycle-stock holding cost.

![EOQ total cost curve](images/eoq-cost.png)

**Numerical:** \(D=12{,}000\) units/year, \(K=₹500\)/order, \(h=₹20\)/unit/year.

$$
Q^*=\sqrt{\frac{2(500)(12000)}{20}}\approx775\text{ units}.
$$

Approximate orders/year \(=12000/775\approx15.5\).

## 10.3 Reorder point and safety stock

For deterministic lead time \(L\), reorder point \(ROP=dL\), where \(d\) is demand per time unit.

If demand during lead time is random with mean \(\mu_{LT}\) and standard deviation \(\sigma_{LT}\), a normal approximation gives

$$
ROP=\mu_{LT}+z_\alpha\sigma_{LT},
$$

where \(z_\alpha\) corresponds to the target cycle-service probability. This assumes a suitable distributional approximation and stable parameter estimates.

For independent daily demand with mean \(\mu_d\), standard deviation \(\sigma_d\), and fixed lead time \(L\):

$$
\mu_{LT}=L\mu_d,\qquad \sigma_{LT}=\sqrt L\,\sigma_d.
$$

If lead time is also random, its variance contributes and a different expression is required.

## 10.4 Continuous vs periodic review

- **Continuous review (Q-system):** monitor inventory position continuously; order fixed quantity \(Q\) when position reaches ROP.
- **Periodic review (P-system):** review every \(T\) time units; order enough to raise inventory position to a target level. Protection period includes review interval plus lead time.

Inventory position = on-hand + on-order − backorders.

## 10.5 Multi-product and multi-echelon systems

Multi-product models may share budget, storage, truck, or supplier capacity. Multi-echelon systems include suppliers, central warehouses, regional distribution centres, and retailers. Decisions interact because upstream stock can buffer downstream demand.

Important concepts:
- base-stock policies;
- echelon inventory;
- risk pooling;
- lead-time demand;
- service-level allocation;
- transshipment and lateral replenishment.

## 10.6 Stochastic inventory and practice

- **Newsvendor:** balance underage and overage costs for a single selling period.
- **(Q,r) policy:** order quantity \(Q\) at reorder point \(r\).
- **JIT:** reduce buffers through reliable flow and supplier coordination; not “zero inventory at any cost”.
- **VMI:** supplier participates in replenishment decisions using shared inventory/demand data.
- **ABC analysis:** classify items by annual consumption value; it is a prioritization tool, not a complete inventory policy.

## Questions and solutions

**Q1. Derive EOQ.**  
**Solution:** Minimize \(KD/Q+hQ/2\); derivative zero gives \(Q^*=\sqrt{2KD/h}\), and the second derivative \(2KD/Q^3>0\) confirms a minimum.

**Q2. Daily demand is 40 units, lead time 5 days, no uncertainty. Find ROP.**  
**Solution:** \(ROP=40(5)=200\) units.

**Q3. Mean lead-time demand is 300, standard deviation 25, target service factor \(z=1.645\). Find ROP.**  
**Solution:** \(300+1.645(25)=341.125\), round up to 342 units.

**Q4. What is the difference between cycle stock and safety stock?**  
**Answer:** Cycle stock arises from ordering in batches; safety stock protects against demand/lead-time uncertainty.

**Q5. Why can local inventory minimization increase total supply-chain cost?**  
**Answer:** It can shift buffers upstream/downstream, increase transport frequency, cause stockouts, or amplify variability. Decisions should consider the full network.

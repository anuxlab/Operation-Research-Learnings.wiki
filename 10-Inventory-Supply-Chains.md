# 10. Inventory and Supply Chains

Inventory balances ordering/setup, holding, shortage, service, lead-time and perishability costs. Types include cycle, safety, pipeline, anticipation and decoupling stock. Supply-chain decisions span procurement, production, storage and distribution.

## EOQ classroom numerical
Annual demand D=12,000 units, order cost S=₹500/order, annual holding cost H=₹20/unit/year.

| Step | Calculation | Result |
|---|---|---:|
| 1 | EOQ formula | \(Q^*=\sqrt{2DS/H}\) |
| 2 | Substitute | \(\sqrt{2×12000×500/20}\) |
| 3 | Simplify | \(\sqrt{600000}\) |
| 4 | Optimal lot | 774.6 ≈ 775 units |
| 5 | Orders/year | 12000/774.6 ≈15.49 |
| 6 | Ordering cost | DS/Q ≈₹7,746 |
| 7 | Holding cost | HQ/2 ≈₹7,746 |

Relevant annual cost ≈₹15,492, excluding purchase cost. Reorder point = expected lead-time demand + safety stock. If daily demand is 40 and deterministic lead time 5 days, ROP=200 units. With uncertainty, estimate lead-time demand distribution and choose a service-level quantile.

## Questions
1. What does JIT aim to reduce? **Answer:** Excess inventory and associated waste, while requiring reliable processes and suppliers.
2. What is bullwhip effect? **Answer:** Demand variability amplifies upstream in a supply chain.

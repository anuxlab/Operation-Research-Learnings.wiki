# Chapter 01 — Foundations of Operations Research

> **Learning objective:** By the end of this chapter, a reader should be able to translate a practical decision problem into decision variables, an objective function, and constraints; solve small models by hand; and explain what the numerical answer means operationally.

**How to study this chapter:** Follow each worked example with paper and pencil. Do not jump to the boxed answer. The important skill is not memorising a formula; it is identifying what each number represents and why each constraint is required.

## 1. A decision problem before it becomes mathematics

Operations Research (OR) is the disciplined use of mathematical models, data, and computational methods to support decisions when resources are limited and multiple choices compete. Typical decisions include how much to produce, which route to select, how many staff to schedule, how much inventory to hold, or which projects to fund.

A manager rarely asks, “Please solve a linear program.” The manager asks something operational:

- We have limited machine hours. Which products should we make?
- Demand is uncertain. How much stock should we order?
- Several delivery vehicles are available. Which customer should each vehicle serve?
- A service desk has long queues. How many counters should operate?

The OR analyst turns that narrative into a model that makes assumptions explicit and allows alternatives to be compared consistently.

![OR decision modelling cycle](images/or-decision-cycle.svg)

### 1.1 The modelling cycle

```mermaid
flowchart TD
 A[Operational situation] --> B[Define decision and scope]
 B --> C[Identify decision variables]
 C --> D[Build objective function]
 D --> E[Translate limits into constraints]
 E --> F[Check units and assumptions]
 F --> G[Solve the model]
 G --> H[Validate with domain experts]
 H --> I{Useful and feasible?}
 I -- No --> B
 I -- Yes --> J[Implement and monitor]
```

A model is an abstraction, not a perfect copy of reality. A useful model retains the details that can change the decision and deliberately omits details that do not materially affect it.

## 2. Four building blocks of a mathematical model

| Building block | Meaning | Typical question |
|---|---|---|
| Decision variables | Unknown quantities controlled by the decision-maker | How many units should be produced? |
| Objective function | A measurable quantity to maximise or minimise | What is the total profit or cost? |
| Constraints | Limits or requirements that decisions must satisfy | Are machine hours, labour, and demand respected? |
| Parameters | Known input values for the model | What is the profit per unit or available capacity? |

### 2.1 Decision variables

Decision variables must be defined with units and a clear index where needed. For example:

- \(x_1\): number of tables produced per week (tables/week)
- \(x_2\): number of chairs produced per week (chairs/week)
- \(y_{ij}\): quantity shipped from factory \(i\) to warehouse \(j\) (units)

A frequent modelling mistake is to define a variable too vaguely. “Production” is not enough: specify the product, time period, and unit.

### 2.2 Objective function

If a product earns ₹500 contribution per unit and another earns ₹300, total contribution is

\[
\max Z = 500x_1 + 300x_2.
\]

The coefficients must have compatible units. Here, each coefficient is rupees per unit and each variable is units, so \(Z\) is rupees.

### 2.3 Constraints

If each unit of product 1 consumes 2 machine-hours and each unit of product 2 consumes 1 machine-hour, while 100 machine-hours are available, then

\[
2x_1+x_2\leq 100.
\]

The inequality direction matters. “At most 100 hours” means \(\leq\); “at least 100 units” means \(\geq\); “exactly 100 units” means equality.

### 2.4 Non-negativity and integrality

Production quantities cannot be negative:

\[
x_1,x_2\geq 0.
\]

If products are indivisible, the model may also require integer variables:

\[
x_1,x_2\in\mathbb{Z}_{\geq 0}.
\]

Do not add integer restrictions automatically. If the variables represent thousands of litres, fractional values may be perfectly meaningful. If they represent trucks or employees, integrality is usually essential.

## 3. Worked Numerical 1 — Product mix with two scarce resources

**Problem.** A small workshop manufactures desks and chairs. Each desk earns a contribution of ₹500 and each chair earns ₹300. A desk requires 4 carpentry hours and 2 finishing hours. A chair requires 3 carpentry hours and 1 finishing hour. Each week, 240 carpentry hours and 100 finishing hours are available. Determine the production quantities that maximise weekly contribution. Assume products can be produced fractionally for this introductory LP exercise.

### Step 1 — Define the decision variables

Let

\[
x=\text{desks produced per week},\qquad y=\text{chairs produced per week}.
\]

### Step 2 — Write the objective function

Contribution from desks = \(500x\). Contribution from chairs = \(300y\).

Therefore,

\[
\boxed{\max Z=500x+300y.}
\]

### Step 3 — Translate carpentry capacity

Each desk consumes 4 hours and each chair consumes 3 hours. Total use cannot exceed 240 hours:

\[
\boxed{4x+3y\leq 240.}
\]

### Step 4 — Translate finishing capacity

Each desk consumes 2 hours and each chair consumes 1 hour. Total use cannot exceed 100 hours:

\[
\boxed{2x+y\leq 100.}
\]

### Step 5 — Add non-negativity

\[
x\geq0,\qquad y\geq0.
\]

The complete model is

\[
\begin{aligned}
\max\quad & Z=500x+300y\\
\text{s.t.}\quad &4x+3y\leq240\\
&2x+y\leq100\\
&x,y\geq0.
\end{aligned}
\]

### Step 6 — Find the corner points

For a two-variable linear program, if an optimum exists, at least one optimal solution occurs at a corner point of the feasible polygon.

**Axis intercepts:**

- On the \(x\)-axis, set \(y=0\). The constraints give \(4x\leq240\) and \(2x\leq100\), hence \(x\leq60\) and \(x\leq50\). The feasible endpoint is \((50,0)\).
- On the \(y\)-axis, set \(x=0\). The constraints give \(3y\leq240\) and \(y\leq100\), hence \(y\leq80\) and \(y\leq100\). The feasible endpoint is \((0,80)\).
- The origin \((0,0)\) is also feasible.

**Intersection of the two resource boundaries:**

\[
4x+3y=240\tag{1}
\]
\[
2x+y=100\tag{2}
\]

Multiply equation (2) by 3:

\[
6x+3y=300\tag{3}
\]

Subtract equation (1) from equation (3):

\[
(6x-4x)+(3y-3y)=300-240
\]
\[
2x=60\quad\Rightarrow\quad \boxed{x=30}.
\]

Substitute \(x=30\) into equation (2):

\[
2(30)+y=100\Rightarrow60+y=100\Rightarrow\boxed{y=40}.
\]

The intersection is \((30,40)\). It satisfies both constraints at equality.

### Step 7 — Evaluate the objective at every feasible corner

| Corner point \((x,y)\) | Calculation | Contribution \(Z\) |
|---|---:|---:|
| \((0,0)\) | \(500(0)+300(0)\) | ₹0 |
| \((50,0)\) | \(500(50)+300(0)\) | ₹25,000 |
| \((30,40)\) | \(500(30)+300(40)\) | ₹27,000 |
| \((0,80)\) | \(500(0)+300(80)\) | ₹24,000 |

<figure>
<img src="images/product-mix-feasible-region.svg" alt="Feasible region and objective comparison for the desk and chair product mix" width="760" />
<figcaption>Figure 1. Feasible region; the intersection (30, 40) gives the highest contribution among the corner points.</figcaption>
</figure>

### Step 8 — Interpret the answer operationally

The best LP production plan is **30 desks and 40 chairs per week**, giving a contribution of **₹27,000 per week**.

Resource check:

- Carpentry: \(4(30)+3(40)=120+120=240\) hours — all 240 hours are used.
- Finishing: \(2(30)+40=60+40=100\) hours — all 100 hours are used.

Both resources are binding. There is no unused capacity in either department at this solution.

**Important practical note:** If desks and chairs must be whole units, the solution is already integral, so no rounding is needed. In other examples, simply rounding an LP answer may violate constraints or lose optimality; an integer programming model may be required.

## 4. Worked Numerical 2 — A minimum-requirement diet model

**Problem.** A meal-planning unit chooses between food A and food B. One serving of A costs ₹40 and supplies 3 units of nutrient P and 1 unit of nutrient Q. One serving of B costs ₹30 and supplies 1 unit of P and 2 units of Q. The meal must supply at least 12 units of P and 8 units of Q. Find the least-cost combination, allowing fractional servings.

### Step 1 — Variables and objective

Let \(x\) and \(y\) be servings of foods A and B.

\[
\min C=40x+30y.
\]

### Step 2 — Nutrient constraints

Nutrient P requirement:

\[
3x+y\geq12.
\]

Nutrient Q requirement:

\[
x+2y\geq8.
\]

Also, \(x,y\geq0\).

### Step 3 — Solve the intersection

At the intersection, both minimum requirements are met exactly:

\[
3x+y=12\tag{1}\qquad x+2y=8\tag{2}
\]

From equation (1), \(y=12-3x\). Substitute into equation (2):

\[
x+2(12-3x)=8
\]
\[
x+24-6x=8
\]
\[-5x=-16\Rightarrow\boxed{x=3.2}.
\]

Then

\[
y=12-3(3.2)=12-9.6=\boxed{2.4}.
\]

### Step 4 — Calculate cost

\[
C=40(3.2)+30(2.4)=128+72=\boxed{₹200}.
\]

### Step 5 — Verify nutrient totals

- P: \(3(3.2)+2.4=9.6+2.4=12\) units.
- Q: \(3.2+2(2.4)=3.2+4.8=8\) units.

The plan exactly meets both requirements and costs ₹200. To establish optimality, compare the feasible extreme points (including axis intersections) or use the graphical/LP optimality argument. Here the cost lines have slope \(-40/30=-4/3\), while the two constraint boundaries have slopes \(-3\) and \(-1/2\); the intersection is the least-cost feasible corner.

**Interpretation:** Compare the relevant feasible boundary corner points: on the x-axis, the least feasible point is (8, 0), costing ₹320; on the y-axis, the least feasible point is (0, 12), costing ₹360; the intersection (3.2, 2.4) costs ₹200. Since the feasible region lies on or above both requirement lines in the first quadrant and the cost coefficients are positive, moving farther into the feasible region cannot reduce cost. Thus the intersection is the least-cost solution. Real diet design would need additional nutritional, safety, preference, and whole-serving constraints.

## 5. Worked Numerical 3 — Detecting a modelling error before solving

**Problem.** A factory makes two products. Product X earns ₹80 per unit and uses 2 kg of raw material. Product Y earns ₹60 per unit and uses 1 kg. The factory has 100 kg available. A contract requires at least 20 units of Y. Write the model and explain why a proposed plan \((x,y)=(50,0)\) is invalid.

### Step 1 — Define variables

\(x\) = units of X; \(y\) = units of Y.

### Step 2 — Objective

\[
\max Z=80x+60y.
\]

### Step 3 — Constraints

Raw material:

\[
2x+y\leq100.
\]

Contractual minimum:

\[
y\geq20.
\]

Non-negativity:

\[
x,y\geq0.
\]

### Step 4 — Test the proposed plan

For \((50,0)\), raw-material use is \(2(50)+0=100\) kg, so the material constraint is satisfied. But the contract requires \(y\geq20\), while the plan has \(y=0\). Therefore, the plan is **infeasible**, even though it uses the raw material perfectly.

### Step 5 — Construct one feasible alternative

Choose \(y=20\). The material constraint becomes

\[
2x+20\leq100\Rightarrow2x\leq80\Rightarrow x\leq40.
\]

For example, \((x,y)=(40,20)\) is feasible and earns

\[
Z=80(40)+60(20)=3200+1200=₹4400.
\]

This is only a feasible plan, not yet a proof of optimality. The distinction matters: **feasibility means all rules are obeyed; optimality means no feasible plan gives a better objective value.**

## 6. How to read a feasible-region diagram

![Feasible region concept](images/feasible-region-guide.svg)

1. Each linear inequality defines a half-plane.
2. The feasible region is the intersection of all half-planes and non-negativity conditions.
3. A point outside even one required half-plane is infeasible.
4. Parallel objective-function lines represent equal objective values.
5. Move the objective line in the improving direction until it last touches the feasible region. For a bounded two-variable LP, this occurs at a corner or along an optimal edge.

## 7. Common modelling errors and how to catch them

| Error | Why it is wrong | Quick check |
|---|---|---|
| Reversing \(\leq\) and \(\geq\) | Changes capacity into a minimum, or vice versa | Translate the words “at most”, “at least”, “exactly” first |
| Omitting non-negativity | Allows physically impossible negative production | Ask whether negative values have meaning |
| Mixing units | Adds incompatible quantities | Write units beside every coefficient and variable |
| Maximising revenue when contribution is required | Ignores variable costs | Confirm the business objective with the decision-maker |
| Treating a feasible point as optimal | Constraint satisfaction alone does not prove best value | Compare all relevant extreme points or use a solver certificate |
| Rounding fractional decisions blindly | May break feasibility or optimality | Decide whether variables must be integer before solving |

## 8. Practice set — with complete answers

### Question 1 — Formulate a production model

A bakery produces cakes and bread. Each cake contributes ₹120 and each bread contributes ₹40. A cake needs 2 oven-hours and 1 labour-hour; a bread needs 1 oven-hour and 2 labour-hours. The bakery has 40 oven-hours and 50 labour-hours. Formulate the LP.

**Answer, step by step**

Let \(x\) = cakes and \(y\) = bread loaves produced in the planning period.

Contribution to maximise:

\[
Z=120x+40y.
\]

Oven capacity: each cake uses 2 hours and each loaf uses 1 hour:

\[
2x+y\leq40.
\]

Labour capacity: each cake uses 1 hour and each loaf uses 2 hours:

\[
x+2y\leq50.
\]

Non-negativity:

\[
x,y\geq0.
\]

That is the complete model. The question asks for formulation, not the optimal production plan; solving it would be a separate task.

### Question 2 — Find and compare corner points

Maximise \(Z=6x+5y\), subject to \(x+y\leq8\), \(2x+y\leq10\), and \(x,y\geq0\).

**Answer, step by step**

**(a) Origin:** \((0,0)\), with \(Z=0\).

**(b) Feasible x-axis endpoint:** set \(y=0\). Then \(x\leq8\) and \(2x\leq10\), so \(x\leq5\). Endpoint: \((5,0)\), with \(Z=6(5)=30\).

**(c) Feasible y-axis endpoint:** set \(x=0\). Then \(y\leq8\) and \(y\leq10\), so endpoint \((0,8)\), with \(Z=5(8)=40\).

**(d) Intersection:**

\[
x+y=8,\qquad2x+y=10.
\]

Subtract the first equation from the second: \(x=2\). Then \(y=8-2=6\). The point is \((2,6)\), and \(Z=6(2)+5(6)=12+30=42\).

**Comparison:**

| Corner | Objective value |
|---|---:|
| (0,0) | 0 |
| (5,0) | 30 |
| (0,8) | 40 |
| (2,6) | **42** |

Therefore the optimal solution is \(\boxed{x=2,y=6,Z_{\max}=42}\).

### Question 3 — Check feasibility

A plan uses 18 machine-hours and 25 labour-hours. Available capacity is 20 machine-hours and 24 labour-hours. Is it feasible?

**Answer:** Machine use satisfies \(18\leq20\), leaving 2 hours. Labour use violates \(25\leq24\) by 1 hour. Since every constraint must be satisfied, the plan is infeasible. One violated constraint is sufficient to reject a plan.

### Question 4 — Explain binding and slack constraints numerically

A plan uses 72 of 90 available machine-hours and 40 of 40 available labour-hours. Find the slack in each resource and identify the binding constraint.

**Answer:** Machine slack = \(90-72=18\) hours, so the machine constraint is non-binding. Labour slack = \(40-40=0\), so the labour constraint is binding. A binding constraint is exactly tight at the solution; it does not automatically mean that increasing its capacity will improve the objective by a particular amount—that requires sensitivity/dual analysis.

## 9. Mini case study — allocating a student project team's time

A student team has 30 hours this week. It can spend time on implementation tasks (I) and evaluation tasks (E). Each implementation hour is expected to earn 5 project points and each evaluation hour 4 points. At least 6 hours must be spent on evaluation to satisfy the review plan. The team can spend no more than 18 hours on implementation because test infrastructure is shared.

Model:

\[
\max P=5I+4E
\]

subject to

\[
I+E\leq30,\quad E\geq6,\quad I\leq18,\quad I,E\geq0.
\]

Because implementation has the larger point rate, a sensible optimum uses the maximum allowed implementation time and allocates the remaining total time to evaluation: \(I=18,E=12\). The score is

\[
P=5(18)+4(12)=90+48=\boxed{138\text{ points}}.
\]

Check: total time \(18+12=30\), evaluation minimum \(12\geq6\), implementation cap \(18\leq18\). All constraints hold. This small example illustrates how operational rules become model constraints.

## 10. Chapter summary — what you should now be able to do

- Identify the controllable decisions and define variables with units.
- Express the goal as a measurable objective function.
- Translate capacity, demand, contractual, and policy rules into inequalities.
- Check whether a proposed plan is feasible.
- For a small two-variable LP, find corner points and compare objective values.
- Explain the operational meaning of the solution, including resource usage and slack.

## 11. Further reading

- [Introduction to Operations Research — Hillier and Lieberman, McGraw Hill](https://www.mheducation.com/highered/product/introduction-operations-research-hillier-lieberman/M9781260575873.html)
- [Operations Research: An Introduction — Hamdy A. Taha, Pearson](https://www.pearson.com/en-us/subject-catalog/p/operations-research-an-introduction/P200000003236)
- [INFORMS — Operations Research & Analytics](https://www.informs.org/Explore/Operations-Research-Analytics)
- [MIT OpenCourseWare — Optimization Methods in Management Science](https://ocw.mit.edu/)

---

**Next chapter:** Mathematical Modelling — translating word problems into decision variables, objectives, constraints, and assumptions, including multi-period and indexed models.

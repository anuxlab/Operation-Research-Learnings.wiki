# 19. Forecasting, Analytics and Decision Support

Forecasts feed decisions such as inventory, workforce, capacity and routing. Methods include moving averages, exponential smoothing, regression, ARIMA/SARIMA, state-space and machine learning. A decision support system combines data, models, interface and governance; it should expose assumptions and record overrides.

## Moving-average numerical
Observed demand is 100, 120 and 110 units. A three-period moving-average forecast is (100+120+110)/3=110 units. Absolute errors on a holdout set can be summarised by MAE; RMSE penalises large errors. MAPE is unstable when actual values are zero or near zero.

Use time-aware train/validation/test splits; random splitting can leak future information. Evaluate forecasts at the horizon and aggregation level used by the decision.

## Questions
1. Why is a forecast not a decision? **Answer:** The action also depends on costs, capacity, service goals and constraints.
2. What is forecast bias? **Answer:** A systematic tendency to over- or under-predict.

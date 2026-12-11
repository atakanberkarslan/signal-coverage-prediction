# Signal Coverage Prediction with Machine Learning

Predicting 4G/LTE signal strength (RSRP) on a map of Cork, Ireland, from a public measurement dataset (121,500 samples, Raca et al.). Team project.

![Predicted coverage map](coverage-map.png)

## My part
- Data preprocessing
- Testing machine learning models and ordinary kriging in MATLAB

## Result
The final Random Forest model achieved 19% lower RMSE than ordinary kriging. Data was split randomly, so nearby measurements can appear in both training and test sets; performance in unmeasured areas may be lower.

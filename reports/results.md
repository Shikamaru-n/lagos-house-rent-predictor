# Model results

Written by `python src/train.py`. Don't edit by hand.

Rows after step 2 cleaning, untrimmed: 9,454.
Dev set: 7,563. Holdout: 1,891 (20%, random_state=42).

Chosen model: `pipeline_rf_floor`, trim k = 1.5.
It has the lowest mean CV median absolute % error over all listings.

## 5-fold CV on the dev set

Mean ± std over folds, each model at its own best trim k.
The trim is applied to each fold's training part only.
Scores are on the untrimmed validation part.

| model | trim_k | segment | R2 | R2 (log) | MAE (₦) | MdAPE % |
|---|---|---|---|---|---|---|
| pipeline_rf_floor | 1.5 | all | 0.160 ± 0.120 | 0.728 ± 0.013 | 1,185,958 ± 211,736 | 25.6 ± 0.7 |
| pipeline_rf | 1.5 | all | 0.156 ± 0.122 | 0.727 ± 0.012 | 1,187,875 ± 213,601 | 25.6 ± 0.7 |
| pipeline_lgbm_floor | 1.5 | all | 0.164 ± 0.121 | 0.739 ± 0.015 | 1,170,095 ± 207,305 | 25.6 ± 0.6 |
| pipeline_lgbm | 1.5 | all | 0.154 ± 0.122 | 0.734 ± 0.018 | 1,177,620 ± 210,429 | 25.7 ± 0.5 |
| old_rf | 1.5 | all | -0.231 ± 0.824 | 0.703 ± 0.014 | 1,289,031 ± 223,206 | 26.4 ± 0.7 |
| baseline_median | none | all | -0.145 ± 0.563 | 0.698 ± 0.007 | 1,302,965 ± 261,116 | 28.6 ± 1.0 |
| pipeline_rf | 1.5 | homes | 0.270 ± 0.196 | 0.781 ± 0.015 | 996,952 ± 212,284 | 24.4 ± 0.7 |
| pipeline_rf_floor | 1.5 | homes | 0.270 ± 0.196 | 0.781 ± 0.015 | 996,607 ± 212,068 | 24.4 ± 0.7 |
| pipeline_lgbm | 1.5 | homes | 0.268 ± 0.194 | 0.782 ± 0.017 | 994,091 ± 207,369 | 24.5 ± 0.4 |
| pipeline_lgbm_floor | 1.5 | homes | 0.268 ± 0.194 | 0.782 ± 0.017 | 994,378 ± 207,730 | 24.5 ± 0.5 |
| old_rf | 1.5 | homes | 0.274 ± 0.195 | 0.774 ± 0.016 | 1,017,154 ± 198,037 | 25.2 ± 0.6 |
| baseline_median | none | homes | 0.240 ± 0.188 | 0.747 ± 0.013 | 1,063,087 ± 217,532 | 26.2 ± 1.7 |
| pipeline_lgbm_floor | 1.5 | commercial | 0.097 ± 0.078 | 0.363 ± 0.021 | 3,685,026 ± 1,868,233 | 57.3 ± 5.5 |
| pipeline_lgbm | 1.5 | commercial | 0.109 ± 0.116 | 0.324 ± 0.034 | 3,814,549 ± 1,941,776 | 58.6 ± 5.2 |
| pipeline_rf_floor | 1.5 | commercial | 0.080 ± 0.114 | 0.264 ± 0.025 | 3,896,182 ± 1,941,297 | 59.3 ± 7.7 |
| baseline_median | none | commercial | -5.583 ± 10.931 | 0.268 ± 0.112 | 4,646,163 ± 1,769,153 | 61.0 ± 3.6 |
| pipeline_rf | 1.5 | commercial | 0.082 ± 0.141 | 0.264 ± 0.046 | 3,924,236 ± 1,920,937 | 63.4 ± 5.4 |
| old_rf | 1.5 | commercial | -7.380 ± 16.134 | 0.076 ± 0.196 | 5,031,921 ± 1,555,923 | 73.6 ± 7.1 |

## Trim k selection

Mean CV median absolute % error over all listings.

| model | k = 1.5 | k = 2 | k = 3 | no trim |
|---|---|---|---|---|
| baseline_median | 28.63 | 28.65 | 28.74 | 28.60 |
| old_rf | 26.36 | 26.93 | 27.17 | 29.92 |
| pipeline_lgbm | 25.70 | 26.08 | 26.07 | 26.73 |
| pipeline_lgbm_floor | 25.62 | 25.92 | 26.06 | 26.53 |
| pipeline_rf | 25.61 | 25.72 | 26.15 | 26.42 |
| pipeline_rf_floor | 25.59 | 25.67 | 26.11 | 26.29 |

## Holdout

Each model at its best k, refit on all dev rows, scored once on the untrimmed holdout.

| model | trim_k | segment | n_test | R2 | R2 (log) | MAE (₦) | MdAPE % |
|---|---|---|---|---|---|---|---|
| pipeline_lgbm_floor | 1.5 | all | 1,891 | 0.187 | 0.718 | 1,067,728 | 25.0 |
| pipeline_lgbm | 1.5 | all | 1,891 | 0.179 | 0.711 | 1,073,989 | 25.1 |
| pipeline_rf_floor | 1.5 | all | 1,891 | 0.194 | 0.715 | 1,071,098 | 25.3 |
| pipeline_rf | 1.5 | all | 1,891 | 0.186 | 0.709 | 1,080,563 | 25.4 |
| old_rf | 1.5 | all | 1,891 | 0.193 | 0.692 | 1,131,412 | 26.4 |
| baseline_median | none | all | 1,891 | 0.177 | 0.685 | 1,140,032 | 27.3 |
| pipeline_lgbm_floor | 1.5 | homes | 1,751 | 0.184 | 0.764 | 953,496 | 23.9 |
| pipeline_rf | 1.5 | homes | 1,751 | 0.180 | 0.763 | 955,490 | 24.0 |
| pipeline_rf_floor | 1.5 | homes | 1,751 | 0.180 | 0.762 | 955,618 | 24.0 |
| pipeline_lgbm | 1.5 | homes | 1,751 | 0.184 | 0.763 | 953,120 | 24.1 |
| baseline_median | none | homes | 1,751 | 0.164 | 0.736 | 1,015,366 | 25.0 |
| old_rf | 1.5 | homes | 1,751 | 0.182 | 0.758 | 988,691 | 25.9 |
| pipeline_rf_floor | 1.5 | commercial | 140 | 0.293 | 0.290 | 2,515,422 | 53.3 |
| pipeline_lgbm | 1.5 | commercial | 140 | 0.097 | 0.245 | 2,585,708 | 55.6 |
| pipeline_lgbm_floor | 1.5 | commercial | 140 | 0.179 | 0.312 | 2,496,447 | 57.6 |
| baseline_median | none | commercial | 140 | 0.266 | 0.230 | 2,699,250 | 60.0 |
| pipeline_rf | 1.5 | commercial | 140 | 0.210 | 0.231 | 2,644,872 | 60.0 |
| old_rf | 1.5 | commercial | 140 | 0.253 | 0.103 | 2,916,447 | 70.7 |

## Price range shown in the app

The app shows the estimate times the 10th and 90th percentile of
out-of-fold log(actual / predicted) for `pipeline_rf_floor` on the dev set.
Homes and commercial listings get separate multipliers.
The multipliers come from dev rows only.
Coverage is the share of untrimmed holdout rents inside the range,
with the model refit on all dev rows.
The target is 80%.

| segment | low x estimate | high x estimate | holdout rows | holdout rents inside range % |
|---|---|---|---|---|
| all | per segment | per segment | 1,891 | 80.6 |
| homes | 0.623 | 1.662 | 1,751 | 80.4 |
| commercial | 0.252 | 3.968 | 140 | 82.9 |

## Notes

R2 is on naira. R2 (log) is on log1p(price).
MdAPE is the median absolute percentage error.
Commercial means office space, shop and commercial property. Homes are the other types.

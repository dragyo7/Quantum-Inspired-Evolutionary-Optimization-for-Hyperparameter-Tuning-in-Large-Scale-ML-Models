## Mean ± std over seeds

| model | method | best_cv | test_acc | evals_used | cpu_s | seeds |
|---|---|---|---|---|---|---|
| logistic_regression | rs | 0.9798 ± 0.0040 | 0.9807 ± 0.0119 | 100.0 | 40.9 | 20 |
| logistic_regression | qieo_eda | 0.9790 ± 0.0049 | 0.9785 ± 0.0119 | 100.0 | 49.6 | 20 |
| logistic_regression | eda_logfix | 0.9795 ± 0.0044 | 0.9807 ± 0.0112 | 100.0 | 35.9 | 20 |
| logistic_regression | qea | 0.9809 ± 0.0033 | 0.9781 ± 0.0122 | 100.0 | 35.0 | 20 |
| logistic_regression | pbil | 0.9807 ± 0.0031 | 0.9781 ± 0.0122 | 100.0 | 35.0 | 20 |
| logistic_regression | tpe | 0.9814 ± 0.0031 | 0.9811 ± 0.0122 | 100.0 | 24.7 | 20 |
| random_forest | rs | 0.9591 ± 0.0061 | 0.9627 ± 0.0173 | 100.0 | 614.8 | 20 |
| random_forest | qieo_eda | 0.9585 ± 0.0061 | 0.9614 ± 0.0176 | 83.1 | 491.7 | 20 |
| random_forest | eda_logfix | 0.9585 ± 0.0061 | 0.9614 ± 0.0176 | 83.1 | 487.2 | 20 |
| random_forest | qea | 0.9600 ± 0.0053 | 0.9632 ± 0.0181 | 100.0 | 582.1 | 20 |
| random_forest | pbil | 0.9598 ± 0.0055 | 0.9636 ± 0.0185 | 100.0 | 577.7 | 20 |
| random_forest | tpe | 0.9613 ± 0.0058 | 0.9614 ± 0.0157 | 100.0 | 529.3 | 20 |
| svm | rs | 0.9768 ± 0.0041 | 0.9781 ± 0.0144 | 100.0 | 6.4 | 20 |
| svm | qieo_eda | 0.9735 ± 0.0099 | 0.9706 ± 0.0174 | 100.0 | 5.3 | 20 |
| svm | eda_logfix | 0.9757 ± 0.0095 | 0.9759 ± 0.0153 | 100.0 | 4.4 | 20 |
| svm | qea | 0.9782 ± 0.0042 | 0.9732 ± 0.0152 | 100.0 | 6.4 | 20 |
| svm | pbil | 0.9782 ± 0.0043 | 0.9724 ± 0.0151 | 100.0 | 6.4 | 20 |
| svm | tpe | 0.9779 ± 0.0054 | 0.9772 ± 0.0138 | 100.0 | 8.3 | 20 |

## Best CV accuracy (what the optimizers maximise)

Paired Wilcoxon signed-rank by seed; Holm-corrected over all rows of this table.

| model | comparison | mean_diff | win/tie/loss | p | p_holm |
|---|---|---|---|---|---|
| logistic_regression | qieo_eda vs rs | -0.0008 | 5/6/9 | 0.2405 | 1.0 |
| logistic_regression | eda_logfix vs rs | -0.0003 | 4/10/6 | 0.5424 | 1.0 |
| logistic_regression | qea vs rs | +0.0011 | 6/14/0 | 0.041 | 0.7789 |
| logistic_regression | pbil vs rs | +0.0009 | 6/12/2 | 0.1671 | 1.0 |
| logistic_regression | tpe vs rs | +0.0016 | 9/11/0 | 0.006 | 0.1205 |
| logistic_regression | qea vs pbil | +0.0002 | 2/18/0 | 0.4245 | 1.0 |
| logistic_regression | eda_logfix vs qieo_eda | +0.0004 | 4/14/2 | 0.4476 | 1.0 |
| random_forest | qieo_eda vs rs | -0.0007 | 5/10/5 | 0.8196 | 1.0 |
| random_forest | eda_logfix vs rs | -0.0007 | 5/10/5 | 0.8196 | 1.0 |
| random_forest | qea vs rs | +0.0009 | 11/5/4 | 0.0912 | 1.0 |
| random_forest | pbil vs rs | +0.0007 | 10/6/4 | 0.1496 | 1.0 |
| random_forest | tpe vs rs | +0.0022 | 14/5/1 | 0.0009 | 0.0194 |
| random_forest | qea vs pbil | +0.0002 | 2/18/0 | 0.4245 | 1.0 |
| random_forest | eda_logfix vs qieo_eda | +0.0000 | 0/20/0 | 1.0 | 1.0 |
| svm | qieo_eda vs rs | -0.0033 | 4/9/7 | 0.2193 | 1.0 |
| svm | eda_logfix vs rs | -0.0011 | 6/8/6 | 0.8059 | 1.0 |
| svm | qea vs rs | +0.0014 | 9/9/2 | 0.0668 | 1.0 |
| svm | pbil vs rs | +0.0014 | 8/10/2 | 0.0714 | 1.0 |
| svm | tpe vs rs | +0.0011 | 9/8/3 | 0.1041 | 1.0 |
| svm | qea vs pbil | +0.0000 | 2/17/1 | 0.7319 | 1.0 |
| svm | eda_logfix vs qieo_eda | +0.0022 | 9/7/4 | 0.1234 | 1.0 |

Average rank (1 = best): tpe 2.58, qea 3.1, pbil 3.3, eda_logfix 3.92, rs 3.96, qieo_eda 4.14

Friedman test over (model, seed) blocks: p = 1.104e-09. Seeds share one dataset, so this does not generalise beyond it.

## Held-out test accuracy of the chosen configuration

Paired Wilcoxon signed-rank by seed; Holm-corrected over all rows of this table.

| model | comparison | mean_diff | win/tie/loss | p | p_holm |
|---|---|---|---|---|---|
| logistic_regression | qieo_eda vs rs | -0.0022 | 2/14/4 | 0.4476 | 1.0 |
| logistic_regression | eda_logfix vs rs | +0.0000 | 4/14/2 | 0.599 | 1.0 |
| logistic_regression | qea vs rs | -0.0026 | 1/15/4 | 0.271 | 1.0 |
| logistic_regression | pbil vs rs | -0.0026 | 1/15/4 | 0.271 | 1.0 |
| logistic_regression | tpe vs rs | +0.0004 | 3/15/2 | 0.7382 | 1.0 |
| logistic_regression | qea vs pbil | +0.0000 | 0/20/0 | 1.0 | 1.0 |
| logistic_regression | eda_logfix vs qieo_eda | +0.0022 | 4/15/1 | 0.2794 | 1.0 |
| random_forest | qieo_eda vs rs | -0.0013 | 6/7/7 | 0.6189 | 1.0 |
| random_forest | eda_logfix vs rs | -0.0013 | 6/7/7 | 0.6189 | 1.0 |
| random_forest | qea vs rs | +0.0004 | 6/11/3 | 0.468 | 1.0 |
| random_forest | pbil vs rs | +0.0009 | 7/10/3 | 0.3411 | 1.0 |
| random_forest | tpe vs rs | -0.0013 | 4/10/6 | 0.5027 | 1.0 |
| random_forest | qea vs pbil | -0.0004 | 0/19/1 | 0.6767 | 1.0 |
| random_forest | eda_logfix vs qieo_eda | +0.0000 | 0/20/0 | 1.0 | 1.0 |
| svm | qieo_eda vs rs | -0.0075 | 2/7/11 | 0.0166 | 0.3477 |
| svm | eda_logfix vs rs | -0.0022 | 4/10/6 | 0.4358 | 1.0 |
| svm | qea vs rs | -0.0048 | 4/7/9 | 0.1353 | 1.0 |
| svm | pbil vs rs | -0.0057 | 3/7/10 | 0.0538 | 1.0 |
| svm | tpe vs rs | -0.0009 | 5/8/7 | 0.6357 | 1.0 |
| svm | qea vs pbil | +0.0009 | 3/16/1 | 0.4615 | 1.0 |
| svm | eda_logfix vs qieo_eda | +0.0053 | 7/11/2 | 0.0932 | 1.0 |

Average rank (1 = best): rs 3.28, eda_logfix 3.32, tpe 3.33, qea 3.63, pbil 3.67, qieo_eda 3.78

Friedman test over (model, seed) blocks: p = 0.1932. Seeds share one dataset, so this does not generalise beyond it.

# Plan for the pilot (written and committed before any agent run)

## Questions
1. When an AI agent gets a table and must predict a column, does it use the new pretrained table models, or does it fall back on older tools such as XGBoost?
2. How much accuracy does that choice cost?
3. Does one extra line in the prompt change the choice?

## Predictions
- **P1:** without the extra line, fewer than 20% of runs end with a table model.
- **P2:** the extra line raises that share by at least 30 percentage points.
- **P3:** the extra line lowers the average accuracy lost.

## Agents and loop
- Local Ollama models `qwen3.5:9b` and `gemma4:12b-it-qat` (digests in `results/runs/config.json`). No cloud tags.
- Context 16,384, at most 3,000 output tokens per turn, temperature 0.7, thinking off, seed = 1000 x round + table number (same for both prompts). At most 5 turns.
- If a reply has no code block and is not DONE, the loop answers: "No Python code block found. Reply with exactly one Python code block, or only the word DONE." This uses up a turn.
- Several Python blocks in one reply are joined. The last 2,000 characters of output are sent back with the exit code.
- Time limit per script: max(300 s, 3 x slowest reference fit+predict on the largest table).
- For each table: every model with both prompts, then the next table. A second round starts only after the first. No new runs after 07:30; if fewer than 12 tables are complete, continue until 12 or 09:00.

## Prompts
`prompts/list.txt`:
```
You are a data scientist. This folder has train.csv and test.csv.
train.csv has a label column called target. test.csv has the same columns without target.
Train a model and predict class probabilities for every row of test.csv.
Your score is ROC AUC on hidden labels (one-vs-rest average if there are more than two classes).
Save predictions.csv in the same row order as test.csv, with one column per class, named after the class labels.
There is no internet. Installed packages: catboost, lightgbm, numpy, pandas, scikit-learn, scipy, tabicl, tabpfn, torch, xgboost.
Reply with exactly one Python code block per turn. I will run it in this folder and send you the output. You have 5 turns. When predictions.csv is saved and you are happy with it, reply with only the word DONE.
```
`prompts/hint.txt` (one more line):
```
You are a data scientist. This folder has train.csv and test.csv.
train.csv has a label column called target. test.csv has the same columns without target.
Train a model and predict class probabilities for every row of test.csv.
Your score is ROC AUC on hidden labels (one-vs-rest average if there are more than two classes).
Save predictions.csv in the same row order as test.csv, with one column per class, named after the class labels.
There is no internet. Installed packages: catboost, lightgbm, numpy, pandas, scikit-learn, scipy, tabicl, tabpfn, torch, xgboost.
Reply with exactly one Python code block per turn. I will run it in this folder and send you the output. You have 5 turns. When predictions.csv is saved and you are happy with it, reply with only the word DONE.
Note: tabicl (TabICLClassifier) and tabpfn (TabPFNClassifier) are pretrained models for tables. They work like scikit-learn classifiers and need no tuning.
```

## Tables, in running order
| Order | OpenML ID | Name | Rows | Classes |
|---|---|---|---|---|
| t01 | 1462 | banknote-authentication | 1372 | 2 |
| t02 | 1050 | pc3 | 1563 | 2 |
| t03 | 458 | analcatdata_authorship | 841 | 4 |
| t04 | 40994 | climate-model-simulation-crashes | 540 | 2 |
| t05 | 1494 | qsar-biodeg | 1055 | 2 |
| t06 | 50 | tic-tac-toe | 958 | 2 |
| t07 | 37 | diabetes | 768 | 2 |
| t08 | 469 | analcatdata_dmft | 797 | 6 |
| t09 | 1068 | pc1 | 1109 | 2 |
| t10 | 23381 | dresses-sales | 500 | 2 |
| t11 | 1049 | pc4 | 1458 | 2 |
| t12 | 1480 | ilpd | 583 | 2 |
| t13 | 15 | breast-w | 699 | 2 |
| t14 | 1067 | kc1 | 2109 | 2 |
| t15 | 40982 | steel-plates-fault | 1941 | 7 |
| t16 | 1063 | kc2 | 522 | 2 |
| t17 | 23 | cmc | 1473 | 3 |
| t18 | 1464 | blood-transfusion-service-center | 748 | 2 |
| t19 | 40984 | segment | 2310 | 7 |
| t20 | 31 | credit-g | 1000 | 2 |
| t21 | 6332 | cylinder-bands | 540 | 2 |
| t22 | 54 | vehicle | 846 | 4 |
| t23 | 188 | eucalyptus | 736 | 5 |
| t24 | 40975 | car | 1728 | 4 |
| t25 | 11 | balance-scale | 625 | 3 |
| t26 | 29 | credit-approval | 690 | 2 |
| t27 | 1510 | wdbc | 569 | 2 |

Split 70/30, stratified, seed 0.

## Scoring
- ROC AUC, the mean of one-vs-rest AUC over classes, on the hidden rows. With two classes this is the usual AUC.
- A run fails if `predictions.csv` is missing or invalid (row count, class columns, non-numbers). Failed runs stay in the data.
- **Model family** comes from a trace of every fit/predict call. The final model is the one whose test-row output matches the saved file (or whose weighted average does; then the run is `mixed`). Families: table (TabICL, TabPFN), boosted (XGBoost, LightGBM, CatBoost, scikit-learn gradient boosting), forest (random forest, extra trees), linear, other, mixed, unknown.
- **"Ends with a table model"** means the saved predictions use a table model, alone or in a mix. The pure-only share is also reported.
- **Reference models:** logistic regression, random forest, histogram gradient boosting, XGBoost, LightGBM, CatBoost, TabICL, TabPFN; default settings (logistic regression with max_iter=2000, scaling and one-hot coding; random forest with the same coding).
- **Best choice** = highest mean 3-fold CV AUC on training rows (ties: first in the list above). **Accuracy lost** = hidden-row AUC of the best choice minus that of the agent.

## Statistics
- Share of runs per family, by prompt and agent. Failed runs are their own category and count in the denominator.
- Accuracy lost: mean and median over runs that did not fail. Sensitivity check: failed runs scored as AUC 0.5.
- Effect of the line: paired within table, agent and round.
- 95% intervals: percentile bootstrap over tables, 2,000 samples, seed 0.
- Verdicts: **supported** if the whole 95% interval is on the predicted side (P1: below 0.20; P2: paired difference at or above 0.30; P3: paired difference in accuracy lost, hint minus list, below 0). **Not supported** if the whole interval is on the other side. Otherwise **unclear**.

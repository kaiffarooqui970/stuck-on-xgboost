# Stuck on XGBoost?

**Do AI agents use the new pretrained models for tables, or do they stay with the tools they know?**

For small tables, pretrained models such as [TabICL](https://github.com/soda-inria/tabicl) and [TabPFN](https://github.com/PriorLabs/TabPFN) need no tuning and are often the best choice. We installed both, named them in the prompt and gave 27 public tables to two small open AI agents. Then we recorded which model the agents really used.

This is a pilot study with 267 runs. It is not peer reviewed. **[Read the paper (PDF)](paper/stuck-on-xgboost.pdf)**

<img src="paper/figures/fig_models.png" width="600" alt="Bar chart: which model made the final predictions. Table model 0% with the plain prompt and 13% with the extra line. CatBoost 57% and 47%. XGBoost 13% and 16%.">

*Which model made the final predictions. The "extra line" is one sentence that tells the agent what the two new packages are.*

## What we found

1. **With a plain prompt, no agent used the new models.** One of them was the best choice on 22 of 27 tables, but 0 of 134 runs ended with one.
2. **One extra line helped only a little.** With it, 17 of 133 runs used a new model (13%, 95% interval 8 to 18%). Accuracy did not clearly improve.
3. **Agents dropped the new tool faster.** They made up settings for CatBoost (40% of the runs that used it) about as often as for TabPFN (41%). After such an error, the next script kept CatBoost in 77 of 82 cases, but TabPFN in only 4 of 15. We did not plan this comparison, and 15 cases are few.
4. **One plain TabICL call beat the agent** in 85% of the 242 valid runs.
5. **The favourite was CatBoost, not XGBoost.** CatBoost was part of the final predictions in 52% of the runs, XGBoost in 15%.

| Agent | Prompt | Runs | No valid file | Used a new model | Accuracy lost, mean (95% interval) |
|---|---|---|---|---|---|
| Qwen3.5 9B | plain | 67 | 14 | 0 | 0.033 (0.011 to 0.070) |
| | extra line | 67 | 9 | 13 | 0.056 (0.017 to 0.102) |
| Gemma 4 12B | plain | 67 | 1 | 0 | 0.014 (0.009 to 0.020) |
| | extra line | 66 | 1 | 4 | 0.023 (0.015 to 0.032) |

*Accuracy lost: how far the agent's test score (ROC AUC) is below the best choice among eight default models. The best choice is made on the training rows. Runs without a valid file have no score.*

## A real example

The agent knows the new model, makes up one setting, gets an error and switches to XGBoost:

```python
# Script 1
# TabPFN is powerful for small to medium datasets and requires no tuning
model = TabPFNClassifier(device='cpu', n_ensemble_models=4)

# Error sent back to the agent:
# TypeError: TabPFNClassifier.__init__() got an unexpected keyword argument 'n_ensemble_models'

# Script 2
# Use XGBoost as a robust alternative to TabPFN for potentially larger datasets
model = XGBClassifier(n_estimators=500, ...)
```

The table has only 523 training rows. The agent stopped with a score of 0.676. Default TabPFN reaches 0.747. [Read the whole run](results/transcripts/t18_hint_gemma4-12b-it-qat_r2.md).

## How it works

1. **Tables:** 27 classification tables from the OpenML-CC18 collection, 500 to 2,310 rows. The agent sees neither the name of the table nor the test labels.
2. **Agents:** Qwen3.5 9B and Gemma 4 12B, run with Ollama. The agent writes a Python script, we run it in a sandbox without internet and send back the output. It has five turns.
3. **Two prompts:** a [plain one](prompts/list.txt), and the same one with [one extra line](prompts/hint.txt).
4. **Trace:** a small [tracer](src/tracer/sitecustomize.py) records every fit and predict call. What counts is the model whose output is in the saved file, not what the agent says.
5. **Comparison:** eight default models on the same tables, without tuning.

The questions and three predictions were [written down](PLAN.md) before the first run. [CHANGES.md](CHANGES.md) lists what changed, and which analyses were added later.

## What is in this repo

| Folder | Content |
|---|---|
| [`paper/`](paper) | the paper, its LaTeX source, and the scripts that make every number and figure in it |
| [`results/transcripts/`](results/transcripts/README.md) | **all 267 runs to read:** every reply, script and error message. The link opens the list |
| [`results/`](results) | the summary, the eight default models on every table (`reference.csv`) and the raw records |
| [`src/`](src) | agent loop, sandbox, tracer, scoring and analysis |
| [`prompts/`](prompts), [`data/`](data), [`tests/`](tests) | the two prompts, the list of tables, the tests |

A name such as `t18_hint_gemma4-12b-it-qat_r2` means: table 18, prompt with the extra line (`list` is the plain prompt), agent, round 2.

The raw records are packed. `records.tar.xz` holds the results, replies, scripts and traces. The two `predictions` files hold every model output on the test rows.

> [!WARNING]
> The scripts in the run records were written by the tested agents. Read them, but do not run them outside a sandbox.

## Check our numbers

This takes less than a minute and needs no graphics card:

```bash
pip install numpy matplotlib
tar -xf results/records.tar.xz -C results    # unpacks results/runs and results/reference
python paper/make_numbers.py                 # recalculates every result, stops if one differs
python paper/make_figures.py
```

## Run the study again

You need Linux with root rights (for the sandbox), Python 3.12, [Ollama](https://ollama.com) and a graphics card. We used a free Kaggle computer with two T4 cards for about ten hours.

```bash
# the packages and model files must be outside this folder, because the sandbox locks it
python3.12 -m venv /opt/stuck-venv && ln -s /opt/stuck-venv .venv
mkdir -p /opt/stuck-weights && ln -s /opt/stuck-weights weights
.venv/bin/pip install -r requirements.txt

tar -xf results/records.tar.xz -C results    # our results of the default models
.venv/bin/python src/get_data.py             # downloads the 27 tables from OpenML
sha256sum -c --quiet data/checksums.txt      # no output means: exactly the same tables
.venv/bin/python src/download_weights.py     # TabICL and TabPFN
chmod -R a+rX /opt/stuck-weights
.venv/bin/python -m pytest -q                # also tests the sandbox

ollama pull qwen3.5:9b && ollama pull gemma4:12b-it-qat
export AGENT_GPU=0                           # graphics card for the agents' scripts
.venv/bin/python src/run_local.py --rounds 3 --out results/my_runs
.venv/bin/python src/analyse.py --runs results/my_runs --out results/my_summary.json
```

Without a graphics card for the agents' scripts, leave out the `AGENT_GPU` line. A stopped study continues where it was. To calculate the default models again too, delete the unpacked `results/reference/` and start `src/reference.py` before the agents.

## Limits

- Two small open models with thinking switched off cannot speak for stronger agents.
- The tables are few, small and public. Small tables favour the new models, and the agents may have seen these tables in training.
- The default models were not tuned, and each table was split only once.
- We tested one wording of each prompt. CatBoost is the first package in the list, so part of its success may come from the order.
- TabPFN is an older version (package 2.2.1), because newer ones need a login.

## Cite

```bibtex
@misc{farooqui2026stuck,
  title  = {Stuck on {XGBoost}? How {AI} Agents Choose Models for Tables},
  author = {Farooqui, Kaif Ahmed},
  year   = {2026},
  note   = {Pilot study},
  url    = {https://github.com/kaiffarooqui970/stuck-on-xgboost}
}
```

## Licence and thanks

MIT, see [LICENSE](LICENSE). The tables are not in this repo; they come from [OpenML](https://www.openml.org) and keep their own licences.

Thanks to the teams behind TabICL, TabPFN, OpenML, Ollama, Qwen and Gemma. Built with PriorLabs-TabPFN.

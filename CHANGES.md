# Changes to the first plan

All of these were decided **before the first agent run**.

1. **Second agent:** `gemma4:12b-it-qat` replaced a smaller Gemma model, because it was already installed.
2. **Class names:** pandas reads a class called `None` (table `analcatdata_dmft`) as a missing value. Such names get the prefix `class_`. Upper and lower case do not matter when class columns are compared.
3. **Stricter sandbox:** the agents' scripts cannot read the hidden labels, the results of the default models or the downloaded tables.
4. **Kaggle instead of a laptop:** all agent runs were made on a free Kaggle computer. All 216 results of the default models were made again there, so every number comes from the same kind of machine.
5. **Protection on Linux:** each script runs in a throw-away copy of its folder, as a user account that cannot open the project folder. Kaggle does not allow a separate empty network, so internet access is blocked inside Python (see `results/environment.json`).
6. **Graphics cards:** the language model uses the first card. The agents' scripts and the default models use the second one, so the table models are not slowed down by the language model.
7. **Time limit:** no new runs after 10 hours, instead of a fixed time of day. The order of tables, prompts and agents is unchanged.

## Analyses that were not planned

These were added after the runs. They are ideas to test again, not proof:

- how often agents used CatBoost,
- the comparison of the agents with one default model call,
- how agents react to an error after a made-up setting,
- the results without the three runs in which an agent swapped the two class columns.

# Tables

All tables come from OpenML. The list of IDs was fixed before any result existed.
A table is kept if it has 500 to 3,000 rows, at most 70 input columns and 2 to 10 classes.
The order below is one shuffle with seed 42. Each table is split 70/30, stratified, seed 0.
Class names that pandas would read as missing (such as `None`) get the prefix `class_`.
Raw tables and hidden labels are not in git. Run `python src/get_data.py` to rebuild them.

## Kept (27)

| Order | OpenML ID | Name | Rows | Columns | Text columns | Classes | Missing cells |
|---|---|---|---|---|---|---|---|
| t01 | 1462 | banknote-authentication | 1372 | 4 | 0 | 2 | 0 |
| t02 | 1050 | pc3 | 1563 | 37 | 0 | 2 | 0 |
| t03 | 458 | analcatdata_authorship | 841 | 70 | 0 | 4 | 0 |
| t04 | 40994 | climate-model-simulation-crashes | 540 | 18 | 0 | 2 | 0 |
| t05 | 1494 | qsar-biodeg | 1055 | 41 | 0 | 2 | 0 |
| t06 | 50 | tic-tac-toe | 958 | 9 | 9 | 2 | 0 |
| t07 | 37 | diabetes | 768 | 8 | 0 | 2 | 0 |
| t08 | 469 | analcatdata_dmft | 797 | 4 | 4 | 6 | 0 |
| t09 | 1068 | pc1 | 1109 | 21 | 0 | 2 | 0 |
| t10 | 23381 | dresses-sales | 500 | 12 | 11 | 2 | 835 |
| t11 | 1049 | pc4 | 1458 | 37 | 0 | 2 | 0 |
| t12 | 1480 | ilpd | 583 | 10 | 1 | 2 | 0 |
| t13 | 15 | breast-w | 699 | 9 | 0 | 2 | 16 |
| t14 | 1067 | kc1 | 2109 | 21 | 0 | 2 | 0 |
| t15 | 40982 | steel-plates-fault | 1941 | 27 | 0 | 7 | 0 |
| t16 | 1063 | kc2 | 522 | 21 | 0 | 2 | 0 |
| t17 | 23 | cmc | 1473 | 9 | 7 | 3 | 0 |
| t18 | 1464 | blood-transfusion-service-center | 748 | 4 | 0 | 2 | 0 |
| t19 | 40984 | segment | 2310 | 18 | 0 | 7 | 0 |
| t20 | 31 | credit-g | 1000 | 20 | 13 | 2 | 0 |
| t21 | 6332 | cylinder-bands | 540 | 37 | 19 | 2 | 999 |
| t22 | 54 | vehicle | 846 | 18 | 0 | 4 | 0 |
| t23 | 188 | eucalyptus | 736 | 19 | 5 | 5 | 448 |
| t24 | 40975 | car | 1728 | 6 | 6 | 4 | 0 |
| t25 | 11 | balance-scale | 625 | 4 | 0 | 3 | 0 |
| t26 | 29 | credit-approval | 690 | 15 | 9 | 2 | 67 |
| t27 | 1510 | wdbc | 569 | 30 | 0 | 2 | 0 |

## Dropped (0)

| OpenML ID | Name | Reason |
|---|---|---|

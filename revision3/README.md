# Revision 3 (release 1.3.0)

Material added in response to the third review round.

| Path | Content | Paper |
|---|---|---|
| `alarm_accounting.py` | (a) simulator: J-LSM's true alarms per attack file against caught episode-fold instances; (b) the 27 extra true alarms are Aborts sent by the attacked node 1.25 to 1.44 s after a forged RTS or CTS; (c) Turku truck: alarms, true and false alarms, alarms that overlap several episodes, episodes and distinct events caught | Section 5.3, Supplementary S1 and Table S12b |
| `out/` | Outputs of `alarm_accounting.py` as reported | |
| `reconciliation/` | Recorded outputs of our earlier feature-selection studies on the J1939DB-IDS truck logs, from which the values 0.50 and 0.36 of the submitted manuscript were taken, and `fs_values_reconciliation.csv`, which lists the submitted and revised values with their sources | Supplementary S4, Table S8b |

`reconciliation/protocol_fs_4b_tests.csv` and `protocol_fs_4c_selection_stability.csv` were written by the notebook
"J1939 protocol feature selection" (cross-truck selection on the J1939DB-IDS Kenworth and Freightliner logs, five seeds
per selector). `robustness_E_*.csv` are the outputs of the notebook "J1939 robustness checks" on the same data. These
studies are not part of the paper; they are included only so that the values of the submitted manuscript can be traced.

Run `alarm_accounting.py` after `revision2/paired/part_g.py` (it reads the truck event table), with the caches described
in `revision2/README.md`.

The Supplementary Material of the revised manuscript is `paper/J-LSM_IJIES_supplementary.pdf`.

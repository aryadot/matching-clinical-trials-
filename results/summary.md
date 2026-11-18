| model | PR-AUC | precision @ capacity | recall @ capacity | alerts → cases | case recall |
|---|---|---|---|---|---|
| table | 0.0333 | 0.0867 | 0.0114 | 150 → 135 | 0.0656 |
| table_graph | 0.1713 | 0.5733 | 0.0752 | 150 → 104 | 0.2732 |

Recall by pattern at capacity:

| pattern | n | table | table_graph |
|---|---|---|---|
| UNLABELED | 459 | 0.0022 | 0.0044 |
| GATHER-SCATTER | 147 | 0.0136 | 0.1293 |
| SCATTER-GATHER | 123 | 0.0163 | 0.1545 |
| STACK | 107 | 0.0093 | 0.0935 |
| FAN-OUT | 74 | 0.0405 | 0.1081 |
| FAN-IN | 71 | 0.0 | 0.2817 |
| CYCLE | 65 | 0.0 | 0.0769 |
| BIPARTITE | 52 | 0.0577 | 0.0192 |
| RANDOM | 45 | 0.0222 | 0.0444 |
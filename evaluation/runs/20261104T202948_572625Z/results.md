| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| C01 | normal | pass | pass | 77.013 |  |
| C02 | normal | pass | pass | 194.453 |  |
| C03 | normal | pass | pass | 97.653 |  |
| C04 | normal | pass | FAIL | 143.785 | knock must not be called a wipe |
| C05 | normal | pass | pass | 112.771 |  |
| C06 | normal | pass | pass | 136.926 |  |
| C07 | normal | pass | pass | 177.945 |  |
| C08 | edge | FAIL | FAIL | 1013.109 | exit 1 |
| C09 | edge | pass | pass | 70.211 |  |
| C10 | edge | pass | pass | 111.617 |  |
| C11 | edge | pass | pass | 116.536 |  |

Shape pass:   10/11 (91%, 95% CI 62 to 98%)
Meaning pass: 9/11 (82%, 95% CI 52 to 95%)
Valid but wrong (shape pass, meaning fail): 1
  tag edge:        meaning pass 3/4 (75%, 95% CI 30 to 95%)
  tag normal:      meaning pass 6/7 (86%, 95% CI 49 to 97%)

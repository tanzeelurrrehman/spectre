| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| C01 | normal | pass | pass | 117.411 |  |
| C02 | normal | pass | pass | 180.104 |  |
| C03 | normal | pass | pass | 188.388 |  |
| C04 | normal | pass | FAIL | 89.513 | knock must not be called a wipe |
| C05 | normal | pass | pass | 119.195 |  |
| C06 | normal | pass | pass | 127.8 |  |
| C07 | normal | FAIL | FAIL | 471.592 | exit 1 |
| C08 | edge | pass | pass | 119.326 |  |
| C09 | edge | FAIL | FAIL | 540.162 | exit 1 |
| C10 | edge | pass | pass | 94.036 |  |
| C11 | edge | pass | pass | 114.581 |  |

Shape pass:   9/11 (82%, 95% CI 52 to 95%)
Meaning pass: 8/11 (73%, 95% CI 43 to 90%)
Valid but wrong (shape pass, meaning fail): 1
  tag edge:        meaning pass 3/4 (75%, 95% CI 30 to 95%)
  tag normal:      meaning pass 5/7 (71%, 95% CI 36 to 92%)

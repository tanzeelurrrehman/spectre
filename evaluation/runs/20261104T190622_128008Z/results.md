| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| C01 | normal | pass | pass | 130.661 |  |
| C02 | normal | pass | pass | 132.284 |  |
| C03 | normal | pass | pass | 138.594 |  |
| C04 | normal | pass | FAIL | 86.669 | knock must not be called a wipe |
| C05 | normal | pass | pass | 89.582 |  |
| C06 | normal | pass | pass | 93.914 |  |
| C07 | normal | FAIL | FAIL | 236.224 | exit 1 |
| C08 | edge | pass | pass | 116.177 |  |
| C09 | edge | FAIL | FAIL | 236.467 | exit 1 |
| C10 | edge | pass | pass | 85.929 |  |
| C11 | edge | pass | pass | 105.0 |  |

Shape pass:   9/11 (82%, 95% CI 52 to 95%)
Meaning pass: 8/11 (73%, 95% CI 43 to 90%)
Valid but wrong (shape pass, meaning fail): 1
  tag edge:        meaning pass 3/4 (75%, 95% CI 30 to 95%)
  tag normal:      meaning pass 5/7 (71%, 95% CI 36 to 92%)

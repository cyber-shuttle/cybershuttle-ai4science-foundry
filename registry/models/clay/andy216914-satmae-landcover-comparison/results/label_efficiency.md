# Label efficiency (test split, 5400 images; 10 draws per fraction)

Test accuracy in %, mean ± standard deviation over the draws. Clay - SatMAE in percentage points, mean [lowest, highest draw]; sign test: exact, two-sided, over the draws.

| Labels | Train / validation images | Clay | SatMAE | Spectral | Clay - SatMAE | Clay ahead | Sign test p |
|---|---|---|---|---|---|---|---|
| 1% | 162 / 54 | 90.3 ± 1.0 | 76.5 ± 1.6 | 75.6 ± 1.7 | +13.8 [+11.6, +16.3] | 10 of 10 | 0.002 |
| 2% | 324 / 108 | 92.9 ± 0.5 | 81.8 ± 1.1 | 80.2 ± 1.7 | +11.1 [+10.3, +13.9] | 10 of 10 | 0.002 |
| 5% | 810 / 270 | 94.8 ± 0.3 | 87.0 ± 0.5 | 84.3 ± 0.7 | +7.8 [+6.9, +8.8] | 10 of 10 | 0.002 |
| 10% | 1,620 / 540 | 95.7 ± 0.2 | 89.7 ± 0.5 | 86.1 ± 0.2 | +6.1 [+5.4, +7.0] | 10 of 10 | 0.002 |
| 25% | 4,050 / 1,350 | 96.9 ± 0.2 | 92.3 ± 0.3 | 87.0 ± 0.2 | +4.6 [+4.1, +5.1] | 10 of 10 | 0.002 |
| 50% | 8,100 / 2,700 | 97.4 ± 0.1 | 93.6 ± 0.2 | 87.4 ± 0.1 | +3.7 [+3.2, +4.1] | 10 of 10 | 0.002 |
| 100% | 16,200 / 5,400 | 97.8 | 94.7 | 87.6 | +3.0 | 1 of 1 | - |

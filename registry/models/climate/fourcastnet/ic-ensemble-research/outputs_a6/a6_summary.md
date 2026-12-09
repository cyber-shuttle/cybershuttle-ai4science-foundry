# Assignment 6 diagnostics

## E1. Z500 ACC from every usable initial state

Starts are 6 h apart, so they overlap heavily and are not independent samples. N is the number of starts long enough to reach that lead.

| lead (h) | N starts | min | mean | max | start 0 | paper (approx) | persistence mean |
|---|---|---|---|---|---|---|---|
| 96 | 24 | 0.871 | 0.897 | 0.914 | 0.878 | 0.93 | 0.324 |
| 144 | 16 | 0.697 | 0.751 | 0.803 | 0.739 | 0.83 | 0.275 |
| 192 | 8 | 0.362 | 0.540 | 0.648 | 0.443 | 0.71 | 0.356 |
| 234 | 1 | 0.287 | 0.287 | 0.287 | 0.287 | 0.61 | 0.175 |

T850 (same columns, no paper reference)

| lead (h) | N starts | min | mean | max | start 0 | persistence mean |
|---|---|---|---|---|---|---|
| 96 | 24 | 0.814 | 0.840 | 0.882 | 0.831 | 0.313 |
| 144 | 16 | 0.663 | 0.696 | 0.735 | 0.692 | 0.314 |
| 192 | 8 | 0.322 | 0.478 | 0.574 | 0.402 | 0.259 |
| 234 | 1 | 0.234 | 0.234 | 0.234 | 0.234 | 0.214 |

## E2. Same start-0 forecast, four ACC definitions

| var | lead (h) | upstream | unweighted | centered | window-mean clim | persistence |
|---|---|---|---|---|---|---|
| z500 | 96 | 0.878 | 0.866 | 0.878 | 0.748 | 0.282 |
| z500 | 144 | 0.739 | 0.717 | 0.738 | 0.529 | 0.262 |
| z500 | 192 | 0.443 | 0.359 | 0.441 | 0.201 | 0.335 |
| z500 | 234 | 0.287 | 0.284 | 0.285 | 0.186 | 0.175 |
| t850 | 96 | 0.831 | 0.851 | 0.830 | 0.710 | 0.241 |
| t850 | 144 | 0.692 | 0.670 | 0.689 | 0.465 | 0.342 |
| t850 | 192 | 0.402 | 0.322 | 0.396 | 0.135 | 0.231 |
| t850 | 234 | 0.234 | 0.204 | 0.230 | 0.140 | 0.214 |

- Check, z500: recomputed upstream ACC vs the value inference.py wrote, max abs diff = 9.12e-08
- Check, t850: recomputed upstream ACC vs the value inference.py wrote, max abs diff = 9.95e-08

## E3. Window statistics against the released normalization statistics

z = (window mean - global mean) / global std. ratio = window std / global std. Matched statistics give small |z| and a ratio near 1. Flagged when |z| > 3 or the ratio is outside 0.3 to 3. Channel names follow the paper's table order.

| ch | name | window mean | global mean | global std | z | ratio | flag |
|---|---|---|---|---|---|---|---|
| 0 | u10 | -0.2467 | -0.006421 | 5.613 | -0.04 | 0.96 |  |
| 1 | v10 | 0.3751 | 0.2937 | 4.78 | 0.02 | 0.97 |  |
| 2 | t2m | 288 | 279 | 21.42 | 0.42 | 0.68 |  |
| 3 | sp | 9.858e+04 | 9.66e+04 | 9669 | 0.21 | 0.70 |  |
| 4 | msl | 1.011e+05 | 1.009e+05 | 1386 | 0.17 | 0.81 |  |
| 5 | t850 | 281.4 | 274.9 | 15.74 | 0.41 | 0.76 |  |
| 6 | u1000 | -0.2516 | 0.01071 | 6.196 | -0.04 | 0.97 |  |
| 7 | v1000 | 0.3897 | 0.3001 | 5.31 | 0.02 | 0.98 |  |
| 8 | z1000 | 950.1 | 698.3 | 1129 | 0.22 | 0.81 |  |
| 9 | u850 | 1.349 | 1.477 | 8.282 | -0.02 | 0.95 |  |
| 10 | v850 | 0.09858 | 0.2156 | 6.25 | -0.02 | 0.97 |  |
| 11 | z850 | 1.428e+04 | 1.374e+04 | 1560 | 0.35 | 0.81 |  |
| 12 | u500 | 6.904 | 6.357 | 11.91 | 0.05 | 0.98 |  |
| 13 | v500 | -0.0491 | -0.03787 | 9.145 | -0.00 | 0.96 |  |
| 14 | z500 | 5.555e+04 | 5.417e+04 | 3440 | 0.40 | 0.81 |  |
| 15 | t500 | 258.4 | 202.9 | 11.55 | 4.81 | 0.93 | FLAG |
| 16 | z50 | 2.008e+05 | 1.992e+05 | 6703 | 0.23 | 0.67 |  |
| 17 | r500 | 43.27 | 49.95 | 33.51 | -0.20 | 0.96 |  |
| 18 | r850 | 65.52 | 69.04 | 26.32 | -0.13 | 0.98 |  |
| 19 | tcwv | 24.57 | 18.72 | 16.25 | 0.36 | 1.02 |  |

Channels flagged: 1 of 20.

### ACC of the flagged channels from the same forecasts

The upstream ACC is uncentered. When a channel's data sit several standard deviations from the climatology file, both anomalies share a large constant and ACC approaches 1 whatever the forecast does. Read this table as a symptom of that offset. It is not a skill score for the channel.

| channel | lead (h) | start 0 | mean over starts | N starts |
|---|---|---|---|---|
| t500 | 96 | 0.999 | 0.999 | 24 |
| t500 | 144 | 0.999 | 0.999 | 16 |
| t500 | 192 | 0.998 | 0.998 | 8 |
| t500 | 234 | 0.997 | 0.997 | 1 |

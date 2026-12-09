# E4. Channel 15 mean re-normalization, start 0

Released mean 202.87, window mean 258.41, std 11.55, so f = 1 moves the normalized input of channel 15 from +4.81 to 0 standard deviations. f = 0 is the unchanged control.

Control check: f = 0 against start 0 of the Assignment 6 multi-start run, max abs ACC difference over all channels and leads = 0.00e+00.

Z500 ACC (paper approx: 96 h 0.93, 144 h 0.83, 192 h 0.71, 234 h 0.61)

| f | normalized ch15 input | 96 h | 144 h | 192 h | 234 h |
|---|---|---|---|---|---|
| -0.50 | +7.22 | 0.037 | -0.028 | 0.020 | -0.042 |
| +0.00 | +4.81 | 0.878 | 0.739 | 0.443 | 0.287 |
| +0.50 | +2.41 | 0.034 | -0.061 | -0.008 | -0.016 |
| +1.00 | +0.00 | -0.091 | -0.066 | -0.009 | -0.016 |
| +1.50 | -2.41 | -0.080 | -0.066 | -0.009 | -0.016 |

T850 ACC

| f | normalized ch15 input | 96 h | 144 h | 192 h | 234 h |
|---|---|---|---|---|---|
| -0.50 | +7.22 | 0.025 | 0.002 | 0.014 | 0.053 |
| +0.00 | +4.81 | 0.831 | 0.692 | 0.402 | 0.234 |
| +0.50 | +2.41 | 0.077 | 0.092 | 0.076 | 0.045 |
| +1.00 | +0.00 | 0.072 | 0.092 | 0.076 | 0.045 |
| +1.50 | -2.41 | 0.072 | 0.092 | 0.076 | 0.045 |

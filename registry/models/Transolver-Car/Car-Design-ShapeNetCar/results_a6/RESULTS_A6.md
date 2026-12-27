# Assignment 6 results (job 7645729, Quadro RTX 6000)

Parsed from `logs/poc-a6-7645729.out`. 100 test cars, fold 0, final epoch (or the held-out best epoch where stated). Rebuild from the saved files with `python scripts/summarize_results.py results_poc results_a6`.

| Run | Pressure err | Speed err | Drag err | Spearman | GPU ms/car | CPU ms/car | Extra GPU MB | Trainable params | Frozen params | Train s | Train cars | Best held-out epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeponet_seed1 | 0.3263 | 0.1032 | 0.1674 | 0.349 | 4.5 | 34.7 | 128 | 3,719,428 | 0 | 137 | 789 |  |
| deeponet_seed2 | 0.3144 | 0.1008 | 0.1862 | 0.302 | 4.4 | 34.1 | 128 | 3,719,428 | 0 | 129 | 789 |  |
| deeponet_s256_seed0 | 0.3056 | 0.0998 | 0.1423 | 0.515 | 10.1 | 33.9 | 128 | 956,164 | 0 | 122 | 789 |  |
| deeponet_s512_seed0 | 0.3125 | 0.1067 | 0.1947 | 0.428 | 4.2 | 33.9 | 128 | 1,350,916 | 0 | 123 | 789 |  |
| deeponet_s1024_seed0 | 0.3478 | 0.1074 | 0.2329 | 0.284 | 4.3 | 33.5 | 128 | 2,140,420 | 0 | 125 | 789 |  |
| deeponet_pointnet_resample_seed0 | 0.2118 | 0.0911 | 0.0544 | 0.885 | 5.7 | 34.7 | 128 | 866,180 | 0 | 130 | 789 |  |
| deeponet_trunkpos_seed0 | 0.4576 | 0.1536 | 0.2383 | 0.107 | 4.4 | 34.0 | 128 | 3,718,404 | 0 | 129 | 789 |  |
| deeponet_pointnet_resample_trunkpos_seed0 | 0.3474 | 0.1532 | 0.1199 | 0.349 | 29.0 | 34.9 | 128 | 865,156 | 0 | 138 | 789 |  |
| deeponet_wd0.01_seed0 | 0.3064 | 0.1004 | 0.2150 | 0.259 | 22.5 | 34.5 | 128 | 3,719,428 | 0 | 131 | 789 |  |
| deeponet_do0.1_seed0 | 0.2429 | 0.1030 | 0.0968 | 0.673 | 4.4 | 34.0 | 128 | 3,719,428 | 0 | 143 | 789 |  |
| deeponet_ho80_seed0 | 0.2589 | 0.1219 | 0.0912 | 0.694 | 4.5 | 33.8 | 128 | 3,719,428 | 0 | 121 | 709 | 10 |
| deeponet_pointnet_resample_wd0.01_do0.1_ho80_seed0 | 0.2148 | 0.0971 | 0.0572 | 0.878 | 4.1 | 34.8 | 128 | 866,180 | 0 | 131 | 709 | 40 |
| deeponet_pointnet_resample_seed1 | 0.2117 | 0.0907 | 0.0521 | 0.899 | 4.1 | 34.6 | 128 | 866,180 | 0 | 129 | 789 |  |
| deeponet_pointnet_resample_seed2 | 0.2123 | 0.0899 | 0.0519 | 0.893 | 7.0 | 35.2 | 128 | 866,180 | 0 | 128 | 789 |  |
| hybrid_meanmax_enc200_seed1 | 0.1436 | 0.0661 | 0.0282 | 0.963 | 75.2 | 649.0 | 223 | 824,580 | 3,860,804 | 116 | 789 |  |
| hybrid_meanmax_enc200_seed2 | 0.1436 | 0.0645 | 0.0311 | 0.953 | 75.2 | 648.1 | 223 | 824,580 | 3,860,804 | 115 | 789 |  |

GPU times are noisy on this card (4.1 to 29 ms for same-size DeepONets); use the median (about 4.5 ms). Speeds are not comparable with the Assignment 5 job (Tesla V100).

# Clay with and without its location input (test split, 5400 images)

| Features | Best C | Test accuracy [95% CI] | Macro-F1 |
|---|---|---|---|
| clay: zeros for location (Assignment 5) | 0.01 | 0.9776 [0.9737, 0.9817] | 0.9765 |
| clay_location: each image's own location | 0.1 | 0.9787 [0.9748, 0.9826] | 0.9777 |
| clay_location_shuffled: real locations given to the wrong images | 0.1 | 0.9781 [0.9741, 0.9820] | 0.9772 |
| location only: class of the 1 nearest training images on the map | - | 0.7654 [0.7541, 0.7765] | - |

## Paired differences (exact McNemar test, Bonferroni x3)

| A vs B | A right, B wrong | A wrong, B right | p | p corrected |
|---|---|---|---|---|
| clay_location vs clay | 24 | 18 | 4.41e-01 | 1.00e+00 |
| clay_location_shuffled vs clay | 22 | 19 | 7.55e-01 | 1.00e+00 |
| clay_location vs clay_location_shuffled | 14 | 11 | 6.90e-01 | 1.00e+00 |

## Accuracy per class

| Class | clay | clay_location | clay_location_shuffled | location - zeros (points) |
|---|---|---|---|---|
| AnnualCrop | 0.9916 | 0.9916 | 0.9849 | +0.0 |
| Forest | 0.9967 | 0.9951 | 0.9951 | -0.2 |
| HerbaceousVegetation | 0.9668 | 0.9703 | 0.9721 | +0.3 |
| Highway | 0.9456 | 0.9516 | 0.9516 | +0.6 |
| Industrial | 0.9741 | 0.9780 | 0.9760 | +0.4 |
| Pasture | 0.9545 | 0.9545 | 0.9596 | +0.0 |
| PermanentCrop | 0.9591 | 0.9591 | 0.9554 | +0.0 |
| Residential | 0.9946 | 0.9946 | 0.9946 | +0.0 |
| River | 0.9773 | 0.9792 | 0.9811 | +0.2 |
| SeaLake | 1.0000 | 0.9984 | 0.9984 | -0.2 |

## How far the location input moves the features (cosine similarity, same image)

| Pair | Mean | Lowest |
|---|---|---|
| clay vs clay_location | 0.9897 | 0.9296 |
| clay vs clay_location_shuffled | 0.9899 | 0.9346 |
| clay_location vs clay_location_shuffled | 0.9981 | 0.9521 |

## Distance from each test image to the nearest training image

Median 1.19 km; same spot (under 10 m): 0.0%; under 1 km: 47.3%; under 5 km: 90.7%; under 50 km: 100.0%.

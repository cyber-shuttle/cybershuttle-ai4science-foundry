"""Sentinel-2 spectral band bookkeeping shared by the robustness experiment.

fMoW-Sentinel GeoTIFFs store 13 raw Sentinel-2 bands in a fixed order (this
is the same order SatMAE's `util/datasets.py` assumes via its per-band
`mean`/`std` lists). SatMAE's fine-tuned ViT-Base `group_c` checkpoint drops
three of them (atmospheric/calibration bands with little land-cover signal)
and tokenizes the remaining 10 as three channel groups fed through separate
patch embeddings. See:
  - scripts/satmae_evaluate.py (DROPPED_BANDS, CHANNEL_GROUPS, this repo)
  - registry/models/earth-science/satmae/model.yaml (architecture.channel_groups)
  - upstream util/datasets.py: SentinelIndividualImageDataset.mean/.std,
    and models_vit_group_channels.py for how channel_groups are consumed.

Raw band order (index -> Sentinel-2 band name / description):
  0  B01  Coastal aerosol   (60m, atmospheric correction only)
  1  B02  Blue              (10m)
  2  B03  Green             (10m)
  3  B04  Red               (10m)
  4  B05  Red Edge 1        (20m)
  5  B06  Red Edge 2        (20m)
  6  B07  Red Edge 3        (20m)
  7  B08  NIR               (10m)
  8  B8A  Narrow NIR        (20m)
  9  B09  Water vapor       (60m, atmospheric correction only)
  10 B10  Cirrus            (60m, atmospheric correction only)
  11 B11  SWIR 1            (20m)
  12 B12  SWIR 2            (20m)

DROPPED_BANDS = [0, 9, 10] (matches scripts/satmae_evaluate.py exactly): the
three atmospheric-correction-only bands are dropped before the model ever
sees them, leaving 10 channels at raw indices [1,2,3,4,5,6,7,8,11,12].

CHANNEL_GROUPS = [[0,1,2,6], [3,4,5,7], [8,9]] is expressed in that *kept*
10-channel index space (0..9), not raw indices -- it is what
models_vit_group_channels.vit_base_patch16(channel_groups=...) actually
receives, each group getting its own patch-embedding stream. Mapping kept
index -> raw index (kept = sorted([i for i in range(13) if i not in
DROPPED_BANDS])) gives, per group:

  visible_nir : kept [0,1,2,6] -> raw [1,2,3,7]   = B02,B03,B04,B08
  red_edge    : kept [3,4,5,7] -> raw [4,5,6,8]   = B05,B06,B07,B8A
  swir        : kept [8,9]     -> raw [11,12]     = B11,B12

So masking/corrupting one of these three groups is not an arbitrary choice
of channels -- it knocks out exactly one of the model's three independent
input tokenization streams, which is the most mechanistically meaningful
way to ask "which spectral information does this model rely on."
"""

BAND_NAMES = [
    "B01_coastal_aerosol", "B02_blue", "B03_green", "B04_red",
    "B05_red_edge1", "B06_red_edge2", "B07_red_edge3", "B08_nir",
    "B8A_narrow_nir", "B09_water_vapor", "B10_cirrus", "B11_swir1", "B12_swir2",
]

DROPPED_BANDS = [0, 9, 10]
CHANNEL_GROUPS_KEPT_INDEX = [[0, 1, 2, 6], [3, 4, 5, 7], [8, 9]]

KEPT_RAW_INDICES = sorted(i for i in range(13) if i not in DROPPED_BANDS)
assert KEPT_RAW_INDICES == [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]


def kept_to_raw(kept_indices):
    return [KEPT_RAW_INDICES[k] for k in kept_indices]


SPECTRAL_GROUPS = {
    name: {
        "kept_indices": kept_idx,
        "raw_indices": kept_to_raw(kept_idx),
        "band_names": [BAND_NAMES[kept_to_raw(kept_idx)[j]] for j in range(len(kept_idx))],
    }
    for name, kept_idx in zip(
        ["visible_nir", "red_edge", "swir"], CHANNEL_GROUPS_KEPT_INDEX
    )
}

if __name__ == "__main__":
    import json
    print(json.dumps(SPECTRAL_GROUPS, indent=2))

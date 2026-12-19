import torch

data = torch.load(...)

sample = data["y"][0]

well_like = {
    "input_fields": sample,
    "metadata": {
        "dataset_name": "darcy_flow",
        "n_spatial_dims": 2,
    }
}

print(well_like.keys())
print(well_like["metadata"])
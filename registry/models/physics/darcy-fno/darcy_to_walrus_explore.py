import torch

data = torch.load(
    "../neuraloperator/neuralop/data/datasets/data/darcy_test_16.pt"
)

x = data["x"]
y = data["y"]

print("Permeability field:")
print("shape:", x.shape)
print("dtype:", x.dtype)

print()

print("Pressure field:")
print("shape:", y.shape)
print("dtype:", y.dtype)

print()

sample_x = x[0]
sample_y = y[0]

print("Single sample permeability:", sample_x.shape)
print("Single sample pressure:", sample_y.shape)
import torch

data = torch.load(
    "../neuraloperator/neuralop/data/datasets/data/darcy_test_16.pt"
)

pressure = data["y"][0]

trajectory = pressure.unsqueeze(0).repeat(6, 1, 1)

print("Original pressure:")
print(pressure.shape)

print()

print("Fake trajectory:")
print(trajectory.shape)
import torch

# Load Darcy dataset
data = torch.load(
    "../neuraloperator/neuralop/data/datasets/data/darcy_test_16.pt"
)

x = data["x"]
y = data["y"]

# Use the first sample
permeability = x[0]
pressure = y[0]

# Prototype conversion:
# Create a synthetic 6-step trajectory from a single pressure field
fake_trajectory = pressure.unsqueeze(0).repeat(6, 1, 1)

print("=" * 60)
print("NeuralOperator → WALRUS Compatibility Experiment")
print("=" * 60)

print("\nNeuralOperator Darcy Dataset")
print("----------------------------")
print(f"Permeability dataset shape: {x.shape}")
print(f"Permeability dtype: {x.dtype}")
print(f"Pressure dataset shape: {y.shape}")
print(f"Pressure dtype: {y.dtype}")

print("\nSingle Darcy Sample")
print("-------------------")
print(f"Permeability sample shape: {permeability.shape}")
print(f"Pressure sample shape: {pressure.shape}")

print("\nPrototype WALRUS-Style Transformation")
print("-------------------------------------")
print(f"Synthetic trajectory shape: {fake_trajectory.shape}")

print("\nInterpretation")
print("--------------")
print("Darcy samples are independent operator-learning examples.")
print("No temporal ordering exists between samples.")
print("The synthetic trajectory consists of six repeated copies")
print("of the same pressure field and therefore is structurally")
print("similar to a WALRUS input but not physically meaningful.")

print("\nConclusion")
print("----------")
print("A tensor-level transformation from Darcy data to a")
print("WALRUS-style trajectory is possible.")
print("However, meaningful WALRUS forecasting would require")
print("true temporal trajectory data rather than repeated")
print("static states.")
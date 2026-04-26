import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 1. Create synthetic dataset
X = torch.rand(200, 4)

# Real rule we want the model to learn
y = 4 * X[:, 0] + 2 * X[:, 1] - 3 * X[:, 2] + 0.5 * X[:, 3] + 1
y = y.view(200, 1)

# 2. Define neural network
class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden1 = nn.Linear(4, 16)
        self.relu = nn.ReLU()
        self.hidden2 = nn.Linear(16, 8)
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        x = self.hidden1(x)
        x = self.relu(x)
        x = self.hidden2(x)
        x = self.relu(x)
        x = self.output(x)
        return x

model = RegressionModel()

# 3. Training setup
loss_function = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

loss_values = []

# 4. Train model
for epoch in range(100):
    predictions = model(X)
    loss = loss_function(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_values.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 5. Evaluate one example
test_input = torch.tensor([[0.5, 0.2, 0.7, 0.1]])
prediction = model(test_input)

real_value = 4 * 0.5 + 2 * 0.2 - 3 * 0.7 + 0.5 * 0.1 + 1

print("\nTest input:", test_input)
print("Predicted value:", prediction.item())
print("Real value:", real_value)

# 6. Plot loss
plt.plot(loss_values)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Mini Project Training Loss")
plt.show()
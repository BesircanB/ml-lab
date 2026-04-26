import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


# 1. Load MNIST
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)


# 2. Define the same CNN from Exercise 4
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(1, 8, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(8 * 13 * 13, 10)

    def forward(self, x):
        x = self.conv(x)
        x = torch.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = self.fc(x)
        return x


# 3. Create model
model = SimpleCNN()

# 4. Train shortly
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1):
    total_loss = 0

    for images, labels in train_loader:
        outputs = model(images)
        loss = loss_function(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")


# 5. Extract convolutional filters
filters = model.conv.weight.data

print("Filter tensor shape:", filters.shape)


# 6. Visualize filters
for i in range(filters.shape[0]):
    filter_image = filters[i, 0]

    plt.imshow(filter_image, cmap="gray")
    plt.title(f"Filter {i + 1}")
    plt.axis("off")
    plt.show()
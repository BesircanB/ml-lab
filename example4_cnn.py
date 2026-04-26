import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# 1. Convert images to tensors
transform = transforms.ToTensor()

# 2. Load MNIST training dataset
train_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# 3. Load MNIST test dataset
test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 4. Create data loaders
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# 5. Define CNN model
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 1 input channel, 8 filters, 3x3 kernel
        self.conv = nn.Conv2d(1, 8, kernel_size=3)

        # 2x2 max pooling
        self.pool = nn.MaxPool2d(2, 2)

        # fully connected layer: 8*13*13 inputs -> 10 classes
        self.fc = nn.Linear(8 * 13 * 13, 10)

    def forward(self, x):
        # convolution layer
        x = self.conv(x)

        # activation function
        x = torch.relu(x)

        # pooling layer
        x = self.pool(x)

        # flatten: (batch, 8, 13, 13) -> (batch, 1352)
        x = x.view(x.size(0), -1)

        # fully connected layer
        x = self.fc(x)

        return x


# 6. Create model
model = SimpleCNN()

# 7. Loss and optimizer
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 8. Train model
for epoch in range(3):
    total_loss = 0

    for images, labels in train_loader:
        outputs = model(images)

        loss = loss_function(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")

# 9. Evaluate accuracy
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
import os
import time
import copy
import threading
import queue
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# =========================================================
# LeNet-5 Architecture
# Based on LeCun et al. paper
# =========================================================

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),      # C1
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),         # S2

            nn.Conv2d(6, 16, kernel_size=5),     # C3
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2),         # S4
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),          # C5
            nn.Tanh(),

            nn.Linear(120, 84),                  # F6
            nn.Tanh(),

            nn.Linear(84, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# =========================================================
# Dataset
# =========================================================

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

device = torch.device("cpu")

# =========================================================
# Utility Functions
# =========================================================

def evaluate(model):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


# =========================================================
# Strategy 1:
# Synchronous Checkpointing
# =========================================================

def train_sync():

    print("\n===== Strategy 1: Synchronous Checkpointing =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []

    for epoch in range(100):

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }

        torch.save(checkpoint, f'checkpoints_sync/epoch_{epoch}.pth')

        # artificial disk latency
        time.sleep(0.1)

        acc = evaluate(model)
        accuracy_history.append(acc)

        print(f"Epoch [{epoch+1}/100], Accuracy: {acc:.2f}%")

    total_time = time.time() - start_time

    return total_time, accuracy_history


# =========================================================
# Strategy 2:
# persist() pipelining
# =========================================================

def async_save(checkpoint, path):
    torch.save(checkpoint, path)
    time.sleep(0.1)


def train_persist_pipeline():

    print("\n===== Strategy 2: Persist() Pipelining =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []

    threads = []

    for epoch in range(100):

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }

        t = threading.Thread(
            target=async_save,
            args=(checkpoint,
                  f'checkpoints_persist/epoch_{epoch}.pth')
        )

        t.start()
        threads.append(t)

        acc = evaluate(model)
        accuracy_history.append(acc)

        print(f"Epoch [{epoch+1}/100], Accuracy: {acc:.2f}%")

    for t in threads:
        t.join()

    total_time = time.time() - start_time

    return total_time, accuracy_history


# =========================================================
# Strategy 3:
# snapshot() + persist() pipelining
# =========================================================

def train_snapshot_pipeline():

    print("\n===== Strategy 3: Snapshot() + Persist() Pipelining =====")

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()

    accuracy_history = []

    threads = []

    for epoch in range(100):

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # snapshot in memory
        snapshot = {
            'epoch': epoch,
            'model_state_dict': copy.deepcopy(model.state_dict()),
            'optimizer_state_dict': copy.deepcopy(optimizer.state_dict())
        }

        t = threading.Thread(
            target=async_save,
            args=(snapshot,
                  f'checkpoints_snapshot/epoch_{epoch}.pth')
        )

        t.start()
        threads.append(t)

        acc = evaluate(model)
        accuracy_history.append(acc)

        print(f"Epoch [{epoch+1}/100], Accuracy: {acc:.2f}%")

    for t in threads:
        t.join()

    total_time = time.time() - start_time

    return total_time, accuracy_history


# =========================================================
# Create directories
# =========================================================

os.makedirs("checkpoints_sync", exist_ok=True)
os.makedirs("checkpoints_persist", exist_ok=True)
os.makedirs("checkpoints_snapshot", exist_ok=True)

# =========================================================
# Run Experiments
# =========================================================

sync_time, sync_acc = train_sync()

persist_time, persist_acc = train_persist_pipeline()

snapshot_time, snapshot_acc = train_snapshot_pipeline()

# =========================================================
# Final Comparison
# =========================================================

print("\n================ FINAL RESULTS ================")

print(f"Synchronous Checkpointing Time: {sync_time:.2f} sec")

print(f"Persist() Pipelining Time: {persist_time:.2f} sec")

print(f"Snapshot() + Persist() Time: {snapshot_time:.2f} sec")

# =========================================================
# Plot Accuracy
# =========================================================

plt.figure(figsize=(10, 6))

plt.plot(sync_acc, label='Synchronous')
plt.plot(persist_acc, label='Persist Pipeline')
plt.plot(snapshot_acc, label='Snapshot + Persist')

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison")

plt.legend()

plt.savefig("accuracy_comparison.png")

# =========================================================
# Plot Training Time
# =========================================================

methods = [
    "Synchronous",
    "Persist Pipeline",
    "Snapshot + Persist"
]

times = [
    sync_time,
    persist_time,
    snapshot_time
]

plt.figure(figsize=(8, 5))

plt.bar(methods, times)

plt.ylabel("Training Time (sec)")
plt.title("Checkpointing Strategy Comparison")

plt.savefig("time_comparison.png")

print("\nPlots saved successfully.")
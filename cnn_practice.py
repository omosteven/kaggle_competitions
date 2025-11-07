import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.datasets import MNIST
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset, random_split
import pandas as pd
import numpy as np

df = pd.read_csv("./dataset/digit_recognition/train.csv")
df_testt = pd.read_csv("./dataset/digit_recognition/test.csv")

X = df.drop(columns=['label']).values/255.0
df_test = df_testt.values/255.0

y = df['label'].values

X = X.reshape(-1, 1, 28, 28)
df_test = df_test.reshape(-1, 1, 28, 28)
# print(X)
X_tensor = torch.tensor(X, dtype=torch.float32)
df_test_tensor = torch.tensor(df_test, dtype=torch.float32)

y_tensor = torch.tensor(y, dtype=torch.long)

dataset = TensorDataset(X_tensor, y_tensor)
# train_size = int(0.8 * len(dataset))
train_size = int(0.95 * len(dataset))
val_size = len(dataset) - train_size
train_data, val_data = random_split(dataset,[train_size, val_size])

train_transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
])

class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

augmented_train = AugmentedDataset(train_data, transform=train_transform)
train_loader = DataLoader(augmented_train, batch_size=64, shuffle=True)
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

test_loader = DataLoader(df_test_tensor, batch_size=64, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            # nn.Conv2d(64, 128, 3, padding=1),
            # nn.ReLU(),
            # nn.MaxPool2d(2,2)
        )

        # with torch.no_grad():
        #     dummy_input = torch.zeros(1, 1, 28, 28)
        #     conv_output = self.conv_layers(dummy_input)
        #     self.flattened_size = conv_output.numel()
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            # nn.Linear(self.flattened_size, 256),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

scheduler = StepLR(optimizer, step_size=2, gamma=0.5)
epochs = 25
for epoch in range(epochs):
    model.train()
    running_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        # print('out:', outputs, 'act:', labels)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
acc = correct/total
print(f"CNN Accuracy: {acc:.4f}")

model.eval()
correct, total = 0, 0
predictions  = []
with torch.no_grad():
    for imgs in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)
        predictions.extend(predicted.cpu().numpy())

# results = pd.DataFrame({
#     'ImageId': np.arrange(1, len(predictions)+1),
#     'Label': predictions
#                         })
results = pd.DataFrame(df_testt.index[0:]+1, columns=['ImageId']).join(pd.DataFrame(predictions, columns=['Label']))

results.to_csv("./results/digit_recognition_cnn.csv", index=False)
print('all predictions:', predictions)

# https://www.kaggle.com/competitions/digit-recognizer/submissions
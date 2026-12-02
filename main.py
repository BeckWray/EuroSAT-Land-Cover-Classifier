import torch
from torchvision.datasets import EuroSAT
from collections import Counter
import matplotlib.pyplot as plt
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# Set torch device as my GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load RESNET18 model with ImageNet(default) weights
model = models.resnet18(weights = models.ResNet18_Weights.DEFAULT)
# replaces the 1,000-output layer with a new 10-output layer for the land-cover classes
model.fc = nn.Linear(in_features=512, out_features=10)
# Set the model to use my GPU
model.to(device)

# Create loss function (will later be used to determine how good or bad model output is)
loss_function = nn.CrossEntropyLoss()
# Create optimizer which updates the weights
optimizer = optim.Adam(model.parameters(), lr=0.0001)


# Transforms the data so that the tensors have the shape (C x H x W), with values (3, 224, 224)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# load EuroSAT data
dataset = EuroSAT(root="data", transform=transform, download=True)

# split the data into 70/30. This gives 70% for training and 30% for validation and testing (which are split later)
train_idx, rest_idx = train_test_split(
    range(len(dataset)),
    train_size=0.70,
    stratify=dataset.targets,
    random_state=1
)

# looping through rest_idx to extract the labels of each image
rest_labels = []
for position in rest_idx:
    rest_labels.append(dataset.targets[position])

# split rest_idx 50/50 to give 15% to validation and 15% to testing 
validation_idx, test_idx = train_test_split(
    rest_idx,
    train_size=0.50,
    stratify=rest_labels,
    random_state=1
)

# Subset each data set to create reference to original data sets
train_set = Subset(dataset, train_idx)
validation_set = Subset(dataset, validation_idx)
test_set = Subset(dataset, test_idx)

# Load batches of data for each Subset
train_set_loader = DataLoader(
    train_set,
    batch_size=32,
    shuffle=True
)
validation_set_loader = DataLoader(
    validation_set,
    batch_size=32,
)
test_set_loader = DataLoader(
    test_set,
    batch_size=32
)


# Training Loop
model.train()
loss_total = 0;
for images, labels in train_set_loader:
    images = images.to(device)
    labels = labels.to(device)

    outputs = model(images)
    loss = loss_function(outputs, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss_total += loss.item()

print(loss_total / len(train_set_loader))

# Validation Loop
model.eval()
correct = 0
with torch.no_grad():
    for images, labels in validation_set_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = torch.Tensor.argmax(outputs, dim=1)
        correct += (predictions == labels).sum().item()

accuracy = correct / len(validation_set)
print(accuracy)










# Extract the index from each image
# counts = Counter(dataset.targets)
# n = 0
# image_indexes = []
# for index in range(10):
#     image_indexes.append(n)
#     n += counts[index]

# # create subplots to display images in a table
# fig, ax = plt.subplots(2, 5, figsize=(14, 6))
# ax = ax.flatten() # flatten converts the 2,5 subplot into 1,10 so that ax can be used in the loop below

# # loop through image_indexes, enumerating position and index so they can be used to extract image and title from the dataset
# for position, index in enumerate(image_indexes):
#     image_tuple = dataset[index]
#     image = image_tuple[0]
#     image = image.permute(1, 2, 0)
#     title = image_tuple[1]
#     ax[position].set_title(f"{dataset.classes[title]}")
#     ax[position].imshow(image)

# plt.show()

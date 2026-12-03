import torch
from torchvision.datasets import EuroSAT
import matplotlib.pyplot as plt
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Set torch device as my GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load RESNET18 model with ImageNet(default) weights
model = models.resnet18(weights = models.ResNet18_Weights.DEFAULT)

# set constants so model settings can be changed for testing
TRAIN = False # IMPORTANT: "TRAIN = True" will overwrite the weights file
FREEZE_WEIGHTS = False

if FREEZE_WEIGHTS:
    BEST_WEIGHT = "best_model_final_layer_only.pth"
    CURVES_FILE = "training_curves_final_layer_only.png"
else:
    BEST_WEIGHT = "best_model_finetuned.pth"
    CURVES_FILE = "training_curves.png"

if FREEZE_WEIGHTS:
    # loop to freeze the pretrained weights so a test can be run on only the new final layer
    for parameter in model.parameters():
        parameter.requires_grad = False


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
    T.Resize((224, 224)), # resize images to 224x224 pixels from 64x64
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

# function to check accuracy
def evaluate(loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.Tensor.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()

    accuracy = correct / len(loader.dataset)
    return accuracy

if TRAIN:
    average_training_loss_list = [] 
    validation_accuracy_list = []
    training_accuracy_list = []
    average_validation_loss_list = []

    curr_best_validation = 0

    # epoch loop
    for epoch in range(5):

        # Training Loop
        model.train() # set model to training mode
        loss_total = 0
        training_correct = 0
        for images, labels in train_set_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_function(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_total += loss.item()

            training_predictions = torch.Tensor.argmax(outputs, dim=1)
            training_correct += (training_predictions == labels).sum().item()

        average_training_loss = loss_total / len(train_set_loader)
        training_accuracy = training_correct / len(train_set)

        # Validation Loop
        model.eval() # set model to evaluation mode
        correct = 0
        validation_loss_total = 0
        with torch.no_grad():
            for images, labels in validation_set_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                validation_loss = loss_function(outputs, labels)
                validation_predictions = torch.Tensor.argmax(outputs, dim=1)
                correct += (validation_predictions == labels).sum().item()
                validation_loss_total += validation_loss.item()

        accuracy = correct / len(validation_set)
        average_validation_loss = validation_loss_total / len(validation_set_loader)

        print(f"Epoch Number: {epoch + 1}\nAverage Training Loss: {average_training_loss:.4f}\nTraining Accuracy: {training_accuracy:.4f}\nValidation Accuracy: {accuracy:.4f}\nAverage Validation Loss: {average_validation_loss:.4f}\n")

        average_training_loss_list.append(average_training_loss)
        validation_accuracy_list.append(accuracy)
        training_accuracy_list.append(training_accuracy)
        average_validation_loss_list.append(average_validation_loss)

        if accuracy > curr_best_validation:
            curr_best_validation = accuracy
            torch.save(model.state_dict(), BEST_WEIGHT)

    # training curve plots
    fig, ax = plt.subplots(1, 2)

    ax[0].plot(average_training_loss_list, label="Training Loss")
    ax[0].plot(average_validation_loss_list, label="Validation Loss")
    ax[0].set_title("Training/Validation Loss")
    ax[0].legend()

    ax[1].plot(training_accuracy_list, label="Training Accuracy")
    ax[1].plot(validation_accuracy_list, label="Validation Accuracy")
    ax[1].set_title("Training/Validation Accuracy")
    ax[1].legend()
    plt.savefig(CURVES_FILE)

# load best weights from epoch
model.load_state_dict(torch.load(BEST_WEIGHT, map_location=device))

# Validation score
print(f"Validation Score: {evaluate(validation_set_loader):.4f}")
# Test score
print(f"Test Score: {evaluate(test_set_loader):.4f}")


# Collect Test predictions
all_predictions = []
all_labels = []
model.eval()
with torch.no_grad():
    for images, labels in test_set_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = torch.Tensor.argmax(outputs, dim=1)
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())


# Check difference between all_predictions and all_labels
incorrect = 0
for prediction, label in zip(all_predictions, all_labels):
    if prediction != label:
        incorrect += 1
print(f"Number of incorrectly labeled images: {incorrect}")

# print matrix showing the correct/incorrect images from each class
print(confusion_matrix(all_labels, all_predictions))

# find mistaken images
mistakes = []
for i, (label, prediction) in enumerate(zip(all_labels, all_predictions)):
    if prediction != label:
        mistakes.append((test_idx[i], label, prediction))


# Create copy of dataset so mistaken images can be plotted without reversing the normalization transform
raw_dataset = EuroSAT(root="data")

fig, ax = plt.subplots(2, 5, figsize=(14, 7))
ax = ax.flatten()

# Loop to plot 10 mistaken images (a random draw of 10 images from the 98 mistakes)
for position, (dataset_position, label, prediction) in enumerate(mistakes[:10]):
    image = raw_dataset[dataset_position][0]
    ax[position].imshow(image)
    ax[position].set_title(f"True: {dataset.classes[label]}\nPredicted: {dataset.classes[prediction]}", fontsize=9)

plt.savefig("mistaken_images.png")

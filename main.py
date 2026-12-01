from torchvision.datasets import EuroSAT
from collections import Counter
import matplotlib.pyplot as plt
import torchvision.transforms as T
from torch.utils.data import DataLoader
dataset = EuroSAT(root="data", transform=T.PILToTensor(), download=True)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)
batch = next(iter(loader))
image, label = batch
print(label)

counts = Counter(dataset.targets)
start = 0
image_indexes = []
for index in range(10):
    image_indexes.append(start)
    start += counts[index]

fig, ax = plt.subplots(2, 5, figsize=(14, 6))
ax = ax.flatten()

for position, index in enumerate(image_indexes):
    image_tuple = dataset[index]
    image = image_tuple[0]
    image = image.permute(1, 2, 0)
    title = image_tuple[1]
    ax[position].set_title(f"{dataset.classes[title]}")
    ax[position].imshow(image)

plt.show()

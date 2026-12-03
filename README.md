# EuroSAT Land-Cover Image Classifier

A PyTorch image classifier that sorts satellite images into 10 land-cover classes using a fine-tuned ResNet18 model. I was able to reach 97.58% accuracy on a controlled test.


## Dataset

- EuroSAT dataset is based on Sentinel-2 satellite images covering 13 spectral bands and consisting of 10 classes with 27,000 labeled and geo-referenced samples. I used the RGB version of the dataset. https://www.tensorflow.org/datasets/catalog/eurosat
- The dataset contains 10 classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake.
- There is a slight imbalance in the number of images for each class. This affected how the data was split for training/validation/testing. (split details below)

## Approach

**Split.** Stratified 70/15/15 split (18,900 training images / 4,050 validation images / 4,050 testing images), Seed: 'random_state=1'. The data was stratified to ensure that there was a proportionate split of images from each class. 

**Model.** ResNet18 pretrained on ImageNet, with its final layer replaced by a new 10-output layer.

**Preprocessing.** Images are resized to 224x224 pixels, converted to tensors, and normalized with ImageNet. (The ResNet18 model is pretrained on ImageNet, so the images must be standardized to the format of the ImageNet data.)

**Training Setting.** Adam optimizer, learning rate 0.0001, batch size 32, 5 epochs. The weights from the epoch with the best validation accuracy are kept.

## Results

![Training curves](training_curves.png)

### Training:
Six full training runs were done with identical settings and the scores showed a consistent pattern. Validation accuracy climbed quickly in the first epoch or two, then tapered off, sometimes climbing slightly towards the end and sometimes falling off slightly. Training loss tended to decrease until the run was over.

### Training on final layer only:
One test trained on only the final layer and froze the weights, and reached 89.2% validation accuracy after 5 epochs. This means that the model trained on the whole network was pretty far ahead. However, the frozen model was still improving at epoch 5, so given more training time maybe it would be closer or better.

![Training curves for final layer only test](training_curves_final_layer_only.png)

### Final Test (This test was done using the best model/weights from training):
- Validation Score: 97.60%
- Test Score: 97.58%
- Out of 4,050 images in the test, 98 were labeled incorrectly by the model

## Errors

![Example set of 10 images out of the 98 that were incorrectly labeled](mistaken_images.png)

Confusion matrix: <br>
```python
[[441   0   0   0   0   1   4   0   1   3]
[  0 442   4   0   0   2   0   0   0   2]
[  1   0 437   0   0   8   3   0   0   1]
[  2   0   1 368   0   0   0   0   4   0]
[  0   0   1   2 368   0   2   2   0   0]
[  2   0   5   0   0 291   0   0   1   1]
[ 15   0   4   0   0   4 352   0   0   0]
[  0   0   0   0   4   0   0 446   0   0]
[  7   1   3   3   0   1   0   0 359   1]
[  0   0   0   0   0   1   0   0   1 448]]
```
<br>
This matrix shows correctly labeled images on the diagonal line from the top left to bottom right (all of the numbers over 200). Every other number over 0 is an incorrectly labeled image. On row 6 column 0, you will see 15, these are the mistakes made when comparing "PermanentCrop" and "AnnualCrop" class images that were incorrect.

The most common error was on the "PermanentCrop" class of images. On the test run, 23 of 375 were wrong. Prior to training, I predicted that "Forest" and "SeaLake" would cause the most errors, and "PermanentCrop" and "AnnualCrop" would be second. My prediction on the crop classes holds up, but surprisingly the forest and sealake classes had very few errors despite being very similar in texture and color. I believe the reason the crop classes caused so many errors is that, based on what i've seen from the image samples, they have inconsistent patterns and colors, so maybe the model couldn't get a solid understanding of what to look for in them.

## How to run

PyTorch Version: Stable - 2.15.0
CUDA Version: 13.4
I ran the model on an Nvidia RTX 3080ti GPU. It's not a very intensive model or training set, so each epoch averaged about 1 minute 30 seconds.

1. Install the requirements: `torch`, `torchvision`, `scikit-learn`, `matplotlib`.
2. Run `main.py`. The dataset downloads automatically into the `data/` file. 
3. At the top of `main.py`:
    - `TRAIN`: Set to `True` trains and saves the best weights; Set to 'False' loads the saved weights and only evaluates.  
    - `FREEZE_WEIGHTS`: Set to `True` trains on only the final layer; Set the `False` trains on the whole network.
    - IMPORTANT: Atleast one training run must be done with `TRAIN` set to `True` so that the weights can be stored.
    
## AI USE

This project was intended to be a learning experience for me, so I was intentional with my AI use.

What AI assisted with:
- Brainstorming/solidifying the project idea prior to starting.
- Helping me understand a specific section of code if I got stuck, acting like a tutor would (asking questions and giving hints rather than feeding me the code).
- Occasionally, before large training runs, or before important GitHub commits, I would have AI review the code to make sure there weren't any catastrophic bugs that would destroy the progress that I had made.

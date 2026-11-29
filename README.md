# Explainable COVID-19 Chest X-Ray Classifier

A learning and portfolio project that fine-tunes a pretrained **ResNet18** to classify chest X-ray images into four categories: **COVID**, **Lung_Opacity**, **Normal**, and **Viral Pneumonia**. The notebook also uses **Grad-CAM** to visualize image regions that contribute to predictions.

> **Disclaimer:** This project is for educational purposes only. It is not a medical device and must not be used to diagnose, treat, or make health decisions.

## Problem description

Chest X-ray images can show patterns associated with different respiratory conditions, but interpreting these patterns is a complex visual task. This project formulates the problem as a **four-class, single-image classification problem**:

- decide whether an input chest X-ray belongs to **COVID**, **Lung_Opacity**, **Normal**, or **Viral Pneumonia**;
- learn visual patterns from labeled radiography images with a convolutional neural network; and
- provide a qualitative explanation of the model's prediction with Grad-CAM.

Each X-ray is processed as a 224 x 224 RGB image and assigned exactly one of the four class labels.

![Examples of the four chest X-ray classes](assets/images_to_task.svg)

| Class | Clinical/visual description | Dataset images |
|---|---|---:|
| COVID | Chest X-ray showing signs of COVID-19 infection | 3,616 |
| Lung_Opacity | Non-COVID lung opacity, such as inflammation or fluid-related patterns | 6,012 |
| Normal | Healthy lung appearance with no evidence of pneumonia or opacity | 10,192 |
| Viral Pneumonia | Chest X-ray showing signs of non-COVID viral pneumonia | 1,345 |

The goal is not to replace a radiologist or provide a diagnosis. The model is a learning project that demonstrates how transfer learning and explainability can be applied to medical-image classification.

## Results

The best checkpoint was selected using validation loss and evaluated on a held-out test split of 2,120 images.

| Test metric | Result |
|---|---:|
| Accuracy | **95.47%** |
| Test loss | 0.1101 |
| Macro F1-score | 0.9586 |
| Balanced accuracy | 0.9664 |
| Multiclass ROC AUC (one-vs-rest) | 0.9962 |

Accuracy is calculated from the class-wise correct counts below; the notebook's classification report rounds it to 0.95.

| Class | Support | Precision | Recall | F1-score | Correct |
|---|---:|---:|---:|---:|---:|
| COVID | 363 | 0.99 | 0.98 | 0.98 | 355 / 363 |
| Lung_Opacity | 602 | 0.92 | 0.95 | 0.93 | 573 / 602 |
| Normal | 1,020 | 0.97 | 0.94 | 0.96 | 962 / 1,020 |
| Viral Pneumonia | 135 | 0.93 | 0.99 | 0.96 | 134 / 135 |

The best validation loss was 0.1120 at epoch 23. ROC AUC measures class discrimination; it should not be interpreted as a probability-calibration metric.

## Grad-CAM

Grad-CAM heatmaps are generated from the final ResNet block (`layer4[-1]`) to provide a qualitative view of where the model attends. They are an interpretability aid, not proof that a prediction is correct or clinically grounded.

![Class-wise Grad-CAM visualizations](assets/Grad-CAM%20Visualization.svg)

## Dataset

The project uses the [COVID-19 Radiography Database on Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database). The notebook uses the `images/` folders and excludes the accompanying segmentation masks.

| Class | Images |
|---|---:|
| COVID | 3,616 |
| Lung_Opacity | 6,012 |
| Normal | 10,192 |
| Viral Pneumonia | 1,345 |
| **Total** | **21,165** |

Images are split by class into **80% training, 10% validation, and 10% test** using `splitfolders` with seed `42`. This is a random image-level split; the notebook does not group images by patient or hospital. Therefore, the reported test results are not patient-independent or external-site validation.

## Model and training

- **Backbone:** ImageNet-pretrained ResNet18 from `torchvision`
- **Classifier:** A linear layer from 512 features to 4 class logits (the notebook configures dropout at 0)
- **Input:** Resize to 224 x 224, then normalize with ImageNet statistics
- **Training augmentation:** Random horizontal flips, small affine transformations, and brightness/contrast jitter
- **Class imbalance:** Inverse-frequency class weights passed to cross-entropy loss
- **Optimizer:** AdamW with differential learning rates across ResNet blocks and the classifier; weight decay `1e-4`
- **Scheduler:** `ReduceLROnPlateau`
- **Batch size / epochs:** 32 / 25
- **Training environment:** Google Colab with an NVIDIA T4 GPU; the notebook estimates 55-60 minutes for a full run

```mermaid
flowchart LR
    A["Chest X-ray<br/>224 x 224 x 3"] --> B["ResNet18 convolutional backbone<br/>ImageNet-pretrained"]
    B --> C["Global average pooling"]
    C --> D["512-dimensional feature vector"]
    D --> E["Linear classifier<br/>512 -> 4"]
    E --> F["COVID / Lung_Opacity<br/>Normal / Viral Pneumonia"]
```

The pretrained convolutional backbone extracts hierarchical image features. The original 1,000-class ImageNet fully connected layer is replaced with a 512-to-4 linear head for this project. Grad-CAM is derived from the final convolutional block, `layer4[-1]`.

## Run the notebook

The notebook was developed for Google Colab with GPU acceleration. It can also be opened in Jupyter with Python 3.10 or later and compatible PyTorch/torchvision packages.

1. Open [`classifier_ct.ipynb`](classifier_ct.ipynb) in Colab and select a GPU runtime.
2. Install the notebook's non-PyTorch dependencies if they are not already available:

   ```bash
   pip install kaggle split-folders scikit-learn seaborn
   ```

   For a local environment, install a PyTorch/torchvision build compatible with your Python version and hardware using the [official instructions](https://pytorch.org/get-started/locally/).
3. Create a Kaggle API token and make `kaggle.json` available to the notebook. **Do not commit this file or expose its credentials.**
4. Download and extract the dataset. The notebook expects the extracted class folders under `dataset/COVID-19_Radiography_Dataset`:

   ```bash
   kaggle datasets download -d tawsifurrahman/covid19-radiography-database
   unzip -q covid19-radiography-database.zip -d dataset
   ```

5. Run the notebook cells in order. It prepares the image folders, creates the splits, trains the model, evaluates it, and generates Grad-CAM visualizations.

The notebook saves the best validation-loss checkpoint as `best_model.pth`. A checkpoint is also available in this repository at [`outputs/ResNet-18_best_model.pth`](outputs/ResNet-18_best_model.pth).

## Use the provided checkpoint

The following example loads one image and prints its predicted class probabilities:

```python
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

class ResNet18Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.0),
            nn.Linear(self.model.fc.in_features, 4),
        )

    def forward(self, x):
        return self.model(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet18Classifier().to(device)
state_dict = torch.load(
    "outputs/ResNet-18_best_model.pth",
    map_location=device,
    weights_only=True,
)
model.load_state_dict(state_dict)
model.eval()

class_names = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

image = Image.open("path/to/xray.png").convert("RGB")
input_tensor = preprocess(image).unsqueeze(0).to(device)

with torch.no_grad():
    probabilities = torch.softmax(model(input_tensor), dim=1)[0].cpu()

for name, probability in zip(class_names, probabilities):
    print(f"{name}: {probability:.1%}")
```

## Limitations

- The split is image-level rather than patient- or hospital-level. The test score does not establish performance on entirely new patients or institutions.
- The dataset is limited to its source images and may not represent other populations, imaging equipment, or acquisition protocols.
- This model classifies individual images and does not consider a complete study, patient history, symptoms, or laboratory results.
- Grad-CAM visualizations are qualitative and do not provide a clinical explanation or guarantee correctness.

## Acknowledgements

- **Dataset:** We thank the contributors to the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) for collecting and sharing the images. The notebook identifies the collection as compiled by researchers from Qatar University and the University of Dhaka. Please consult the Kaggle page for the dataset's original terms and attribution requirements.
- **Model tooling:** The ResNet18 architecture and pretrained ImageNet weights are provided through [Torchvision](https://pytorch.org/vision/stable/models/resnet.html), part of the PyTorch project.

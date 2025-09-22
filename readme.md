# Cat Facial Keypoint Detection using a ResNet50-FPN Architecture

## 📜 Overview

This project implements a deep learning model for detecting facial keypoints on cat images from the CAT Dataset. The primary goal is to accurately predict the coordinates of 9 distinct facial landmarks: eyes, ears, and mouth. The model leverages a sophisticated computer vision architecture, combining a pre-trained **ResNet50** backbone with a **Feature Pyramid Network (FPN)** for multi-scale feature extraction, followed by a dense regression head to predict the keypoint coordinates.


---

## 📋 Table of Contents
- [Dataset](#-dataset)
- [Methodology](#-methodology)
  - [Data Preprocessing](#-data-preprocessing)
  - [Model Architecture](#-model-architecture)
  - [Training](#-training)
- [Results](#-results)
- [How to Use](#-how-to-use)
- [Future Work](#-future-work)

---

## 📊 Dataset

The model was trained on the **CAT Dataset**, which contains thousands of cat images with corresponding annotations for facial features.

- **Images**: Standard `.jpg` files of various cat breeds, poses, and lighting conditions.
- **Annotations**: Each image has a corresponding `.cat` file containing a sequence of numbers. The first number indicates the count of keypoints, followed by the `(x, y)` coordinates for each of the 9 landmarks:
    1.  `LEFT_EYE`
    2.  `RIGHT_EYE`
    3.  `MOUTH`
    4.  `LEFT_EAR_1` (base)
    5.  `LEFT_EAR_2` (mid)
    6.  `LEFT_EAR_3` (tip)
    7.  `RIGHT_EAR_1` (base)
    8.  `RIGHT_EAR_2` (mid)
    9.  `RIGHT_EAR_3` (tip)

---

## ⚙️ Methodology

### Data Preprocessing
To ensure model stability and performance, the data underwent the following preprocessing steps:

1.  **Image Normalization**: All images were resized to `224x224` pixels to match the input dimensions of the ResNet50 model. Pixel values were scaled from the `[0, 255]` range to the `[0.0, 1.0]` range by dividing by `255.0`.
2.  **Label Normalization**: The `(x, y)` keypoint coordinates were normalized to be proportional to the image dimensions. This makes the model's predictions scale-invariant.
    - $x_{norm} = x_{pixel} / \text{image\_width}$
    - $y_{norm} = y_{pixel} / \text{image\_height}$

### Model Architecture
The network architecture is designed for robust feature detection at multiple scales, which is crucial for accurate keypoint localization.

1.  **Backbone (Feature Extractor)**: A **ResNet50** model, pre-trained on ImageNet, is used as the primary feature extractor. Its deep convolutional layers are excellent at identifying hierarchical features in images. The top classification layer of ResNet50 was excluded (`include_top=False`).

2.  **Feature Pyramid Network (FPN)**: An FPN was built on top of the ResNet50 backbone. The FPN enhances standard convolutional networks by adding top-down pathways to combine high-level semantic features with low-level, high-resolution features. This allows the model to detect landmarks accurately regardless of their size or the cat's pose. Feature maps from `conv3_block4_out`, `conv4_block6_out`, and `conv5_block3_out` of the ResNet50 were used as inputs to the FPN.

3.  **Regression Head**: The multi-scale feature maps from the FPN are flattened and concatenated. This combined feature vector is then fed into a sequential regression head consisting of four `Dense` layers with `ReLU` activation and `BatchNormalization`. The starting number of nodes is 256, halving at each layer. The final output layer is a `Dense` layer with 18 neurons (for 9 keypoints with 2 coordinates each) and a `sigmoid` activation function, which outputs the normalized coordinates in the `[0, 1]` range.

### Training
- **Loss Function**: **Mean Squared Error (MSE)** was used, as it is a standard and effective loss function for regression tasks like coordinate prediction.
- **Optimizer**: The model was trained using the **Adam** optimizer with a learning rate of `0.0005`.
- **Data Split**: The dataset was split into an 80% training set and a 20% validation set.
- **Epochs**: The model was trained for **40 epochs** with a batch size of **32**.

---

## 📈 Results

The model successfully learned to identify the facial keypoints with a high degree of accuracy. The validation loss (`val_loss`) converged to a low value (around **0.0086**), indicating good generalization on unseen data.

Below is a comparison between the ground truth keypoints and the model's predictions on a test image:

![Ground Truth vs Predicted Keypoints](plots/output.png)

*The left image shows the ground truth labels, and the right image shows the model's predicted labels.*

![](plots/output1.png)
---

## 🚀 How to Use

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/cat-facial-keypoint-detection.git](https://github.com/your-username/cat-facial-keypoint-detection.git)
    cd cat-facial-keypoint-detection
    ```

2.  **Install dependencies:**
    ```bash
    pip install numpy opencv-python matplotlib tensorflow scikit-learn
    ```

3.  **Run Prediction:**
    Use the `predict_image(path, model)` function from the notebook to make predictions on a new cat image. Ensure the model is trained or loaded first.

---

## 🔮 Future Work
- **Data Augmentation**: Implement data augmentation techniques (e.g., rotation, flipping, brightness changes) to improve model robustness.
- **Different Architectures**: Experiment with other modern backbones like EfficientNet or Vision Transformers (ViT).
- **Deployment**: Deploy the trained model as a web application or API for real-time inference.
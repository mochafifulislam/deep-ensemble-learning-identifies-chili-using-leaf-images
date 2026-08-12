# 🌶️ Deep Ensemble Learning for Chili Variety Identification Using Leaf Images

[![Conference](https://img.shields.io/badge/IC3INA-2026-blue.svg)](https://ic3ina.org/)
[![Method](https://img.shields.io/badge/Method-ResNet18%20%2B%20StackingClassifier-green.svg)]()
[![Dataset](https://img.shields.io/badge/Dataset-2077%20Leaf%20Images-orange.svg)]()

An experimental **deep learning and ensemble learning framework for identifying Indonesian chili varieties from leaf images** using **ResNet18**, **GridSearchCV**, and **StackingClassifier**.

This repository contains the supplementary materials, experimental results, evaluation metrics, hyperparameter configurations, and computational analysis associated with the research:

> **Deep Ensemble Learning Identifies Chili Using Leaf Images**

The study compares two ResNet18-based classification pipelines:

1. **ResNet18 Transfer Learning + GridSearchCV** — baseline approach
2. **ResNet18 Feature Extraction + StackingClassifier + GridSearchCV** — proposed ensemble approach

The proposed stacking-based pipeline achieves **92% test accuracy**, outperforming the transfer-learning baseline at **88%**, while requiring substantially less computation during hyperparameter optimization.

---

## 📌 Research Overview

Accurate identification of chili varieties is important for agricultural applications such as:

* Seed certification
* Plant breeding
* Crop quality control
* Digital agriculture
* Automated plant phenotyping

Traditional identification often relies on visual inspection by experts. However, closely related chili varieties can have highly similar leaf shapes and textures, making manual identification difficult and potentially inconsistent.

This research investigates whether **deep visual features extracted by ResNet18**, combined with **ensemble classification**, can provide an accurate and computationally efficient solution for fine-grained chili variety identification.

---

## 🎯 Research Objectives

The study aims to:

* Identify chili varieties automatically from leaf images.
* Evaluate the effectiveness of pretrained **ResNet18** features.
* Compare transfer learning with an ensemble-based classification strategy.
* Optimize model hyperparameters using **GridSearchCV**.
* Evaluate classification performance using accuracy, precision, recall, and F1-score.
* Analyze computational efficiency between the two pipelines.
* Investigate the potential of ensemble learning for practical agricultural applications.

---

## 🌱 Chili Varieties

The dataset consists of four Indonesian chili varieties:

| Class               | Number of Images |
| :------------------ | ---------------: |
| **Carvi Agrihorti** |              675 |
| **Ciko**            |              420 |
| **Lingga**          |              411 |
| **Tanjung**         |              571 |
| **Total**           |        **2,077** |

The dataset is moderately balanced, with Carvi Agrihorti having the largest number of samples and Lingga the smallest.

---

## 📊 Dataset Split

The dataset is divided into training and testing sets using an **80:20 stratified split**:

```text
Total Dataset
    │
    ├── 80% Training → 1,661 images
    │
    └── 20% Testing  →   416 images
```

The split preserves the distribution of chili varieties between the training and testing subsets.

---

## 🖼️ Image Preprocessing

Each leaf image undergoes the following preprocessing pipeline:

```text
Original Image
      │
      ▼
Resize
224 × 224
      │
      ▼
Convert to PyTorch Tensor
      │
      ▼
ImageNet Normalization
      │
      ▼
ResNet18
```

Images are resized to **224 × 224 pixels**, matching the standard ResNet18 input dimension.

ImageNet normalization is applied using:

```text
Mean = [0.485, 0.456, 0.406]
Std  = [0.229, 0.224, 0.225]
```

No additional augmentation such as random cropping, flipping, or rotation is applied. This design evaluates the models under relatively realistic conditions where users capture leaf images using ordinary smartphones without controlled lighting or fixed camera distances.

---

# 🧠 Model Architecture

The research evaluates two different machine-learning pipelines using the same pretrained **ResNet18** backbone.

```text
                         Chili Leaf Image
                                │
                                ▼
                         Preprocessing
                                │
                                ▼
                         Pretrained
                           ResNet18
                                │
                    ┌───────────┴───────────┐
                    │                       │
                    ▼                       ▼
             Pipeline 1               Pipeline 2
          Transfer Learning        Feature Extraction
                    │                       │
                    ▼                       ▼
              Classifier              512-D Features
                    │                       │
                    │                ┌──────┴──────┐
                    │                ▼             ▼
                    │              SVM      Decision Tree
                    │                │             │
                    │                └──────┬──────┘
                    │                       ▼
                    │                Logistic Regression
                    │                       │
                    └───────────────┬───────┘
                                    ▼
                              Final Prediction
```

The complete research framework consists of preprocessing, an 80:20 train-test split, two parallel classification pipelines, and a common evaluation stage.

---

# 🔵 Pipeline 1 — ResNet18 Transfer Learning

The first pipeline serves as the baseline.

A pretrained **ResNet18** model trained on ImageNet is used as the backbone. The original fully connected layer is replaced with custom classification blocks for the four chili varieties.

### Architecture

The modified network consists of:

* ResNet18 backbone
* 512-dimensional backbone representation
* `pre_net`

  * Linear layer
  * ReLU
  * BatchNorm
  * Dropout (`p = 0.3`)
* Tanh activation
* `post_net`
* Four-class output

The backbone is kept frozen (`freeze=True`) in the selected configuration.

### Training

The baseline uses:

* Cross-entropy loss
* Adam optimizer
* Early stopping
* Patience = 10 epochs
* Best validation weights restored

Hyperparameter optimization is performed using **5-fold GridSearchCV**.

### Search Space

| Hyperparameter  | Values        |
| :-------------- | :------------ |
| Batch Size      | 32, 64        |
| Learning Rate   | 0.001, 0.0001 |
| Maximum Epochs  | 100           |
| Freeze Backbone | True          |

The best configuration uses:

```text
Batch Size      = 32
Learning Rate   = 0.0001
Freeze Backbone = True
CV Accuracy     = 87.06%
```

---

# 🟢 Pipeline 2 — ResNet18 + StackingClassifier

The second pipeline is the proposed ensemble approach.

Instead of fine-tuning the complete CNN, **ResNet18 is used as a fixed feature extractor**.

The final fully connected layer is replaced with `nn.Identity()`, and the global average pooling output is used as a **512-dimensional feature vector**.

```text
Leaf Image
    │
    ▼
ResNet18
    │
    ▼
Global Average Pooling
    │
    ▼
512-D Feature Vector
    │
    ├───────────────┐
    ▼               ▼
   SVM        Decision Tree
    │               │
    └───────┬───────┘
            ▼
   Logistic Regression
        Meta-Learner
            │
            ▼
     Chili Variety
```

---

## 🔹 Level-0 Base Learners

Two different classifiers are used as base learners:

### SVM with RBF Kernel

The Support Vector Machine uses an RBF kernel to construct flexible decision boundaries within the 512-dimensional feature space.

### Decision Tree

The Decision Tree learns hierarchical classification rules based on feature thresholds.

The two classifiers have different inductive biases, providing diversity that can be exploited by the stacking architecture.

---

## 🔸 Level-1 Meta-Learner

The predictions from the base learners are passed to a **Logistic Regression classifier**.

The meta-learner learns how to combine the predictions from SVM and Decision Tree to produce the final chili-variety prediction.

---

## 🔍 Cross-Validation & Hyperparameter Optimization

The stacking classifier uses **5-fold cross-validation** to reduce the risk of data leakage when generating predictions for the meta-learner.

GridSearchCV is then used to optimize the ensemble configuration.

### Search Space

| Component           | Hyperparameter | Values  |
| :------------------ | :------------- | :------ |
| SVM                 | C              | 10, 20  |
| SVM                 | Kernel         | RBF     |
| Decision Tree       | Criterion      | Entropy |
| Decision Tree       | Max Depth      | 10, 20  |
| Logistic Regression | C              | 10, 20  |

### Best Configuration

```text
SVM:
    C       = 10
    Kernel  = RBF

Decision Tree:
    Criterion = Entropy
    Max Depth = 20

Logistic Regression:
    C = 20

Best CV Accuracy = 91.63%
```

---

# 📏 Evaluation Metrics

Both pipelines are evaluated using four standard classification metrics:

### Accuracy

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

### Precision

```text
Precision = TP / (TP + FP)
```

### Recall

```text
Recall = TP / (TP + FN)
```

### F1-Score

```text
F1 = 2 × (Precision × Recall)
       / (Precision + Recall)
```

A confusion matrix is also generated to analyze which chili varieties are most frequently confused with one another.

---

# 📈 Experimental Results

## Cross-Validation Performance

| Pipeline                      | Best CV Accuracy |
| :---------------------------- | ---------------: |
| ResNet18 Transfer Learning    |       **87.06%** |
| ResNet18 + StackingClassifier |       **91.63%** |

The stacking pipeline improves cross-validation accuracy by approximately **4.6 percentage points** over the transfer-learning baseline.

---

# 🏆 Test Set Performance

The final evaluation is performed on **416 previously unseen test images**.

## ResNet18 Transfer Learning

| Variety              | Precision |   Recall | F1-Score | Support |
| :------------------- | --------: | -------: | -------: | ------: |
| Carvi Agrihorti      |      0.98 |     0.96 |     0.97 |     135 |
| Ciko                 |      0.79 |     0.73 |     0.76 |      84 |
| Lingga               |      0.84 |     0.82 |     0.83 |      82 |
| Tanjung              |      0.84 |     0.94 |     0.89 |     115 |
| **Accuracy**         |           |          | **0.88** | **416** |
| **Macro Average**    |  **0.86** | **0.86** | **0.86** | **416** |
| **Weighted Average** |  **0.88** | **0.88** | **0.88** | **416** |

---

## ResNet18 + StackingClassifier

| Variety              | Precision |   Recall | F1-Score | Support |
| :------------------- | --------: | -------: | -------: | ------: |
| Carvi Agrihorti      |      0.98 |     0.95 |     0.97 |     135 |
| Ciko                 |      0.86 |     0.83 |     0.85 |      84 |
| Lingga               |      0.90 |     0.91 |     0.91 |      82 |
| Tanjung              |      0.90 |     0.96 |     0.93 |     115 |
| **Accuracy**         |           |          | **0.92** | **416** |
| **Macro Average**    |  **0.91** | **0.91** | **0.91** | **416** |
| **Weighted Average** |  **0.92** | **0.92** | **0.92** | **416** |

---

# ⚡ Computational Efficiency

One of the key findings is the substantial difference in computational cost.

| Method                        | Refit Time | GridSearchCV Time |
| :---------------------------- | ---------: | ----------------: |
| ResNet18 Transfer Learning    |   142.82 s |        2,464.21 s |
| ResNet18 + StackingClassifier |    11.70 s |          364.02 s |

The stacking approach requires approximately **7× less GridSearchCV computation time**:

```text
Transfer Learning : 2,464.21 seconds
Stacking          :   364.02 seconds

Speedup ≈ 6.77×
```

The major efficiency gain comes from extracting ResNet18 features once and then training lightweight classifiers, rather than repeatedly backpropagating through the CNN during every training epoch and cross-validation fold.

---

# 🔎 Key Findings

### 1. Stacking improves classification accuracy

The proposed ensemble achieves:

```text
Transfer Learning : 88%
Stacking          : 92%
```

This represents a **4 percentage-point improvement on the held-out test set**.

### 2. Difficult classes benefit from ensemble learning

The largest improvements occur in the more challenging classes:

| Class  | Transfer Learning Recall | Stacking Recall | Improvement |
| :----- | -----------------------: | --------------: | ----------: |
| Ciko   |                      73% |         **83%** |      +10 pp |
| Lingga |                      82% |         **91%** |       +9 pp |

The stacking architecture combines the different decision behaviors of SVM and Decision Tree through Logistic Regression, allowing the ensemble to correct some individual classifier errors.

### 3. Stacking is substantially more computationally efficient

The proposed method reduces GridSearchCV time from approximately **41 minutes to 6 minutes**:

```text
Transfer Learning : ≈ 41 minutes
Stacking          : ≈ 6 minutes
```

This makes the feature-extraction + ensemble approach attractive for scenarios where computational resources are limited.

---

# 🖥️ Experimental Environment

All computational experiments were conducted on the **HPC Nebula**.

| Component           | Specification   |
| :------------------ | :-------------- |
| System              | HPC Nebula      |
| OS                  | Linux           |
| CPU                 | Intel, 96 cores |
| RAM                 | 201 GB          |
| GPU                 | Not used        |
| Language            | Python          |
| Deep Learning       | PyTorch         |
| Computer Vision     | torchvision     |
| Machine Learning    | scikit-learn    |
| Numerical Computing | NumPy           |
| Data Processing     | Pandas          |

## The experiments were performed using **CPU-based computation without GPU acceleration**.

# 🛠️ Technology Stack

```text
Python
│
├── PyTorch
│   └── ResNet18
│
├── torchvision
│   └── Image preprocessing
│
├── scikit-learn
│   ├── GridSearchCV
│   ├── SVM
│   ├── Decision Tree
│   ├── Logistic Regression
│   └── StackingClassifier
│
├── NumPy
└── Pandas
```

The implementation uses PyTorch, torchvision, scikit-learn, NumPy, and Pandas.

---

# 🔒 Code Availability

The repository provides supplementary experimental materials associated with the research.

Depending on repository access restrictions, the materials may include:

* Experimental results
* Classification reports
* Hyperparameter configurations
* GridSearchCV results
* Confusion matrices
* Computational timing logs
* Evaluation summaries

The research paper itself documents the experimental methodology, dataset composition, model configurations, hyperparameter search spaces, and final results to support understanding of the experimental process.

> **Note:** The original chili leaf dataset is not reproduced in this repository unless explicitly authorized for redistribution.

---

# 🚀 Research Workflow

The complete experimental workflow can be summarized as:

```text
2,077 Chili Leaf Images
          │
          ▼
     Stratified Split
          │
    ┌─────┴─────┐
    │           │
    ▼           ▼
  Train        Test
  1,661         416
    │
    ▼
Resize 224×224
    │
    ▼
ImageNet Normalization
    │
    ▼
Pretrained ResNet18
    │
    ├─────────────────────┐
    │                     │
    ▼                     ▼
Transfer Learning    Feature Extraction
    │                     │
    ▼                     ▼
GridSearchCV          512-D Features
    │                     │
    │              ┌──────┴──────┐
    │              ▼             ▼
    │             SVM      Decision Tree
    │              │             │
    │              └──────┬──────┘
    │                     ▼
    │             Logistic Regression
    │                     │
    └──────────────┬──────┘
                   ▼
             Model Evaluation
                   │
                   ▼
      Accuracy / Precision / Recall
                   │
                   ▼
               F1-Score
```

---

# 📌 Main Results at a Glance

| Metric            | Transfer Learning |     Stacking |
| :---------------- | ----------------: | -----------: |
| Best CV Accuracy  |            87.06% |   **91.63%** |
| Test Accuracy     |               88% |      **92%** |
| GridSearchCV Time |        2,464.21 s | **364.02 s** |
| Refit Time        |          142.82 s |  **11.70 s** |
| Ciko Recall       |               73% |      **83%** |
| Lingga Recall     |               82% |      **91%** |

## Overall, the proposed **ResNet18 feature extraction + StackingClassifier** pipeline provides both **higher classification accuracy and substantially lower computational cost** than the transfer-learning baseline.

# 🔬 Future Work

The paper identifies several potential directions for future development:

* 🌶️ Expand the dataset to additional chili varieties.
* 📷 Collect more samples for Ciko and Lingga.
* ⚡ Investigate GPU acceleration.
* 📱 Deploy the model to mobile applications.
* 💻 Explore edge-device deployment.
* 🌱 Evaluate the system under broader field conditions.

These directions aim to improve discrimination between morphologically similar chili varieties and move the system toward practical agricultural deployment.

---

# 📚 Publication

This repository accompanies the research:

> **Deep Ensemble Learning Identifies Chili Using Leaf Images**

**Authors**

* Moch Afiful Islam
* Syifa Frielsi Nazera
* Efendi Zaenudin
* Wiwin Suwarningsih
* Rinda Kirana

The paper identifies Moch Afiful Islam with the Faculty of Science, Technology, and Mathematics, Brawijaya University, while the other authors are affiliated with Sebelas Maret University and research centers at the National Research and Innovation Agency (BRIN).

---

# 👨‍💻 Author

**Moch Afiful Islam**

Undergraduate Mathematics Student
Universitas Brawijaya, Indonesia

### Research Interests

* Artificial Intelligence
* Machine Learning
* Computer Vision
* Deep Learning
* Ensemble Learning
* Image Classification
* Data Science
* Agricultural AI

---

# 🙏 Acknowledgement

The authors gratefully acknowledge the **Faculty of Sciences, Technology, and Mathematics, Brawijaya University**, for providing access to the **HPC Nebula**, where all computational experiments were conducted.

---

## ⭐ Summary

This project demonstrates that combining **deep feature extraction with classical ensemble learning** can be an effective alternative to conventional CNN transfer learning for fine-grained plant-variety classification.

The proposed pipeline:

```text
ResNet18
   ↓
512-D Deep Features
   ↓
SVM + Decision Tree
   ↓
Logistic Regression
   ↓
Chili Variety
```

achieves:

**92% test accuracy**
**91.63% cross-validation accuracy**
**~6.8× faster GridSearchCV optimization**

while improving classification of challenging chili varieties such as **Ciko** and **Lingga**.

The results demonstrate the potential of combining **deep learning representations with ensemble machine learning** to build accurate and computationally efficient agricultural AI systems.


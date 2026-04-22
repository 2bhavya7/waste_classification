<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/timm-0.9+-4B8BBE?logo=python&logoColor=white" alt="timm"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"/>
  <img src="https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle"/>
</p>

# ♻️ Automatic Household Garbage Classification into 12 Categories Using Transfer Learning

> A comparative study of **five state-of-the-art deep learning models** for fine-grained waste classification, achieving up to **98.11% test accuracy** with DINOv2.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Results](#-key-results)
- [Dataset](#-dataset)
- [Model Architectures](#-model-architectures)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Training Pipeline](#-training-pipeline)
- [Results & Analysis](#-results--analysis)
- [Visualizations](#-visualizations)
- [Tech Stack](#-tech-stack)
- [Citation](#-citation)
- [License](#-license)

---

## 🔍 Overview

Improper waste sorting is a major obstacle to effective recycling worldwide. This project addresses the challenge by building and benchmarking **five modern transfer learning models** on a **12-class household garbage classification** task. Unlike prior works that typically handle only 2–7 waste categories, this study provides a fine-grained classification across all common household waste types.

### 🎯 Objectives

1. Classify household waste images into **12 detailed categories**
2. Compare **five pre-trained architectures** under identical training conditions
3. Analyze the **accuracy vs. efficiency trade-off** for real-world deployment
4. Provide actionable recommendations for different deployment scenarios

---

## 🏆 Key Results

| Rank | Model | Test Accuracy | Macro F1 | Macro Precision | Macro Recall | Training Time |
|:----:|-------|:------------:|:--------:|:---------------:|:------------:|:-------------:|
| 🥇 | **DINOv2 (ViT-S/14)** | **98.11%** | **97.84%** | **97.78%** | **97.91%** | 58.9 min |
| 🥈 | ConvNeXt V2 (Tiny) | 97.85% | 97.34% | 97.29% | 97.43% | 55.8 min |
| 🥉 | MaxViT (Tiny) | 97.08% | 96.12% | 96.09% | 96.22% | 76.7 min |
| 4 | EfficientNetV2-S | 92.91% | 91.08% | 90.13% | 92.21% | **5.1 min** |
| 5 | MobileNetV4 (Small) | 88.57% | 85.17% | 84.05% | 86.83% | 50.6 min |

> **Best Overall:** DINOv2 — Highest accuracy & F1 across all 12 classes  
> **Fastest Training:** EfficientNetV2-S — Only ~5 minutes with 92.91% accuracy  
> **Best for Edge Deployment:** MobileNetV4 — Lightweight architecture for IoT/smart bins

---

## 📊 Dataset

**Source:** [`mostafaabla/garbage-classification`](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) on Kaggle

### 12 Waste Categories

| Category | Description | Category | Description |
|----------|-------------|----------|-------------|
| 🔋 Battery | Hazardous waste | 📰 Paper | Recyclable dry material |
| 🥬 Biological | Organic / food waste | 🧴 Plastic | Containers & packaging |
| 🟤 Brown Glass | Colored glass stream | 👟 Shoes | Reusable wearables |
| 📦 Cardboard | Packaging material | 🗑️ Trash | Mixed non-recyclable |
| 👕 Clothes | Textile items | ⬜ White Glass | Clear glass stream |
| 🟢 Green Glass | Colored glass stream | 🔩 Metal | Cans & metal items |

### Data Split (Stratified)

```
┌──────────────────────────────────────────────────────────┐
│  Total Images: ~15,515                                   │
│                                                          │
│  ┌─────────────────────────────────────┐                 │
│  │  Training Set:  10,860 (70%)        │                 │
│  └─────────────────────────────────────┘                 │
│  ┌───────────────────┐                                   │
│  │  Validation: 2,327 (15%)            │                 │
│  └───────────────────┘                                   │
│  ┌───────────────────┐                                   │
│  │  Test Set:   2,328 (15%)            │                 │
│  └───────────────────┘                                   │
└──────────────────────────────────────────────────────────┘
```

### Class Imbalance

The dataset is **imbalanced** — `clothes` has ~3,727 training samples while `brown-glass` has only ~425 (imbalance ratio ≈ 8.8×). This is handled through **class-weighted cross-entropy loss**.

---

## 🧠 Model Architectures

### 1. ConvNeXt V2 (Tiny)
- **Family:** Modern CNN
- **Strength:** Texture and shape recognition
- **Pre-trained on:** ImageNet-1K
- **timm key:** `convnextv2_tiny.fcmae_ft_in1k`

### 2. DINOv2 (ViT-S/14) ⭐ Best Model
- **Family:** Vision Transformer (Self-Supervised)
- **Strength:** Rich visual feature representations
- **Pre-trained on:** LVD-142M (curated dataset)
- **timm key:** `vit_small_patch14_dinov2.lvd142m`

### 3. EfficientNetV2-S ⚡ Fastest
- **Family:** Efficient CNN
- **Strength:** Speed–accuracy trade-off
- **Pre-trained on:** ImageNet-1K
- **timm key:** `tf_efficientnetv2_s.in1k`

### 4. MaxViT (Tiny)
- **Family:** Hybrid CNN-Transformer
- **Strength:** Multi-axis attention + local convolutions
- **Pre-trained on:** ImageNet-1K
- **timm key:** `maxvit_tiny_tf_224.in1k`

### 5. MobileNetV4 (Small) 📱 Edge-Ready
- **Family:** Lightweight CNN
- **Strength:** Designed for mobile/edge deployment
- **Pre-trained on:** ImageNet-1K
- **timm key:** `mobilenetv4_conv_small.e2400_r224_in1k`

---

## 🏗️ System Architecture

```mermaid
graph LR
    A["📷 Input Image<br/>(224×224×3)"] --> B["🔄 Preprocessing<br/>Resize, Normalize, Augment"]
    B --> C{"🧠 Model Selection"}
    C --> D["ConvNeXt V2"]
    C --> E["DINOv2"]
    C --> F["EfficientNetV2-S"]
    C --> G["MaxViT"]
    C --> H["MobileNetV4"]
    
    D --> I["📊 Shared Evaluation"]
    E --> I
    F --> I
    G --> I
    H --> I
    
    I --> J["📈 Metrics<br/>Accuracy, F1, Precision, Recall"]
    I --> K["📉 Confusion Matrix"]
    I --> L["📋 Classification Report"]
    
    J --> M["🏆 Model Comparison<br/>& Recommendation"]
    K --> M
    L --> M
```

### Two-Phase Training Strategy

```mermaid
graph LR
    A["🧊 Phase 1<br/>Frozen Backbone<br/>5 Epochs"] -->|"Unfreeze All Layers"| B["🔥 Phase 2<br/>Full Fine-Tuning<br/>5 Epochs"]
    
    A -->|"LR: 7.5e-4<br/>Train HEAD only"| A
    B -->|"LR: 3e-5<br/>Train ALL layers"| B
    B --> C["✅ Best Checkpoint<br/>Saved"]
```

---

## 📁 Project Structure

```
waste_classification/
│
├── 📓 Notebooks
│   ├── 01_convnext_v2.ipynb              # Individual ConvNeXt V2 training
│   ├── 02_dinov2.ipynb                    # Individual DINOv2 training
│   ├── 03_efficientnet_v2.ipynb           # Individual EfficientNetV2-S training
│   ├── 04_maxvit.ipynb                    # Individual MaxViT training
│   ├── 05_mobilenet_v4.ipynb              # Individual MobileNetV4 training
│   ├── 06_model_comparison.ipynb          # Standalone comparison notebook
│   ├── 07_mega_model_training_and_comparison.ipynb  # ⭐ Consolidated pipeline
│   ├── ALL_model_training_and_comparison.ipynb      # Full run version
│   ├── Analysis_7.ipynb                   # Dataset EDA & class distribution
│   ├── FirstPaper (1).ipynb               # Initial baseline experiments
│   └── Garbage(6class).ipynb              # 6-class subset experiment
│
├── 📊 results/
│   ├── convnext_v2_results.json           # ConvNeXt V2 metrics & predictions
│   ├── dinov2_results.json                # DINOv2 metrics & predictions
│   ├── efficientnet_v2_results.json       # EfficientNetV2-S metrics & predictions
│   ├── maxvit_results.json                # MaxViT metrics & predictions
│   └── mobilenet_v4_results.json          # MobileNetV4 metrics & predictions
│
└── 📄 README.md                           # This file
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python ≥ 3.10
- CUDA-capable GPU (recommended; training is possible on CPU but very slow)
- ~4 GB free disk space for dataset + checkpoints

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/waste-classification-transfer-learning.git
cd waste-classification-transfer-learning
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision timm kagglehub scikit-learn matplotlib seaborn pandas numpy tqdm
```

Or install everything at once:

```bash
pip install -r requirements.txt
```

### 4. Kaggle API Setup (for dataset download)

```bash
# Place your Kaggle API token at ~/.kaggle/kaggle.json
# The notebook auto-downloads the dataset via kagglehub
```

---

## 🚀 Usage

### Option A: Run the Mega Notebook (Recommended)

The **Mega Notebook** (`07_mega_model_training_and_comparison.ipynb`) trains all 5 models sequentially under identical conditions and generates comparison results automatically.

```bash
jupyter notebook 07_mega_model_training_and_comparison.ipynb
```

### Option B: Run Individual Model Notebooks

Each model has its own dedicated notebook (`01_` through `05_`) for focused experimentation:

```bash
jupyter notebook 01_convnext_v2.ipynb   # Train ConvNeXt V2 only
jupyter notebook 02_dinov2.ipynb        # Train DINOv2 only
```

### Option C: Google Colab

1. Upload the desired notebook to Google Colab
2. Enable GPU runtime: `Runtime → Change runtime type → GPU`
3. Run all cells — dependencies are installed in the first cell

---

## 🔧 Training Pipeline

### Hyperparameter Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Image Size | 224 × 224 | Standard ImageNet input |
| Batch Size | 32 | — |
| Frozen Epochs (Phase 1) | 5 | Train classifier head only |
| Fine-Tune Epochs (Phase 2) | 5 | Train all layers |
| Head Learning Rate | 7.5e-4 | Phase 1 |
| Fine-Tune Learning Rate | 3e-5 | Phase 2 |
| Optimizer | AdamW | With weight decay |
| Weight Decay | 5e-4 | L2 regularization |
| Scheduler | Cosine Annealing | Smooth LR decay |
| Label Smoothing | 0.10 | Prevents overconfidence |
| Gradient Clipping | 1.0 | Training stability |
| Early Stopping Patience | 3 | Epochs without improvement |
| Random Seed | 42 | Reproducibility |

### Data Augmentation Pipeline

**Training Transforms:**
```
RandomResizedCrop(224, scale=(0.75, 1.0))
  → RandomHorizontalFlip(p=0.5)
  → RandomVerticalFlip(p=0.2)
  → RandomRotation(±15°)
  → ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
  → RandomAffine(translate=(0.1, 0.1))
  → RandomGrayscale(p=0.05)
  → ToTensor → Normalize(ImageNet) → RandomErasing(p=0.15)
```

**Validation/Test Transforms:**
```
Resize(257) → CenterCrop(224) → ToTensor → Normalize(ImageNet)
```

---

## 📈 Results & Analysis

### Overall Model Comparison

```
Accuracy (%)  ┃  DINOv2       ████████████████████████████████████████████ 98.11
              ┃  ConvNeXt V2  ███████████████████████████████████████████  97.85
              ┃  MaxViT       ██████████████████████████████████████████   97.08
              ┃  EffNetV2-S   ████████████████████████████████████         92.91
              ┃  MobileNetV4  █████████████████████████████████            88.57
              ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                0%           25%           50%           75%          100%
```

### Per-Class F1 Scores — Best Model (DINOv2)

| Class | F1 Score | Precision | Recall |
|-------|:--------:|:---------:|:------:|
| Battery | 98.60% | 97.92% | 99.30% |
| Biological | 98.64% | 99.32% | 97.97% |
| Brown Glass | 97.83% | 96.77% | 98.90% |
| Cardboard | 98.13% | 98.50% | 97.76% |
| Clothes | 98.99% | 99.75% | 98.25% |
| Green Glass | 97.33% | 97.85% | 96.81% |
| Metal | 98.69% | 99.12% | 98.26% |
| Paper | 98.09% | 98.72% | 97.47% |
| Plastic | 95.79% | 95.42% | 96.15% |
| Shoes | 96.88% | 94.55% | 99.33% |
| Trash | 98.56% | 98.10% | 99.04% |
| White Glass | 96.52% | 97.37% | 95.69% |

### Training Time Comparison

```
Training Time  ┃
(minutes)      ┃
               ┃
  80 ─ ─ ─ ─ ─┃─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ■ MaxViT (76.7)
               ┃
  60 ─ ─ ─ ─ ─┃─ ■ DINOv2 (58.9)─ ─ ─ ─ ─ ─ ─ 
               ┃  ■ ConvNeXt V2 (55.8)
  50 ─ ─ ─ ─ ─┃─ ─ ─ ─ ─ ─ ─ ─ ■ MobileNetV4 (50.6)
               ┃
               ┃
   5 ─ ─ ─ ─ ─┃─■ EffNetV2-S (5.1) ⚡
               ┃
   0 ──────────┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### Deployment Recommendations

| Use Case | Recommended Model | Why |
|----------|-------------------|-----|
| 🏭 Industrial recycling plant | DINOv2 | Highest accuracy (98.11%), best class-balanced performance |
| 🔬 Research prototype | ConvNeXt V2 | Near-best accuracy (97.85%), strong texture features |
| ⚡ Fast retraining / limited GPU | EfficientNetV2-S | Trains in ~5 min with 92.91% accuracy |
| 🔬 Academic feature study | MaxViT | Hybrid CNN-Transformer architecture |
| 📱 Smart bin / edge device | MobileNetV4 | Lightweight, designed for mobile inference |

---

## 📊 Visualizations

The training pipeline automatically generates the following plots saved to `results/`:

- **📈 Training & Validation Curves** — Loss and accuracy per epoch for each model
- **📊 Confusion Matrices** — 12×12 heatmaps showing per-class prediction patterns
- **📋 Classification Reports** — Precision, recall, and F1 per class (CSV format)
- **📉 Model Comparison Charts** — Bar charts for accuracy, F1, and training time
- **🕸️ Radar Charts** — Multi-metric visual comparison across all models

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [PyTorch](https://pytorch.org/) | Deep learning framework |
| [torchvision](https://pytorch.org/vision/) | Image transforms & data loading |
| [timm](https://github.com/huggingface/pytorch-image-models) | Pre-trained model zoo (ConvNeXt V2, DINOv2, MaxViT, etc.) |
| [scikit-learn](https://scikit-learn.org/) | Metrics, classification reports, train/test split |
| [kagglehub](https://github.com/Kaggle/kagglehub) | Dataset download API |
| [matplotlib](https://matplotlib.org/) | Plotting & visualization |
| [seaborn](https://seaborn.pydata.org/) | Statistical visualization |
| [pandas](https://pandas.pydata.org/) | Tabular data handling |
| [NumPy](https://numpy.org/) | Numerical operations |
| [tqdm](https://tqdm.github.io/) | Training progress bars |

---

## 📚 References

1. **Amin, Z. M. A., Sami, K. N., & Hassan, R.** (2021). An approach of classifying waste using transfer learning method. *International Journal on Perceptive and Cognitive Computing*, 7(1), p. 41.

2. **Kumala, R. A., Sari, C. A., & Rachmawanto, E. H.** (2025). A comparison of MobileNetV2 and VGG16 architectures with transfer learning for multi-class image-based waste classification. *Journal of Applied Informatics and Computing*, 9(4).

3. **Lilhore, U. K., Simaiya, S., Dalal, S., & Damasevicius, R.** (2023). A smart waste classification model using hybrid CNN-LSTM with transfer learning for sustainable environment. *Multimedia Tools and Applications*, 83.

4. **Oza, P., Agrawal, S., Kapadia, M., & Raotole, O.** (2025). Solid waste classification using deep neural network — a transfer learning approach. *Earth Science Informatics*, 18.

5. **Shetty, S., Kallianpur, S., Fernandes, R., Rodrigues, A. P., & Padmanabha, V.** (2025). ECO-HYBRID: sustainable waste classification using transfer learning with hybrid and enhanced CNN models. *Sustainability*, 17, 8761.

6. **Mostafa Abla.** Garbage classification dataset. [Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification).

---

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@misc{sodhi2026wasteclassification,
  title   = {Automatic Household Garbage Classification into 12 Categories Using Transfer Learning},
  author  = {Bhavya Sodhi},
  year    = {2026},
  school  = {Bennett University},
  note    = {CSET431 - Special Topics in Computer Engineering}
}
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Bennett University** — School of Computer Science Engineering and Technology
- **Kaggle** — For hosting the garbage classification dataset
- **Hugging Face / timm** — For the pre-trained model library
- **PyTorch** — For the deep learning framework

---

<p align="center">
  <b>Made with ♻️ for a cleaner planet</b>
  <br/>
  <sub>⭐ Star this repo if you found it useful!</sub>
</p>

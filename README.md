# CSCFusion: Implicit Consensus Modeling via State-Space Duality for Cross-Modal Medical Image Fusion

## 🧠 Method

### Overview

CSCFusion is a unified multimodal image fusion framework built upon both a principled theoretical foundation and an effective model realization. From an information-theoretic perspective, we formulate multimodal fusion as a conditional representation learning problem, where the objective is to maximize modality-specific information while suppressing redundant shared content. This provides a clear guideline for designing fusion models beyond heuristic feature aggregation.

Guided by this theory, we propose a novel fusion paradigm based on **cross-generated, modality-aware parameters**, which enables fusion-oriented representation learning. Specifically, instead of independently encoding each modality, CSCFusion performs **content-aware cross-parameter generation between modalities**, allowing features to be aligned and interact during the representation learning stage. This design achieves implicit cross-modal alignment and deeper information coupling, leading to more informative and structurally consistent fused representations.

---

### Overall Architecture

<p align="center">
  <img src="figures/framework.png" width="1172"/>
</p>

---

### Core Module

<p align="center">
  <img src="figures/cross_ssd.png" width="500"/>
</p>

## 🚀 Highlights

### 🔹 Key Contributions

- **A theoretically grounded multimodal fusion framework.**  
  We formulate multimodal fusion as a conditional representation learning problem from an information-theoretic perspective, providing a principled guideline to maximize modality-specific information while suppressing redundancy.

- **Cross-generated modality-aware parameterization for fusion-oriented representation learning.**  
  We introduce a novel mechanism where modality-specific parameters are dynamically generated across modalities, enabling implicit cross-modal alignment and deep interaction during the representation learning stage.

- **A unified and adaptable framework for diverse data modalities.**  
  CSCFusion supports different data types (e.g., grayscale and RGB) and incorporates flexible loss designs, making it applicable to a wide range of multimodal fusion scenarios.

- **Superior performance in both visual quality and downstream tasks.**  
  Extensive experiments demonstrate that CSCFusion achieves consistent improvements over state-of-the-art methods in image fusion benchmarks and downstream medical image segmentation tasks.


## ⚙️ Installation

### Environment Requirements

- OS: Linux (recommended)
- GPU: NVIDIA GPU with CUDA support
- - CUDA: = 12.6
- Python: = 3.11
- PyTorch: = 2.3.1
- Mamba: = 2.2.2


---

### Setup

Clone the repository:

```bash
git clone https://github.com/kanglzu/CSCFusion.git
```

Create a virtual environment (optional but recommended):
```bash
conda create -n cscfusion python=3.11
conda activate cscfusion
```

Install dependencies:
```bash
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
--index-url https://download.pytorch.org/whl/cu126
pip install mamba-ssm==2.2.2
pip install -r requirements.txt
```

### Notes

- Please ensure that your CUDA and PyTorch versions are compatible.
- A GPU environment is strongly recommended for both training and testing.
- All required dependencies are listed in requirements.txt.


## 🏋️ Training

### Data Format

CSCFusion currently supports the following input formats:

- Image formats: `.png`, `.nii.gz`
- Recursive loading: all files under the given directory will be automatically loaded

> ⚠️ Note:  
> Other formats can be supported by extending the dataset loader.

---

### Data Preprocessing

All input images are resized to **256 × 256** before being fed into the model.

- If the image size is **smaller than 256×256**:  
  → zero-padding (centered) is applied  
  → the original image can be recovered by cropping the fused result

- If the image size is **larger than 256×256**:  
  → interpolation-based resizing is applied (e.g., bicubic)  
  → this may introduce **intensity distortion**, especially for medical images

> ⚠️ Important:  
> Please be aware of potential distortion when resizing high-resolution inputs.

---

### Data Configuration

Training data is loaded via the dataset interface with the following key options:

- `use_color=True / False` → RGB or grayscale input
- `use_nii=True / False` → `.nii.gz` or `.png` format

Example configuration:

```python
train_dataset = Fusion_dataset(
    'train',
    data_root="your_dataset_path",
    vis_name='modality_1',
    ir_name='modality_2',
    use_color=True,
    use_nii=False
)
```

### Loss Functions

We provide two loss configurations for different fusion scenarios:

- FusionLoss:
    
  Used when both modalities are equally important (e.g., CT-MRI fusion)

- FusionLossPETMRI:

  Designed for cases where one modality contains sparse but critical information (e.g., PET-MRI fusion), preventing interference from irrelevant regions


### Training Command

```bash
python train.py \
    --batch_size 2 \
    --epochs 100 \
    --lr 1e-4 \
    --gpu 0 \
    --num_workers 8
```

### Training Arguments

| Argument        | Description               | Default |
| --------------- | ------------------------- | ------- |
| `--batch_size`  | Batch size                | 2       |
| `--epochs`      | Number of training epochs | 100     |
| `--lr`          | Learning rate             | 1e-4    |
| `--gpu`         | GPU id                    | 0       |
| `--num_workers` | Data loading workers      | 8       |



## 🧪 Testing

### Input Format

CSCFusion supports multiple input types:

- Image formats: `.png`, `.nii.gz`
- Input modes:
  - Grayscale images
  - RGB images

The input type is controlled by:

- `use_color=True / False`
- `use_nii=True / False`

---

### Inference

Run the testing script:

```bash
python test_sewar.py
```

### Configuration
Key parameters in the testing script:
```python
test_model(
    model_path="path_to_model.pth",
    data_root="your_dataset_path",
    vis_name="modality_1",
    ir_name="modality_2",
    save_dir="./fusion_results",
    use_color=False,  # It depends on your dataset
    use_nii=True,  # It depends on your dataset
    save_nii=True,  # It depends on your dataset and your requirements
    batch_size=4
)
```

### Evaluation Metrics
The testing script computes multiple fusion metrics:

- SSIM
- PSNR
- VIF
- FMI
- SCD
- Qabf

These metrics are computed automatically and averaged over the dataset.



## 📊 Results

### 📊 Qualitative Results

We provide visual comparisons and quantitative evaluations across multiple multimodal fusion tasks and downstream segmentation to demonstrate the effectiveness of CSCFusion.

---

#### CT-MRI Fusion

<div align="center">
  <img src="figures/visualization1.png" width="800"/>
</div>

| Method | SSIM ↑ | PSNR ↑ | VIF ↑ | FMI ↑ | SCD ↑ | Qabf ↑ |
|--------|--------|--------|--------|--------|--------|--------|
| IFT (2022) | 0.6729 | 15.47 | 0.2243 | 1.5873 | 0.1519 | 0.7581 |
| MATR (2022) | 0.0224 | 11.15 | 0.0115 | 0.3815 | 0.0236 | 0.2535 |
| SwinFusion (2022) | 0.6866 | 16.08 | **1.5979** | **0.4105** | 1.3405 |
| BSAFusion (2025) | 0.6142 | 14.41 | 0.1570 | 1.5362 | 0.1711 | 0.8366 |
| FusionMamba (2024) | 0.6835 | 15.43 | 0.2197 | 1.4338 | 0.3336 | **1.6554** |
| **CSCFusion (Ours)** | **0.7059** | **17.60** | **0.2907** | 1.5715 | 0.1131 | 1.0838 |

> CSCFusion achieves the best performance in SSIM, PSNR, and VIF, demonstrating superior structural preservation and visual fidelity.

---

#### PET-MRI Fusion

<div align="center">
  <img src="figures/visualization2.png" width="800"/>
</div>

| Method | SSIM ↑ | PSNR ↑ | VIF ↑ | FMI ↑ | SCD ↑ | Qabf ↑ |
|--------|--------|--------|--------|--------|--------|--------|
| IFT (2022) | 0.6949 | 17.95 | 0.2471 | 1.8133 | 0.1086 | 0.6517 |
| MATR (2022) | 0.2821 | 18.25 | 0.3092 | 2.3131 | **0.6637** | 0.8335 |
| SwinFusion (2022) | 0.7047 | **20.41** | 0.3229 | 2.2181 | 0.2218 | 0.8714 |
| BSAFusion (2025) | 0.0954 | 6.24 | 0.0062 | 0.8435 | 0.4032 | 0.4477 |
| FusionMamba (2024) | 0.6344 | 14.90 | 0.2062 | 1.5154 | 0.1651 | **1.1505** |
| **CSCFusion (Ours)** | **0.7049** | 20.27 | **0.3525** | **2.3680** | 0.5194 | 1.0173 |

> CSCFusion effectively suppresses modality imbalance and achieves the best performance in VIF and FMI.

---

#### SPECT-MRI Fusion

<div align="center">
  <img src="figures/visualization3.png" width="800"/>
</div>

| Method | SSIM ↑ | PSNR ↑ | VIF ↑ | FMI ↑ | SCD ↑ | Qabf ↑ |
|--------|--------|--------|--------|--------|--------|--------|
| IFT (2022) | 0.7065 | 18.73 | 0.2833 | 1.9206 | 0.0581 | 0.4706 |
| MATR (2022) | 0.3719 | 20.94 | 0.3967 | **3.2369** | 0.4776 | 0.4577 |
| SwinFusion (2022) | 0.7540 | 22.11 | 0.3704 | 2.2233 | 0.2022 | 0.6400 |
| BSAFusion (2025) | 0.2561 | 8.70 | 0.0593 | 0.8402 | 0.2184 | **1.0811** |
| FusionMamba (2024) | 0.7150 | 20.27 | 0.1804 | 1.4131 | 0.2586 | 0.8257 |
| **CSCFusion (Ours)** | **0.7641** | **25.68** | **0.3991** | 1.9793 | **0.4966** | 0.6738 |

> CSCFusion achieves the best overall performance in SSIM, PSNR, VIF, and SCD, demonstrating strong robustness across modalities.

---

#### Downstream Segmentation (BRaTS 2021)

<div align="center">
  <img src="figures/seg.png" width="1172"/>
</div>

| Method | WT | TC | ET |
|--------|----|----|----|
| Unet + T2 | 93.18 | 90.77 | 86.59 |
| Unet + Flair | 92.14 | 91.80 | 85.73 |
| SwinFusion + Unet | 94.14 | 91.69 | 85.18 |
| **CSCFusion + Unet** | **94.94** | **94.51** | **91.40** |

> CSCFusion significantly improves segmentation performance across all tumor regions, demonstrating strong downstream effectiveness.
---


### Data Access

- Harvard Dataset: http://www.med.harvard.edu/AANLIB/home.html  
- BRaTS 2021: https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1  

> Please refer to the official websites for dataset usage and licensing details.

<div align="center">

# GraviTNet
### A Unified Transformer-Enhanced Physics-Aware Framework for 3D Gravity Inversion

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1-EE4C2C?logo=pytorch&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white)

**2D gravity anomalies → 3D subsurface density reconstruction**

[Overview](#overview) · [Architecture](#architecture) · [Getting started](#getting-started) · [Results](#results) · [Citation](#citation)

</div>

## Overview

GraviTNet is a unified deep-learning framework for reconstructing three-dimensional subsurface density contrasts from two-dimensional surface gravity anomalies. Gravity inversion is inherently ill-posed, non-unique, and sensitive to measurement noise. The framework combines local convolutional features, global Transformer attention, gravitational forward-model consistency, and explicit volumetric modeling to address these challenges.

Three progressively enhanced models enable systematic investigation of the contributions of spatial feature learning, physical consistency, and depth-dependent interactions.

| Model | Description | Training objective |
|---|---|---|
| **GraviTNet** | Residual Transformer-enhanced U-Net with coordinate augmentation and learnable positional embeddings | Density MSE |
| **GraviTNet-PI** | GraviTNet with a differentiable gravitational forward-model loss | Density + gravity-data MSE |
| **GraviTNet-3D** | Explicit physics-aware volumetric decoder with Physics FiLM, depth attention and 3D refinement | Density + gravity-data MSE |

## Architecture

<!-- Upload architecture.png to the repository root. This is the only research figure used in this README. -->
<p align="center">
  <img src="https://github.com/Gourab111186/GraviTNet3D/blob/main/GraviTNet3D_architecture.png" alt="GraviTNet3D_architecture" width="100%">
</p>
<p align="center">
  <em>Figure 1. Overview of the proposed GraviTNet-3D framework for physics-aware 3D gravity inversion.</em>
</p>

The shared 2D backbone uses CoordConv, residual CNN blocks, multi-head self-attention, learnable positional embeddings and U-Net skip connections. GraviTNet-3D extends this backbone through:

- **3D lifting:** projects 2D features into a latent volumetric representation.
- **Physics FiLM:** conditions volumetric features using voxel-wise gravity sensitivity derived from the gravitational forward operator.
- **Depth-wise self-attention:** models interactions between different depth levels at each horizontal location.
- **3D convolutional refinement:** captures local spatial continuity across all three dimensions.
- **Forward-model consistency:** maps the predicted density volume back to gravity observations during training.

### Physics-aware learning

The gravitational forward problem is expressed as:

$$\mathbf{d}=\mathbf{O}\mathbf{m}$$

where $\mathbf{d}$ is the observed gravity anomaly, $\mathbf{O}$ is the fixed gravitational kernel matrix, and $\mathbf{m}$ is the subsurface density-contrast vector.

GraviTNet-PI and GraviTNet-3D combine density reconstruction and gravity-data consistency:

$$\mathcal{L}=\lambda_m\mathcal{L}_m+\lambda_d\mathcal{L}_d$$

$$\mathcal{L}_m=\frac{1}{N}\|\hat{\mathbf{m}}-\mathbf{m}\|_2^2,\qquad \mathcal{L}_d=\frac{1}{M}\|\mathbf{O}\hat{\mathbf{m}}-\mathbf{d}\|_2^2$$

The reported GraviTNet-3D experiments use density and gravity loss weights of 0.9 and 0.1, respectively. Physics FiLM additionally uses column-wise kernel sensitivity $s_j=\|\mathbf{O}_{:,j}\|_2$, with logarithmic transformation and normalization.

## Repository structure

| Notebook | Purpose |
|---|---|
| [`GraviTNet.ipynb`](GraviTNet.ipynb) | Baseline GraviTNet implementation |
| [`PIGraviTNet.ipynb`](PIGraviTNet.ipynb) | Physics-informed GraviTNet variant |
| [`GRAVITNET3D .ipynb`](GRAVITNET3D%20.ipynb) | Physics-aware volumetric GraviTNet-3D implementation |
| [`GraviTNet3D5.ipynb`](GraviTNet3D5.ipynb) | Additional GraviTNet-3D experiment notebook |
| [`GraviTNet3D_SanNicholas.ipynb`](GraviTNet3D_SanNicholas.ipynb) | San Nicolas field-data application |

## Getting started

### Installation

Clone the repository and install the core dependencies:

```bash
git clone https://github.com/Gourab111186/GraviTNet3D.git
cd GraviTNet3D
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2" h5py jupyter matplotlib scipy
```

The PyTorch installation above targets CUDA 11.8, matching the reported experimental environment. For other platforms, see the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Additional dependencies may be required by individual notebooks.

### Data preparation and execution

The main GraviTNet-3D notebook references the following local paths:

```text
GraviTNet3D/
├── G.mat                  # Gravitational forward kernel
└── data/
    ├── tra&val/           # Training/validation MATLAB data files
    └── syn/               # Synthetic data files
```

These data files and pretrained checkpoints are not present in the repository at the time of writing. Supply compatible files and update notebook paths as needed. Ensure that the kernel, density units and voxel ordering match the notebook preprocessing.

```bash
jupyter notebook
```

Open the desired notebook, review the configuration and data-loading cells, and execute the cells in order. A CUDA-capable GPU is recommended for training. The notebook workflow has not been independently executed as part of this documentation.

## Experimental setup

| Parameter | Value |
|---|---|
| Input gravity grid | 32 × 32 |
| Output density grid (D × H × W) | 16 × 32 × 32 |
| Cell spacing | 50 m |
| Model domain | 800 × 1600 × 1600 m |
| Single-density contrast | 1.0 g/cm³ |
| Multi-density contrasts | 1.0 and 0.6 g/cm³ |
| Single-density training samples | 20,000 |
| Single-density test samples | 2,000 irregular + 600 regular |
| Multi-density split | 10,000 training / 1,200 validation / 200 test |

The seven synthetic test categories comprise irregular structures (ST I), rectangular prisms (ST II), dipping dikes (ST III), vertically separated prisms (ST IV), syncline-shaped arrangements (ST V), parallel vertical prisms (ST VI), and faulted prisms (ST VII).

### Training configuration

| Hyperparameter | Value |
|---|---|
| Initial feature width / volumetric channels | 32 / 32 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Initial learning rate | 3 × 10⁻⁴ |
| Weight decay | 10⁻⁵ |
| Batch size | 16 |
| Maximum epochs | 120 |
| Gradient clipping norm | 1.0 |
| Early stopping patience | 25 epochs |

Reported hardware: NVIDIA RTX A4000, PyTorch 2.2.1 and CUDA 11.8.

## Results

The following values are reported in the accompanying research manuscript, not independently reproduced here. Lower relative model error ($E$) and higher gravity-data coefficient of determination ($R^2$) indicate better performance.

### Noise-free synthetic inversion

| Test set | GraviTNet E ↓ | GraviTNet-PI E ↓ | GraviTNet-3D E ↓ | GraviTNet-3D R² ↑ |
|---|---:|---:|---:|---:|
| ST I | 0.584 | 0.538 | **0.502** | 0.995 |
| ST II | 0.334 | 0.313 | **0.267** | 0.996 |
| ST III | 0.345 | 0.342 | **0.293** | 0.996 |
| ST IV | 0.548 | 0.533 | **0.441** | 0.995 |
| ST V | 0.468 | 0.451 | **0.416** | 0.996 |
| ST VI | 0.382 | 0.321 | **0.256** | 0.997 |
| ST VII | 0.472 | 0.445 | **0.331** | 0.996 |

GraviTNet-3D achieves lower reconstruction error than both other variants across all seven test categories, with gravity-data R² ranging from 0.995 to 0.997.

### Multi-density inversion

| Model | E ↓ (mean ± SD) | R² ↑ (mean ± SD) |
|---|---:|---:|
| GraviTNet | 0.594 ± 0.005 | 0.970 ± 0.004 |
| GraviTNet-PI | 0.568 ± 0.004 | 0.990 ± 0.003 |
| **GraviTNet-3D** | **0.508 ± 0.006** | **0.994 ± 0.005** |

### Noise robustness and ablation

Experiments examine Gaussian noise levels of 3%, 5%, and 8%. Under 5% noise during training and testing, GraviTNet-3D reports the lowest mean reconstruction error among the three variants for every test category. Ablation experiments examine Physics FiLM, kernel sensitivity, 3D positional embeddings, depth attention and 2D Transformer attention.

### Field-data application

The framework is applied to gravity observations from the San Nicolas volcanogenic massive sulfide deposit in central Mexico to investigate practical applicability. Field-data agreement does not establish uniqueness of the reconstructed subsurface density model.

## Citation

If you use this framework in your research, please cite the accompanying manuscript:

> GraviTNet: A Unified Transformer-Enhanced Physics-Aware Framework for 3D Gravity Inversion.

<!-- Add the final author list, year, publication venue, DOI and BibTeX entry when public citation details are available. -->

## Contact

For questions, suggestions or implementation issues, please use the [GitHub Issues](https://github.com/Gourab111186/GraviTNet3D/issues) page.

---

If you find this work useful, consider starring the repository.

# Diffusion-Inversion-Net (DIN)

**An End-to-End Direct Probabilistic Framework for Characterizing Hydraulic Conductivities and Quantifying Uncertainty**

## 📖 Introduction

Diffusion-Inversion-Net (DIN) is a deep learning framework for probabilistic inversion of groundwater flow and solute transport processes. It utilizes diffusion models as geological priors and directly generates posterior parameter ensembles without iterative forward simulations.

## ✨ Key Highlights

- **🔄 Direct Probabilistic Inversion**: End-to-end framework for hydraulic conductivity field characterization
- **🎯 Conditional Diffusion Models**: Incorporates sparse multi-source data (hydraulic head, concentration, conductivity)
- **📊 Uncertainty Quantification**: Generates posterior ensembles for reliable uncertainty assessment
- **⚡ Computational Efficiency**: Bypasses traditional iterative forward simulations

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/your_username/Diffusion-Inversion-Net.git
cd Diffusion-Inversion-Net
```
### Training
python main.py
### Sampling
Please use "Sampling.ipynb" for field generations.
### Folder Structure


## 🧠 Methodology
DIN leverages Denoising Diffusion Probabilistic Models (DDPM) as powerful geological priors. The framework incorporates observational data through conditional injection mechanisms and directly generates posterior ensembles via stochastic sampling, enabling effective uncertainty quantification without iterative forward simulations.



## 📝 Citation
@article{zhang2024diffusion,
  title={Diffusion-Inversion-Net (DIN): An End-to-End Direct Probabilistic Framework for Characterizing Hydraulic Conductivities and Quantifying Uncertainty},
  author={Zhang, Xun and Yang, Weijie and Jiang, Simin},
  year={2024}
}

## 📮 Contact

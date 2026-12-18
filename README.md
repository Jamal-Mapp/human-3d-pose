# Human 3D Pose & Shape Reconstruction

This project is a prototype pipeline for predicting 3D human joint positions and visualizing them as a mesh from RGB images. Built with PyTorch, it demonstrates human-centric 3D pose and shape estimation, combining lightweight CNN models with stable 3D visualization.
The project currently uses a synthetic dataset for rapid prototyping and is designed to be extended to real datasets, temporal 4D reconstruction, and mobile deployment.

---

## Features

- Lightweight CNN (TinyRegressor) predicting 24-joint 3D skeletons  
- Synthetic dataset generation for rapid experimentation  
- Training loop with MSE loss and checkpoint saving  
- 3D visualization of predicted joints and mesh using Matplotlib  
- Modular code structure for evaluation and visualization scripts  
- GPU acceleration if available  

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for GPU support)

```bash
conda env create -f environment.yml
conda activate human_3d
```
### Option 2: pip (CPU-only or lightweight setup)

```bash
pip install -r requirements.txt
```

---

## Usage

Train the model:

```bash
python human_3d_pose.py
```

This will train the TinyRegressor model on the synthetic dataset and save a checkpoint as `tiny_regressor_demo.pth` in the working directory.

## Roadmap / Next Steps
- Replace synthetic dataset with real human 3D datasets (e.g., Human3.6M, CMU Panoptic)  
- Extend to temporal/4D reconstruction for video sequences  
- Integrate multi-view input and learned depth models  
- Optimize model for mobile / Apple Silicon deployment  
- Explore hybrid approaches combining classical geometry + deep learning for improved reconstruction

---

## Status and Repository Contents

This is a **prototype** trained and evaluated on a synthetic dataset only. The repository contains no quantitative results, and no claims about accuracy on real human data are made.

| File | Description |
|------|-------------|
| `human_3d_pose.py` | Prototype training and visualization script. |
| `requirements.txt`, `environment.yml` | Dependencies (minimum versions only). |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |

The empty placeholder files `notebooks/note` and `results /note` (the latter in a folder whose name ended with a space) were removed.

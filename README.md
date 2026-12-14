# EndoLRMGS Plus

The Plus branch uses SAM 3D Objects to reconstruct surgical instruments and FMGaussianSplatting to reconstruct deformable tissue.

### 📄Our paper is accepted to [IEEE TMI](https://ieeexplore.ieee.org/document/11579428)

## 📝 Abstract

Complete reconstruction of surgical scenes is crucial for robot-assisted surgery (RAS). Deep depth estimation is promising but existing works struggle with depth discontinuities, resulting in noisy predictions at object boundaries and do not achieve complete reconstruction omitting occluded surfaces. 

To address these issues we propose **EndoLRMGS**, that combines **Large Reconstruction Modelling (LRM)** and **Gaussian Splatting (GS)**, for complete surgical scene reconstruction. GS reconstructs deformable tissues and LRM generates 3D models for surgical tools while position and scale are subsequently optimized by introducing **orthogonal perspective joint projection optimization (OPjPO)** to enhance accuracy.

## 🏗️ Architecture

![m3dris-architecture](media/pipeline.png)

## Frequency-Modulated Gaussian Splatting

If you are only interested in FMGS, please refer to another repo: https://github.com/MichaelWangGo/Frequency-Modulated-Gaussian-Splatting.git


##  Supplementary results

![EndoLRMGS Demo](media/demo.gif)

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
  - [Inference](#inference)
  - [Training](#training)
  - [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## 🔧 Prerequisites

- Python 3.10
- CUDA 12.1 compatible GPU (tested on NVIDIA RTX A6000)
- Docker (recommended)
- Conda or Miniconda

## 📦 Installation

```bash
# Clone the repository
git clone --branch EndoLRMGS_plus https://github.com/MichaelWangGo/EndoLRMGS.git
cd EndoLRMGS

# Create and activate Python environment
conda create -n endolrmgs python=3.10
conda activate endolrmgs

# Install PyTorch with CUDA 12.1 support
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt

# Install Gaussian Splatting submodules
cd FMGaussianSplatting
pip install submodules/depth-diff-gaussian-rasterization
pip install submodules/simple-knn
cd ..

# If you encountered error, like "ModuleNotFoundError: No module named 'torch'",
# please try this : pip install submodules/depth-diff-gaussian-rasterization --no-build-isolation
```

Install SAM 3D Objects in its own environment using the [upstream setup instructions](https://github.com/facebookresearch/sam-3d-objects/blob/f91db41/doc/setup.md). From the repository root, fetch the version used by this integration if you do not already have a local copy.

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git sam_3d_objects
git -C sam_3d_objects checkout f91db41
```

Store the SAM checkpoints under `sam_3d_objects/checkpoints/hf/` or pass an absolute path to `pipeline.yaml` with `--sam-config`. Keep your local SAM checkout and weights in that directory when switching branches.

## 📂 Dataset Preparation

### 1. Download Datasets

Download the required surgical datasets:
- [EndoNeRF Dataset](https://github.com/med-air/EndoNeRF)
- [SCARED Dataset](https://endovissub2019-scared.grand-challenge.org/)
- [StereoMIS Dataset](https://www.synapse.org/#!Synapse:syn25101790)
- [Curated Hamlyn Dataset](https://download.loping151.com/hamlyn_forplane)

### 2. Prepare Annotations

Follow [DEVA](https://github.com/hkchengrex/Tracking-Anything-with-DEVA.git) to generate the required annotations and binary masks for surgical instruments. Use text-prompted : 
```bash
python demo/demo_with_text.py --chunk_size 4 --img_path ./stereomis/p2_6/left_finalpass --amp --temporal_setting semionline --size 480 --output ./output/stereomis/p2_6 --prompt instruments.tools
```

### 3. Dataset Structure

Organize your dataset with the following structure:
```tree
endonerf/               # Root directory
├── pulling/
│   ├── Annotations/    # Surgical instruments color masks
│   ├── binary_mask_deva/ # Surgical instruments binary masks
│   ├── depth/         # Depth maps
│   └── images/        # Left rectified images
├── cutting_tissues_twice/
├── scared/
└── stereomis/
```

### 4. Pre-processed EndoNeRF Dataset

For reproducing our work, we provide a pre-processed EndoNeRF dataset that includes:
- Surgical instrument mask annotations
- Binary segmentation masks
- Depth maps
- Our reconstruction results

Download from: [EndoLRMGS_endonerf](https://drive.google.com/drive/folders/1zhYnVXXgWDMCvA6vV4CR5PIovzKykaS4?usp=drive_link)

## 🚀 Usage

### Inference

Run instrument reconstruction from the repository root in the SAM environment. For EndoNeRF pulling, set `sequence` to the dataset directory and use the same output directory for both reconstruction commands.

```bash
sequence=/workspace/datasets/endolrm_dataset/endonerf/pulling
output=./endonerf/pulling/sam_3d_objects
python reconstruct.py tools \
    --image-input "$sequence/images" \
    --mask-input "$sequence/Annotations" \
    --output-dir "$output"
```

Each non-black annotation color defines one instrument. A single instrument produces `meshes/<frame>.ply`. When a frame contains multiple instruments, the suffixes are `_mask0`, `_mask1`, and so on. Mesh vertices include color and the pose predicted by SAM in right/down/forward camera coordinates. Black-only annotations produce no mesh. For one frame, pass the image and annotation files directly.

Switch to the FMGaussianSplatting environment to render tissue RGB and depth from the trained checkpoint.

```bash
python reconstruct.py tissues \
    --image-input "$sequence/images" \
    --gaussian-config FMGaussianSplatting/arguments/endonerf/pulling.py \
    --output-dir "$output"
```

RGB and depth PNGs are written to `rendered/` and `rendered_depth/`. Use `--source-path` and `--model-path` to override the dataset and checkpoint directories in the FMGaussian config. Use `--iteration -1` to select the latest checkpoint.

| Dataset | Image directory under the sequence | FMGaussian config under `FMGaussianSplatting/arguments/` | OPjPO script |
| --- | --- | --- | --- |
| EndoNeRF pulling | `images` | `endonerf/pulling.py` | `postprocess_sequences_pulling.py` |
| EndoNeRF cutting | `images` | `endonerf/cutting.py` | `postprocess_sequences_cutting.py` |
| StereoMIS p2_6 | `left_finalpass` | `stereomis/stereomis_2_6.py` | `postprocess_sequences_stereomis.py` |
| SCARED d6k4 | `data/left_finalpass` | `scared/d6k4.py` | `postprocess_sequences_scared.py` |

### Training

Train the tissue model in the FMGaussianSplatting environment. Update `source_path` and `model_path` in the appropriate dataset config before training.

```bash
python -m FMGaussianSplatting.train --gaussian-config FMGaussianSplatting/arguments/endonerf/pulling.py
```

Instrument reconstruction uses the pretrained SAM 3D Objects checkpoint.

### Optimize surgical instruments via OPjPO

Run the matching script in the FMGaussianSplatting environment. The StereoMIS script contains example camera intrinsics. Set its `K1` matrix from the calibration for your sequence.

```bash
python postprocess_sequences_pulling.py \
    --mesh-dir "$output/meshes" \
    --depth-dir "$output/rendered_depth" \
    --mask-dir "$sequence/Annotations" \
    --output-dir "$output/postprocessed_tools"
```

Use `--raw-depth` with a directory of per-frame depth maps named `<frame>.png`. Use `--legacy-lrm-coordinates` when processing meshes from the original EndoLRMGS workflow.

### Evaluation
To evaluate the reconstructed tissues and surgical instruments, use the following scripts:

#### Evaluate tissues
```bash
python ./evaluation/metrics.py
```

#### Evaluate surgical instruments
```bash
python ./evaluation/tools_reprojection_loss.py
```

## Visualization

To generate a spinning point cloud, please refer to another repo: https://github.com/MichaelWangGo/3D_spinning_visualization.git


## 📑 Citation

If you find this repository useful for your research, please consider citing our work:

```
@ARTICLE{11579428,
  author={Wang, Xu and Zhang, Shuai and Huang, Baoru and Xu, Jialang and Stoyanov, Danail and Mazomenos, Evangelos B.},
  journal={IEEE Transactions on Medical Imaging}, 
  title={EndoLRMGS: Combining Large Reconstruction Modelling and Gaussian Splatting for Complete Endoscopic Scene Reconstruction}, 
  year={2026},
  doi={10.1109/TMI.2026.3707404}}
```

## 🙏 Acknowledgements

This project builds upon the following works:
- [EndoGaussian](https://github.com/CUHK-AIM-Group/EndoGaussian.git)
- [Deformable-3D-Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians)
- [Mip-Splatting](https://github.com/autonomousvision/mip-splatting.git)
- [LRM](https://yiconghong.me/LRM/)
- [OpenLRM](https://github.com/3DTopia/OpenLRM.git) (original EndoLRMGS)
- [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects)
- [DEVA](https://github.com/hkchengrex/Tracking-Anything-with-DEVA.git)

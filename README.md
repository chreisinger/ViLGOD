<div align ="center">
<h2>Vision-Language Guidance for LiDAR-based Unsupervised 3D Object Detection</h2>

[Christian Fruhwirth-Reisinger](https://scholar.google.com/citations?user=Mg5Vlp8AAAAJ&hl=de&oi=ao) <sup>1,2</sup>, [Wei Lin](https://scholar.google.com/citations?user=JJRr8c8AAAAJ&hl=de&oi=sra) <sup>3</sup>, [Dušan Malić](https://scholar.google.com/citations?user=EXovq6wAAAAJ&hl=de&oi=sra) <sup>1,2</sup>, [Horst Bischof](https://scholar.google.com/citations?user=_pq05Q4AAAAJ&hl=de&oi=ao) <sup>1</sup>, [Horst Possegger](https://scholar.google.com/citations?user=iWPrl3wAAAAJ&hl=de&oi=ao) <sup>1,2</sup>

<sup>1</sup>Graz University of Technology, <sup>2</sup>Christian Doppler Laboratory for Embedded Machine Learning, <sup>3</sup>Johannes Kepler University Linz

[![arxiv paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2408.03790)
</div>


# ViLGOD

![Overview](assets/method.png#gh-light-mode-only)
![Overview](assets/method.png#gh-dark-mode-only)

## 🚩News

`[2026-12-28]:` Added optional [ViLGOD++](#vilgod-plus-plus) refinement for Waymo. The release pipeline remains the default.<br>
`[2026-12-28]:` Added [Waymo table reproduction](#reproduce-the-waymo-table) from saved predictions.<br>
`[2026-12-28]:` Added [parallel inference](#parallel-inference) with per-worker CPU and GPU assignments.<br>
`[2026-12-28]:` 3.01× CPU speedup from tracking through prediction output on 595 frames. Predictions were identical on all 202 Waymo validation sequences.<br>
`[2026-12-28]:` Fixed issues in tracking and bounding box fitting. See the [Waymo validation results](#waymo-validation).<br>
`[2024-11-20]:` Code released.<br>
`[2024-09-10]:` ViLGOD has been accepted for BMVC 2024 as an oral presentation. See you in Glasgow!<br>
`[2024-08-07]:` ViLGOD [arXiv](https://arxiv.org/abs/2408.03790) paper released.<br>

## Waymo validation

Zero-shot AP (%) on all 202 validation sequences at Level 2 and IoU 0.4 in a 100 × 40 m region. Overall AP pools all three classes into one category. [Reproduce the table](#reproduce-the-waymo-table).

| Class | Paper BEV AP | Release BEV AP | ViLGOD++ BEV AP | Paper 3D AP | Release 3D AP | ViLGOD++ 3D AP |
|---|---:|---:|---:|---:|---:|---:|
| Vehicle | 49.0 | 51.55 | 56.56 | 44.8 | 47.14 | 53.35 |
| Pedestrian | 16.8 | 16.44 | 35.29 | 14.1 | 13.76 | 32.73 |
| Cyclist | 7.6 | 8.73 | 20.44 | 7.4 | 8.46 | 20.24 |
| **Overall** | **36.3** | **37.42** | **49.14** | **32.3** | **33.20** | **46.01** |

**Release** is the default. [ViLGOD++](#vilgod-plus-plus) uses past and future frames. Its refinements were selected on this validation split.

## 📝 TODO List

- [x] Initial release.
- [x] Add installation details.
- [x] Add visual code run config for zero-shot detection.
- [ ] Update arXiv paper.
- [x] Add additional run & evaluation instructions.
- [x] Add run scripts for multi-CPU/GPU inference.

## 🚀 Quick Start
### Tested environment
- Ubuntu 22.04
- Python 3.8
- CUDA 11.7

### Environment setup

<b>Creat virtual environment and intstall required packages</b>

1) Create virtual environment

```bash
virtualenv vilgod -p python3.8
source <home/to/virtualenv>/bin/activate
```

2) Install required packages

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
```
```bash
pip install spconv-cu117
```
```bash
pip install numpy==1.21.5 \
            llvmlite==0.39.0 \
            numba==0.56.4 \
            tensorboardX==2.4.1 \
            easydict==1.9 \
            pyyaml==6.0 \
            scikit-image==0.20.0 \
            tqdm==4.64.0 \
            SharedArray==3.1.0 \
            protobuf==3.19.6 \
            open3d==0.15.2 \
            gpustat==1.0.0 \
            av2==0.2.0 \
            kornia==0.5.8 \
            waymo-open-dataset-tf-2-11-0
```
```bash
pip install hdbscan \
            hydra-core \
            colorlog \
            ftfy \
            regex \
            pyransac3d \
            fvcore \
            torch_scatter \
            filterpy
```
```bash
pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt1131/download.html
```
```bash
pip install numpy==1.23.5
```

<b>Clone and install required repositories</b>
1) Clone repository and create folder structure
```bash
git clone git@github.com:chreisinger/ViLGOD.git
cd ViLGOD
mkdir models
mkdir data
cd models
mkdir clip
cd ..
python setup.py develop
```

2) Insall adapted Patchwork++

```bash
cd third_party/patchwork-plusplus
python setup.py install
```

3) Download [clip model](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) to: ViLGOD/models/clip

4) Install OpenPCDet (outside of ViLGOD folder)
```bash
git clone https://github.com/open-mmlab/OpenPCDet.git
cd OpenPCDet
python setup.py develop
```
5) Extract data following the [OpenPCDet tutorial](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md). No ground truth database needed!

6) Create softlinks of your extracted data into ViLGOD (we support [Waymo Open Dataset v1.2](https://waymo.com/open/) and [Argoverse 2](https://www.argoverse.org/av2.html))

```bash
ln -s <path/to/extracted/data> ViLGOD/data/
```

## Run ViLGOD
### Run unsupervised 3D object detection

Make sure the CLIP folder is part of your python path:
```
export PYTHONPATH=${PYTHONPATH}:<path/to/ViLGOD>/third_party/CLIP
```
For the Waymo Open Dataset:
```bash
cd tools
python preprocess_data.py preprocessor=waymo
```

For the Argoverse 2 dataset:
```bash
cd tools
python preprocess_data.py preprocessor=argoverse
```

### Parallel inference

On Linux, run from `tools/` with one `--worker GPU:CPUS` per process. Use disjoint logical CPU IDs from `lscpu -e`. GPU indices refer to devices visible through `CUDA_VISIBLE_DEVICES`.

```bash
# Split Waymo validation across two GPUs and report per-class 3D AP and APH
python run_parallel.py --worker 0:0-3 --worker 1:4-7 \
    --end 202 --output ../outputs/waymo-val --evaluate

# Share one GPU between two workers
python run_parallel.py --worker 0:0,1 --worker 0:2,3 \
    --start 0 --end 10 --output ../outputs/waymo-sample
```

Workers split the range `[--start, --end)` into whole sequences. Defaults are `--dataset waymo --split val --start 0`. Use `--split train` for training data. Preview assignments with `--dry-run`.

Choose a new output directory for each run. It contains `predictions/`, `cache/` and worker logs. With `--evaluate`, the first GPU evaluates the full range once all workers succeed. See `evaluation.log` for per-class 3D AP and APH at Level 2 and IoU 0.4.

For `--dataset argoverse`, the prepared Argoverse 2 metadata must include frame poses (`pose`) and object track IDs (`annos.obj_ids`). ViLGOD uses the same Waymo evaluation protocol for both datasets.

### Reproduce the Waymo table

Run from `tools/` with all 202 Waymo v1.2 validation sequences prepared under `../data/waymo`. Skip inference if you already have predictions for the full split.

```bash
# Generate predictions using the release sampling order
python run_parallel.py --worker 0:0-3 --end 202 --seed-per-pair \
    --output ../outputs/waymo-release

# Compare the release with the paper
python evaluate_waymo.py --predictions ../outputs/waymo-release/predictions \
    --output ../outputs/waymo-release/table.md
```

Adjust the CPU IDs and GPU index for your machine. Add more `--worker` arguments to run pairs in parallel. The release run reset the random seed to 666 at the start of each consecutive pair. Without `--seed-per-pair`, the launcher seeds each sequence independently, which can change clustering.

The evaluator reads each sequence's `.pkl` and `_indices.pkl` files for each run and checks all 39,987 frames against the validation split. Use `--data-root` for a different Waymo directory. The published **Paper** values are included for reference. To reproduce all columns, add the [ViLGOD++ run](#vilgod-plus-plus) below.

The table uses ViLGOD’s bundled Waymo evaluator at Level 2 with IoU **0.4** for all three classes. It includes every frame. All box corners must lie within ±50 m longitudinally and ±20 m laterally. BEV uses a common height and elevation. The evaluator computes overall AP in a separate class-agnostic pass over the full split.

<a id="vilgod-plus-plus"></a>
### ViLGOD++ (optional)

Add `--vilgod++` to `run_parallel.py` or `preprocess_data.py` for Waymo. ViLGOD++ ranks boxes by geometry and track support, propagates sizes from the three best moving observations and refines boxes using local ground and LiDAR visibility. It also fills short gaps, recovers missed detections, splits merged clusters and smooths moving trajectories.

ViLGOD++ also needs the Waymo v2.0.1 `lidar_calibration` component for the same sequences. From `tools/`, with authorized Waymo access, run

```bash
pip install pyarrow
mkdir -p ../data/waymo/lidar_calibration
gcloud storage cp 'gs://waymo_open_dataset_v_2_0_1/validation/lidar_calibration/*.parquet' ../data/waymo/lidar_calibration/

python run_parallel.py --vilgod++ --worker 0:0-3 --end 202 --seed-per-pair \
    --output ../outputs/waymo-plus

# Reproduce the full table using both prediction directories
python evaluate_waymo.py --predictions ../outputs/waymo-release/predictions \
    --plus-predictions ../outputs/waymo-plus/predictions \
    --output ../outputs/waymo-plus/table.md
```

## 📖 Citation

If you find our code or paper helpful, please leave a ⭐ and cite us:

```bibtex
@inproceedings{fruhwirth2024vilgod,
    title={Vision-Language Guidance for LiDAR-based Unsupervised 3D Object Detection}, 
    author={Christian Fruhwirth-Reisinger and Wei Lin and Dušan Malić and Horst Bischof and Horst Possegger},
    year={2024},
    booktitle={British Machine Vision Conference}
}
```

## 🙌 Acknowledgments
Many thanks to [Patchwork++](https://github.com/url-kaist/patchwork-plusplus), [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), [MODEST](https://github.com/YurongYou/MODEST?tab=readme-ov-file), [CLIP](https://github.com/openai/CLIP) and [PointCLIPv2](https://github.com/yangyangyang127/PointCLIP_V2) for code and models.

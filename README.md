# Separable Scale-Equivariant Object Perception

Source code for the paper ["Scale-Equivariant Object Perception for Autonomous Driving"](https://ieeexplore.ieee.org/document/10480255) (IEEE Transactions on Intelligent Vehicles).  
This repository provides the restored implementation along with a post-publication **Technical Note** documenting implementation details and re-evaluations.

[![IEEE T-IV](https://img.shields.io/badge/IEEE_T--IV-Paper-00629B?style=flat-square&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/10480255)
[![Technical Note](https://img.shields.io/badge/Technical_Note-PDF-b31b1b?style=flat-square&logo=adobeacrobatreader&logoColor=white)](./docs/Technical_Note.pdf)

## Environment

### Prerequisites

Ensure the following requirements are met before running the code:

1. Python == 3.8.19
2. PyTorch == 1.11.0 and torchvision == 0.12.0
3. mmcv == 2.0.1
4. mmdet == 3.1.0
   - Only the modified MMDetection files are included under `mmdetection/`. Install or clone MMDetection v3.1.0 and overwrite the corresponding files with those in this repository.
5. mmengine == 0.10.4
6. [TrackEval](https://github.com/JonathonLuiten/TrackEval) == 1.0.dev1
7. KITTI Dataset
   - [KITTI 2D Object Detection Dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d)
   - [KITTI Multi Object Tracking Dataset](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

Detailed package dependencies are listed in `requirements.txt`.

### Data Preparation

Before generating the dataset pickle files, organize the KITTI 2D object detection dataset into the following directory structure:

```text
data/
├── train.txt
├── val.txt
├── image_2/
│   ├── 000000.png
│   ├── 000001.png
│   └── ... (007480.png)
└── label_2/
    ├── 000000.txt
    ├── 000001.txt
    └── ... (007480.txt)
```

Run the following script to generate the data pickle files:

```bash
python tools/data_converter/kitti_converter.py \
    --data_path ${RAW_DATA_PATH}/ \
    --save_path ${PICKLE_SAVE_PATH}
```

**Note:** Ensure that `${RAW_DATA_PATH}` ends with a trailing slash (`/`), as `train.txt`, `val.txt`, `image_2/`, and `label_2/` are accessed directly under this directory.

### Scale-Equivariant Basis Functions

Configure the basis functions according to the selected backbone:

- **Scale-Equivariant Steerable Basis Functions (SESN / SSE)**
  - Pre-calculated basis functions can be generated using `plugin/utils/basis.py`.
  - Specify the storage path and filename via `save_dir` and `filename` in the backbone parameters of the config file.
  - If these parameters are set to `None`, the basis functions are generated automatically during model initialization.

- **Discrete Scale-Equivariant Basis Functions (DISCO)**
  - Unlike the steerable version, DISCO requires pre-calculated basis functions. Refer to the [DISCO](https://github.com/ISosnovik/disco) repository for generation details.
  - For convenience, pre-calculated DISCO basis files used in the experiments are included under `pre_calculated_basis/`:
    - `disco.pt`: Dilated from a 3x3 base kernel
    - `disco2.pt`: Dilated from a 7x7 base kernel
  - Specify the corresponding `save_dir` and `filename` in the configuration file to load these files.

## Training

### Object Detection

Run `tools/run_train.sh`:

```bash
bash tools/run_train.sh
```

In the configuration files, the permutation option controls how scale-equivariant convolution kernels are constructed:

1. `Inter-scale combined convolution kernel`: Mixes basis functions across different scales within each scale dimension (used in the initial paper implementation).
2. `Scale isolated convolution kernel`: Keeps basis functions isolated within each scale dimension. **(Recommended)**

### Object Tracking (Re-Identification)

For ReID branch training and evaluation, organize the KITTI tracking images and label files as follows:

```text
├── tracking_data/
│   └── image_02/
│       ├── 0000/
│       │   ├── 000000.png
│       │   └── ...
│       ├── 0001/
│       │   └── ...
│       └── 0020/
│           └── ...
└── tracking_reid/
    ├── label_02/               # Label files for training
    │   ├── 0000.txt
    │   ├── 0001.txt
    │   └── ... (0020.txt)
    └── track_label/            # Ground truth and seqmap for TrackEval
        ├── evaluate_tracking.seqmap.training
        ├── idx1.txt
        ├── idx2.txt
        └── ... (idxN.txt)
```

Run the `tracking_reid.train` module with the desired configuration file and pre-trained detection backbone:

```bash
python -m tracking_reid.train \
    --cfg_path ${CONFIG_FILE} \
    --pretrained_backbone_path ${PRETRAINED_BACKBONE_PATH} \
    --save_dir ${SAVE_DIR} \
    --val_idxs "[idx1, idx2, ..., idxN]" \
    --seed ${SEED}
```

The kernel permutation option (`inter-scale combined` or `scale-isolated`) can also be configured in the corresponding config file.

## Implementation Notes and Technical Note

Following publication in IEEE Transactions on Intelligent Vehicles, a post-publication review identified three implementation deviations in the initial codebase relative to the original scale-equivariant and ResNet formulations:

1. **Inter-scale kernel mixing:** An unintended tensor permutation mixed basis functions across scales instead of preserving per-scale isolation.
2. **Spatial kernel truncation:** Convolution kernels were spatially truncated to standard ResNet dimensions, clipping the outer basis support at larger scales.
3. **Additional activation function:** An extra ReLU was inserted at the end of the residual branch before residual addition, deviating from the standard ResNet structure.

This repository has been updated to restore the proper scale-equivariant design. Full details, ablation studies, and re-evaluation results are documented in the attached [**Technical Note**](./docs/Technical_Note.pdf).
Apologies for any confusion caused by these implementation discrepancies in the original publication.

**Recommended Configuration:** Use the `Scale isolated convolution kernel` without the additional ReLU activation to adhere to the original scale-equivariant formulation and standard ResNet structure.

## Issues and Questions

If any bugs, reproducibility discrepancies, or questions arise, please open an Issue in this repository.

## Acknowledgements

Thanks to the authors of [SESN](https://github.com/ISosnovik/sesn) and [DISCO](https://github.com/ISosnovik/disco) for their foundational research and open-source implementations, and to the [MMDetection](https://github.com/open-mmlab/mmdetection) team for the detection framework.
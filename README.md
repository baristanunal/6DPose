# Enhancing 6D Object Pose Estimation using RGB-D Fusion

A two-stream **RGB-D** network that estimates the 6D pose (3D translation + 3D rotation) of objects in the **LineMod** dataset. It replaces an RGB-only baseline that suffers from scale ambiguity, and raises ADD(S) accuracy from **4.9% to 81.8%**.

Team project for **Advanced Machine Learning**, Politecnico di Torino, Fall 2025/26.
📄 [**Read the full report**](Enhancing_6D_Object_Pose_Estimation_using_RGB_D_Fusion.pdf)

## Method: the Disentangled RGB-D Pose Network

1. **ROI detection.** A fine-tuned **YOLOv8-Nano** finds the object's bounding box; the same crop is taken from the RGB and the depth image.
2. **Geometric translation stream.** Instead of regressing absolute distance, a residual depth CNN predicts a small correction `δz` on top of a *geometric anchor*: the median depth of the crop. The x/y position follows from the box centre and the camera intrinsics.
3. **Semantic rotation stream.** **ResNet-50** appearance features and depth-based geometric embeddings are combined by a late-fusion MLP that regresses the rotation.

Training translation and rotation separately stops the two losses from interfering with each other, which was the main problem of the joint models we tried first.

## Results (LineMod, mean over 13 objects)

| Model | ADD(S) error (cm) | Accuracy @ 0.1d | AUC | Translation error (cm) | Rotation error (°) |
|---|---:|---:|---:|---:|---:|
| RGB-only baseline (pinhole) | 10.39 | 4.91% | 23.25 | 10.93 | 18.55 |
| **Disentangled RGB-D (ours)** | **1.27** | **81.80%** | **87.14** | **1.27** | **4.91** |

- Accuracy improves **16×** over the baseline, and translation error falls from 10.9 cm to 1.3 cm.
- The model reaches 81.8% in a single forward pass, 4.4 points below DenseFusion's per-pixel variant (86.2%), with a much lighter depth stream.
- On symmetric objects it scores 100% on Eggbox and Glue and 96.8% on Can.

Per-object numbers, ablations (joint late fusion, translation-only "oracle" runs) and loss curves are in the report.

## Repository

```
src/
├── 6D_Baseline.ipynb                  # RGB-only monocular baseline (pinhole model)
├── 6D_Joint RGBD Late Fusion.ipynb    # intermediate model: one joint RGB-D late-fusion network
├── 6D_Extension.ipynb                 # final disentangled two-stream model
└── split/                             # train/val/test file lists (60-20-20 and 80-10-10)
Enhancing_6D_Object_Pose_Estimation_using_RGB_D_Fusion.pdf   # report
```

## Running

The notebooks were written for **Google Colab** with a GPU. They mount Google Drive and unzip the preprocessed LineMod dataset (`Linemod_preprocessed.zip`, as distributed with DenseFusion), which is not included here. Set the dataset path in the first cells, then run the notebooks top to bottom.

**Stack:** Python · PyTorch · Ultralytics YOLOv8 · torchvision (ResNet-50) · NumPy · OpenCV

## Team

Nejla Dinçer, Mustafa Burak Erkoçak, Can Ersoy, Barış Tan Ünal (Politecnico di Torino)

## License

Apache 2.0, see [LICENSE](LICENSE).

# Visual Object Search in Drone Images

Small-object detection on the **VisDrone2019-DET** benchmark. The project extends a
YOLO11s baseline with three additions aimed specifically at the failure mode that
dominates aerial imagery — objects only a few pixels across, packed densely into a
small part of the frame:

1. **VMamba state-space blocks** injected into the detection neck, for long-range
   spatial context at linear cost.
2. **Density-guided adaptive slicing** at inference, tiling dense regions finer than
   sparse ones, with **Weighted Box Fusion** to merge predictions across tiles.
3. **A scale-balanced loss** that amplifies the box-loss term when a batch is
   dominated by tiny ground-truth boxes.

EE655 course project.

---

## Results

Validation split — 548 images, 38,759 instances, YOLO11s + VMamba after two-phase
training:

| Metric | Value |
| --- | --- |
| mAP@50 | **0.3590** |
| mAP@50-95 | **0.2108** |
| Precision | 0.4539 |
| Recall | 0.3616 |

Model: 238 layers (fused), 9,416,670 parameters, 21.3 GFLOPs.
Inference 5.3 ms/image on a Tesla T4.

### Per-class mAP@50

| Class | mAP@50 | | Class | mAP@50 |
| --- | --- | --- | --- | --- |
| car | 0.7636 | | truck | 0.3525 |
| bus | 0.5304 | | people | 0.2970 |
| van | 0.4101 | | tricycle | 0.2364 |
| pedestrian | 0.3865 | | awning-tricycle | 0.1506 |
| motor | 0.3677 | | bicycle | 0.0952 |

The spread is the story: `car` (14,064 val instances, physically large) reaches 0.76,
while `bicycle` (1,287 instances, thin structure, heavy occlusion) sits at 0.095.
Small, thin and rare classes remain the bottleneck.

---

## Method

### 1. VMamba blocks in the neck

`SelectiveScan1D` implements a selective state-space scan (`d_state=16`, `d_conv=3`,
`expand=2`) with input-dependent Δ, B and C projections. `VMambaBlock` wraps it into a
four-directional 2D scan — left->right, right->left, top->bottom, bottom->top — so each
position accumulates context along both axes at **O(HW)** cost rather than the O(H²W²)
of dense self-attention.

`replace_c3k2_with_vmamba` swaps the `C3k2` modules at **neck layers 16 and 19** for
VMamba blocks, preserving channel counts so the pretrained detection head still loads.
Backbone layers are left untouched.

### 2. Density-guided adaptive slicing + WBF

`DensityHeatmapBuilder` accumulates an **8×8** object-count grid over the training
labels and applies a Gaussian blur (`sigma=1.5`), producing a prior for where objects
concentrate.

`AdaptiveSlicer` reads that map and tiles the image at two scales:

| Parameter | Value |
| --- | --- |
| Dense-region tile | 320 px |
| Sparse-region tile | 640 px |
| Tile overlap | 0.20 |
| Density threshold | 0.35 |

Fine tiles go where objects cluster; coarse tiles cover background, so inference cost
is not paid uniformly across the frame.

`SliceInferenceWBF` runs the detector per tile, maps boxes back to full-image
coordinates, and merges them with **Weighted Box Fusion** (`conf_thr=0.25`,
`iou_thr=0.55`). Unlike NMS, which discards all but one box in a cluster, WBF averages
the cluster weighted by confidence — better suited to duplicates arriving from
overlapping tiles.

### 3. Scale-balanced loss

`patch_model_loss` wraps the Ultralytics criterion via an `on_train_start` callback.
Ground-truth boxes with normalised area below `(16 / imgsz)²` are counted as tiny, and
the box-loss term is scaled by:

```
1.0 + (tiny_weight - 1.0) * fraction_tiny     clamped to [1.0, 3.0]
```

with `tiny_weight = 3.0`. Batches dominated by tiny objects therefore contribute up to
3× the localisation gradient, without disturbing batches of ordinary-sized objects.

---

## Training

Two phases, 50 epochs each, from `yolo11s.pt`:

- **Phase 1** — backbone frozen (layers 0-9) so the newly initialised VMamba blocks
  can settle without corrupting pretrained features.
- **Phase 2** — full network unfrozen.

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, `lr0=1e-3`, `lrf=0.01`, cosine schedule |
| Weight decay / momentum | 5e-4 / 0.937 |
| Warmup | 3 epochs |
| Batch / image size | 16 / 640 (multi-scale) |
| Augmentation | mosaic 1.0, mixup 0.1, copy-paste 0.1, ±5° rotation, translate 0.1, scale 0.5, fliplr 0.5 |
| Early stopping | patience 20 |
| Seed | 42 |

Phase 2 ran 2.23 hours on a single Tesla T4.

---

## Dataset

[VisDrone2019-DET](http://aiskyeye.com/) — DET-train, DET-val and DET-test-dev.
Annotations are converted from VisDrone's `x, y, w, h` corner format to normalised
YOLO `cx, cy, w, h`; the `ignored regions` (0) and `others` (11) categories are
dropped, leaving 10 classes:

`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`,
`awning-tricycle`, `bus`, `motor`

---

## Repository contents

A single self-contained notebook, written for Kaggle with the VisDrone dataset mounted
at `/kaggle/input/`:

| Cells | Stage |
| --- | --- |
| 0-2 | Environment setup and imports |
| 3-7 | Paths, VisDrone -> YOLO label conversion, dataset YAML |
| 8-12 | Density heatmap, adaptive slicer, tiling visualisation |
| 13-15 | `SelectiveScan1D`, `VMambaBlock`, neck injection |
| 16-17 | Sliced inference with WBF, scale-balanced loss patch |
| 18-22 | Two-phase training and validation |
| 23-25 | Qualitative inference and ablation |

Requires `ultralytics==8.3.40`, `torch` with CUDA, `opencv-python`, `numpy`,
`matplotlib`, `PyYAML`.

---

## Notes and limitations

- The headline metrics above are the **trained model evaluated with standard
  full-image inference**. The sliced/WBF path is implemented and demonstrated, but the
  ablation cell reports only average detections per image for those rows (812/image
  with slicing, 912/image with slicing + WBF, on a 20-image subset) — it does not
  compute mAP under slicing. Quantifying the slicing and WBF contributions separately
  is the obvious next step.
- Slicing multiplies forward passes per image, so the 5.3 ms/image figure applies to
  the unsliced path only.
- `bicycle` and `awning-tricycle` remain far below the other classes and would be the
  first targets for class-balanced sampling or a dedicated small-object head.

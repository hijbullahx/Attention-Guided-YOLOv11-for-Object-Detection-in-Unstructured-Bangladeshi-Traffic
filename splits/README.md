# Dataset Partitioning & Class Mapping Documentation

## 1. Source Harmonization
The unified benchmark (`masterv1`, 23,648 images, 265,698 annotated bounding boxes) merges three publicly accessible regional traffic repositories:
1. **Mendeley Bangladeshi Traffic Flow Dataset** (`doi:10.17632/h8bfgtdp2r.6`)
2. **DhakaAI Dataset** (`doi:10.7910/DVN/POREXF`)
3. **Poribohon-BD Dataset**

All Pascal VOC XML and COCO JSON annotations were parsed, checked for out-of-bounds `[0, 1]` coordinates and corrupt files, and normalized to YOLO `[class_id, x_center, y_center, width, height]` format.

## 2. Verified 9-Class Mapping (`models/data_traffic9.yaml`)
| Class ID | Label Name | Semantic Description | Tier | Train Instances | Val Instances | Total Instances |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: |
| 0 | `Bike` | Two-wheeled Motorcycle | Mid-Tier | 12,740 | 3,154 | 15,894 |
| 1 | `Bus` | Urban / Inter-district Bus | Dominant | 41,573 | 10,423 | 51,996 |
| 2 | `Car` | Private Sedan / Microbus | Dominant | 50,584 | 12,523 | 63,107 |
| 3 | `Cng` | Three-wheeled CNG Auto-Rickshaw | Mid-Tier | 22,356 | 5,467 | 27,823 |
| 4 | `Cycle` | Human-powered Bicycle | Minority | 566 | 148 | 714 |
| 5 | `Mini-Truck` | Light Commercial Mini-Truck / Van | Minority | 4,647 | 1,187 | 5,834 |
| 6 | `People` | Pedestrian | Mid-Tier | 30,924 | 7,855 | 38,779 |
| 7 | `Rickshaw` | Non-motorized Cycle Rickshaw | Dominant | 48,357 | 11,884 | 60,241 |
| 8 | `Truck` | Heavy Cargo Truck | Minority | 1,009 | 301 | 1,310 |
| **Total** | **9 Classes** | — | — | **212,756** | **52,942** | **265,698** |

*(Note: During Ultralytics validation in `baseline_run3` and `cbam_master_run2`, 1 duplicate annotation in `val/frame1_jpg...` was automatically deduplicated at load time, yielding 52,941 evaluated validation boxes across 4,729 images; in `dcfm_master_run`, 1 corrupt frame was additionally filtered yielding 4,728 images and 52,932 instances.)*

## 3. Video-Wise Sequence Partitioning Protocol
To eliminate temporal data leakage from consecutive 30 FPS frames, images were grouped by source video/camera sequence prefix prior to partitioning:
- Sequence prefixes (e.g., `videoID_frameN`, Roboflow hash groups) are extracted via regex filename grouping (`re.sub(r'frame\d+.*', '', filename)` / sequence key).
- Entire sequence groups are assigned atomically to either **Train (80%, 18,919 images)** or **Validation (20%, 4,729 images)** so that no adjacent frames from the same recording ever span both splits.
- A downstream 3-way protocol (`70% / 15% / 15%` across 5,436 grouped sequences) was also prototyped in `IPYNBS/YOLOv11_+_DCFM_+_Transformer_+_CBAM_V6.ipynb` for future multi-seed benchmarking.

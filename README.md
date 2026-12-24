# Calibrated Photometric Stereo for 3D Surface Reconstruction (2.5D)

A from-scratch Python implementation of **calibrated Photometric Stereo**: estimate per-pixel surface normals and albedo from images captured under known directional lights, then integrate the normal field into a 2.5D depth/height map. Includes a quantitative comparison of baseline **Least Squares** against outlier-robust estimation (**Thresholded LS**, **IRLS-Huber**, **IRLS-Cauchy**) and two surface integrators (**Frankot-Chellappa FFT** and **Sparse Poisson**), evaluated on both synthetic data and the **DiLiGenT** benchmark.

> Course project: **Image Processing and Analysis / Computer Vision**

---

## Problem Statement

Given _K_ images of a static object captured from a fixed viewpoint under _K_ known distant directional lights (lighting matrix `L` of shape `K x 3`), estimate the per-pixel unit normal `n` and albedo `rho`, then integrate the normal field into a depth map `z(x, y)`.

Under the **Lambertian reflectance model**:

```text
I_k = rho * max(n · l_k, 0)   ==>   I = L g,    g = rho * n
```

with `rho = ||g||_2` and `n = g / ||g||_2`. Real surfaces violate this linear model due to **attached/cast shadows**, **specular highlights**, **interreflections**, and **non-Lambertian BRDFs**, which bias plain Least Squares.

---

## Coordinate Convention

Every module shares one consistent right-handed image coordinate system:

- `+x`: image columns (right)
- `+y`: image rows (down)
- `+z`: toward the camera (out of the image plane)

Because DiLiGenT stores `light_directions.txt` and `Normal_gt.mat` with `+y` pointing **up**, `load_diligent(..., y_down=True)` (default) negates the `y` component of both `L` and `normal_gt` on load. Dot products `l · n` (and angular errors) remain identical, while gradient integration (`p = -nx / nz`, `q = -ny / nz`) produces geometrically consistent convex 2.5D depth maps (fixing vertical inversion on objects such as `bear`).

---

## Methods & Image Processing Operations

| Stage               | Method / Operation                                                                                                                            | Domain / Role                                              |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| Preprocessing       | Intensity normalization (`img / scales[k]`), RGB→Gray luminance, gamma linearization (`load_custom`), binary mask thresholding, `y_down=True` | Point operations & calibration                             |
| Normal estimation   | `estimate_normals_ls` — Ridge-stabilized Least Squares (`reg=1e-8`)                                                                           | Baseline linear solver                                     |
| Normal estimation   | `estimate_normals_threshold` — Drops darkest/brightest `10%` per pixel across `K` lights                                                      | Order-statistic / alpha-trimmed filter across illumination |
| Normal estimation   | `estimate_normals_irls` — Huber (`c=1.345`) & Cauchy (`c=2.385`) M-estimators with MAD scale (`median(\|r\|)`)                                | Robust iterative reweighting                               |
| Surface integration | `frankot_chellappa` — FFT integration with `2H x 2W` mirror extension & DC removal (`Z[0,0]=0`)                                               | Frequency-domain linear filter (`1 / (wx² + wy²)`)         |
| Surface integration | `poisson` — Sparse least squares on masked object pixels only (`spsolve`)                                                                     | Spatial-domain finite-difference operator                  |
| Evaluation          | `cv2.erode` (`9 x 9` binary kernel) on synthetic sphere masks                                                                                 | Morphological spatial filter (excludes silhouette ring)    |

All core algorithms are implemented from scratch using only **NumPy**, **SciPy**, and **OpenCV** (no black-box photometric stereo libraries).

---

## Repository Structure

```text
.
├── data/
│   ├── pmsData/                # DiLiGenT dataset (download separately, not tracked)
│   └── synthetic/              # Generated on the fly (not tracked)
├── results/                    # Generated figures and JSON tables
│   ├── diligent_comparison.png / .json
│   ├── integration_comparison.json
│   ├── synthetic_sweeps.png / .json
│   ├── failure_cases.png
│   └── <object>_depth.png      # Reconstructed 2.5D depth maps for all 10 objects
├── data_loader.py              # DiLiGenT loader, synthetic sphere generator, custom loader
├── photometric.py              # Vectorized LS / Thresholded LS / IRLS (Huber & Cauchy)
├── integrate.py                # Gradients, mirror-extended Frankot-Chellappa, sparse Poisson
├── metrics.py                  # Angular error (deg), offset-invariant depth MAE/RMSE, summarize
├── visualize.py                # Normal RGB maps, input grids, 2D/3D depth plots
├── experiments.py              # End-to-end reproducible benchmark driver
├── main.ipynb                  # Interactive 8-stage notebook for live walkthrough/defense
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/Talalkhateeb/archaeological-photometric-stereo-3d.git
cd archaeological-photometric-stereo-3d
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Data

- **DiLiGenT (real benchmark):** 10 objects, 96 images each (`612 x 512`, 16-bit PNG), calibrated lighting, ground-truth normals.
  1. Download `DiLiGenT.zip` (~850 MB) from https://sites.google.com/site/photometricstereodata/single
  2. Extract `pmsData` into `data/` so the layout is `data/pmsData/<object>PNG/`.
- **Synthetic sphere:** generated automatically by `data_loader.make_sphere()` with exact ground-truth normals and depth (no download required).
- **Custom data:** load any image folder + `K x 3` light-direction file (and optional mask) using `data_loader.load_custom()` (natural numeric filename sorting, optional `gamma=2.2` linearization, and percentile-based auto-masking).

---

## Usage

Run the complete benchmark suite (regenerates all tables, charts, failure maps, and all 10 depth maps):

```bash
python experiments.py
```

Or open `main.ipynb` in Jupyter / VS Code and run the cells sequentially for stage-by-stage outputs and visualizations.

---

## Experimental Results

### 1. DiLiGenT Benchmark (10 Real Objects — Mean Angular Error in Degrees)

| Object      |    LS     | Threshold | IRLS-Huber | IRLS-Cauchy |
| ----------- | :-------: | :-------: | :--------: | :---------: |
| `ball`      |   4.17    | **2.74**  |    2.88    |    2.81     |
| `bear`      |   8.39    | **6.82**  |    7.32    |    7.20     |
| `buddha`    |   14.92   |   13.26   |   13.39    |  **13.17**  |
| `cat`       |   8.41    |   7.63    |    7.63    |  **7.54**   |
| `cow`       |   25.60   | **23.95** |   24.25    |    24.15    |
| `goblet`    |   18.50   | **16.67** |   16.94    |    16.75    |
| `harvest`   |   30.63   | **28.39** |   29.14    |    28.75    |
| `pot1`      |   8.89    |   8.30    |    8.21    |  **8.13**   |
| `pot2`      |   14.65   | **13.18** |   13.74    |    13.66    |
| `reading`   |   19.94   |   15.28   |   15.33    |  **14.70**  |
| **Average** | **15.41** | **13.62** | **13.88**  |  **13.69**  |

![DiLiGenT comparison](results/diligent_comparison.png)

### 2. Surface Integration Comparison (5-Seed Average)

Synthetic sphere: `K=24, noise_std=0.01, specular_ks=2.0, shininess=30` (evaluated on the eroded interior mask):

| Pipeline (Normals + Integrator) | MAE (px)  | RMSE (px) | Integration Time (s) |
| ------------------------------- | :-------: | :-------: | :------------------: |
| LS + Frankot-Chellappa          |   3.697   |   4.607   |        0.038         |
| LS + Poisson                    |   3.964   |   4.941   |        0.189         |
| IRLS-Cauchy + Frankot-Chellappa |   0.963   | **1.397** |      **0.031**       |
| IRLS-Cauchy + Poisson           | **0.962** |   1.481   |        0.174         |

### 3. Synthetic Sensitivity Sweeps (5-Seed Average Highlights)

| Parameter     | Setting | LS (Normal° / RMSE px) | IRLS-Cauchy (Normal° / RMSE px) |
| ------------- | :-----: | :--------------------: | :-----------------------------: |
| `specular_ks` |    0    |    3.43° / 3.50 px     |         1.45° / 1.46 px         |
| `specular_ks` |    4    |    10.06° / 7.64 px    |         2.46° / 1.70 px         |
| `specular_ks` |   24    |   16.75° / 22.83 px    |       **4.38° / 3.88 px**       |
| `noise_std`   |  0.00   |    7.56° / 4.94 px     |         1.54° / 1.33 px         |
| `noise_std`   |  0.01   |    7.60° / 4.94 px     |         2.05° / 1.48 px         |
| `noise_std`   |  0.05   |    8.07° / 4.94 px     |         4.48° / 2.60 px         |
| `K` (lights)  |    4    |   10.18° / 10.53 px    |        10.16° / 10.45 px        |
| `K` (lights)  |    8    |    8.20° / 6.54 px     |         4.33° / 3.51 px         |
| `K` (lights)  |   24    |    7.60° / 4.94 px     |         2.05° / 1.48 px         |
| `K` (lights)  |   48    |    7.84° / 4.47 px     |       **1.67° / 1.48 px**       |

![Synthetic sweeps](results/synthetic_sweeps.png)

### 4. End-to-End Runtime (`python experiments.py`)

| Step                | Output(s)                                             |        Runtime         |
| ------------------- | ----------------------------------------------------- | :--------------------: |
| `sweeps`            | `synthetic_sweeps.json`, `synthetic_sweeps.png`       |        178.9 s         |
| `integration_table` | `integration_comparison.json`                         |         9.2 s          |
| `diligent_all`      | `diligent_comparison.json`, `diligent_comparison.png` |         58.0 s         |
| `failure_cases`     | `failure_cases.png` (`harvest`, `cow`)                |         8.0 s          |
| `real_depth_all`    | `<object>_depth.png` for all 10 DiLiGenT objects      |         41.1 s         |
| **Total**           | **All tables, charts & 10 reconstructed depth maps**  | **295.2 s (~4.9 min)** |

### 5. Real-Data 2.5D Reconstruction (All 10 Objects)

Reconstructed using `IRLS-Cauchy + Poisson` with the corrected `y_down=True` convention:

- Saved to `results/`: `ball_depth.png`, `bear_depth.png`, `buddha_depth.png`, `cat_depth.png`, `cow_depth.png`, `goblet_depth.png`, `harvest_depth.png`, `pot1_depth.png`, `pot2_depth.png`, `reading_depth.png`.

![Bear 2.5D depth map](results/bear_depth.png)

---

## Key Findings & Failure Modes

- **Normal estimation matters most for depth accuracy:** switching from `LS` to `IRLS-Cauchy` cuts depth RMSE by more than **3x** (`4.941 px` → `1.397–1.481 px`), whereas changing the integrator changes RMSE by under `0.1 px` on the sphere.
- **Speed vs mask flexibility:** `Frankot-Chellappa` is **~5.5x faster** than sparse `Poisson` (`0.031 s` vs `0.174 s`) on rectangular domains; `Poisson` natively handles irregular silhouettes and holes without assuming zero gradients outside the mask.
- **Threshold vs IRLS-Cauchy on real data:** `IRLS-Cauchy` strongly dominates synthetic outlier sweeps (`4.38°` vs `16.75°` at `specular_ks=24`), while `Threshold` slightly edges out `IRLS-Cauchy` on DiLiGenT (`13.62°` vs `13.69°`) because widespread non-Lambertian deviations can corrupt `IRLS`'s initial `LS` estimate (an optional `init="threshold"` flag is supported in `photometric.py`).
- **Low light counts (`K = 4`):** all methods converge to `~10.18°` because there is no redundancy left to reject outliers when solving for 3 unknowns.
- **Failure cases (`results/failure_cases.png`):**
  - `harvest` (`30.63°` → `28.75°`): deep concavities cause strong interreflections and broad cast shadows across most lights.
  - `cow` (`25.60°` → `24.15°`): highly metallic surface violates the Lambertian model across most illumination directions.

![Failure cases](results/failure_cases.png)

---

## Limitations & Future Work

**Limitations**

- Single-view setup produces a **2.5D heightfield** (visible front side only, not a closed 360° 3D mesh).
- Assumes distant directional lighting, fixed camera, linear intensity response, and predominantly Lambertian reflectance.
- Grazing silhouette clamping (`nz_min=0.2`) prevents division blow-up but slightly flattens steep edges.

**Future Work**

- Benchmark `init="threshold"` inside `estimate_normals_irls` across all 10 DiLiGenT objects.
- Extend to multi-view Photometric Stereo and export watertight 3D meshes (`.obj` / `.ply`).
- Explore non-Lambertian BRDF models (Oren-Nayar / Cook-Torrance) and learned deep PS architectures (e.g., PS-FCN, CNN-PS) for `cow` and `harvest`.

---

## References

1. R. J. Woodham, _"Photometric method for determining surface orientation from multiple images,"_ Optical Engineering, 19(1), 139–144, 1980.
2. R. T. Frankot and R. Chellappa, _"A method for enforcing integrability in shape from shading algorithms,"_ IEEE TPAMI, 10(4), 439–451, 1988.
3. B. Shi, Z. Mo, Z. Wu, D. Duan, S.-K. Yeung, and P. Tan, _"A Benchmark Dataset and Evaluation for Non-Lambertian and Uncalibrated Photometric Stereo,"_ IEEE TPAMI, 41(2), 271–284, 2019.
4. P. J. Huber, _"Robust Estimation of a Location Parameter,"_ Annals of Mathematical Statistics, 35(1), 73–101, 1964.

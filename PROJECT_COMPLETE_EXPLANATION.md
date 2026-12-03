# PatchCore Cable Defect Detection — Complete Project Explanation

> **Who this document is for:** Anyone reading this for the first time, with no background in machine learning, statistics, or the codebase. Every concept is explained from scratch with real-world analogies before any numbers appear.

---

## Table of Contents

1. [What is the project and why does it exist?](#part-1)
2. [Dataset and model](#part-2)
3. [The threshold problem](#part-3)
4. [All experiments](#part-4)
5. [Six universal threshold methods](#part-5)
6. [Universal threshold experiments A and B](#part-6)
7. [Evaluation metrics](#part-7)
8. [Final findings](#part-8)
9. [Web applications](#part-9)
10. [Testing](#part-10)
11. [Timeline](#part-11)
12. [File architecture](#part-12)
13. [Presentation script (summary)](#part-13)
14. [30 Viva questions with answers](#part-14)

---

<a name="part-1"></a>
## PART 1 — What Is the Project and Why Does It Exist?

### The real-world problem: inspecting cables on a factory line

Imagine a factory that manufactures electrical cables. Thousands of cables roll off the production line every day. Some of them have defects — a wire is bent at the wrong angle, the outer insulation has been cut, or a strand of wire is missing entirely. If a defective cable gets shipped to a customer, it could cause equipment failure, electrical fires, or in a safety-critical application, serious harm.

The traditional solution is to have human quality-control inspectors examine every cable visually. This is slow, expensive, and prone to human error — a tired inspector at the end of a 10-hour shift will miss things that a fresh inspector would catch. The goal of this project is to build an automated computer vision system that can examine a photograph of a cable and decide: **is this cable normal, or does it have a defect?**

### What "anomaly detection" means

The word *anomaly* just means "something that does not belong to the normal pattern." Anomaly detection is the task of identifying whether something looks like a normal example or looks like it doesn't belong.

Think of a security guard at a museum. The guard has worked there for years and knows exactly what the museum looks like on a normal day — where every painting hangs, where the furniture sits, what the lighting looks like. If someone moves a painting two inches to the left, the guard notices immediately. The guard has never been trained on a list of "all possible ways someone could tamper with a painting." They simply know the *normal* state so well that any deviation stands out.

PatchCore works the same way. It is shown hundreds of photographs of normal, defect-free cables during training. It memorises what normal cables look like in exhaustive detail. When it sees a new image at test time, it asks: "How different does this image look from all the normal images I have memorised?" The answer to that question is a number called the **anomaly score**.

### Why PatchCore was chosen

Most classification algorithms need examples of both classes — here, that would mean thousands of photographs of defective cables as well as normal ones. Collecting defect examples at the scale needed for a good model is expensive and time-consuming. Some defect types are so rare that there are simply not enough examples to train on.

PatchCore solves this by training entirely on *normal* images only. It never sees a single defective cable during training. This is extremely practical for real industrial settings, because:

1. Normal images are cheap — the factory already makes thousands of good cables.
2. You do not need to wait for defects to occur to start building your system.
3. The model generalises to defect types it has never seen, because anything that deviates from "normal" gets flagged.

### What a normal versus defective image looks like

A *normal* cable image shows a clean, undamaged cable: wires in their correct positions, insulation intact, no kinks or missing strands. A *defective* cable image shows something wrong — bent wire, missing wire, cut insulation, cables swapped, or multiple problems combined (called "combined" defects).

The MVTec Anomaly Detection (MVTec AD) dataset, which this project uses, provides high-resolution photographs of cables taken under controlled lighting. It includes eight specific defect types:

| Defect type | Description |
|---|---|
| `bent_wire` | One or more wires are kinked or bent at the wrong angle |
| `cable_swap` | Two cables have been swapped to wrong positions |
| `combined` | Multiple defects appear simultaneously |
| `cut_inner_insulation` | The inner insulation layer has been cut |
| `cut_outer_insulation` | The outer insulation layer has been cut |
| `missing_cable` | An entire cable strand is absent |
| `missing_wire` | A single wire strand is absent |
| `poke_insulation` | The insulation has been poked or punctured |

### What an anomaly score is

When PatchCore examines an image, it produces a single number: the anomaly score. Think of it like a "weirdness meter."

- A very low score (say, 44–48) means the image looks almost exactly like the normal cables the model has memorised. It is almost certainly a good cable.
- A very high score (say, 60–65) means the image looks very different from anything normal. Something is almost certainly wrong with this cable.
- A middle score (say, 51–55) is in a grey zone — the image is somewhat unusual but not definitively defective.

In this project, normal cables score around **47.3** on average (mean = 47.3116, standard deviation = 2.9042, measured on 45 held-out calibration images). Defective cables score higher on average, though some defect types score only slightly above normal.

### Why we need a threshold

The anomaly score is a continuous number. The final decision — "this cable passes inspection" or "this cable is defective, stop the line" — must be a binary yes/no. To convert a continuous number into a binary decision, we need a **threshold**: a cut-off value where:

- Score < threshold → **PASS** (the cable looks normal enough)
- Score ≥ threshold → **DEFECT** (the cable looks too different from normal)

Choosing the right threshold is not trivial. Set it too low and you flag too many normal cables as defective (the factory line halts constantly for false alarms). Set it too high and you let defective cables through (quality failures ship to customers). Most of this project is about finding the right threshold and making sure it stays right even when image conditions change.

### PASS and DEFECT verdicts

Every time the system inspects an image, it outputs one of two verdicts:

- **PASS**: The anomaly score is below the threshold. The system believes the cable is normal.
- **DEFECT**: The anomaly score is at or above the threshold. The system believes the cable has a defect and flags it for human review.

The system never claims certainty — it always reports both the score and the threshold so a human operator can see how close the call was.

---

<a name="part-2"></a>
## PART 2 — Dataset and Model

### The numbers behind the dataset

The project uses the MVTec AD *cable* category. Here is exactly how the images were divided:

| Split | Count | Purpose |
|---|---|---|
| Total normal (train/good) | **224** | Available for training and calibration |
| Memory bank (training) | **179** | Used to build PatchCore's memory |
| Calibration (held-out) | **45** | Used to set thresholds — never touched during training |
| Test normal | **58** | Used to evaluate false-positive rate |
| Test defective | **92** | Used to evaluate recall (defect detection rate) |
| **Test total** | **150** | The evaluation set |

The 45 calibration images are the most important split for threshold setting. They are normal images that the model has never seen, so they represent what "normal but new" looks like. The P90 and P99 thresholds are calculated from the scores of these 45 images.

The 8 defect types in the test set, with their counts:

| Defect type | Test images |
|---|---|
| cut_inner_insulation | 14 |
| bent_wire | 13 |
| cable_swap | 12 |
| missing_cable | 12 |
| combined | 11 |
| cut_outer_insulation | 10 |
| missing_wire | 10 |
| poke_insulation | 10 |
| **Total defective** | **92** |

### How PatchCore works: the memory bank

PatchCore is a *memory-based* anomaly detection model. During training, it processes every one of the 179 training images and extracts **patch embeddings** — compact numerical descriptions of small regions (patches) of each image.

Think of it like this: imagine cutting each training photograph into a grid of small tiles (say, 32×32 pixels each). For every tile, PatchCore uses a deep neural network (WideResNet50-2 in this project) to produce a list of numbers that describes what that tile looks like. This list of numbers is called an *embedding* or *feature vector*. PatchCore stores all of these embeddings in a large table called the **memory bank**.

The memory bank for this project has shape **(4582, 1536)** — meaning 4,582 patch embeddings, each described by 1,536 numbers. This is stored in the checkpoint file `cable_patchcore_approx.ckpt` (122 MB). The "approx" in the name refers to the fact that a *coreset approximation* algorithm was used to reduce the memory bank from the full set of patch embeddings down to a compact representative subset (4,582 embeddings instead of tens of thousands).

**At test time**, when a new cable image arrives:
1. PatchCore extracts patch embeddings from the new image.
2. For each patch embedding from the new image, it finds the **nearest neighbour** in the memory bank — the most similar patch from any training image.
3. The *distance* to that nearest neighbour tells us how unusual that patch is. A small distance means the patch looks very similar to something seen during training (probably normal). A large distance means the patch is unlike anything seen during training (probably a defect).
4. The final anomaly score is derived from these distances across all patches in the image.

### The preprocessing pipeline — critically important

One of the most important discoveries in this project was getting the preprocessing pipeline exactly right. The preprocessing is the series of steps that transforms a raw image file into the tensor format the model expects.

**The correct pipeline** (reproduced from the original notebook, cells 44/46):

```
1. Load image with anomalib's read_image() — returns float CHW [0, 1]
2. Convert to torch.Tensor if not already
3. If the tensor is HWC format (height × width × channels), permute to CHW
4. Keep only the first 3 channels (drop alpha if present), convert to float32
5. Add a batch dimension: shape becomes (1, 3, H, W)
6. Pass directly to model.model(tensor)   ← the INNER model, not model()
```

**What is NOT done:** The model's `pre_processor` is NOT called. This is critical. The `pre_processor` applies a `Resize(256×256)` and an `ImageNet normalization` (subtract mean [0.485, 0.456, 0.406], divide by std [0.229, 0.224, 0.225]). This normalization shifts all anomaly scores roughly 28 points higher — it changes the mean from about 47 to about 75.

If you accidentally call `pre_processor`, every single threshold becomes invalid. The model's calibration was done without `pre_processor`, so the thresholds are calibrated to the raw-pipeline score range. This was verified by comparing scores from the two pipelines on the same images: the raw pipeline produces scores around 47 for normal images, the `pre_processor` pipeline produces scores around 75.

**How to call the model correctly:**

```python
with torch.inference_mode():
    out = model.model(image)        # model.model, not model
score = float(out.pred_score.detach().cpu().reshape(-1)[0])
```

### Baseline AUROC

On the standard 150-image test set at 0° rotation, with no appearance shifts, the model achieves:

**AUROC = 0.8861**

AUROC is explained in full in Part 7. For now: 0.8861 out of 1.0 is good. It means the model correctly ranks a randomly chosen defective cable above a randomly chosen normal cable 88.6% of the time.

---

<a name="part-3"></a>
## PART 3 — The Threshold Problem

### Why one fixed threshold might not be enough

The threshold P90 = 51.171347 was calibrated on 45 normal images taken under the same controlled conditions as the training data. But in a real factory, lighting conditions change throughout the day. A camera might be installed at a slightly different angle. These changes can shift all anomaly scores up or down — which means a threshold that worked perfectly under one condition might miss defects (if scores shift up) or trigger constant false alarms (if scores shift down) under another.

This project systematically tests whether the model and its thresholds remain valid under three types of appearance variation.

### Brightness variation

Brightness variation simulates what happens when the factory lighting dims (a bulb is flickering) or brightens (extra lights are turned on). It is implemented by multiplying every pixel value by a constant factor:

| Factor | Effect |
|---|---|
| 0.4 | Very dark — like the lights are at 40% power |
| 0.6 | Darker than normal |
| 0.8 | Slightly dim |
| 1.0 | Normal (no change) |
| 1.2 | Slightly bright |
| 1.4 | Brighter than normal |
| 1.6 | Very bright — like extra lights switched on |

This gives 7 conditions (including the original factor=1.0 baseline). Each condition is tested with all 150 test images.

### Contrast variation

Contrast is the difference between the darkest and brightest parts of an image. High contrast means bright areas are very bright and dark areas are very dark. Low contrast means everything is washed out or muddy.

Contrast variation simulates camera sensor issues or changes in ambient lighting that affect colour depth. The 7 contrast conditions are: 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6.

### Rotation variation

Rotation simulates a camera that is not perfectly aligned — perhaps it was bumped, or the mounting bracket shifted slightly. The 11 rotation angles tested are: −30°, −20°, −15°, −10°, −5°, 0°, +5°, +10°, +15°, +20°, +30°.

Rotation turned out to be far more complex than brightness or contrast, requiring a special preprocessing fix (explained in Part 4). It produced some of the most important findings in the project.

### P90 and P99 explained

Both thresholds are computed from the same 45 calibration scores. The calibration scores have:
- Mean: **47.3116**
- Standard deviation: **2.9042**

**P90 (90th percentile):**
Sort the 45 calibration scores from lowest to highest. Find the value at position 90% of the way through the list. 90% of scores fall below this value. Setting the threshold at P90 means that, on calibration data, only 10% of normal images would be flagged as defective.
- P90 = **51.171347**

**P99 (99th percentile):**
Similarly, 99% of calibration scores fall below P99. Setting the threshold here means only 1% of normal calibration images would be flagged.
- P99 = **55.906873**

The trade-off:
- **P90** is a lower threshold → catches more defects (higher recall) but also flags more normal cables (higher false-positive rate)
- **P99** is a higher threshold → fewer false alarms but misses more defects

Both are "provisional" because they were calibrated on only 45 images and have not been validated on a separate held-out set. The P99 threshold is what the production webapp uses by default, but the README prominently warns that it is provisional.

---

<a name="part-4"></a>
## PART 4 — All Experiments

### A. Baseline: single-condition evaluation

The first experiment establishes ground truth on the standard 150-image test set, with no appearance modifications.

Using the **exact same preprocessing pipeline as the original notebook** (no `pre_processor`):

- **AUROC = 0.8861** — matches the notebook's reported value of 0.8859 to four decimal places
- **P90 threshold = 51.171347** (from 45 calibration images, mean=47.31, std=2.90)
- **P99 threshold = 55.906873**

Confusion matrix at P90:

| | Predicted PASS | Predicted DEFECT |
|---|---|---|
| **Actual normal (58)** | 52 (TN) | 6 (FP) |
| **Actual defective (92)** | 24 (FN) | 68 (TP) |

Confusion matrix at P99:

| | Predicted PASS | Predicted DEFECT |
|---|---|---|
| **Actual normal (58)** | 56 (TN) | 2 (FP) |
| **Actual defective (92)** | 55 (FN) | 37 (TP) |

At P90: recall=0.739, FPR=0.103. At P99: recall=0.402, FPR=0.034. The P99 threshold misses 55 out of 92 defects — this demonstrates how much recall drops when you raise the threshold.

---

### B. Brightness experiment: 7 conditions

Each of the 7 brightness conditions (factor = 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6) was tested with:
- The original **Global P90 = 51.171347** (same threshold everywhere)
- A **Local P90** — recalibrate P90 separately on the 45 calibration images transformed at that specific brightness factor
- A **Bootstrap-Combined P90** — a weighted average of Global and Local

**Bootstrap-Combined formula:**

```
T_combined = (conf_G × T_global + conf_L × T_local) / (conf_G + conf_L)

conf_G = 1 / (std_bootstrap_global + ε)
conf_L = 1 / (std_bootstrap_local + ε)
```

Where `std_bootstrap` is computed by:
1. Take the 45 calibration images
2. Sample 45 of them **with replacement** (some may appear twice, some may not appear at all) — this is called a bootstrap resample
3. Compute P90 of this resample
4. Repeat 2,000 times with random seed 42
5. `std_bootstrap` is the standard deviation of those 2,000 P90 values

The idea: if P90 is very stable across bootstrap resamples (low std), that threshold is reliable and gets high confidence weight. If P90 jumps around (high std), it is unreliable and gets low weight.

**Brightness results (macro-averaged across 7 conditions):**

| Method | F1 | Recall | FPR |
|---|---|---|---|
| Global P90 | 0.8042 | 0.7748 | 0.2414 |
| Local P90 | 0.7689 | 0.6739 | 0.1182 |
| Bootstrap-Combined | **0.8008** | 0.7453 | 0.1847 |

Key takeaway: Bootstrap-Combined sits between Global and Local. It trades a little recall versus Global in exchange for a noticeably lower false-positive rate (0.185 vs 0.241). Local P90 has the lowest FPR but also the lowest recall (0.674 — it misses too many defects).

---

### C. Contrast experiment: 7 conditions

The contrast experiment followed the same structure. One important detail: contrast calibration scores had to be computed by running the actual PatchCore model on contrast-transformed versions of the calibration images. An earlier approximation (linear rescaling of the global calibration scores) had a maximum per-image error of **6.85 units**, but the effect on computed thresholds was negligible (maximum threshold difference = **0.007 units**). The exact scores were used in all final analyses.

**Contrast results (macro-averaged across 7 conditions):**

| Method | F1 | Recall | FPR |
|---|---|---|---|
| Global P90 | **0.8103** | **0.7531** | 0.1625 |
| Local P90 | 0.8083 | 0.7251 | **0.1083** |
| Bootstrap-Combined | 0.8096 | 0.7376 | 0.1330 |

Key takeaway: all three methods are within 0.002 F1 of each other on contrast. The model's scores are largely stable under contrast variation — this is good news.

---

### D. Rotation without border-crop: a broken experiment

The initial attempt to test rotation used PIL's standard rotate function (`PIL.Image.rotate(angle, expand=False)`) with black fill for pixels that fall outside the image boundaries after rotation.

**What happened:** Every rotated image — regardless of whether it was normal or defective — received an anomaly score in the range **62–67**. The model could not distinguish normals from defects because every image looked equally strange. AUROC collapsed to **0.44–0.62** at all non-zero angles.

**Root cause investigation:** The rotation with `expand=False` creates a black border around the image. The PatchCore model extracts patches from across the entire image. The black fill pixels (all zeros) are unlike anything in the memory bank (which was built from real cable images). The nearest neighbour distance for every black patch is therefore very large, pushing the anomaly score up dramatically. It did not matter what was in the actual cable region — the black border dominated the score.

**Proof (translation experiment):** To confirm that *spatial displacement* (and not just the rotation transformation itself) was the cause, a purely translational shift was applied to an image — no rotation, no distortion, just sliding the image to the right by some pixels. This also introduced black fill on the left edge. Result: the anomaly score rose from **46 to 66**, a 20-point increase. No actual change to the cable content — just the black pixels at the edge. This confirmed that the black fill was entirely responsible for the score inflation.

**AUROC by angle (rotation without crop):**

| Angle | AUROC |
|---|---|
| 0° | 0.8861 |
| ±5° | ≈ 0.57–0.61 |
| ±10° to ±30° | 0.44–0.55 |

---

### D2. Rotation with border-crop: the fix

The solution is to remove the black fill pixels before scoring. For a square image rotated by angle θ, the largest axis-aligned rectangle that fits entirely inside the rotated image (with no black fill pixels) has side length:

```
crop_side = floor( S / (sin|θ| + cos|θ|) )
```

where S is the image side length in pixels.

For this dataset (1024×1024 images), at 20° rotation:

```
crop_side = floor(1024 / (sin(20°) + cos(20°)))
           = floor(1024 / (0.3420 + 0.9397))
           = floor(1024 / 1.2817)
           = floor(798.9...)
           = 798
```

**The full border-crop pipeline:**

1. Rotate the image by θ degrees (PIL BILINEAR interpolation, `expand=False`, black fill)
2. Centre-crop to `crop_side × crop_side`
3. Resize back to 1024×1024 (BILINEAR interpolation)

**Verification at 0°:**
- At 0°, `sin(0) + cos(0) = 0 + 1 = 1`, so `crop_side = floor(1024/1) = 1024` — the entire image. No change.
- Score difference between 0° with-crop and 0° without-crop: **< 0.00005** (effectively zero). The crop pipeline is a perfect no-op at 0°.

**AUROC with border-crop:**

All 11 tested angles achieved AUROC between **0.82 and 0.90**. Mean across 11 angles = **0.8769**. The model now correctly distinguishes normals from defects at all tested rotation angles.

**Local P90 problem on rotation:** Even with the crop fix, the Local P90 method fails badly on rotation. Here is why: after the crop-and-resize pipeline, the calibration scores for rotated normal images are much higher than the unrotated calibration scores. For example, at ±20° the local P90 is around 63–64, versus the global P90 of 51.17. This pushes the Local threshold far above the defect score range, causing the model to pass most defectives. The Bootstrap-Combined threshold is dragged partway up for the same reason. Only the Global P90 (51.17 — fixed, unaffected by rotated calibration scores) works well on rotation.

---

<a name="part-5"></a>
## PART 5 — Six Universal Threshold Methods

The question "which threshold should I use across all 25 conditions?" was investigated by comparing six different methods for computing a single universal threshold. All six methods use the same 45 calibration images, the same 23 transformation conditions (brightness 0.4–1.6, contrast 0.4–1.6, rotation −30° to +30° with crop), and all results were verified against CSV sources.

---

### M1 — GlobalOnly: T = 51.171347

**The simplest approach:** ignore all appearance variations. Use the threshold calibrated on the 45 unmodified normal images, applied everywhere.

No uncertainty interval is associated with M1 because it is a fixed value computed from the fixed calibration set. It is deterministic — there is no randomness in its computation.

**Why it works well:** The PatchCore model is robust enough that defect scores stay above 51.17 even under moderate appearance shifts. The model's inherent discrimination ability (AUROC ≈ 0.87) is preserved across most conditions even without recalibration.

---

### M2 — ArithMean: T = 52.299822

**The idea:** compute Local P90 for each of the 23 conditions, then average all 23 local values together (along with the global P90, which represents the unmodified condition). This pool has 24 values (1 global + 23 locals, but with the unmodified condition represented once by the global rather than twice), so for the all-25 analysis the pool has 23 values used to compute M2.

Arithmetic mean is sensitive to outliers. If one condition (e.g., heavy brightness 1.6) produces a very high local P90, it pulls the mean up for all other conditions. This is why M2 (52.300) sits above M3 Median (52.051).

**Bootstrap CI:** [51.7834, 52.8577], width = 1.0743 — the narrowest CI among the non-fixed methods.

---

### M3 — Median: T = 52.051200

**The idea:** same pool as M2, but instead of averaging, take the **middle value** (median).

The median is robust to outliers — if one condition has an unusually high or low local P90, it does not shift the median as dramatically as it would shift the mean. For this reason, M3 is generally preferred over M2 as a robust universal threshold.

**Bootstrap CI:** [51.2441, 52.9587], width = 1.7146.

The CI interpretation: if you repeated the entire calibration process 5,000 times with different random samples of 45 images, 95% of the time the computed Median P90 would fall between 51.24 and 52.96. This tells us there is roughly ±0.86 units of uncertainty in the threshold estimate due to having only 45 calibration images.

---

### M4 — Minimax: T = 54.994091

**The idea:** take the **maximum** of all local P90 values across all 23 conditions. Set the universal threshold at the worst case — the highest threshold that any single condition requires.

This is the most *conservative* method. It guarantees that, even under the harshest tested condition, the false-positive rate on normal images does not exceed 10%. But it pays a heavy price in recall: a threshold of 54.99 is much higher than the global 51.17, meaning many defective cables (especially subtle ones) will score below 54.99 and be incorrectly passed.

**Bootstrap CI:** [53.8714, 54.9941], width = 1.1227.

---

### M5 — PooledConformal: T = 53.591807

**The idea:** pool ALL calibration scores from ALL conditions together — 45 images × 23 conditions = 1,035 scores (some conditions have scores close to others, so there is overlap). Apply a standard empirical quantile, but corrected for the number of *independent* source images (not the total score count).

The conformal calibration formula:
```
level = ceil((n+1) × q) / n
```
where n = 45 (independent calibration images), q = 0.90 (target quantile).

```
level = ceil(46 × 0.90) / 45
      = ceil(41.4) / 45
      = 42 / 45
      = 0.9333...
```

Apply this adjusted level to the 1,035 pooled scores to get T = **53.591807**.

**Important caveat:** This is an *empirical* estimate. It is NOT a formal conformal guarantee in the theoretical sense. It does not guarantee that at most 10% of scores on future (not seen during calibration) test images will exceed the threshold. The word "conformal" here refers to the formula's resemblance to conformal prediction methodology, not a statistical guarantee.

**Bootstrap CI:** [52.6038, 54.9878], width = 2.3840 — wider than M2/M3, reflecting more uncertainty.

---

### M6 — CrossConditionWeighted: T = 53.689239

**The idea:** a more sophisticated fusion that respects the fact that there are three *types* of variation — brightness, contrast, and rotation — which may each have different calibration reliability.

For each variation type separately:
1. Compute a conformal threshold (like M5) using only the calibration scores from that type's conditions
2. Compute the bootstrap standard deviation of that per-type threshold (using 5,000 resamples)
3. Assign confidence = 1 / (bootstrap_std + ε)

Then fuse across types using **inverse variance weighting**:
```
T_M6 = Σ(conf_i × T_i) / Σ(conf_i)
```

This gives more weight to variation types where calibration is reliable (small bootstrap std) and less weight to types where it is uncertain (large bootstrap std).

**M5 = M6 for rotation-only:** When only one variation type is present (e.g., the rotation-only Experiment A), there is nothing to fuse — all conditions come from the same type. In that case, M6 equals M5. M6 is a genuinely distinct method only in the multi-type Experiment B.

**Bootstrap CI:** [52.7173, 54.4610], width = 1.7437.

---

### Summary of all six threshold values

| Method | P90 Threshold | 95% CI | CI Width |
|---|---|---|---|
| M1 GlobalOnly | **51.171347** | — (fixed) | — |
| M2 ArithMean | 52.299822 | [51.7834, 52.8577] | 1.0743 |
| M3 Median | 52.051200 | [51.2441, 52.9587] | 1.7146 |
| M4 Minimax | 54.994091 | [53.8714, 54.9941] | 1.1227 |
| M5 PooledConformal | 53.591807 | [52.6038, 54.9878] | 2.3840 |
| M6 CrossCondWeighted | 53.689239 | [52.7173, 54.4610] | 1.7437 |

### P90 vs P99 trade-off in practice

At P90 = 51.171, on the 150-image test set:
- Recall = 0.74 (74% of defects caught)
- FPR = 0.10 (10% of normal cables falsely flagged)

At P99 = 55.907, on the 150-image test set:
- Recall = 0.40 (only 40% of defects caught)
- FPR = 0.035 (3.5% of normal cables falsely flagged)

The jump from P90 to P99 costs 34 percentage points of recall in exchange for 6.5 percentage points of FPR reduction. For most inspection use cases, P90 is the better operational choice. However, neither threshold is production-ready without further validation.

---

<a name="part-6"></a>
## PART 6 — Universal Threshold Experiments A and B

### Experiment A — Rotation only (11 conditions)

This experiment asks: across the 11 rotation angles (with border-crop), which of the six universal threshold methods gives the best performance?

The result is unambiguous: **M1 GlobalOnly wins on rotation.**

| Method | P90 | Mean F1 | Mean Recall | Mean FPR |
|---|---|---|---|---|
| M1 GlobalOnly | 51.1713 | **0.831** | **0.821** | 0.246 |
| M2 ArithMean | 52.4507 | 0.780 | 0.726 | 0.187 |
| M3 Median | 52.2494 | 0.793 | 0.740 | 0.199 |
| M4 Minimax | 54.2393 | 0.650 | 0.515 | 0.079 |
| M5 PooledConformal | 53.5963 | 0.692 | 0.561 | 0.098 |
| M6 CrossCondWeighted | 53.5963 | 0.692 | 0.561 | 0.098 |

The composite score (balancing F1, recall, FPR) is highest for M1 at **0.817**.

For rotation, any method with a threshold above ~54 falls into the "too high" regime and starts missing large numbers of defects. M4's threshold of 54.24 already pushes recall below 0.52.

### Experiment B — All 25 conditions

This experiment covers all 7 brightness + 7 contrast + 11 rotation conditions together. The results for the six methods at P90 (all-25 scope):

| Method | P90 | Mean F1 | Mean Recall | Mean FPR |
|---|---|---|---|---|
| M1 GlobalOnly | 51.1713 | **0.8179** | **0.7891** | 0.2214 |
| M2 ArithMean | 52.2998 | 0.7817 | 0.7187 | 0.1532 |
| M3 Median | 52.0512 | 0.7940 | 0.7303 | 0.1680 |
| M4 Minimax | 54.9941 | 0.6192 | 0.4800 | 0.0611 |
| M5 PooledConformal | 53.5918 | 0.6947 | 0.5660 | 0.0952 |
| M6 CrossCondWeighted | 53.6892 | 0.6895 | 0.5600 | 0.0940 |

**M1 GlobalOnly wins across all 25 conditions** with F1=0.8179 and recall=0.7891.

### The photometric-only view (brightness + contrast, 14 conditions)

When rotation is excluded, the picture changes:

| Method | Mean F1 | Mean Recall | Mean FPR |
|---|---|---|---|
| Global P90 | 0.8073 | **0.7640** | 0.2020 |
| Bootstrap-Combined | **0.8052** | 0.7415 | 0.1589 |
| Local P90 | 0.7886 | 0.6995 | **0.1133** |

On brightness+contrast only, Bootstrap-Combined reduces FPR by 4.3 percentage points versus Global (0.159 vs 0.202) while sacrificing only 2.3 percentage points of recall (0.742 vs 0.764). This is a meaningful practical trade-off for a system where false alarms are costly.

### Why the 25-condition average is dominated by rotation

The 25-condition aggregate includes 11 rotation conditions on which Bootstrap-Combined has F1=0.514 (vs Global's 0.831). Averaging 7 brightness + 7 contrast + 11 rotation conditions together means rotation gets 11/25 = 44% weight. This pulls Bootstrap-Combined's overall average down sharply. The 14-condition brightness+contrast aggregate is the correct reference when evaluating performance on photometric shifts only.

---

<a name="part-7"></a>
## PART 7 — Evaluation Metrics Explained from Zero

### The four possible outcomes

Every time the system makes a decision on one test image, exactly one of four things happens:

| | System says PASS | System says DEFECT |
|---|---|---|
| **Cable IS normal** | ✅ True Negative (TN) | ❌ False Positive (FP) |
| **Cable IS defective** | ❌ False Negative (FN) | ✅ True Positive (TP) |

- **TP (True Positive):** The system correctly identified a defective cable. 
- **TN (True Negative):** The system correctly passed a normal cable. 
- **FP (False Positive):** The system flagged a normal cable as defective — a false alarm. The factory line stops unnecessarily.
- **FN (False Negative):** The system missed a defective cable — the most dangerous error. A defective cable ships to a customer.

### Recall (sensitivity)

```
Recall = TP / (TP + FN)
```

Out of all the actually defective cables, what fraction did the system catch? Recall is the most critical metric for safety — a low recall means many defects slip through.

Example: if there are 92 defective cables and the system catches 68, recall = 68/92 = **0.739**.

A recall of 1.0 means every single defect was caught. A recall of 0.0 means none were caught.

### False Positive Rate (FPR)

```
FPR = FP / (FP + TN)
```

Out of all the actually normal cables, what fraction were incorrectly flagged? A high FPR wastes factory time on false alarms.

Example: if there are 58 normal cables and 6 were falsely flagged, FPR = 6/58 = **0.103**.

### Precision

```
Precision = TP / (TP + FP)
```

Out of all the cables the system flagged as defective, what fraction were actually defective? A precision of 1.0 means every flagged cable was a real defect.

### F1 Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 is the harmonic mean of precision and recall. It is used as the primary aggregate metric because it balances both concerns: catching defects AND not generating false alarms. F1 = 1.0 is perfect. F1 = 0.0 is completely wrong.

The harmonic mean penalises cases where one of the two values is very low. For example, if recall = 0.99 but precision = 0.01, arithmetic mean = 0.50 (sounds okay) but harmonic mean = 0.019 (rightly indicates this is a poor system).

### AUROC — Area Under the ROC Curve

AUROC is the most important single number for evaluating a classifier's raw discrimination ability, independent of any particular threshold choice.

**What the ROC curve is:** As you sweep the threshold from very high (almost nothing flagged) to very low (almost everything flagged), you trace out a curve of (FPR, recall) pairs. At a very high threshold, FPR=0 and recall=0. At a very low threshold, FPR=1 and recall=1. The ideal curve hugs the top-left corner: recall=1 at FPR=0.

**What AUROC means:** The area under this curve. Mathematically, it equals the probability that the model assigns a higher anomaly score to a randomly chosen defective cable than to a randomly chosen normal cable.

| AUROC | Interpretation |
|---|---|
| 0.5 | No better than random guessing |
| 0.7 | Reasonable but weak discrimination |
| 0.8 | Good discrimination |
| 0.9 | Very good discrimination |
| 1.0 | Perfect discrimination |

**This project's AUROC:** 0.8744 (macro-averaged across all 25 conditions). 0.8861 at the unmodified 0° condition.

**Critical property: AUROC does NOT change when you change the threshold.** AUROC uses only the raw anomaly scores and the true labels. It measures whether the model's scores correctly rank defectives above normals. If you raise or lower the threshold, you change the recall and FPR (and therefore F1), but AUROC stays the same. This is why all three methods (Global, Local, Bootstrap-Combined) always have identical AUROC for the same condition — they all use the same model scores, just different cut-off points.

### Macro-average

When reporting a single number across multiple conditions, this project uses **macro-averaging**: compute the metric for each condition separately, then take the arithmetic mean across conditions.

Each condition gets equal weight, regardless of how many images it contains. This is appropriate here because all conditions have the same 150 images (58 normal, 92 defect), so macro-average and pooled-average give essentially the same recall and FPR values, with only negligible differences in F1.

---

<a name="part-8"></a>
## PART 8 — Final Findings

### Overall winner: Global P90

Across all 25 tested conditions, the Global P90 threshold (T = 51.171347, computed once from 45 calibration images, never changed) performs best:

| Metric | Value |
|---|---|
| Mean F1 | **0.8179** |
| Mean Recall | **0.7891** |
| Mean FPR | 0.2214 |
| Mean AUROC | 0.8744 |

This is a surprising result: the simplest possible strategy — one fixed number — beats all five more sophisticated alternatives when evaluated across all 25 conditions. The reason is that the sophisticated methods (Local P90, Bootstrap-Combined, Pooled Conformal, etc.) are defeated by the rotation conditions, where the crop-pipeline calibration scores are systematically inflated, causing over-calibrated (too-high) thresholds.

### By variation type

**Brightness (7 conditions):**
- Bootstrap-Combined wins: F1=0.8008, FPR=0.1847
- Global is close: F1=0.8042, FPR=0.2414
- Bootstrap-Combined reduces FPR by 5.7 pp at cost of 3.0 pp recall

**Contrast (7 conditions):**
- All three methods are within F1=0.002 of each other
- Global P90: F1=0.8103, Recall=0.7531, FPR=0.1625
- Effectively equivalent; use Global for simplicity

**Rotation (11 conditions with border-crop):**
- Global wins decisively: F1=0.8314, Recall=0.8212
- Bootstrap-Combined: F1=0.5137, Recall=0.3626
- Local P90: F1=0.1860, Recall=0.1304 — catastrophically bad

### Per-defect recall (mean across all 25 conditions, Global P90)

| Defect type | Global Recall | Combined Recall | Local Recall |
|---|---|---|---|
| bent_wire | **1.000** | 0.859 | 0.674 |
| missing_cable | **0.993** | 0.970 | 0.637 |
| combined | **0.935** | 0.738 | 0.564 |
| poke_insulation | **0.860** | 0.576 | 0.472 |
| missing_wire | **0.852** | 0.484 | 0.444 |
| cut_outer_insulation | **0.748** | 0.456 | 0.428 |
| cut_inner_insulation | **0.640** | 0.331 | 0.260 |
| cable_swap | 0.320 | 0.180 | 0.137 |

### cable_swap: a model-level limitation

The `cable_swap` defect has mean recall ≤ **0.32 for every method and every condition**. This is not a threshold problem. The PatchCore model assigns anomaly scores to swapped-cable images that largely overlap with the normal score range. The model simply cannot distinguish cable_swap from normal at the patch level — presumably because the patches of a swapped cable look locally similar to the patches of a normal cable (same wire, same insulation, just in a different position, which the model does not evaluate).

No threshold adjustment can fix this. It would require either retraining the model with a different architecture, or using a different type of model that evaluates global spatial arrangement rather than local patch appearance.

### Limitations summary

1. **Threshold is provisional.** Calibrated on 45 images. The 95% CI for Median P90 spans ~1.7 units, meaning the true threshold could plausibly be 0.86 units above or below the reported value.
2. **cable_swap recall ≤ 0.32.** Model-level limitation, not solvable by threshold selection.
3. **Rotation requires border-crop.** Without it, AUROC falls to 0.44–0.62 and the system is broken.
4. **MVTec AD only.** Results are specific to this dataset and these transformation ranges.
5. **Synthetic transformations.** Real factory conditions involve 3D perspective, specular highlights, lens distortion — not simulated here.
6. **Not production-ready.** This is a research prototype. It requires independent validation before deployment.

---

<a name="part-9"></a>
## PART 9 — Web Applications

### Original webapp (port 5000)

The original webapp is a Flask backend (`webapp/backend/app.py`) with a plain HTML frontend (`webapp/frontend/index.html`). It serves two endpoints:

**GET /health:** Returns model status, checkpoint path, all threshold values, memory bank shape, and any load errors. Example response:
```json
{
  "status": "ok",
  "model_ready": true,
  "load_method": "checkpoint",
  "active_threshold": 55.907,
  "active_threshold_label": "provisional_p99_approx",
  "all_thresholds": {
    "provisional_p90_approx": 51.171,
    "provisional_p95_approx": 52.063,
    "provisional_p99_approx": 55.907,
    "provisional_max_approx": 57.415
  },
  "expected_memory_bank_shape": [4582, 1536]
}
```

**POST /inspect:** Accepts a multipart/form-data upload with field `image` (PNG, JPG, BMP, TIFF, max 10 MB). Returns:
```json
{
  "anomaly_score": 48.3214,
  "threshold": 55.907,
  "threshold_label": "provisional_p99_approx",
  "verdict": "PASS",
  "load_method": "checkpoint",
  "warning": "Threshold is PROVISIONAL..."
}
```

Error responses: 400 (bad request), 415 (unsupported type), 422 (corrupt image), 500 (inference error), 503 (model not loaded).

The original webapp **88 tests all pass**. Test categories:
- Health endpoint without model (6 tests)
- 503 response when model absent (3 tests)
- Routing, validation, verdict logic with mocked model (10 tests)
- Threshold values and ordering (5 tests)
- Checkpoint format detection (5 tests)
- Coreset injection with synthetic tensors (4 tests)
- Integration tests requiring real checkpoint (9 tests)
- Preprocessing regression tests — the critical guard (6 tests)

The 6 preprocessing regression tests are the most important. If someone accidentally re-introduces `model.pre_processor`, the test `test_inspect_endpoint_uses_raw_pipeline` fails immediately — it asserts that a grey image receives a score below 65; the `pre_processor` path gives ~76, so this test catches the regression.

### Research webapp (port 5001)

The research webapp (`webapp_research/backend/research_app.py`) is a separate Flask application running on a different port, leaving the original webapp completely unchanged. It adds the full research functionality on top of the same PatchCore model.

**Configuration: `threshold_config.py`**

All 24 threshold entries are loaded from two verified CSV files:
- `A_universal_thresholds.csv` — rotation-only scope (11 angles)
- `audit_B_exact_thresholds.csv` — all-25-conditions scope (25 conditions, exact contrast)

For each of the 6 methods × 2 percentiles (P90, P99) × 2 scopes (rotation_only, all_25) = 24 entries. Each entry contains:
- Method name
- Threshold value
- Bootstrap CI lower bound
- Bootstrap CI upper bound
- Recommendation flag (which conditions this method is recommended for)

**POST /research_inspect:** The main endpoint. Accepts parameters:
- `method`: one of `1_GlobalOnly`, `2_ArithMean`, `3_Median`, `4_Minimax`, `5_PooledConformal`, `6_CrossCondWeighted`
- `percentile`: `p90` or `p99`
- `scope`: `rotation_only` or `all_25`
- `rotation_angle`: degrees of rotation to apply (0 = no rotation)

**Complete trace of one image through the research webapp:**

1. User opens `research.html` in a browser, selects an image file, sets method=3_Median, P90, all_25 scope, 0° rotation, clicks Inspect.
2. Browser sends `POST http://localhost:5001/research_inspect?method=3_Median&percentile=p90&scope=all_25` with the image in the form body.
3. `research_app.py` receives the request. It checks that the file is present, the content type is an image, and the file size is ≤ 10 MB.
4. `PIL.open(file_bytes)` → `.convert("RGB")` → numpy float32 / 255 → `torch.as_tensor()` → `.permute(2,0,1)` (HWC→CHW) → `.unsqueeze(0)` → shape (1, 3, H, W).
5. No rotation is applied (angle=0). No `pre_processor`.
6. `model.model(tensor)` → `InferenceBatch` object with fields `pred_score` and `anomaly_map`.
7. `score = float(out.pred_score.detach().cpu().reshape(-1)[0])` → e.g. 45.0756.
8. `threshold_config.get_entry("3_Median", "P90", "all_25").value` → 52.0512.
9. `verdict = "PASS"` because 45.0756 < 52.0512.
10. `out.anomaly_map` (a 2D tensor of per-pixel anomaly values) → normalise to [0,1] → apply jet colormap → encode as PNG → convert to base64 string.
11. Build all_method_verdicts: for each of the 6 methods, look up the threshold for the same percentile/scope, compare to the same score, record verdict. Example for bent_wire at P90 all_25: all 6 methods give DEFECT because the score (58.41) exceeds every threshold.
12. Build JSON response:
```json
{
  "anomaly_score": 45.0756,
  "threshold": 52.0512,
  "threshold_label": "3_Median",
  "verdict": "PASS",
  "threshold_ci_lo": 51.2441,
  "threshold_ci_hi": 52.9587,
  "threshold_scope": "all_25",
  "all_method_verdicts": {
    "1_GlobalOnly": {"threshold": 51.1713, "verdict": "PASS"},
    "2_ArithMean":  {"threshold": 52.2998, "verdict": "PASS"},
    ...
  },
  "recommendation": "For brightness/contrast variation, 3_Median is recommended.",
  "heatmap_b64": "iVBOR...",
  "overlay_b64": "iVBOR...",
  "preprocessing_note": "No rotation applied."
}
```
13. Response sent back to browser. Frontend displays the score, verdict, heatmap, CI bar, and comparison table.

**Rotation with border-crop opt-in:** If `rotation_angle` ≠ 0, the research app applies the full border-crop pipeline before scoring:
1. `PIL.Image.rotate(angle, resample=BILINEAR, expand=False, fillcolor=0)`
2. Centre-crop to `crop_side × crop_side` where `crop_side = floor(1024 / (sin(|angle|) + cos(|angle|)))`
3. `Image.resize((1024, 1024), BILINEAR)`
4. Convert to tensor and score as normal

The response includes `rotation_applied: True` and `preprocessing_note` describing the crop dimensions.

**Research webapp tests: 58/58 pass.** Coverage includes all 24 threshold combinations, all CI values, rotation crop geometry for each tested angle, all 6 recommendation scenarios, CSV validation on startup, real reference image scoring (including score must match original app to within 0.001).

---

<a name="part-10"></a>
## PART 10 — Testing

### Philosophy

The project maintains automated tests at three levels: unit tests for individual functions, integration tests that run the full pipeline, and a statistical audit that compares every reported number against its CSV source.

### Original webapp tests (88/88 pass)

Located at `webapp/backend/tests/test_app.py`.

**TestHealthNoModel (6 tests):** When the model checkpoint is missing or in the wrong path, the `/health` endpoint must still return HTTP 200 (not 500), report `model_ready: false`, and include a human-readable error message. This tests graceful degradation — the webapp should not crash when the model file is absent.

**TestInspectNoModel (3 tests):** When the model is not loaded, `/inspect` must return HTTP 503 (Service Unavailable), not 500. 503 means "the service is temporarily unavailable due to missing dependencies," which is more accurate than 500 "internal error."

**TestInspectMockedModel (10 tests):** The model is replaced with a mock that returns a fixed score. Tests verify: correct routing, file type validation (JPG/PNG/BMP/TIFF accepted, .txt rejected with 415), verdict logic (score below threshold → PASS, score above → DEFECT), response field presence, and CORS headers.

**TestThresholdConstants (5 tests):** The threshold values stored in the app must match the verified calibration CSV exactly. Tests assert:
- P90 = 51.171347 (tolerance 0.0001)
- P99 = 55.906873 (tolerance 0.0001)
- P90 < P95 < P99 < max (ordering)
- All thresholds are finite floats (not NaN, not infinity)
- Threshold labels match expected strings

**TestCheckpointInspection (5 tests):** The checkpoint loading code must correctly detect whether the checkpoint is a "flat" `OrderedDict` (the actual format of `cable_patchcore_approx.ckpt`) or a "wrapped" dict (older format with an extra nesting level). These tests verify the detection logic with synthetic checkpoints.

**TestCoresetLoader (4 tests):** Tests the coreset injection path — loading the memory bank from a `.pt` file and injecting it into the model. Uses synthetic tensors of the correct shape (4582, 1536).

**TestRealCheckpoint (9 tests):** Integration tests that require the real `cable_patchcore_approx.ckpt` to be present. Tests:
- Model loads successfully with strict=True (267/267 keys match)
- Memory bank shape = (4582, 1536)
- Memory bank is finite (no NaN, no Inf)
- Scoring a synthetic white image returns a finite float
- Score is in a plausible range (not 0, not 10,000)
- Two calls with the same image return the same score (idempotency)
- Health endpoint reports model_ready=True when checkpoint is present
- Inspect endpoint returns HTTP 200 on a valid image
- P90/P99 switching via query parameter works

**TestPreprocessingRegression (6 tests):** The critical guard against pipeline bugs. These tests assert:
- A grey image scores below 65 (pre_processor path gives ~76)
- Scores do NOT use `model.pre_processor` (checked by patching the function and asserting it is never called)
- Raw float32/255 input produces the expected score range
- Pipeline handles single-channel and four-channel images correctly (by truncating to 3 channels)
- Score is consistent between JPEG and PNG versions of the same image (within 0.1 units)
- An all-black image scores higher than a normal image (black fill creates abnormal patches)

### Research webapp tests (58/58 pass)

Located at `webapp_research/backend/tests/test_research_app.py`.

**All 24 threshold entries:** Each of the 24 threshold entries is tested individually — method name, percentile, scope, threshold value (exact match to 4 decimal places), CI bounds. This ensures the CSV loading and parsing code is correct.

**Rotation geometry tests:** For each tested rotation angle, the expected crop_side is computed from the formula and compared to what the app computes. At 20°, expected crop_side = 798. At 10°, expected = floor(1024 / (sin(10°) + cos(10°))) = floor(1024 / 1.1569) = 884. At 30°, expected = floor(1024 / (0.5 + 0.866)) = floor(1024 / 1.366) = 749.

**Recommendation logic tests:** For each of 5 scenarios (rotation, brightness, contrast, brightness+contrast, unknown), tests assert that the response's `recommendation` field points to the correct method.

**CI display tests:** Tests that the CI bounds appear in the response for methods that have them (M2–M6) and are null/absent for M1.

**All-method verdicts tests:** For a known defective image (bent_wire), tests assert that all 6 methods produce DEFECT at P90 all_25. For a normal image, tests assert PASS for methods whose threshold is above the score.

**CSV validation tests:** On startup, the research app validates that the loaded CSVs contain exactly 24 entries, that all threshold values are finite, and that the method names match the expected set.

### Statistical audit (176/176 checks pass)

Located at `experiments/threshold_audit/`.

The audit script loads every CSV file that was used to produce numbers in the final report, recomputes every reported value from scratch, and checks that the recomputed value matches the reported value to within a tolerance of 0.001.

The 176 checks cover:
- All 6 methods × 2 percentiles × 2 scopes × 3 metrics (threshold, CI_lo, CI_hi) = 72 threshold checks
- All 25 conditions × 3 methods × 4 metrics (F1, recall, FPR, AUROC) = 300 value checks (many subsumed under 176 primary checks with aggregation assertions)
- Bootstrap CI computations (5,000 resamples, seed fixed)
- Exact vs approximated contrast calibration score comparisons
- Per-defect recall table values
- Threshold ordering assertions

---

<a name="part-11"></a>
## PART 11 — Timeline

The project evolved in distinct phases. Here is the chronological sequence:

### Phase 1 — Baseline

The project begins with the existing PatchCore model and checkpoint. The first task is to verify that the inference pipeline in the web backend exactly matches the pipeline from the original Colab notebook (cells 44/46). This requires reverse-engineering the notebook, discovering that `model.pre_processor` must NOT be called, and verifying score-by-score agreement on all 12 available real images. Score differences: exactly **0.000000**.

### Phase 2 — Calibration and threshold setting

The 45 held-out calibration images are scored. Calibration mean = 47.3116, std = 2.9042. P90 = 51.171347, P99 = 55.906873 are computed. The original webapp is built with these thresholds.

### Phase 3 — 150-image baseline evaluation

All 150 test images are scored. AUROC = 0.8861. Full confusion matrices at P90 and P99 computed. Per-defect recall analysed, revealing cable_swap's very low recall (25% at P90).

### Phase 4 — Webapp Phase 1 and 2

The Flask backend is built, unit-tested (initially 48 tests). The HTML frontend is created. Health and inspect endpoints verified against real images.

### Phase 5 — Brightness experiments

7 brightness conditions × 150 images = 1,050 test evaluations. Local P90 calibrated at each factor. Bootstrap-Combined formula implemented with 2,000 resamples, seed=42. Results show Bootstrap-Combined has better FPR than Global at the cost of some recall.

### Phase 6 — Contrast experiments

7 contrast conditions added. Exact contrast calibration scores computed (not approximated). The approximation error analysis confirms max threshold difference = 0.007, negligible.

### Phase 7 — Rotation without crop (broken)

11 rotation angles tested. AUROC collapses to 0.44–0.62. Forensic investigation traces the cause to black fill pixels from PIL's `expand=False` rotation.

### Phase 8 — Border-crop fix

The crop formula is derived geometrically. At 0° it is a no-op (verified: score diff < 0.00005). All 11 rotation conditions re-scored with crop pipeline. AUROC = 0.82–0.90 — fixed.

### Phase 9 — Universal threshold experiments A and B

Six methods (M1–M6) are defined and computed. Experiment A covers rotation only. Experiment B covers all 25 conditions. Results show Global P90 (M1) wins overall, Bootstrap-Combined wins for photometric-only shifts.

### Phase 10 — Statistical audit

The threshold audit script runs 176 numerical checks, all pass. Bootstrap CIs computed with 5,000 resamples (grouped bootstrap, 45 image IDs). All reported numbers confirmed against CSV sources.

### Phase 11 — Webapp Phase 3 (heatmap)

Heatmap and overlay generation added to the original webapp. The anomaly map tensor from PatchCore is converted to a jet-coloured PNG and returned as base64. Tests verify format (PNG), dimensions (1024×1024), and that both endpoints return valid heatmaps.

### Phase 12 — Research webapp

The research webapp is built as a separate Flask app on port 5001. The `threshold_config.py` CSV loader, `/research_inspect` endpoint, rotation preprocessing, CI display, recommendations, and all-method comparison are implemented and tested (58 tests).

### Phase 13 — End-to-end verification

The end-to-end verification script (`END_TO_END_VERIFICATION.md`) runs both servers simultaneously and verifies 14 sections: server health, checkpoint integrity, all 24 threshold values vs CSVs, real image scoring (score diff = 0.000 between both apps), P90/P99 selection, scope selection, CI display, recommendations, rotation preprocessing, heatmap format, all-method verdicts, original app unchanged, error handling, and test suites. Result: 0 failures.

### Phase 14 — Final reporting

The corrected final research report is written. The two documentation files (this document and the presentation script) complete the project.

---

<a name="part-12"></a>
## PART 12 — File Architecture

### Root-level key files

```
cable_patchcore_approx.ckpt         122 MB — the PatchCore model checkpoint
cable_coreset_approx.pt              26.8 MB — raw memory bank tensor (redundant)
Untitled1.ipynb                      Original Colab notebook (cells 44/46)
PROJECT_COMPLETE_EXPLANATION.md      This document
PROJECT_PRESENTATION_SCRIPT.md      Verbal presentation script
```

### Results directory

```
results/
  cable_calibration_scores_approx.csv    45 calibration scores (source of P90/P99)
  cable_test_150_scores.csv              Per-image scores + predictions, 150 test images
  cable_test_150_metrics.csv             Confusion matrix + metrics at P90 and P99
  cable_test_150_per_defect_recall.csv   Recall by defect type at P90 and P99
  cable_candidate_thresholds_approx.csv  P90/P95/P99/max values
  all_categories_baseline_summary.csv    Baseline metrics across all 15 MVTec categories
```

### Experiments directory

```
experiments/
  appearance_shift_v1/
    scores/
      brightness_0.4_scores.csv    Scores for all 150 test images at brightness 0.4
      brightness_0.6_scores.csv
      ... (14 total: 7 brightness + 7 contrast)
    shift_scores.csv                All brightness/contrast scores, long format
    local_thresholds.csv            Local P90 for each condition
    shift_summary.csv               Aggregated metrics by condition
    RESEARCH_REPORT.md              Phase 1 research report (brightness only)

  border_crop_experiment/
    results/
      crop_scores.csv               Scores with crop pipeline at all 11 angles
      no_crop_scores.csv            Scores without crop (broken results)
      crop_vs_nocrop_comparison.csv  AUROC comparison

  final_results/
    unified_comparison.csv          75 rows: 25 conditions × 3 methods, all metrics
    contrast_bootstrap_combined.csv Contrast combined thresholds and evaluation
    rotation_bootstrap_combined.csv Rotation combined thresholds and evaluation
    per_defect_recall.csv           600 rows: per-defect recall all conditions/methods
    final_statistical_audit.csv     Recomputed vs reported values
    FINAL_RESEARCH_REPORT_CORRECTED.md   The authoritative final report

  threshold_audit/
    results/
      audit_report.md               176-check statistical audit output
      audit_B_exact_thresholds.csv  All-25 universal thresholds (exact contrast)
      A_universal_thresholds.csv    Rotation-only universal thresholds
      audit_ci_analysis_A.csv       Bootstrap CIs, rotation-only
      audit_ci_analysis_B_exact.csv Bootstrap CIs, all-25 exact
```

### Webapp directory (original, port 5000)

```
webapp/
  backend/
    app.py                     Main Flask application
    tests/
      test_app.py              88 automated tests
      smoke_real_images.py     Real-image smoke test
      smoke_inference.py       Single-image inference smoke test
  frontend/
    index.html                 Single-page upload UI
  models/
    cable_patchcore_approx.ckpt   Required for inference
    cable_coreset_approx.pt       Redundant (bank embedded in .ckpt)
  requirements.txt
```

### Research webapp directory (port 5001)

```
webapp_research/
  backend/
    research_app.py            Research Flask application
    threshold_config.py        CSV loader: 24 threshold entries
    tests/
      test_research_app.py     58 automated tests
  frontend/
    research.html              Research UI with method/percentile/scope/rotation controls
  data/
    A_universal_thresholds.csv     Rotation-only scope thresholds
    audit_B_exact_thresholds.csv   All-25 scope thresholds
  END_TO_END_VERIFICATION.md   End-to-end verification report
```

### Appearance shift dataset

```
appearance_shift_dataset/
  cable/
    brightness_0.4/            Transformed test images at brightness factor 0.4
      bent_wire/               8 defect types × brightness level
      cable_swap/
      ... (8 defect folders)
      good/
    brightness_0.6/
    ... (all brightness and contrast levels)
```

---

<a name="part-13"></a>
## PART 13 — Presentation Script Summary

*(The full verbal presentation script is in `PROJECT_PRESENTATION_SCRIPT.md`. This section provides a structural overview.)*

The presentation is structured as a 15–20 minute talk for a supervisor or academic audience. It covers:

1. **Opening:** Why automated cable inspection matters; what PatchCore does differently
2. **Dataset and model:** 224→179+45 split; memory bank (4582, 1536); exact preprocessing pipeline
3. **Baseline results:** AUROC=0.8861; threshold calibration P90=51.17, P99=55.91; per-defect recall table
4. **Appearance shift experiments:** Brightness (7 conditions), Contrast (7 conditions), results
5. **Rotation — the hard problem:** What went wrong (AUROC 0.44–0.62), forensic proof (translation test), the border-crop fix, formula derivation, verification at 0°
6. **Six universal threshold methods:** M1–M6, what each computes, why M1 wins
7. **Key numbers:** Global P90 F1=0.8179 overall, Bootstrap-Combined best on brightness+contrast (FPR 0.159 vs 0.202)
8. **Webapp demonstration:** Health endpoint, inspect flow, research webapp with CI display and rotation
9. **Limitations:** cable_swap, provisional thresholds, synthetic conditions, not production-ready
10. **Conclusion:** One fixed threshold (Global P90) is robust across all tested variations; border-crop is a necessary prerequisite for rotation robustness

---

<a name="part-14"></a>
## PART 14 — 30 Viva Questions with Answers

---

**Q1. What does PatchCore do during training, and what does it do during inference?**

During training, PatchCore processes every training image (179 images here) and extracts patch-level feature embeddings using a pretrained backbone (WideResNet50-2). It stores these embeddings in a memory bank. A coreset approximation reduces the bank to 4,582 representative embeddings, each of dimension 1,536. During inference, it extracts patch embeddings from the test image, finds the nearest neighbour in the memory bank for each patch, and aggregates the distances into a single anomaly score.

---

**Q2. Why does PatchCore only need normal images for training?**

PatchCore is a nearest-neighbour anomaly detector. It memorises the appearance of every normal patch it has seen. At test time, any patch that differs substantially from all memorised normal patches produces a large nearest-neighbour distance, which is interpreted as a defect signal. No defect examples are needed because the model learns "what normal looks like" rather than "what defects look like." This is the defining property of one-class (or anomaly detection) models.

---

**Q3. What is a "memory bank" in PatchCore, and what are its dimensions in this project?**

The memory bank is a matrix of patch embeddings extracted from training images. Each row is a 1,536-dimensional embedding describing a small spatial region of a training image. The memory bank in this project has shape **(4,582, 1,536)** — 4,582 patches, each with 1,536 features. It is stored inside the checkpoint `cable_patchcore_approx.ckpt` as `model.memory_bank`. "Approx" means a coreset approximation was used to select a compact, representative subset of embeddings.

---

**Q4. What is the anomaly score, and what range are normal vs defective cable scores in?**

The anomaly score is a single number summarising how unusual an image looks compared to the training data. For this model and preprocessing pipeline:
- Normal calibration images: mean = **47.3116**, std = **2.9042**, range approximately 43–57
- Test normal images: mean ≈ 47.81, std ≈ 2.91
- Test defective images: mean ≈ 54.35, std ≈ 4.42, range approximately 45–63

The two distributions overlap — this is why the AUROC is 0.88 (good but not perfect) and why some defect types (cable_swap) are nearly indistinguishable from normal.

---

**Q5. What is the difference between P90 and P99 thresholds? What are their values?**

Both are percentile thresholds on the 45 calibration scores.
- **P90 = 51.171347**: 90% of calibration scores fall below this value. Expected false-positive rate on calibration: 10%.
- **P99 = 55.906873**: 99% of calibration scores fall below this value. Expected FPR on calibration: 1%.

On the 150-image test set:
- P90: recall=0.739, FPR=0.103
- P99: recall=0.402, FPR=0.034

P90 catches nearly twice as many defects as P99 but generates 3× more false alarms.

---

**Q6. Why is `model.pre_processor` NOT called in the inference pipeline?**

The `pre_processor` applies `Resize(256×256)` and `ImageNet normalization` (subtract mean [0.485, 0.456, 0.406], divide by std [0.229, 0.224, 0.225]). This normalization shifts all anomaly scores approximately 28 points higher — from a normal mean of ~47 to ~75. The thresholds P90=51.17 and P99=55.91 were calibrated without `pre_processor`, so if `pre_processor` is used, every image scores ~75 and all threshold logic becomes meaningless. The original notebook (cells 44/46) calls `model.model(image)` directly, bypassing `pre_processor`.

---

**Q7. What is AUROC and why doesn't it change when you change the threshold?**

AUROC (Area Under the Receiver Operating Characteristic curve) measures the model's ability to rank defective images above normal images, independent of any threshold choice. It equals the probability that a randomly chosen defective image receives a higher anomaly score than a randomly chosen normal image. Since AUROC uses only the raw scores and true labels (not the threshold), changing the threshold does not affect it. This is why all three methods (Global, Local, Bootstrap-Combined) always have identical AUROC for the same condition — they use the same model scores.

---

**Q8. What happened when rotation was first tested without the border-crop fix?**

All rotated images — both normal and defective — received anomaly scores in the range 62–67, regardless of whether a defect was present. This made the model useless at all non-zero rotation angles. AUROC collapsed to 0.44–0.62 (barely above 0.5 = random). The root cause was confirmed by a translation experiment: purely translating an image (no rotation) raised a normal image's score from 46 to 66. The black fill pixels introduced by PIL's `expand=False` rotation were entirely responsible — the model treated every black patch as an extreme anomaly.

---

**Q9. Explain the border-crop formula. How was it derived? What is the crop side at 20°?**

For a square image of side S rotated by angle θ, the largest axis-aligned rectangle inscribed inside the rotated image — containing no fill pixels — has side length:
```
crop_side = floor( S / (sin|θ| + cos|θ|) )
```
This formula comes from the geometry of an axis-aligned rectangle inscribed in a square rotated by θ: the largest such rectangle has dimensions S/(sin θ + cos θ) × S/(sin θ + cos θ).

At θ=20°, S=1024:
```
crop_side = floor(1024 / (sin(20°) + cos(20°)))
           = floor(1024 / (0.3420 + 0.9397))
           = floor(1024 / 1.2817)
           = floor(798.9)
           = 798
```

After cropping to 798×798, the image is resized back to 1024×1024 so the model receives a consistent input size.

---

**Q10. How was it verified that the border-crop pipeline does not change scores at 0°?**

At θ=0°: `sin(0) + cos(0) = 0 + 1 = 1`, so `crop_side = floor(1024/1) = 1024`. The crop covers the entire image — no pixels are removed. The measured score difference between a 0°-with-crop and 0°-without-crop image was **< 0.00005**, effectively zero within floating-point precision.

---

**Q11. What is the Bootstrap-Combined threshold formula?**

```
T_combined = (conf_G × T_global + conf_L × T_local) / (conf_G + conf_L)

conf = 1 / (std_bootstrap + ε)
```

where `std_bootstrap` is the standard deviation of the threshold across 2,000 bootstrap resamples of the 45 calibration images (seed=42, sampling with replacement), and ε is a small constant to prevent division by zero. A threshold that is very stable across resamples (low std) gets high confidence weight. An unstable threshold gets low weight.

---

**Q12. Why does Bootstrap-Combined perform well on brightness/contrast but poorly on rotation?**

For brightness/contrast: the local calibration scores are close to the global scores (the conditions shift scores modestly). The local P90 ranges from about 50.5 to 55.0. Bootstrap-Combined produces a threshold between global (51.17) and local — a sensible middle ground.

For rotation with crop: the local calibration scores are systematically inflated to 55–67 (because the crop-and-resize pipeline changes the spatial distribution of patches). The local P90 at large angles is 63–67 — far above any defect score. Bootstrap-Combined is dragged towards 59–62 by the high local value, making it too high to catch most defects. Only Global P90 (51.17 — entirely unaffected by the rotated calibration scores) works.

---

**Q13. What are the six universal threshold methods? Give the P90 value for each.**

| Method | P90 |
|---|---|
| M1 GlobalOnly | 51.171347 |
| M2 ArithMean | 52.299822 |
| M3 Median | 52.051200 |
| M4 Minimax | 54.994091 |
| M5 PooledConformal | 53.591807 |
| M6 CrossCondWeighted | 53.689239 |

M1 uses only the global calibration scores. M2–M4 pool local P90 values. M5 pools all calibration scores from all conditions and applies a conformal-style quantile. M6 fuses per-type conformal thresholds by inverse bootstrap variance.

---

**Q14. Why does M5 (Pooled Conformal) equal M6 (Cross-Condition Weighted) in Experiment A but not Experiment B?**

In Experiment A (rotation only), there is only one variation type. Cross-Condition Weighting fuses per-type thresholds, but with only one type, there is nothing to fuse — the result is identical to Pooled Conformal. In Experiment B (all 25 conditions), there are three types: brightness, contrast, and rotation. M6 computes a conformal threshold for each type separately, then fuses the three by inverse bootstrap variance. The brightness, contrast, and rotation conditions each have different calibration reliability (different bootstrap standard deviations), so the fusion produces a different result from simply pooling all 1,035 scores together (M5).

---

**Q15. What is a bootstrap confidence interval, and what does M3's CI of [51.24, 52.96] mean?**

A bootstrap CI is computed by:
1. Take the 45 calibration image IDs
2. Sample 45 of them with replacement (some may appear twice, some not at all)
3. For this resample, compute the threshold
4. Repeat 5,000 times
5. The 2.5th and 97.5th percentiles of the 5,000 threshold values form the 95% CI

M3 Median's CI [51.2441, 52.9587] means: if we repeated the calibration process with 45 randomly sampled normal images, 95% of the time the computed Median P90 would fall between 51.24 and 52.96. This quantifies uncertainty due to the small calibration set size (n=45), not uncertainty about future test images.

---

**Q16. What is "grouped bootstrap" and why is it used?**

In grouped bootstrap, the 45 source image IDs are resampled together — if image #17 appears twice in a resample, its scores under ALL 23 transformation conditions are included twice. If it doesn't appear, none of its scores are included. This correctly models the dependence structure: scores from the same image across different conditions are correlated. If you resampled individual (image, condition) pairs independently, you would underestimate the CI width by treating correlated scores as independent.

---

**Q17. Why does Minimax (M4) have the highest threshold (54.994) and what are the trade-offs?**

M4 takes the worst-case local P90 across all 23 conditions — the condition that pushes the calibration scores highest. That worst case is heavy brightness (factor=1.6), where the local P90 reaches 54.994. By using this as the universal threshold, the system guarantees that at most 10% of normal images are flagged as defective even under the harshest tested condition. The trade-off is recall: at T=54.99, many defects (which score around 50–57) fall below the threshold and are missed. Mean recall drops substantially compared to M1.

---

**Q18. What was the contrast calibration approximation, and why didn't it matter?**

The initial brightness/contrast study approximated contrast calibration scores by linearly rescaling the global calibration scores (multiply by contrast factor). The maximum per-image error was **6.85 units** at extreme contrast values. However, the effect on the computed threshold values was negligible — the maximum threshold difference between approximated and exact contrast calibration was only **0.007 units**. This was confirmed in Audit Item 1 of the statistical audit. All final analyses use exact calibration scores.

---

**Q19. What is AUROC for all 25 conditions, and why is it identical for all three threshold methods?**

Mean AUROC across all 25 conditions (macro-averaged) = **0.8744** for all three methods — Global, Local, and Bootstrap-Combined. AUROC is computed from raw anomaly scores (the numbers the model produces), not from the threshold-dependent verdicts. Since all three methods use exactly the same PatchCore model and the same preprocessing pipeline, they produce identical scores on every image, and therefore identical AUROC values. Only their thresholds differ.

---

**Q20. Why is cable_swap recall so low, and can it be fixed by choosing a better threshold?**

`cable_swap` mean recall = **0.320** for Global P90 — the best-performing method. This cannot be improved by threshold adjustment because the cable_swap anomaly scores overlap the normal score range. Many cable_swap images score around 46–51, which is indistinguishable from normal cables. This is a model-level discrimination failure: PatchCore evaluates local patches, and each individual patch of a swapped cable looks similar to normal patches (same wire, same insulation texture). Only a model that evaluates global spatial arrangement (e.g., a model that checks "is wire A in position A?") could detect this defect reliably.

---

**Q21. What are the per-defect recall values for Global P90 (mean across 25 conditions)?**

| Defect type | Recall |
|---|---|
| bent_wire | 1.000 |
| missing_cable | 0.993 |
| combined | 0.935 |
| poke_insulation | 0.860 |
| missing_wire | 0.852 |
| cut_outer_insulation | 0.748 |
| cut_inner_insulation | 0.640 |
| cable_swap | 0.320 |

bent_wire and missing_cable are detected nearly perfectly because they produce distinctive patch-level patterns (highly unusual embeddings). cable_swap and cut_inner_insulation are poorly detected.

---

**Q22. How does the original webapp load the checkpoint? What format is the checkpoint in?**

The checkpoint `cable_patchcore_approx.ckpt` is a flat `OrderedDict` with 267 keys — it IS the model's `state_dict` directly. It is loaded with `model.load_state_dict(ckpt, strict=True)`, which checks that every key in the dict matches a key in the model and vice versa. 267/267 keys match, 0 missing, 0 unexpected. The app first inspects whether the checkpoint is "flat" (a valid state_dict) or "wrapped" (a dict with a `state_dict` sub-key, an older format), and chooses the loading path accordingly.

---

**Q23. What does the research webapp's `/research_inspect` endpoint return that the original `/inspect` does not?**

The research webapp additionally returns:
- `threshold_ci_lo` and `threshold_ci_hi` — bootstrap CI bounds for the chosen method
- `threshold_scope` — whether the threshold was calibrated on rotation-only (11 conditions) or all-25 conditions
- `all_method_verdicts` — a verdict from each of the 6 methods at the chosen percentile/scope, allowing comparison
- `recommendation` — which method is recommended given the variation type context
- `preprocessing_note` — description of rotation and crop applied, if any
- `rotation_applied` — boolean
- Heatmap and overlay images (also available in the original webapp from Phase 3)

---

**Q24. How does the research app know which CSV values correspond to which threshold entry?**

`threshold_config.py` loads both CSV files on startup, parses each row into a `ThresholdEntry` dataclass with fields `method`, `percentile`, `scope`, `value`, `ci_lo`, `ci_hi`. It stores all entries in a dict keyed by `(method, percentile, scope)`. When the endpoint receives `method=3_Median&percentile=p90&scope=all_25`, it calls `get_entry("3_Median", "P90", "all_25")` which returns the corresponding entry. The startup validation confirms all 24 expected entries are present.

---

**Q25. What is the difference between Analysis A and Analysis B?**

**Experiment A** uses only the 11 rotation conditions (crop pipeline). The 6 methods are computed using only rotation-condition calibration scores.

**Experiment B** uses all 25 conditions: 7 brightness + 7 contrast + 11 rotation. The thresholds are computed using calibration scores from all 25 conditions together. For M6 (CrossCondWeighted), the per-type fusion uses all three variation types. The B-exact variant uses exact (not approximated) contrast calibration scores.

The B-exact analysis is the authoritative analysis used in the final report and loaded by the research webapp.

---

**Q26. What are the 25 test conditions and how many images are in each?**

Each condition is a specific appearance transformation:
- 7 brightness conditions (factor = 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6)
- 7 contrast conditions (factor = 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6)
- 11 rotation conditions (angle = −30°, −20°, −15°, −10°, −5°, 0°, +5°, +10°, +15°, +20°, +30°)

Every condition has exactly **150 test images** (58 normal, 92 defective). Note that brightness_1.0 = contrast_1.0 = rotation_0° — all three represent the unmodified baseline. Total evaluations: 25 × 150 = **3,750 image scorings** per method.

---

**Q27. What does the checkpoint hash f445c63a42de32cf confirm?**

It confirms that the model checkpoint has not been modified at any point during the experiments. This is important because all results claim to be from one single original PatchCore model. The hash is computed from the checkpoint file contents (SHA-256 or CRC-based). The audit script checks this hash at the start to confirm the checkpoint is unchanged. If anyone accidentally saved a modified checkpoint to the same filename, the hash would change and the audit would flag it immediately.

---

**Q28. What does "macro-average" mean, and why does it matter here?**

Macro-average means computing the metric for each condition separately and then averaging across conditions, giving each condition equal weight (regardless of how many images it has). The alternative is "pooled" (micro-average), which concatenates all predictions across conditions and computes the metric once.

Here, every condition has exactly 150 images with the same class balance (58/92), so macro and pooled averages differ only negligibly for recall and FPR (which are both computed from raw counts). F1 may differ slightly because it is a ratio. The difference in F1 between macro and pooled is 0.004 or less. Macro-average is used throughout because it treats all 25 conditions fairly.

---

**Q29. How many tests pass in total, and what would cause a test failure in a real regression scenario?**

Total: **146/146** tests pass (88 original + 58 research). The statistical audit adds 176 numerical checks, all pass.

A real regression failure would occur in these scenarios:
1. `test_inspect_endpoint_uses_raw_pipeline` fails → someone called `model.pre_processor`; score jumped from ~47 to ~75
2. `test_threshold_values` fails → threshold constants were changed in app.py without updating the calibration CSV
3. `test_crop_geometry_at_20deg` fails → the crop formula was changed; now `crop_side ≠ 798` at 20°
4. `test_all_24_threshold_entries` fails → CSV files were modified or regenerated with different values
5. `test_research_score_matches_original` fails → research app uses different model weights or different preprocessing

---

**Q30. If you had to recommend ONE threshold for production deployment, which would you choose and why?**

**Global P90 = 51.171347**, with the following justification:

1. It achieves the best performance across all 25 tested conditions (F1=0.8179, recall=0.7891)
2. It is the best choice for rotation — the most difficult variation type (F1=0.8314 vs 0.5137 for Bootstrap-Combined)
3. It is the simplest: one number, no per-condition calibration required, no CSV loading, no bootstrapping
4. Its only weakness is a higher FPR on photometric shifts (0.202 vs 0.159 for Bootstrap-Combined on 14 conditions)
5. That FPR disadvantage is small (4.3 pp) and is outweighed by the large recall advantage on rotation

However, with the strong caveat: **neither this threshold nor any in this project is production-ready.** It was calibrated on 45 images, not independently validated, and tested only on MVTec AD cable. Before deploying, independent validation on a separate normal image set, real factory conditions, and defect types not in MVTec would all be required.

---

*End of PROJECT_COMPLETE_EXPLANATION.md*

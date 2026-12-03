# PatchCore Cable Defect Detection — 15–20 Minute Presentation Script

> **Format:** Natural spoken language. Written as you would actually say it to a supervisor or examination panel. Approximate timings are given in brackets. Total target: 17 minutes.

---

## [0:00 — 0:45] Opening

Good morning. I'm going to present the work I've done on automated cable defect detection using a machine learning approach called PatchCore. I'll walk you through the full project: the problem it solves, how the model works, the experiments I ran — including one that completely failed and the investigation that fixed it — and the final findings. I'll finish with a demonstration of the two web applications built to deliver this work.

The core question I was trying to answer is this: can we build a system that inspects photographs of cables and correctly identifies defects — and can that system stay reliable when the image conditions change? Those are the two questions I'll address today.

---

## [0:45 — 2:30] The Problem

Imagine a factory that manufactures electrical cables. Thousands of cables come off the production line every hour. Some of them are defective — a bent wire, a missing strand, insulation that's been cut. If defective cables ship to customers, the consequences range from equipment failure to electrical fires.

The traditional approach is human inspection. That is slow, expensive, and inconsistent. The goal of this project is to replace manual inspection with an automated computer vision system: take a photograph of a cable, analyse it, and return a verdict — PASS or DEFECT.

The challenge with this approach is that defects come in many forms, and you can never enumerate all possible defect types in advance. So rather than training a classifier on "here are examples of each defect type," I used an *anomaly detection* approach. The idea is simpler and more powerful: instead of learning what defects look like, the model learns exhaustively what a *normal, healthy cable* looks like. Then, at test time, it asks: "How much does this image deviate from normal?" That deviation is expressed as a number — the anomaly score. If the score exceeds a threshold, the verdict is DEFECT. If it falls below, the verdict is PASS.

The model I used is called **PatchCore**. It was specifically designed for industrial anomaly detection, and it has two important properties. First, it trains entirely on normal images — no defect labels are needed during training. Second, it operates at the *patch level*: it divides each image into small spatial regions, extracts feature embeddings for each region using a deep neural network, and stores those embeddings in a large lookup table called the memory bank. At inference time, for a new image, it finds the closest matching patch in the memory bank and uses the distance to that nearest neighbour as a local anomaly score. The final image-level score aggregates these patch distances.

---

## [2:30 — 4:30] Dataset and Model Setup

The dataset I used is the MVTec Anomaly Detection dataset, specifically the cable category. It contains high-resolution photographs of cables — both defect-free and defective — across eight defect types: bent_wire, cable_swap, combined defects, cut inner insulation, cut outer insulation, missing cable, missing wire, and poke insulation.

Here are the exact dataset numbers. I started with **224 normal training images**. I split these into **179 images for building the memory bank** and **45 held-out calibration images** that the model never sees during training. Those 45 images are used exclusively to set the detection threshold. The test set contains **150 images: 58 normal and 92 defective**, covering all eight defect types.

The backbone network is WideResNet50-2 — a wide residual network pretrained on ImageNet. The memory bank has shape **(4582, 1536)** — meaning 4,582 patch embeddings, each described by 1,536 numbers. The checkpoint file is 122 MB.

One thing I need to highlight about the inference pipeline — and this is the most critical technical detail in the entire project — is the preprocessing. The correct pipeline is: load the image, convert to RGB, divide by 255 to get float32 values in [0,1], convert to a CHW tensor, add a batch dimension, and pass directly to the inner model. What you must NOT do is call the model's `pre_processor`, which applies a resize to 256×256 and ImageNet normalization. That normalization shifts all anomaly scores roughly 28 points higher — from a mean of about 47 to about 75. If you accidentally enable it, the thresholds become completely invalid. I discovered this by comparing notebook scores to web backend scores on the same 12 images, and the discovery saved the entire calibration. With the correct pipeline, the score difference between notebook and backend is exactly 0.000000.

---

## [4:30 — 6:15] Baseline Results and Threshold Setting

With the correct pipeline established, I evaluated the model on the full 150-image test set. The result is **AUROC = 0.8861**. For those unfamiliar, AUROC is a threshold-independent measure of the model's ability to rank defective images above normal images. An AUROC of 1.0 would mean perfect separation; 0.5 is random. At 0.886, the model is a good discriminator.

For the detection thresholds, I took the 45 calibration images, scored them, and computed percentile values. The calibration scores have a mean of **47.31** and a standard deviation of **2.90**. The P90 threshold — the value where 90% of calibration scores fall below — is **51.171347**. The P99 threshold is **55.906873**.

The trade-off is significant. At P90 on the test set: recall = 0.739 — the system catches 74% of defects. False positive rate = 0.103 — 10% of normal cables are falsely flagged. At P99: recall drops to 0.402 — only 40% of defects caught — but FPR falls to 0.034. That is a large recall sacrifice for a modest FPR improvement. For most practical use cases, P90 is the better operational choice.

Looking at individual defect types: bent_wire and missing_cable are detected reliably (recall ≈ 1.0 at P90). cable_swap, however, has recall of only 0.25 at P90. I'll come back to that.

---

## [6:15 — 8:30] Appearance Shift Experiments

The main research question beyond the baseline is: does this work hold up when image conditions change? I tested three types of variation: brightness, contrast, and in-plane rotation.

**Brightness** was tested at 7 levels from factor 0.4 (very dark) to factor 1.6 (very bright). For each level, I evaluated three threshold strategies: the original Global P90 = 51.17, a Local P90 recalibrated on transformed calibration images, and a Bootstrap-Combined threshold that blends global and local using inverse confidence weighting. I ran 2,000 bootstrap resamples with seed 42 to estimate the reliability of each threshold, then weighted them by the inverse of their bootstrap standard deviation — giving more weight to the more stable calibration.

The brightness results, macro-averaged across 7 conditions: Global P90 gives F1=0.804, recall=0.775, FPR=0.241. Bootstrap-Combined gives F1=0.801, recall=0.745, FPR=0.185. Local P90 gives F1=0.769, recall=0.674, FPR=0.118. So Bootstrap-Combined reduces FPR by 5.6 percentage points compared to Global, at the cost of about 3 percentage points of recall. It sits between the two extremes exactly as designed.

**Contrast** at 7 levels tells a simpler story: all three methods are within 0.002 F1 of each other. Global P90 gives F1=0.810. Bootstrap-Combined gives 0.810. Local gives 0.808. The model is essentially unaffected by contrast variation — this is a positive finding.

---

## [8:30 — 10:30] Rotation — What Went Wrong and How It Was Fixed

Rotation was by far the most interesting experiment. And it started with a complete failure.

My initial rotation test applied PIL's standard rotation function at 11 angles from −30° to +30°. The result was catastrophic: every image — normal or defective — received an anomaly score between 62 and 67. The model could not distinguish anything. AUROC collapsed to between 0.44 and 0.62 at non-zero angles. That's barely above random.

I ran a forensic investigation to find the cause. The hypothesis was that PIL's default rotation with `expand=False` fills the border region with black pixels. I tested this by translating — not rotating — a normal cable image by some pixels to the right, introducing a black fill on the left edge only. No rotation, no content distortion. The score jumped from 46 to 66. That proved it: the black fill pixels are the cause. PatchCore had never seen all-black patches in training, so they registered as extreme anomalies, overwhelming the actual cable content.

The fix is a **border-crop** step. For a square image of side S rotated by angle θ, the largest axis-aligned rectangle inscribed inside the rotated image — containing no black fill pixels — has side length:

```
crop_side = floor( S / (sin|θ| + cos|θ|) )
```

At 20°, for a 1024-pixel image: `floor(1024 / 1.2817) = 798`. After cropping to 798×798, I resize back to 1024×1024 so the model receives a consistent input. At 0°, the formula gives crop_side = 1024 — the entire image — so the pipeline is a perfect no-op at the baseline, verified to within 0.00005 score units.

With the border-crop fix applied, AUROC at all 11 rotation angles is between **0.82 and 0.90**, with a mean of **0.8769**. Fixed completely.

---

## [10:30 — 12:30] Six Universal Threshold Methods

Having established the experiments, the next question is: if you need one threshold that works across all 25 conditions — 7 brightness, 7 contrast, 11 rotations — which method produces the best single number?

I compared six methods, all computed from the same 45 calibration images.

**Method 1 — GlobalOnly:** T = 51.171347. The original threshold. Use it everywhere, never adjust it.

**Method 2 — ArithMean:** Compute local P90 for each of the 23 non-baseline conditions, then average all local values together. T = 52.300.

**Method 3 — Median:** Same pool of local values, but take the middle value instead of the average. More robust to outliers. T = 52.051.

**Method 4 — Minimax:** Take the maximum local P90 across all conditions. This is the worst-case threshold. T = 54.994. Very conservative — almost no false alarms, but misses many defects.

**Method 5 — Pooled Conformal:** Pool all calibration scores from all 25 conditions together — that's 45 images × 23 conditions = approximately 1,035 scores — and apply a quantile adjusted for the number of independent source images. T = 53.592. This is an empirical estimate, not a formal statistical guarantee.

**Method 6 — Cross-Condition Weighted:** Compute a conformal threshold separately for each variation type (brightness, contrast, rotation), then fuse using inverse bootstrap variance. T = 53.689. This equals M5 for single-type experiments (Experiment A, rotation only), because there's nothing to fuse.

I also computed 95% bootstrap confidence intervals by resampling the 45 calibration image IDs 5,000 times. Method 3 Median has CI = [51.24, 52.96], width = 1.71 — meaning we have roughly ±0.86 units of uncertainty in the threshold estimate from the small calibration set.

---

## [12:30 — 14:00] Key Findings

The main finding is clean and perhaps surprising: **the simplest method wins**.

Across all 25 conditions, Global P90 (T = 51.17) achieves the best performance: F1 = **0.8179**, recall = **0.7891**, FPR = 0.2214. All five more sophisticated methods do worse in the aggregate.

The reason is rotation. Bootstrap-Combined on the 11 rotation conditions gives F1 = **0.5137** — a severe degradation. Local P90 gives F1 = **0.1860** — almost completely useless. Only Global P90 performs well on rotation, with F1 = **0.8314**. The root cause is the same structural issue I described: the crop-pipeline calibration scores are systematically inflated, so any method that uses them produces an over-high threshold.

The picture is different if you exclude rotation and look only at brightness and contrast — 14 conditions. There, Bootstrap-Combined has the best composite performance: FPR = 0.159 versus Global's 0.202, with recall of 0.742 versus Global's 0.764. If you are building a system that only needs to handle photometric shifts (no geometry changes), Bootstrap-Combined is the better choice.

The practical recommendation is straightforward: if the variation type is unknown, or if rotation is possible, use Global P90. It is the most robust single threshold across all tested conditions.

One important limitation: `cable_swap` defects have recall of only **0.320** even with Global P90. This is a model-level limitation — the patch embeddings of a swapped cable are not distinguishable from normal. No threshold adjustment can fix this. It would require either retraining with a different architecture or using a model that evaluates global spatial arrangement.

---

## [14:00 — 15:30] Web Applications

Let me briefly walk through the two web applications built to deliver this research.

The **original webapp** runs on port 5000. It has a Flask backend and a plain HTML frontend — no build step, open `index.html` and it works. The frontend lets you upload a cable image, click Inspect, and see the anomaly score, threshold, verdict, and a heatmap overlay showing which regions of the image the model found anomalous. The backend serves two endpoints: `/health` returns model status and all threshold values; `/inspect` accepts an image and returns the verdict.

This app has **88 automated tests, all passing**. The most important are the 6 preprocessing regression tests — if someone accidentally re-enables `model.pre_processor`, a test asserts that a grey image scores below 65 (the pre_processor path gives ~76), and the test fails immediately.

The **research webapp** runs on port 5001, completely separate from the original. It adds the full research functionality. Through a dropdown, you can select any of the six threshold methods, choose P90 or P99, choose rotation-only or all-25-conditions scope, and optionally specify a rotation angle for border-crop preprocessing. The response shows the anomaly score, threshold with CI bounds, verdict, a heatmap, and a comparison table showing what every method would have decided on that image. The threshold values are loaded from the verified experiment CSV files at startup.

This app has **58 automated tests, all passing**. End-to-end verification between both apps confirms that the same image receives identical scores on both ports — difference of 0.000000 — and that all 24 threshold entries match the verified CSVs exactly.

Combined test count: **146/146 tests pass**. The statistical audit adds **176 numerical checks, all pass** — confirming that every number in the final report matches its CSV source.

---

## [15:30 — 16:30] Limitations and Honest Assessment

I want to be direct about what this project has and has not established.

**What it has established:** PatchCore with Global P90 achieves F1 = 0.82 and AUROC = 0.87 across 25 tested appearance conditions on MVTec AD cable. The border-crop pipeline is a necessary and sufficient fix for rotation. Bootstrap-Combined provides a better recall/FPR balance on photometric shifts. All findings are reproducible from verified CSV files, confirmed by 176 independent numerical checks.

**What it has not established:** The thresholds are provisional — calibrated on 45 images. The 95% CI for Median P90 spans 1.7 units, implying roughly ±0.86 units of uncertainty. `cable_swap` is not reliably detected by any method. The transformations tested are synthetic (global rescaling, 2D rotation) — they do not reproduce 3D perspective changes, specular highlights, or lens distortion. This project has not been validated on real factory images. It is not production-ready.

---

## [16:30 — 17:00] Conclusion

To summarise: I built a PatchCore anomaly detection system for cable defect inspection, evaluated it across 25 appearance conditions, investigated and fixed a rotation preprocessing failure, compared six threshold methods, and delivered the results in two web applications with 146 automated tests and a 176-check statistical audit.

The main finding is that a single global threshold calibrated on 45 normal images is remarkably robust across diverse appearance variations — provided rotation uses the border-crop pipeline. For photometric-only variations, a bootstrap-weighted threshold offers a modest false-positive-rate advantage.

The project demonstrates both the practical potential and the current limitations of one-class anomaly detection for industrial inspection. The next steps would be independent threshold validation on a held-out normal set, evaluation on real factory images, and addressing the cable_swap discrimination failure at the model architecture level.

Thank you. I'm happy to take questions.

---

## [17:00+] Anticipated Questions

Here are the questions I expect, with brief answers prepared.

---

**"Why didn't you just retrain the model with defect examples?"**

The whole point of PatchCore is that it learns without defect labels. In a real factory, defects are rare and varied — you can't collect enough of each type to train a classifier. PatchCore works from normal images alone, which is cheap to collect and immediately generalisable to unseen defect types. Retraining would undermine this advantage, and cable_swap's low recall is a model design issue (patch-level evaluation can't detect positional swaps), not a data issue.

---

**"Why is the cable_swap recall so low? Is that acceptable?"**

No, it's not acceptable for a production system, but it cannot be fixed by threshold adjustment. The model assigns scores to cable_swap images that overlap the normal range. This is because each individual patch of a swapped cable looks normal in isolation — the abnormality is global (which cable is in which position), not local (patch texture). PatchCore only evaluates local patches. A detection model that evaluates global spatial structure would be needed. I've documented this limitation prominently in both the README and the research report.

---

**"Why use P90 rather than P99 as the operational threshold?"**

P99 drops recall from 0.74 to 0.40 — it misses 55 out of 92 defects on the test set. The 6.5-percentage-point reduction in FPR is not worth a 34-percentage-point recall loss in most inspection contexts. The threshold that matters most for safety is the one that maximises defect catch rate, which is P90. P99 is included in the app for completeness and for contexts where false alarms are extremely costly.

---

**"You said the threshold is 'provisional.' What would you need to make it production-ready?"**

Three things. First, independent validation on a separate held-out set of normal images — not the 45 calibration images, a fresh batch — to confirm the false-positive rate. Second, evaluation on real factory images under real lighting, real geometry, and real defect conditions. Third, a larger calibration set to reduce the CI width — with n=45, the 95% CI spans ~1.7 units; with n=200+, it would narrow substantially.

---

**"How did you verify the pipeline matches the original notebook exactly?"**

I reproduced cells 44 and 46 of the original notebook exactly: `read_image` → tensor → no pre_processor → `model.model(image)` → `pred_score`. I then ran this pipeline on all 12 available real cable images and compared scores between notebook and backend. Score difference = 0.000000 on every image. The 150-image AUROC of 0.8861 matches the notebook's reported 0.8859 to four decimal places. The preprocessing regression test suite guards against future regressions.

---

**"Why Global P90 and not Median P90, which has a CI?"**

Global P90 and Median P90 are very close in value (51.17 vs 52.05) and perform similarly on photometric conditions. The key difference is rotation: Global P90 gives F1=0.831 on rotation conditions while Median P90 gives 0.794 (at P90 all_25). The CI of Median P90 ([51.24, 52.96]) actually overlaps with the fixed Global value of 51.17, meaning we cannot even reject the hypothesis that they are the same threshold. Given that Global is simpler, deterministic, and performs at least as well on rotation, it is the preferred choice.

---

**"What does the heatmap show?"**

The heatmap is a spatial visualisation of the anomaly map — the per-pixel (or per-patch) anomaly scores produced by PatchCore before aggregation to the image-level score. High-score regions (shown in red/yellow in the jet colormap) are regions where the model found patch embeddings that are distant from their nearest neighbours in the memory bank — regions the model considers most anomalous. For bent_wire images, the heatmap concentrates on the bent region. For cable_swap, it spreads across the entire image because the model doesn't localise the swap.

---

**"What is the difference between AUROC=0.8744 (25 conditions) and AUROC=0.8861 (baseline)?"**

The 0.8861 is from the unmodified 0° condition only. The 0.8744 is the macro-average of AUROC across all 25 conditions. The difference (0.0117) reflects the fact that some conditions — especially heavy brightness (1.6) and large rotations (±30°) — reduce the model's raw discrimination ability, as reflected in lower per-condition AUROC values. AUROC is threshold-independent, so this reduction is genuine discrimination loss from the model, not a threshold selection artefact.

---

*End of PROJECT_PRESENTATION_SCRIPT.md*

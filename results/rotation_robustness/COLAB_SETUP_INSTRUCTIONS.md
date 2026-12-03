# Running the Rotation-Augmented Experiment in Google Colab

## Why Colab is required

The 179 memory-bank training images and 45 calibration images are at:
```
/content/mvtec_extract/cable/train/good/
```
This is a Google Colab ephemeral path. These images are NOT in the local
workspace. The MVTec AD archive is on your Google Drive at:
```
/content/drive/MyDrive/archive/mvtech.zip  (or similar)
```

---

## Exact steps

### Step 1 — Open Colab and connect to GPU

Select Runtime > Change runtime type > GPU (T4 recommended).

### Step 2 — Mount Drive and verify project

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
project = Path('/content/drive/MyDrive/PatchCore_Project')
print('Project exists:', project.exists())
print('Checkpoint:', (project / 'models/cable_patchcore_approx.ckpt').exists())
print('Test CSV:',   (project / 'results/cable_test_150_scores.csv').exists())
```

### Step 3 — Extract MVTec AD cable training images

```python
import zipfile, shutil
from pathlib import Path

# Adjust zip path if yours is different
zip_path = Path('/content/drive/MyDrive/archive/mvtech.zip')
extract  = Path('/content/mvtec_extract')

if not (extract / 'cable' / 'train' / 'good').exists():
    print(f'Extracting cable/train/ from {zip_path}...')
    with zipfile.ZipFile(zip_path, 'r') as z:
        cable_files = [f for f in z.infolist()
                       if 'cable/train' in f.filename.replace('\\','/')]
        print(f'{len(cable_files)} files to extract')
        z.extractall(extract, members=cable_files)
    print('Done.')

cable_train = extract / 'cable' / 'train' / 'good'
imgs = list(cable_train.glob('*.png'))
print(f'cable/train/good: {len(imgs)} images (expected 224)')
assert len(imgs) == 224, f'Got {len(imgs)}'
```

### Step 4 — Install dependencies

```python
%pip install "anomalib==2.7.0" scikit-learn matplotlib --quiet
import anomalib; print('anomalib:', anomalib.__version__)
import torch;    print('torch:',    torch.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
```

### Step 5 — Copy the experiment script to Colab

```python
import shutil
src = Path('/content/drive/MyDrive/PatchCore_Project/results/rotation_robustness/'
           'colab_rotation_augmented_experiment.py')
dst = Path('/content/colab_rotation_augmented_experiment.py')
shutil.copy2(src, dst)
print('Copied:', dst.exists())
```

### Step 6 — Run the experiment

```python
exec(open('/content/colab_rotation_augmented_experiment.py').read())
```

Expected runtime on GPU:
- Embedding extraction (original, 179 images): ~10 min
- Embedding extraction (augmented, 537 variants): ~30 min
- Coreset selection (both models): ~5 min
- Evaluation (both models, 150 images × 11 angles): ~20 min
- Total: ~65 min on T4 GPU

### Step 7 — Copy results back to Drive

```python
import shutil
from pathlib import Path

exp_dir = Path('/content/drive/MyDrive/PatchCore_Project/experiments/rotation_augmented_v1')
print('Experiment outputs:')
for p in sorted(exp_dir.rglob('*')):
    if p.is_file():
        print(f'  {p.name}  {p.stat().st_size//1024} KB')
```

---

## Expected outputs

All saved under `/content/drive/MyDrive/PatchCore_Project/experiments/rotation_augmented_v1/`:

| File | Description |
|---|---|
| `original_rebuilt.ckpt` | Original model rebuilt from training images |
| `cable_patchcore_rotation_aug_v1.ckpt` | Rotation-augmented model |
| `original_rebuilt_scores.csv` | 1,650 rows (150 test × 11 angles), original model |
| `augmented_scores.csv` | 1,650 rows, augmented model |
| `all_model_scores.csv` | Both models combined |
| `comparison_metrics.csv` | AUROC, recall, FPR, F1 per angle per model |
| `comparison_figures.png` | 4-panel comparison chart |
| `experiment_config.json` | Full configuration and data-leakage attestation |

---

## Data leakage verification

The script verifies:
1. `train_paths` and `cal_paths` come from `cable/train/good/` — never `cable/test/`
2. `train_fnames` and `cal_fnames` have zero intersection
3. Test images (150 from `cable_test_150_scores.csv`) are only read in Cell 9
4. Augmentation range (±10°) was committed before Cell 9 runs
5. Threshold calibration uses only `cal_paths` (45 held-out train normals)

---

## What to report

After running, copy `comparison_metrics.csv` back and run this locally:

```python
import pandas as pd
df = pd.read_csv('experiments/rotation_augmented_v1/comparison_metrics.csv')
# Pivot: angle vs model, showing AUROC and FPR
pivot = df.pivot_table(index='angle_deg', columns='model',
                       values=['auroc','recall','fpr','f1'])
print(pivot.round(4).to_string())
```

Key questions to answer:
1. Does augmented AUROC at ±5°–±10° improve over original?
2. Does augmented FPR at ±5°–±10° drop below 1.0?
3. Does unrotated (0°) performance degrade for the augmented model?
4. Are the two P99 thresholds comparable (< 2 points apart)?

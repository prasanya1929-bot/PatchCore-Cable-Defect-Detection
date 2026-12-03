from pathlib import Path
for d in ['experiments/appearance_shift_v1/scores',
          'experiments/appearance_shift_v1/figures']:
    Path(d).mkdir(parents=True, exist_ok=True)
print('Directories created.')
conflicts = []
for f in ['experiments/appearance_shift_v1/shift_scores.csv',
          'experiments/appearance_shift_v1/shift_summary.csv',
          'experiments/appearance_shift_v1/shift_per_defect.csv']:
    p = Path(f)
    status = 'EXISTS' if p.exists() else 'ok'
    print(f'{status} {f}')
    if p.exists(): conflicts.append(f)
if conflicts:
    print('CONFLICT: remove existing files before running.')
else:
    print('No conflicts - safe to proceed.')

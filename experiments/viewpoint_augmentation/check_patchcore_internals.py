"""Understand PatchCore internal training pipeline."""
import warnings; warnings.filterwarnings("ignore")
import torch, inspect
from anomalib.models import Patchcore
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

# Build via the wrapper (correct way)
pc = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
               pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
m  = pc.model

print("=== PatchcoreModel.__init__ sig ===")
print(inspect.signature(PatchcoreModel.__init__))

print("\n=== subsample_embedding source ===")
src = inspect.getsource(m.subsample_embedding)
print(src)

print("\n=== generate_embedding source ===")
src2 = inspect.getsource(m.generate_embedding)
print(src2[:1000])

print("\n=== embedding_store ===", type(m.embedding_store), 
      getattr(m.embedding_store, 'shape', 'no shape yet'))

print("\n=== coreset_sampling_ratio in model? ===")
# Check where coreset ratio is stored
for attr in dir(m):
    if 'coreset' in attr.lower() or 'sample' in attr.lower():
        try:
            v = getattr(m, attr)
            if not callable(v):
                print(f"  {attr} = {v}")
        except: pass

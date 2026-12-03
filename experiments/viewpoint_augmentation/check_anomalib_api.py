"""Check anomalib API and training approach for PatchCore."""
import warnings; warnings.filterwarnings("ignore")
import anomalib, torch
print("anomalib:", anomalib.__version__, "  torch:", torch.__version__)

# How the original baseline was trained:
# Looking at cable_patchcore_approx.ckpt - it's a flat state_dict
# with model.memory_bank shape (4582, 1536).
# The memory bank is built by extracting patch embeddings from training images
# and running coreset subsampling. We replicate this directly.

from anomalib.models import Patchcore
import inspect

m = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
              pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)

# Key attributes for our training approach
print("Has model.memory_bank:", hasattr(m.model, 'memory_bank'))
print("Has model.feature_extractor:", hasattr(m.model, 'feature_extractor'))

# Check what methods exist on the inner model
inner_methods = [x for x in dir(m.model) if not x.startswith('_')]
relevant = [x for x in inner_methods if any(k in x.lower() for k in
            ['fit','train','embed','patch','memory','coreset','subsample'])]
print("Relevant inner model methods:", relevant)

# Check if there's a subsample_embedding or coreset method
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
pc_methods = [x for x in dir(PatchcoreModel) if not x.startswith('_')]
print("PatchcoreModel methods:", [x for x in pc_methods if any(k in x.lower() for k in
      ['embed','subsample','coreset','memory','fit'])])

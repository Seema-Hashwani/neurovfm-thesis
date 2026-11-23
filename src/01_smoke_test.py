"""Smoke test: load NeuroVFM and embed ONE scan.

Usage:
    python 01_smoke_test.py /path/to/one_T1_scan.nii.gz     (or a DICOM folder, e.g. .../I45108)

Success = prints missing/unexpected key counts of 0 and a shape like [~1500, 768].
"""
import sys
import torch
from neurovfm.pipelines import load_encoder
import neurovfm.pipelines.encoder as enc_mod

scan = sys.argv[1]
assert torch.cuda.is_available(), "No CUDA GPU visible."
print("GPU:", torch.cuda.get_device_name(0))

# load_encoder() uses strict=False, so a bad download fails silently.
# We wrap load_state_dict once to print what was (not) loaded.
_orig = torch.nn.Module.load_state_dict
def _verbose_load(self, state_dict, strict=True, assign=False):
    res = _orig(self, state_dict, strict=False, assign=assign)
    print(f"missing keys: {len(res.missing_keys)}  unexpected keys: {len(res.unexpected_keys)}")
    if res.missing_keys:
        print("  first missing:", res.missing_keys[:5])
    return res
torch.nn.Module.load_state_dict = _verbose_load
encoder, preproc = load_encoder("mlinslab/neurovfm-encoder", device="cuda")
torch.nn.Module.load_state_dict = _orig

batch = preproc.load_study([scan], modality="mri")  # list => a DICOM folder is ONE volume
print("input tokens:", tuple(batch["img"].shape))

with torch.no_grad():
    embs = encoder.embed(batch)
print("embedding shape:", tuple(embs.shape), "dtype:", embs.dtype)
print("finite:", torch.isfinite(embs).all().item())
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

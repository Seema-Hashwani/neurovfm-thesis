# NeuroVFM thesis — starter code (Contribution 1: CN / MCI / AD staging)

Run in this order. Scripts 02, 03, 05, 07 need no GPU.

| Step | Script | GPU? | Output |
|---|---|---|---|
| Preview LONI CSV (no images needed) | `00_preview_csv.py --collection_csv <csv>` | no | counts per class/visit |
| Smoke test one scan | `01_smoke_test.py scan.nii.gz` | yes | prints shape `[N, 768]`, missing keys |
| Build manifest | `02_build_manifest.py --data_dir ... --collection_csv <LONI csv>` (and/or `--adnimerge`) | no | `manifest.csv` |
| Subject-level splits | `03_make_splits.py` | no | `splits.csv` (commit it, never regenerate) |
| Cache embeddings | `04_extract_embeddings.py` | yes (Ampere+) | `embeddings/tokens/*.pt`, `embeddings/pooled.csv` |
| Baselines + linear probe | `05_linear_probe.py --task cn_ad` then `--task 3class` | no | `preds/*.csv` |
| Attention (AB-MIL) head | `06_train_abmil.py --seeds 0 1 2` | any / CPU | `preds/abmil_*.csv`, `runs/` |
| Metrics + figures | `07_evaluate.py preds/*3class*.csv` | no | table + `figures/*.png` |

Environment: Python 3.10.14, PyTorch 2.5.0, `pip install -e` the NeuroVFM repo,
FlashAttention 2.6.3 built from source (+ `csrc/fused_dense_lib`). Log in with `huggingface-cli login`.

Notes
- `02_build_manifest.py` handles NIfTI files and DICOM folders in the LONI layout
  (`<PTID>/<description>/<date>/I<imageID>/...`). Paths must contain the subject ID (`002_S_0295`)
  and the image ID (`I45108`).
- Always pass scans to `load_study()` inside a list (`[path]`): a bare DICOM folder path would make
  NeuroVFM treat every slice as a separate scan.
- Labels: CN=0, EMCI/LMCI=1 (MCI), AD=2. SMC is dropped. Record this in your research log.
- 02, 03, 05 and 07 were tested end-to-end on synthetic data. 01, 04 and 06 need PyTorch /
  the NeuroVFM weights and were not run yet — expect small fixes on first run.
- To try 05-07 before the GPU arrives: `python make_fake_tokens.py` (needs PyTorch), then run them on `fake_embeddings/`.

- `02_build_manifest.py` keeps each subject's earliest visit (sc, then bl, then m06, m12, ...) when the collection CSV has a Visit column.
- Dry run before images arrive: `00_preview_csv.py --write_test_manifest test_manifest.csv`, then `make_fake_tokens.py --manifest test_manifest.csv`, and run 03-07 on those test files in a separate folder.

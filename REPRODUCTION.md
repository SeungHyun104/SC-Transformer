# Reproduction notes

## Provenance

Input: author-provided archive
`same_two_512_16_49_1enc_3dec_CosWR_AdaBelief_scratchCNN_1e-2wd_60(54.753Done).zip`.
SHA-256: `cd7e8b59f40890fac3409a0408dd575f246c38007d207c0e311cf0cd812a7f0b`.

The original archive contains 7 Python source files, a historical XLSX
training log, and Python 3.8 bytecode. The working copy uses original source,
not decompiled bytecode. It does not contain the original checkpoint
source module, trained model weights, data, pinned environment, or exact
historical command-line arguments. The published IEEE PDF is not included.

## Important code/paper differences

| Item | Supplied archive | Repository behavior |
|---|---|---|
| Decoder output | `hs[0]` selects first of 3 normalized intermediate decoder outputs | `--decoder-output first` reproduces that choice. `last` selects the paper-described last layer. |
| Decoder query | Zero target, learned query added in attention | Preserved. |
| Encoder and decoder residuals | Standard DETR-style residual and layer normalization | Preserved. Eq. (12)'s written V residual has incompatible dimensions for a single query; source is authoritative. |
| Hidden width | CLI default D=256; filename includes 512 | 256 default; configurable. Exact historical overrides unknown. |
| Patch size | CLI flag present but convolution and split hardcoded at 16 | P=16 reproduces archive; flag now controls projection, split, and embedding, enabling paper ablations. |
| Positional encoding | Default flat normalized sine; the unused learned variant expected NestedTensor and was incompatible with actual input | Only the working sine path is included; same formula. |
| Checkpoint helper | Imported missing checkpoint.py | Portable training, save/resume/eval implemented in main.py. Legacy trusted formats containing pickled argparse objects are not auto-loaded. |
| Device / paths | CUDA hardcodes and user-specific paths | Explicit CPU/CUDA selection and dataset/weights/output paths. |
| Loss logging | Reports minimum running validation loss in XLSX | Historical column preserved in archival CSV; new runs report full validation mean loss. |
| Attention visualization | Cross-attention weights computed but not returned by supplied class | Added optional extraction via forward hook; paper figures not regenerated. |
| Single-stream ablation | Not exposed by supplied SC code | Optional spatial/channel stream mode; unused projection is frozen. |

The first-decoder setting intentionally retains the original behavior. Because
later decoder outputs are not consumed by the classification loss in this
mode, switching a checkpoint to the final layer should not be represented
as a reproduced result. Retrain with `--decoder-output last` for that design.

## Validation

Validated locally using Python 3.12, PyTorch CPU 2.16.0 and torchvision 0.29.2,
AdaBelief 0.2.1. Synthetic tests do not establish Places365 accuracy.

- Python compilation succeeded.
- Unit tests: tensor dimensions, shared encoder use, first/last decoder
  choice, backbone freezing/gradient flow, top-k metrics, cross-attention
  normalization, and single-stream paths.
- Full architecture CPU forward/backward smoke tests for ResNet-18 and ResNet-50.
- A 6-class synthetic ImageFolder dataset used to test training/validation,
  checkpoint save, resume, evaluation, and attention export.
- No Places365 files or trained weights were supplied; no full 60-epoch
  dataset run, GPU performance validation, or paper-score replication was
  performed.

No new empirical accuracy claim is made.

Conda bootstrap and environment files are provided; Conda itself was not available in the validation environment. Dependencies were installed with pip into an isolated directory and tested as described above.

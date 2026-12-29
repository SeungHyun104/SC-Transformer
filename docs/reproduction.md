# Reproduction notes

The code is based on the author-supplied archive
`same_two_512_16_49_1enc_3dec_CosWR_AdaBelief_scratchCNN_1e-2wd_60(54.753Done).zip`
(SHA-256: `cd7e8b59f40890fac3409a0408dd575f246c38007d207c0e311cf0cd812a7f0b`).

## Archive defaults

| Setting | Value |
|---|---|
| Backbone | Frozen Places365 ResNet-18 (or ResNet-50) |
| Input / feature map | 224×224 / 7×7 |
| Embeddings | 49 tokens per stream, patch 16, sinusoidal positions |
| Transformer | 256 hidden, 8 heads, FFN 2048, dropout 0.1, 1 encoder / 3 decoders |
| Training | 60 epochs, batch 128, seed 42 |
| Optimizer | AdaBelief, lr 1e-4, weight decay 1e-2, eps 1e-16, betas 0.9/0.999, rectification |
| Scheduler | CosineAnnealingWarmRestarts, T0=60, Tmult=2, stepped each epoch |
| Clipping | 0.1 |

The archive's filename includes 512; 512 is the ResNet-18 feature channel count,
while the source parser defaults to 256 hidden dimensions. Exact run overrides
are unavailable (no original checkpoint or argument dump).

## Implementation choices

- Source uses DETR-style attention with LayerNorm and residuals, not the
  dimensionally inconsistent decoder value residual in printed Eq. (12).
- The original classifier selects the first decoder output; the paper describes
  the final output. Both modes are available. Retrain when switching to last.
- The formerly hardcoded channel patch size is configurable; optional
  single-stream ablations use the same encoder. The CBAM baseline is not bundled.
- The original missing checkpoint module and CUDA/path hardcodes were replaced
  with portable train/resume/eval code. New logs use mean validation loss; the
  archival CSV retains the original workbook's running-minimum loss column.
- The original 49-token sinusoidal positions, shared encoder, and parameter
  names are retained. Figure-generation scripts, data, weights, and the IEEE PDF
  were not provided or are not redistributed. Attention export is a new helper.

## Validation

Python 3.12, PyTorch 2.16.0 CPU, torchvision 0.29.2, AdaBelief 0.2.1.
Both ResNet backbones passed forward/backward smoke tests; six unit tests
cover shapes, sharing, decoder selection, gradient flow, top-k and attention
(including ablations). A synthetic 6-class ImageFolder run passed training,
checkpoint resume, evaluation and attention export. Full Places365 training,
GPU execution, and Conda solving were not performed. The original 60-epoch
archive log's best top-1 is 54.7534% at epoch 49 (top-5 84.5479%).

After renaming and formatting modules, both first- and last-decoder logits
were bitwise identical to the previous implementation using identical inputs
and weights; previous checkpoints loaded strictly.

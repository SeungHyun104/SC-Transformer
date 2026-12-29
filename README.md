# Spatial-Channel Transformer for Scene Recognition (SC-Transformer)

PyTorch implementation of *Spatial-Channel Transformer for Scene Recognition*,
Seunghyun Baik, Hongje Seong, Youngjo Lee and Euntai Kim, IJCNN 2022.
DOI: [10.1109/IJCNN55064.2022.9891998](https://doi.org/10.1109/IJCNN55064.2022.9891998).

This repository is a portability and reproducibility pass based on the original
author-supplied experiment archive, not a new implementation inferred solely
from the paper. It preserves the shared encoder, spatial/channel projections,
normalized 1-D sinusoidal positions, learned query, DETR-style decoder, and
two-layer GELU classification MLP.

## Model

Input (B,3,224,224) → frozen Places365 ResNet → F (B,C,7,7).
Spatial projection produces (B,D,49); channel projection produces (B,49×P,7,7).
The channel patches are transformed separately by the same P→D 7×7
convolution; each stream has 49 tokens. A single shared encoder is called on
both streams, and their outputs are concatenated (98 tokens) for decoder
cross-attention. A learned scene query and MLP predict one of 365 classes.

The supplied implementation uses a standard DETR-derived attention layer
with residual connections on the input/target and layer normalization,
rather than adding the full decoder value tensor (whose length does not match
a single query) to a decoder attention result.

## Installation

Python 3.9+; use a matched torch/torchvision build for your CUDA version.

### Conda (recommended)

Create a Conda base environment using the provided TXT file and install the
project's Python dependencies:

```bash
conda create -n sc-transformer -c conda-forge --file conda-requirements.txt
conda activate sc-transformer
python -m pip install -r requirements.txt
python main.py --smoke-test --device cpu
python -m unittest discover -v -s tests
```

Alternatively, from the project root, run `conda env create -f environment.yml`.
For an exact CPU-validated direct dependency set, replace the pip installation
step with `python -m pip install -r requirements-tested-cpu.txt`. This CPU
variant is not intended for GPU training. For CUDA training, install the
appropriate matched PyTorch and torchvision builds and then the project
requirements.

### venv alternative

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --smoke-test --device cpu
python -m unittest discover -v -s tests
```

For a CUDA installation, install a compatible torch/torchvision pair first
using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Places365 data and backbone checkpoints

Obtain the Places365-Standard EasyFormat data and Places365-pretrained ResNet
weights from the [Places365 project](http://places2.csail.mit.edu/download.html)
or [official repository](https://github.com/CSAILVision/places365). No data or
weights are redistributed here. Arrange the extracted data as:

```text
places365standard_easyformat/
  train/<class_name>/<image>
  val/<class_name>/<image>
```

Supply a verified local checkpoint using `--backbone-weights` (for example
`resnet18_places365.pth.tar` or `resnet50_places365.pth.tar`). The backbone
uses the original frozen BatchNorm; all backbone parameters stay frozen.
The original automatic shell download has been replaced by an explicit local
weight path. `--random-backbone` is for testing and is **not** a valid
Places365 accuracy experiment.

## Training and evaluation

Archive defaults:

```bash
python main.py --data /path/to/places365standard_easyformat \
  --backbone resnet18 --backbone-weights /path/to/resnet18_places365.pth.tar \
  --hidden-dim 256 --nheads 8 --dim-feedforward 2048 \
  --patch-size 16 --enc-layers 1 --dec-layers 3 --decoder-output first \
  --batch-size 128 --epochs 60 --lr 0.0001 --weight-decay 0.01 \
  --lr-drop 60 --output-dir runs/archive --device cuda
```

The parser defaults and actual results should be distinguished: the supplied
archive does not include a saved argument namespace, run command, or model
checkpoint. The archive directory name contains `512_16_49_1enc_3dec`; the
source CLI default for D is 256, and ResNet-18's final feature map has 512
channels. A historical command-line override cannot be confirmed.

To train the paper's 1-encoder/1-decoder best patch settings (Table III):

```bash
# ResNet-18: S=49, P=8; paper reported 54.72 top-1 / 84.55 top-5
python main.py --data /path/to/places365standard_easyformat \
  --backbone resnet18 --backbone-weights /path/to/resnet18_places365.pth.tar \
  --patch-size 8 --enc-layers 1 --dec-layers 1 --decoder-output last \
  --output-dir runs/paper-r18 --device cuda

# ResNet-50: S=49, P=32; paper reported 55.58 top-1 / 85.41 top-5
python main.py --data /path/to/places365standard_easyformat \
  --backbone resnet50 --backbone-weights /path/to/resnet50_places365.pth.tar \
  --patch-size 32 --enc-layers 1 --dec-layers 1 --decoder-output last \
  --output-dir runs/paper-r50 --device cuda
```

The above use the supplied source's default hidden dimension and optimizer
settings; they are reproduction recipes, not independently reproduced
paper scores. `--embedding-mode spatial` or `channel` provides single-stream
ablations, and `both` is the default. Unused projection weights are retained
but frozen to keep state-dict structure stable. This repository does not
include the separately trained CBAM baseline.

Use the same architecture arguments and `--resume runs/.../checkpoint_latest.pth`
to continue training; increase `--epochs` for further epochs. Use `--eval` with
a saved checkpoint and the identical model configuration to evaluate. The
checkpoint records its arguments, optimizer, scheduler and best top-1 score.
New training metrics are written to CSV; checkpoints are kept outside Git.

### Attention extraction

```bash
python attention.py --image /path/to/image.jpg \
  --backbone resnet18 --backbone-weights /path/to/resnet18_places365.pth.tar \
  --patch-size 8 --enc-layers 1 --dec-layers 1 --decoder-output last \
  --resume runs/paper-r18/checkpoint_best.pth \
  --attention-output runs/attention.npz --device cuda
```

The NPZ contains logits, predicted class index, the spatial attention 7×7
map, and a 49-element channel attention vector. Attention is averaged over
heads and split from the same decoder distribution; the two streams sum to
one jointly, not independently. By default this extracts the final decoder
layer as described in the paper. For the archived first-output experiment,
request `--layer 0` to view the layer used by the classifier. The original
figure-generation scripts were not supplied; this is a new extraction helper.

## Original settings and result

- Frozen Places365 backbone, 224×224 crop; ImageNet mean/std normalization.
- Default hidden D=256, 8 heads, 2048 FFN, dropout 0.1, 1 encoder / 3 decoders.
- Channel projection originally hardcoded patch P=16 and S=49.
- AdaBelief (eps 1e-16, beta 0.9/0.999, decoupled weight decay, rectify on).
- Batch 128, 60 epochs, initial lr 1e-4, decay 1e-2, clipping 0.1.
- CosineAnnealingWarmRestarts T_0=60, T_mult=2; stepped each epoch.
- `results/original_archive_log.csv`: faithfully extracted numeric rows
  from the supplied workbook. Best top-1 **54.7534%**, top-5 **84.5479%**
  at epoch 49 (zero-indexed). This is historical evidence, not a new run.

See [REPRODUCTION.md](REPRODUCTION.md) for code-versus-paper deviations,
changes made during cleanup, and testing boundaries. For a description of
third-party code attribution, see [NOTICE.md](NOTICE.md).


## Citation and references

If this work is useful in your research, please cite the original publication:

```bibtex
@inproceedings{baik2022sctransformer,
  title={Spatial-Channel Transformer for Scene Recognition},
  author={Baik, Seunghyun and Seong, Hongje and Lee, Youngjo and Kim, Euntai},
  booktitle={2022 International Joint Conference on Neural Networks (IJCNN)},
  year={2022},
  publisher={IEEE},
  doi={10.1109/IJCNN55064.2022.9891998}
}
```

- [CITATION.cff](CITATION.cff) supplies GitHub's citation metadata.
- [references.bib](references.bib) contains the paper's own citation as well
  as key referenced works on Places, ResNet, Transformer, DETR, CBAM,
  AdaBelief, and channel-wise positional information.
- Research output record: [Yonsei University](https://yonsei.elsevierpure.com/en/publications/spatial-channel-transformer-for-scene-recognition/).

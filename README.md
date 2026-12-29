# Spatial-Channel Transformer for Scene Recognition

PyTorch implementation of **SC-Transformer (IJCNN 2022)**.

**Seunghyun Baik, Hongje Seong, Youngjo Lee, and Euntai Kim** · [Paper](https://doi.org/10.1109/IJCNN55064.2022.9891998)

SC-Transformer combines spatial and channel attention for scene classification.
A frozen ResNet produces 7×7 features. Spatial and channel tokens pass through
a shared encoder and a single-query decoder to predict the scene class.

## Installation

```bash
conda create -n sc-transformer -c conda-forge --file conda-requirements.txt
conda activate sc-transformer
pip install -r requirements.txt
```

Alternatively: `conda env create -f environment.yml`.
For CUDA, install a matching [PyTorch/torchvision build](https://pytorch.org/get-started/locally/).
The CPU-tested dependency versions are in [env/requirements-cpu.txt](env/requirements-cpu.txt).

## Data

Download [Places365-Standard EasyFormat and pretrained ResNet weights](https://github.com/CSAILVision/places365).
Use the following layout:

```text
places365standard_easyformat/
├── train/<class>/<image>
└── val/<class>/<image>
```

## Training

```bash
python train.py --data /path/to/places365standard_easyformat \
  --backbone resnet18 --backbone-weights /path/to/resnet18_places365.pth.tar \
  --patch-size 8 --enc-layers 1 --dec-layers 1 --decoder-output last \
  --output-dir runs/resnet18
```

For ResNet-50, change the backbone, weight file, and patch size to 32.
The original archive defaults to patch size 16, 1 encoder, 3 decoders,
and the **first** decoder's output. Use `--decoder-output first` for that
variant. Configuration details: [reproduction notes](docs/reproduction.md).

- **Evaluation:** append `--eval --resume runs/resnet18/checkpoint_best.pth` with the same model arguments.
- **Resume training:** append `--resume runs/resnet18/checkpoint_latest.pth` and increase `--epochs`.
- **Ablations:** `--embedding-mode spatial`, `channel`, or `both`.
- **Attention:** `python extract_attention.py --help` exports spatial and channel maps from a trained checkpoint.

## Results

| Configuration | Top-1 (%) | Top-5 (%) |
|---|---:|---:|
| ResNet-18 SC-Transformer (paper, P=8) | 54.72 | 84.55 |
| ResNet-50 SC-Transformer (paper, P=32) | 55.58 | 85.41 |
| Provided archive (epoch 49) | 54.75 | 84.55 |

The last row is from the [original training log](results/places365_archive.csv),
not a new Places365 run. CPU smoke and unit tests passed; full dataset retraining
and Conda solving have not been verified.

```bash
python train.py --smoke-test --device cpu
python -m unittest discover -v -s tests
```

## Citation

```bibtex
@inproceedings{baik2022sctransformer,
  title={Spatial-Channel Transformer for Scene Recognition},
  author={Baik, Seunghyun and Seong, Hongje and Lee, Youngjo and Kim, Euntai},
  booktitle={2022 International Joint Conference on Neural Networks (IJCNN)},
  year={2022},
  doi={10.1109/IJCNN55064.2022.9891998}
}
```

See [references.bib](references.bib) for related work and [NOTICE.md](NOTICE.md)
for upstream DETR attribution.

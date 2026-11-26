# Colon Cancer Detection | Histopathology Image Classification

Comparative deep learning research on four-class cell nuclei classification using a custom convolutional neural network and pretrained ResNet-18. The project explores image augmentation, transfer learning, hyperparameter optimisation and explainability.

## Approach

- PyTorch datasets and data loaders; 80/20 image-level split (seed 42).
- Resize to 256 × 256, crop to 224 × 224, training rotations and horizontal flips.
- Custom CNN with two convolutional layers, max pooling and three fully connected layers.
- ImageNet-pretrained ResNet-18 with a four-class output layer.
- Cross-entropy loss, SGD for CNN and Adam for ResNet training; Ray Tune with ASHA for hyperparameter search using SGD.
- Accuracy/loss curves, confusion matrices and Captum Integrated Gradients.

## Historical results

| Model | Validation accuracy (original notebook) |
| --- | ---: |
| Custom CNN | approximately 86% (notebook narrative) |
| ResNet-18 | 97.49% (saved Ray Tune output) |

These are historical validation results, not independent test results or clinical performance. The original notebook is preserved in `notebooks/`. The ResNet narrative contains a percentage typo; the saved tuning output reports 0.9748677 as a fraction. The original CNN narrative reports overfitting. Patient-level independence is not established.

## Dataset

The original Kaggle coursework dataset is not bundled. Supply `data/train.csv` with `Filename` and integer `Label` columns, and images under `data/train/`. Optional `data/example.csv` and `data/test/` enable submission generation. Labels: 0 normal epithelial, 1 cancer epithelial, 2 muscle, 3 immune leukocyte cell nuclei.

## Usage

```bash
pip install -r requirements.txt
python main.py --model cnn
python main.py --model resnet18 --explain
python main.py --model resnet18 --tune --epochs 5 --samples 5 --gpus 1
```

Pretrained weights require a download if not cached. Outputs are saved under `results/<model>/`.

## Refactoring notes

The refactor uses configurable paths, deterministic centre crops for validation/test instead of random augmentation, RGB conversion, explicit train/eval modes, fresh models for tuning trials and prediction export without treating example labels as ground truth. ResNet training defaults to the historical tuned learning rate and batch size with Adam, not an exact reproduction of the SGD tuning trial. The original notebook contains all historical experiments. The new scripts have not been executed or tested; dependencies are unpinned. This is educational research, not a clinical diagnostic tool.

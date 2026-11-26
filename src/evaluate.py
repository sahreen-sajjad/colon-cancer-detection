import torch
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from .data import LABELS

@torch.no_grad()
def predictions(model, loader, device):
    model.eval()
    actual, predicted = [], []
    for images, labels in loader:
        predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
        actual.extend(labels.tolist())
    return actual, predicted


def save_metrics(history, actual, predicted, directory):
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots()
        for split in ('train', 'val'):
            ax.plot([row[split][metric] for row in history], label=split)
        ax.set(xlabel='Epoch', ylabel=metric)
        ax.legend()
        fig.savefig(directory / f'{metric}.png', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(actual, predicted, labels=range(4), display_labels=LABELS, xticks_rotation=45, ax=ax)
    fig.savefig(directory / 'confusion_matrix.png', bbox_inches='tight')
    plt.close(fig)

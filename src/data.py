from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

LABELS = ['Normal epithelial cell nuclei', 'Cancer epithelial cell nuclei', 'Muscle cell nuclei', 'Immune leukocyte cell nuclei']

class CellDataset(Dataset):
    def __init__(self, frame, directory, training=False):
        self.frame = frame.reset_index(drop=True)
        self.directory = Path(directory)
        spatial = [transforms.RandomCrop(224), transforms.RandomRotation(15), transforms.RandomHorizontalFlip()] if training else [transforms.CenterCrop(224)]
        self.transform = transforms.Compose([transforms.Resize((256, 256)), *spatial, transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(self.directory / row.Filename) as image:
            return self.transform(image.convert('RGB')), int(row.Label) if 'Label' in row and pd.notna(row.Label) else -1


def loaders(root, batch_size):
    root = Path(root)
    train, val = train_test_split(pd.read_csv(root / 'train.csv'), test_size=.2, random_state=42)
    return (DataLoader(CellDataset(train, root / 'train', True), batch_size=batch_size, shuffle=True), DataLoader(CellDataset(val, root / 'train'), batch_size=batch_size))

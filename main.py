import argparse
import json
from pathlib import Path
import torch
import pandas as pd
from torch.utils.data import DataLoader
from src.data import loaders, CellDataset
from src.models import build_model
from src.train import run_epoch
from src.evaluate import predictions, save_metrics


def main():
    parser = argparse.ArgumentParser(description='Cell nuclei image classification research')
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--model', choices=['cnn', 'resnet18'], default='resnet18')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--tune', action='store_true')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--gpus', type=float, default=0)
    parser.add_argument('--explain', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.tune:
        from src.tuning import search
        search(args.data, args.model, args.epochs, args.samples, args.gpus)
        return
    cnn = args.model == 'cnn'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training, validation = loaders(args.data, args.batch_size or (32 if cnn else 16))
    model = build_model(args.model).to(device)
    optimizer = (torch.optim.SGD if cnn else torch.optim.Adam)(model.parameters(), lr=args.lr or (.004 if cnn else .00015))
    history = []
    output = args.output / args.model
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        row = {'train': run_epoch(model, training, device, optimizer), 'val': run_epoch(model, validation, device)}
        history.append(row)
        print(epoch + 1, row)
    torch.save(model.state_dict(), output / 'model.pt')
    (output / 'history.json').write_text(json.dumps(history, indent=2))
    actual, predicted = predictions(model, validation, device)
    save_metrics(history, actual, predicted, output)
    if args.explain:
        from src.explain import save_attribution
        save_attribution(model, validation, device, output / 'attribution.png')
    if (args.data / 'example.csv').exists() and (args.data / 'test').is_dir():
        frame = pd.read_csv(args.data / 'example.csv')
        _, predicted = predictions(model, DataLoader(CellDataset(frame, args.data / 'test'), batch_size=32), device)
        frame['Label'] = predicted
        frame.to_csv(output / 'submission.csv', index=False)


if __name__ == '__main__':
    main()

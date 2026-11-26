import torch
from ray import tune, train
from ray.tune.schedulers import ASHAScheduler
from .data import loaders
from .models import build_model
from .train import run_epoch


def trial(config, root, name, epochs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(name, config.get('l1', 128), config.get('l2', 16)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    training, validation = loaders(root, config['batch_size'])
    for _ in range(epochs):
        run_epoch(model, training, device, optimizer)
        train.report(run_epoch(model, validation, device))


def search(root, name, epochs, samples, gpus):
    config = {'lr': tune.loguniform(1e-4, 1e-1), 'batch_size': tune.choice([2, 4, 8, 16])}
    if name == 'cnn':
        config.update(l1=tune.choice([4, 8, 16, 32, 64, 128, 256]), l2=tune.choice([4, 8, 16, 32, 64, 128, 256]))
    task = tune.with_resources(tune.with_parameters(trial, root=str(root.resolve()), name=name, epochs=epochs), {'cpu': 2, 'gpu': gpus})
    results = tune.Tuner(task, param_space=config, tune_config=tune.TuneConfig(metric='loss', mode='min', num_samples=samples, scheduler=ASHAScheduler(max_t=epochs))).fit()
    print(results.get_best_result(metric='loss', mode='min').config)

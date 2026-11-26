from captum.attr import IntegratedGradients, visualization
import matplotlib.pyplot as plt


def save_attribution(model, loader, device, path):
    model.eval()
    images, labels = next(iter(loader))
    image = images[:1].to(device)
    attribution = IntegratedGradients(model).attribute(image, target=labels[:1].to(device))
    fig, _ = visualization.visualize_image_attr(attribution[0].detach().cpu().permute(1, 2, 0).numpy(), (image[0].detach().cpu().permute(1, 2, 0).numpy() * .5 + .5), method='heat_map', sign='positive', show_colorbar=True, use_pyplot=False)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.decomposition import PCA

from mrl_ae import MRLAutoencoder, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MRL_DIMS = [2, 4, 8, 32]
    
    model = MRLAutoencoder(max_dim=32, mrl_dims=[2, 4, 8, 16, 32]).to(DEVICE)
    model.load_state_dict(torch.load("mrl_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    all_z = []
    all_labels = []

    print("Extracting full 32D MRL latent representations...")
    with torch.no_grad():
        for images, true_classes, _ in dataloader:
            images = images.to(DEVICE)
            z = model.encode(images)
            all_z.append(z.cpu().numpy())
            all_labels.extend(true_classes.numpy())

    all_z = np.vstack(all_z)
    all_labels = np.array(all_labels)

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    class_names = {0: "circle", 1: "square", 2: "triangle"}
    colors = ['#FF6B6B', '#4D96FF', '#6BCB77']

    for idx, d in enumerate(MRL_DIMS):
        ax = axes[idx]
        z_slice = all_z[:, :d]

        if d == 2:
            coords = z_slice
            title = "Slice d=2 (Raw Latent z0 vs z1)"
            xlabel, ylabel = "Latent z[0]", "Latent z[1]"
        else:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(z_slice)
            var_exp = np.sum(pca.explained_variance_ratio_) * 100
            title = f"Slice d={d} (PCA 2D, Var: {var_exp:.1f}%)"
            xlabel, ylabel = "PC 1", "PC 2"

        for class_idx in [0, 1, 2]:
            mask = (all_labels == class_idx)
            ax.scatter(coords[mask, 0], coords[mask, 1], c=colors[class_idx],
                       label=class_names[class_idx], alpha=0.5, edgecolors='none', s=25)

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle='--', alpha=0.4)
        if idx == 0:
            ax.legend(title="Shape")

    plt.tight_layout()
    plt.savefig("cluster_visualization_mrl.png", dpi=300)
    print("Multi-scale MRL clustering saved to 'cluster_visualization_mrl.png'.")
    plt.show()
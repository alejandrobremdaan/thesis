import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.decomposition import PCA

from ortho_ae import OrthogonalAutoencoder, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 8
    
    model = OrthogonalAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("ortho_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    all_z = []
    all_labels = []

    print("Extracting Orthogonal latent representations...")
    with torch.no_grad():
        for images, true_classes, _ in dataloader:
            images = images.to(DEVICE)
            z = model.encode(images)
            all_z.append(z.cpu().numpy())
            all_labels.extend(true_classes.numpy())

    all_z = np.vstack(all_z)
    all_labels = np.array(all_labels)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. PCA Clustering Plot
    print("Reducing features -> 2D with PCA...")
    pca = PCA(n_components=2)
    coords = pca.fit_transform(all_z)
    
    class_names = {0: "circle", 1: "square", 2: "triangle"}
    colors = ['#FF6B6B', '#4D96FF', '#6BCB77']

    for class_idx in [0, 1, 2]:
        mask = (all_labels == class_idx)
        axes[0].scatter(coords[mask, 0], coords[mask, 1], c=colors[class_idx],
                   label=class_names[class_idx], alpha=0.5, edgecolors='none', s=25)

    axes[0].set_title("Latent Space PCA")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(title="Shape")
    axes[0].grid(True, linestyle='--', alpha=0.4)

    # 2. Correlation Matrix Plot (Proof of Orthogonality)
    # Compute correlation matrix (normalized covariance)
    z_corr = np.corrcoef(all_z, rowvar=False)
    
    cax = axes[1].matshow(np.abs(z_corr), cmap='Blues', vmin=0, vmax=1)
    axes[1].set_title("Latent Absolute Correlation Matrix\n(Off-diagonals should be close to 0)")
    axes[1].set_xticks(range(LATENT_DIM))
    axes[1].set_yticks(range(LATENT_DIM))
    axes[1].set_xlabel("Latent Dimension")
    axes[1].set_ylabel("Latent Dimension")
    fig.colorbar(cax, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("ortho_evaluation.png", dpi=300)
    print("Evaluation saved to 'ortho_evaluation.png'.")
    plt.show()
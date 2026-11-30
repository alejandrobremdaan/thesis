import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.decomposition import PCA

from simple_ae import SimpleAutoencoder, AnnotatedShapeDataset #[cite: 2]

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 32
    
    model = SimpleAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("simple_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform) #[cite: 2]
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False) #[cite: 2]

    all_z = []
    all_labels = []

    print(f"Extracting {LATENT_DIM}D latent representations...")
    with torch.no_grad():
        for images, true_classes, _ in dataloader:
            images = images.to(DEVICE)
            z = model.encode(images)
            all_z.append(z.cpu().numpy())
            all_labels.extend(true_classes.numpy())

    all_z = np.vstack(all_z) #[cite: 2]
    all_labels = np.array(all_labels) #[cite: 2]

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    class_names = {0: "circle", 1: "square", 2: "triangle"} #[cite: 2]
    colors = ['#FF6B6B', '#4D96FF', '#6BCB77'] #[cite: 2]

    # Perform PCA on the full latent space
    pca = PCA(n_components=2)
    coords = pca.fit_transform(all_z)
    var_exp = np.sum(pca.explained_variance_ratio_) * 100
    
    for class_idx in [0, 1, 2]: #[cite: 2]
        mask = (all_labels == class_idx) #[cite: 2]
        ax.scatter(coords[mask, 0], coords[mask, 1], c=colors[class_idx],
                   label=class_names[class_idx], alpha=0.6, edgecolors='none', s=40) #[cite: 2]

    ax.set_title(f"PCA of Latent Space (Variance Explained: {var_exp:.1f}%)", fontweight='bold')
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(True, linestyle='--', alpha=0.4) #[cite: 2]
    ax.legend(title="Shape") #[cite: 2]

    plt.tight_layout() #[cite: 2]
    plt.savefig("cluster_visualization_simple.png", dpi=300)
    print("Clustering visualization saved to 'cluster_visualization_simple.png'.")
    plt.show() #[cite: 2]
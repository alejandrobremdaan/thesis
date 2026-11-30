import os
from glob import glob
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# --- 1. Model Definition ---
class ShapeClusteringAutoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.encoder_fc = nn.Linear(128 * 8 * 8, latent_dim)
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8), nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid() 
        )
        
    def forward(self, x):
        conv_out = self.encoder_conv(x)
        flattened = torch.flatten(conv_out, 1)
        latent = self.encoder_fc(flattened)
        return None, latent # We only need latent for clustering

# --- 2. Dataset Definition ---
class ShapeDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = glob(os.path.join(root_dir, "*", "*.png"))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Extract true label from the folder name to evaluate clustering accuracy visually
        true_label = os.path.basename(os.path.dirname(img_path))
        
        if self.transform:
            image = self.transform(image)
            
        return image, true_label

# --- 3. Extraction & Visualization ---
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Model
    model = ShapeClusteringAutoencoder(latent_dim=16).to(DEVICE)
    model.load_state_dict(torch.load("shape_autoencoder.pth", map_location=DEVICE))
    model.eval()

    # Load Data (shuffle=False to map labels perfectly)
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = ShapeDataset(root_dir="shape_dataset", transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)

    all_latent_vectors = []
    all_true_labels = []

    print("Extracting latent vectors...")
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            _, latent = model(images)
            all_latent_vectors.append(latent.cpu().numpy())
            all_true_labels.extend(labels)

    X_latent = np.vstack(all_latent_vectors)
    
    # Apply K-Means
    print("Running K-Means...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_assignments = kmeans.fit_predict(X_latent)

    # Reduce 16D to 2D for plotting
    print("Reducing dimensions with PCA...")
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_latent)

    # Plotting
    print("Generating plot...")
    plt.figure(figsize=(10, 8))
    
    # Create a scatter plot color-coded by the TRUE shape to see if clusters naturally separated them
    unique_labels = list(set(all_true_labels))
    colors = ['#FF9999', '#66B2FF', '#99FF99']
    
    for label, color in zip(unique_labels, colors):
        idx = [i for i, l in enumerate(all_true_labels) if l == label]
        plt.scatter(X_2d[idx, 0], X_2d[idx, 1], c=color, label=label, alpha=0.6, edgecolors='w', s=50)

    plt.title("Latent Space Clusters (PCA Projection)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="True Shape")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig("cluster_visualization.png")
    print("Visualization saved as 'cluster_visualization.png'!")
    plt.show()
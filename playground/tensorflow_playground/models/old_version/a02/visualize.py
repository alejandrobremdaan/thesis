import os
from glob import glob
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# --- 1. Model Definition (5-Neuron Bottleneck) ---
class ShapeClusteringAutoencoder(nn.Module):
    def __init__(self, latent_dim=5):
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
        
        fc_out = self.decoder_fc(latent)
        reshaped = fc_out.view(-1, 128, 8, 8)
        reconstruction = self.decoder_conv(reshaped)
        
        return reconstruction, latent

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
        if self.transform:
            image = self.transform(image)
        return image

# --- 3. Visualization Logic ---
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize and load the trained model
    model = ShapeClusteringAutoencoder(latent_dim=5).to(DEVICE)
    model.load_state_dict(torch.load("shape_autoencoder.pth", map_location=DEVICE))
    model.eval()

    # Load data using the relative path
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = ShapeDataset(root_dir="../shape_dataset", transform=transform)
    
    # Shuffle=True grabs a random assortment of shapes each time the script runs
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)

    # Grab a single batch of 8 images
    images = next(iter(dataloader)).to(DEVICE)
    
    with torch.no_grad():
        reconstructed, _ = model(images)
        
    # Move tensors back to CPU and convert to numpy for plotting
    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()

    # Plot original vs reconstructed
    fig, axes = plt.subplots(nrows=2, ncols=8, figsize=(16, 4))
    fig.suptitle("Top: Original Images | Bottom: 5-Neuron Reconstructions", fontsize=16)

    for i in range(8):
        # PyTorch format is (Channel, Height, Width), Matplotlib expects (Height, Width, Channel)
        orig_img = np.transpose(images[i], (1, 2, 0))
        recon_img = np.transpose(reconstructed[i], (1, 2, 0))
        
        axes[0, i].imshow(orig_img)
        axes[0, i].axis('off')
        
        axes[1, i].imshow(recon_img)
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig("reconstruction_comparison.png")
    print("Comparison saved as 'reconstruction_comparison.png'!")
    plt.show()
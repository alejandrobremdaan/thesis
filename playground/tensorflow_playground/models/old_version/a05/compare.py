import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from train import ShapeDataset, ShapeClusteringAE 

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 5
    
    model = ShapeClusteringAE(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("shape_ae_sorted_5d_best.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = ShapeDataset(root_dir="../shape_dataset", transform=transform)
    
    # Shuffle to get a random assortment of shapes
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    images = next(iter(dataloader)).to(DEVICE)
    
    with torch.no_grad():
        reconstructed, z = model(images)
        
    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()
    
    fig, axes = plt.subplots(2, 8, figsize=(15, 4))
    plt.suptitle("Top: Original | Bottom: Reconstruction")
    
    for i in range(8):
        # Original Image
        ax_orig = axes[0, i]
        img_orig = np.transpose(images[i], (1, 2, 0))
        ax_orig.imshow(img_orig)
        ax_orig.axis('off')
        
        # Reconstructed Image
        ax_recon = axes[1, i]
        img_recon = np.transpose(reconstructed[i], (1, 2, 0))
        ax_recon.imshow(img_recon)
        ax_recon.axis('off')
        
    plt.tight_layout()
    plt.show()
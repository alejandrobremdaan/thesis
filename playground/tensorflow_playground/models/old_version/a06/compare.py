import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

# Import the new model and dataset from your training script
from supervised_debug_ae import SupervisedDebugAE, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SupervisedDebugAE().to(DEVICE)
    model.load_state_dict(torch.load("supervised_debug_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    # Update root_dir to ".." based on your folder structure
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    images, _, _ = next(iter(dataloader))
    images = images.to(DEVICE)
    
    with torch.no_grad():
        reconstructed, _, _ = model(images)
        
    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()
    
    fig, axes = plt.subplots(2, 8, figsize=(15, 4))
    plt.suptitle("Top: Original | Bottom: Supervised Reconstruction")
    
    for i in range(8):
        ax_orig = axes[0, i]
        img_orig = np.transpose(images[i], (1, 2, 0))
        ax_orig.imshow(img_orig)
        ax_orig.axis('off')
        
        ax_recon = axes[1, i]
        img_recon = np.transpose(reconstructed[i], (1, 2, 0))
        ax_recon.imshow(img_recon)
        ax_recon.axis('off')
        
    plt.tight_layout()
    plt.show()
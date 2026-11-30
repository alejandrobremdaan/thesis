import os
from glob import glob
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

class ShapeClusteringAE(nn.Module):
    def __init__(self, latent_dim=5):
        super().__init__()
        
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        
        self.fc_z = nn.Linear(128 * 8 * 8, latent_dim)
        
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
        z = self.fc_z(flattened)
        fc_out = self.decoder_fc(z)
        reshaped = fc_out.view(-1, 128, 8, 8)
        reconstruction = self.decoder_conv(reshaped)
        return reconstruction, z

def sorted_ae_loss(recon_x, x, z, target_var, lambda_var=10.0, lambda_orth=5.0):
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    
    batch_var = torch.var(z, dim=0)
    var_loss = F.mse_loss(batch_var, target_var)
    
    z_centered = z - torch.mean(z, dim=0)
    cov = torch.mm(z_centered.t(), z_centered) / (z.size(0) - 1)
    eye = torch.eye(z.size(1), device=z.device)
    off_diag_cov = cov * (1 - eye) 
    orth_loss = torch.sum(off_diag_cov ** 2)
    
    total_loss = recon_loss + (lambda_var * var_loss) + (lambda_orth * orth_loss)
    return total_loss, recon_loss.item()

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

if __name__ == "__main__":
    BATCH_SIZE = 64
    EPOCHS = 40
    LEARNING_RATE = 1e-3
    LATENT_DIM = 5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_var = torch.tensor([1.0 / (2**i) for i in range(LATENT_DIM)], device=DEVICE)

    transform = transforms.Compose([transforms.ToTensor()])
    
    # Load full dataset
    full_dataset = ShapeDataset(root_dir="../shape_dataset", transform=transform)
    
    # Define 80/20 Train/Validation Split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Use fixed generator for reproducible splits
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # Separate DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, drop_last=True)

    model = ShapeClusteringAE(latent_dim=LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training Sorted AE on {DEVICE}...")
    print(f"Train Dataset: {train_size} images | Validation Dataset: {val_size} images")
    
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0.0
        train_recon = 0.0
        
        for images in train_loader:
            images = images.to(DEVICE)
            optimizer.zero_grad()
            
            reconstructed, z = model(images)
            loss, recon_val = sorted_ae_loss(reconstructed, images, z, target_var)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_recon += recon_val
            
        avg_train_loss = train_loss / len(train_loader)
        avg_train_recon = train_recon / len(train_loader)
        
        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        val_recon = 0.0
        
        with torch.no_grad():
            for images in val_loader:
                images = images.to(DEVICE)
                reconstructed, z = model(images)
                loss, recon_val = sorted_ae_loss(reconstructed, images, z, target_var)
                
                val_loss += loss.item()
                val_recon += recon_val
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_recon = val_recon / len(val_loader)
        
        # Output Metrics
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
              f"Train Loss: {avg_train_loss:.4f} (Recon: {avg_train_recon:.4f}) | "
              f"Val Loss: {avg_val_loss:.4f} (Recon: {avg_val_recon:.4f})")
              
        # Model Checkpointing (Save Best Validation Model)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "shape_ae_sorted_5d_best.pth")
            print(f"   -> Validation loss improved. Model saved.")

    print("Training complete. Best model weights are stored in 'shape_ae_sorted_5d_best.pth'.")
import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# --- 1. Dataset Loader ---
class AnnotatedShapeDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.class_map = {"circle": 0, "square": 1, "triangle": 2}
        
        csv_path = os.path.join(root_dir, csv_file)
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filepath = os.path.join(root_dir, row['class'], row['filename'])
                # Normalize targets to [0, 1] based on 128x128 image size and 360 deg rotation
                x_norm = float(row['x']) / 128.0
                y_norm = float(row['y']) / 128.0
                scale_norm = float(row['scale']) / 128.0
                rot_norm = float(row['rotation']) / 360.0
                
                self.data.append({
                    "path": filepath,
                    "class_idx": self.class_map[row['class']],
                    "reg_targets": torch.tensor([x_norm, y_norm, scale_norm, rot_norm], dtype=torch.float32)
                })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, item["class_idx"], item["reg_targets"]

# --- 2. Orthogonal Autoencoder ---
class OrthogonalAutoencoder(nn.Module):
    def __init__(self, latent_dim=8):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 128x128x3 -> 8x8x256
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.fc_encode = nn.Linear(256 * 8 * 8, latent_dim)

        # Decoder: latent_dim -> 128x128x3
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        feat = self.encoder_conv(x)
        flat = torch.flatten(feat, 1)
        z = self.fc_encode(flat)
        return z

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 256, 8, 8)
        return self.decoder_conv(h)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

# --- 3. Orthogonal Penalty function ---
def covariance_penalty(z):
    """Computes the Frobenius norm of the off-diagonal covariance matrix elements."""
    batch_size = z.size(0)
    if batch_size == 1: 
        return torch.tensor(0.0, device=z.device)
        
    z_centered = z - z.mean(dim=0)
    cov_matrix = (z_centered.t() @ z_centered) / (batch_size - 1)
    
    # Extract off-diagonal elements
    diag = torch.diag(torch.diag(cov_matrix))
    off_diag = cov_matrix - diag
    
    # Penalize cross-correlation
    return torch.norm(off_diag, p='fro')

# --- 4. Training Loop ---
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 1e-3
    LATENT_DIM = 8
    ORTHO_WEIGHT = 5.0 # Hyperparameter to tune disentanglement strength

    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = OrthogonalAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    criterion_recon = nn.BCELoss()

    best_val_loss = float('inf')
    print(f"Training Orthogonal Autoencoder on {DEVICE}...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for images, _, _ in train_loader:
            images = images.to(DEVICE)
            optimizer.zero_grad()
            
            recons, z = model(images)
            
            l_recon = criterion_recon(recons, images)
            l_ortho = covariance_penalty(z)
            
            loss = (10.0 * l_recon) + (ORTHO_WEIGHT * l_ortho)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        val_loss, val_recon, val_ortho = 0.0, 0.0, 0.0

        with torch.no_grad():
            for images, _, _ in val_loader:
                images = images.to(DEVICE)
                recons, z = model(images)
                
                l_recon = criterion_recon(recons, images)
                l_ortho = covariance_penalty(z)
                loss = (10.0 * l_recon) + (ORTHO_WEIGHT * l_ortho)
                
                val_loss += loss.item()
                val_recon += l_recon.item()
                val_ortho += l_ortho.item()

        b = len(val_loader)
        avg_val_loss = val_loss / b
        scheduler.step(avg_val_loss)

        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"   -> (Recon: {val_recon/b:.4f} | Covariance Penalty: {val_ortho/b:.4f})")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "ortho_ae.pth")
            print("   -> Validation loss improved. Model saved to 'ortho_ae.pth'.")

    print("Training finished.")
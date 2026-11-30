import os
from glob import glob
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# --- 1. Model Definition ---
class ShapeClusteringAutoencoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.encoder_fc = nn.Linear(128 * 8 * 8, latent_dim)
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid() 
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

# --- 3. Training Setup ---
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor()
])

def train_autoencoder():
    # Dataset instantiation inside main block to prevent Windows multiprocessing issues
    dataset = ShapeDataset(root_dir="shape_dataset", transform=transform)
    # num_workers=0 is required on Windows unless dataset logic is highly protected
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = ShapeClusteringAutoencoder(latent_dim=16).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training on {DEVICE}...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for batch_idx, images in enumerate(dataloader):
            images = images.to(DEVICE)
            
            optimizer.zero_grad()
            reconstructed, latent = model(images)
            loss = criterion(reconstructed, images)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | MSE Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "shape_autoencoder.pth")
    print("Model saved to shape_autoencoder.pth")

if __name__ == "__main__":
    train_autoencoder()
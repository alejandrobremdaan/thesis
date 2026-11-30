import os
from glob import glob
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class ShapeClusteringVAE(nn.Module):
    # Latent dim is now 5
    def __init__(self, latent_dim=5):
        super().__init__()
        
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        
        self.fc_mu = nn.Linear(128 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(128 * 8 * 8, latent_dim)
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8), nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid() 
        )
        
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def forward(self, x):
        conv_out = self.encoder_conv(x)
        flattened = torch.flatten(conv_out, 1)
        
        mu = self.fc_mu(flattened)
        logvar = self.fc_logvar(flattened)
        z = self.reparameterize(mu, logvar)
        
        fc_out = self.decoder_fc(z)
        reshaped = fc_out.view(-1, 128, 8, 8)
        reconstruction = self.decoder_conv(reshaped)
        
        return reconstruction, mu, logvar, z

def vae_loss_function(recon_x, x, mu, logvar):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld_loss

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
    EPOCHS = 30
    LEARNING_RATE = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = ShapeDataset(root_dir="../shape_dataset", transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = ShapeClusteringVAE(latent_dim=5).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Training 5-Neuron VAE on {DEVICE}...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for batch_idx, images in enumerate(dataloader):
            images = images.to(DEVICE)
            optimizer.zero_grad()
            reconstructed, mu, logvar, z = model(images)
            loss = vae_loss_function(reconstructed, images, mu, logvar)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() / len(images)
            
        avg_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Total Loss: {avg_loss:.2f}")

    torch.save(model.state_dict(), "shape_vae_5d.pth")
    print("Model saved to shape_vae_5d.pth")
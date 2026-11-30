import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# Dataset definition retains the 128x128 image specs and CSV format[cite: 3]
class AnnotatedShapeDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.class_map = {"circle": 0, "square": 1, "triangle": 2} #[cite: 3]
        
        csv_path = os.path.join(root_dir, csv_file)
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filepath = os.path.join(root_dir, row['class'], row['filename'])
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

# Standard Convolutional Autoencoder with LeakyReLU
class SimpleAutoencoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, latent_dim)
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.LeakyReLU()
        )
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

        self.classifier = nn.Linear(latent_dim, 3)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        h = self.decoder_fc(z)
        h = h.view(-1, 256, 8, 8)
        return self.decoder_conv(h)

    def classify(self, z):
        return self.classifier(z)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        logits = self.classify(z)
        return recon, logits, z

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    EPOCHS = 150 # Increased epochs to observe grokking phase transitions
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-2 # Added weight decay, a common catalyst for grokking

    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleAutoencoder(latent_dim=32).to(DEVICE)
    # AdamW incorporates weight decay effectively for grokking dynamics
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    criterion_recon = nn.MSELoss() # Switched to MSE for sharper regression gradients
    criterion_cls = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    print(f"Training Simple Autoencoder on {DEVICE}...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_acc = 0.0, 0.0

        for images, true_classes, _ in train_loader:
            images, true_classes = images.to(DEVICE), true_classes.to(DEVICE)

            optimizer.zero_grad()
            recon, logits, _ = model(images)

            l_recon = criterion_recon(recon, images)
            l_cls = criterion_cls(logits, true_classes)
            loss = (10.0 * l_recon) + l_cls

            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_acc += (logits.argmax(dim=1) == true_classes).float().mean().item()

        scheduler.step()

        model.eval()
        val_loss, val_acc, val_recon_mse = 0.0, 0.0, 0.0

        with torch.no_grad():
            for images, true_classes, _ in val_loader:
                images, true_classes = images.to(DEVICE), true_classes.to(DEVICE)
                recon, logits, _ = model(images)
                
                l_recon = criterion_recon(recon, images)
                l_cls = criterion_cls(logits, true_classes)
                batch_vloss = (10.0 * l_recon) + l_cls
                
                val_loss += batch_vloss.item()
                val_recon_mse += l_recon.item()
                val_acc += (logits.argmax(dim=1) == true_classes).float().mean().item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_train_acc = train_acc / len(train_loader)
        avg_val_acc = val_acc / len(val_loader)
        avg_val_recon = val_recon_mse / len(val_loader)

        print(f"Epoch [{epoch+1:03d}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} (Acc: {avg_train_acc:.2f}) | "
              f"Val Loss: {avg_val_loss:.4f} (Acc: {avg_val_acc:.2f}, Recon MSE: {avg_val_recon:.4f})")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "simple_ae.pth")

    print("Training finished. Best weights saved to 'simple_ae.pth'.")
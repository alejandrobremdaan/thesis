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

# --- 2. Matryoshka Autoencoder ---
class MRLAutoencoder(nn.Module):
    def __init__(self, max_dim=32, mrl_dims=[2, 4, 8, 16, 32]):
        super().__init__()
        self.max_dim = max_dim
        self.mrl_dims = mrl_dims

        # Encoder: 128x128x3 -> 8x8x256
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.fc_latent = nn.Linear(256 * 8 * 8, max_dim)

        # Decoder: max_dim -> 128x128x3
        self.decoder_fc = nn.Sequential(
            nn.Linear(max_dim, 256 * 8 * 8),
            nn.ReLU()
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

        # MRL Linear Classifier Head (sliced during forward passes)
        self.classifier = nn.Linear(max_dim, 3)

    def encode(self, x):
        feat = self.encoder_conv(x)
        flat = torch.flatten(feat, 1)
        z = self.fc_latent(flat)
        return z

    def decode_dim(self, z, dim):
        """Zero-pads latent slice z[:, :dim] to max_dim and decodes."""
        batch_size = z.size(0)
        z_padded = torch.zeros(batch_size, self.max_dim, device=z.device, dtype=z.dtype)
        z_padded[:, :dim] = z[:, :dim]
        h = self.decoder_fc(z_padded)
        h = h.view(-1, 256, 8, 8)
        return self.decoder_conv(h)

    def classify_dim(self, z, dim):
        """Computes logits using sliced linear weights."""
        z_slice = z[:, :dim]
        w_slice = self.classifier.weight[:, :dim]
        return F.linear(z_slice, w_slice, self.classifier.bias)

    def forward(self, x, dim=None):
        z = self.encode(x)
        if dim is not None:
            recon = self.decode_dim(z, dim)
            logits = self.classify_dim(z, dim)
            return recon, logits, z
        
        # Return nested outputs for all MRL dimensions
        recons = {d: self.decode_dim(z, d) for d in self.mrl_dims}
        logits = {d: self.classify_dim(z, d) for d in self.mrl_dims}
        return recons, logits, z

# --- 3. Training Loop ---
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 1e-3
    MRL_DIMS = [2, 4, 8, 16, 32]

    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MRLAutoencoder(max_dim=32, mrl_dims=MRL_DIMS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    criterion_recon = nn.BCELoss()
    criterion_cls = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    print(f"Training Matryoshka Autoencoder on {DEVICE} across scales {MRL_DIMS}...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for images, true_classes, _ in train_loader:
            images = images.to(DEVICE)
            true_classes = true_classes.to(DEVICE)

            optimizer.zero_grad()
            recons, logits, _ = model(images)

            # Accumulate loss across all nested scales
            total_batch_loss = 0.0
            for d in MRL_DIMS:
                l_recon = criterion_recon(recons[d], images)
                l_cls = criterion_cls(logits[d], true_classes)
                total_batch_loss += (10.0 * l_recon) + (1.0 * l_cls)

            total_batch_loss.backward()
            optimizer.step()
            train_loss += total_batch_loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_dim_recon = {d: 0.0 for d in MRL_DIMS}

        with torch.no_grad():
            for images, true_classes, _ in val_loader:
                images = images.to(DEVICE)
                true_classes = true_classes.to(DEVICE)

                recons, logits, _ = model(images)
                batch_vloss = 0.0
                for d in MRL_DIMS:
                    l_recon = criterion_recon(recons[d], images)
                    l_cls = criterion_cls(logits[d], true_classes)
                    batch_vloss += (10.0 * l_recon) + (1.0 * l_cls)
                    val_dim_recon[d] += l_recon.item()

                val_loss += batch_vloss.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        b = len(val_loader)
        recon_breakdown = " | ".join([f"d={d}: {val_dim_recon[d]/b:.4f}" for d in MRL_DIMS])
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"   -> Val Recon MSE per dim -> [{recon_breakdown}]")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "mrl_ae.pth")
            print("   -> Validation loss improved. Model saved to 'mrl_ae.pth'.")

    print("Training finished. Weights saved to 'mrl_ae.pth'.")
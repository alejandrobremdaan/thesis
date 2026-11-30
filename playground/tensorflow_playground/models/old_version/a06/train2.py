import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

# --- 1. Dataset with Metadata Loading ---
class AnnotatedShapeDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.class_map = {"circle": 0, "square": 1, "triangle": 2}
        
        with open(os.path.join(root_dir, csv_file), 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filepath = os.path.join(root_dir, row['class'], row['filename'])
                
                # Normalize regression targets to [0, 1][cite: 13]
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

# --- 2. The Summarizer (Encoder) ---
class ShapeSummarizer(nn.Module):
    def __init__(self):
        super().__init__()
        # Expanded capacity with Batch Normalization for sharper feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),   
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),  
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),  
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(), 
        )
        
        self.flatten_dim = 256 * 8 * 8
        
        # 3 Shape classes and 4 regression variables strictly maintained[cite: 13]
        self.head_class = nn.Linear(self.flatten_dim, 3) 
        self.head_reg = nn.Linear(self.flatten_dim, 4)   

    def forward(self, x):
        feat = self.features(x)
        flat = torch.flatten(feat, 1)
        class_logits = self.head_class(flat)
        reg_vals = self.head_reg(flat)
        return class_logits, reg_vals

# --- 3. The Generator (Decoder) ---
class ExplicitGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.fc_in = nn.Sequential(
            nn.Linear(7, 256 * 8 * 8), 
            nn.ReLU()
        )
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(), 
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),  
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),  
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid() 
        )

    def forward(self, class_probs, reg_vals):
        z = torch.cat([class_probs, reg_vals], dim=1) 
        x = self.fc_in(z)
        x = x.view(-1, 256, 8, 8)
        return self.decoder_conv(x)

# --- 4. The Fused "Fake Autoencoder" ---
class SupervisedDebugAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.summarizer = ShapeSummarizer()
        self.generator = ExplicitGenerator()

    def forward(self, x):
        class_logits, reg_vals = self.summarizer(x)
        class_probs = F.softmax(class_logits, dim=1)
        reconstruction = self.generator(class_probs, reg_vals)
        return reconstruction, class_logits, reg_vals

# --- 5. Strict Joint Training Loop ---
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 1e-3

    transform = transforms.Compose([transforms.ToTensor()])
    full_dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    
    # 80/20 Train-Validation Split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SupervisedDebugAE().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    criterion_class = nn.CrossEntropyLoss()[cite: 13]
    criterion_reg = nn.MSELoss()[cite: 13]
    criterion_recon = nn.BCELoss()[cite: 13]

    print(f"Training Supervised Debug AE on {DEVICE}...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        
        for images, true_classes, true_regs in train_loader:
            images = images.to(DEVICE)
            true_classes = true_classes.to(DEVICE)
            true_regs = true_regs.to(DEVICE)
            
            optimizer.zero_grad()
            reconstructed, pred_logits, pred_regs = model(images)
            
            loss_cls = criterion_class(pred_logits, true_classes)
            loss_reg = criterion_reg(pred_regs, true_regs)
            loss_recon = criterion_recon(reconstructed, images)
            
            loss = (loss_cls * 0.1) + (loss_reg * 10.0) + (loss_recon * 10.0)[cite: 13]
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # --- Validation Phase ---
        model.eval()
        val_loss, val_recon, val_cls, val_reg = 0, 0, 0, 0
        
        with torch.no_grad():
            for images, true_classes, true_regs in val_loader:
                images = images.to(DEVICE)
                true_classes = true_classes.to(DEVICE)
                true_regs = true_regs.to(DEVICE)
                
                reconstructed, pred_logits, pred_regs = model(images)
                
                loss_cls = criterion_class(pred_logits, true_classes)
                loss_reg = criterion_reg(pred_regs, true_regs)
                loss_recon = criterion_recon(reconstructed, images)
                
                loss = (loss_cls * 0.1) + (loss_reg * 10.0) + (loss_recon * 10.0)[cite: 13]
                
                val_loss += loss.item()
                val_recon += loss_recon.item()
                val_cls += loss_cls.item()
                val_reg += loss_reg.item()
                
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        b = len(val_loader)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} "
              f"(Recon: {val_recon/b:.4f} | Class: {val_cls/b:.4f} | Reg: {val_reg/b:.4f})")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "supervised_debug_ae.pth")
            print("   -> Validation loss improved. Model saved.")

    print("Training complete. Best weights saved to 'supervised_debug_ae.pth'.")
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.decomposition import PCA

from supervised_debug_ae import SupervisedDebugAE, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SupervisedDebugAE().to(DEVICE)
    model.load_state_dict(torch.load("supervised_debug_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)

    all_reg_vectors = []
    all_true_labels = []

    print("Extracting Supervised Regression Vectors...")
    with torch.no_grad():
        for images, true_classes, _ in dataloader:
            images = images.to(DEVICE)
            _, _, pred_regs = model(images)
            all_reg_vectors.append(pred_regs.cpu().numpy())
            all_true_labels.extend(true_classes.numpy())

    X_latent = np.vstack(all_reg_vectors)
    
    print("Reducing 4D Regression features -> 2D with PCA...")
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_latent)

    plt.figure(figsize=(10, 8))
    
    class_names = {0: "circle", 1: "square", 2: "triangle"}
    colors = ['#FF9999', '#66B2FF', '#99FF99']
    
    for class_idx in [0, 1, 2]:
        idx = [i for i, l in enumerate(all_true_labels) if l == class_idx]
        plt.scatter(X_2d[idx, 0], X_2d[idx, 1], c=colors[class_idx], 
                    label=class_names[class_idx], alpha=0.6, edgecolors='w', s=50)

    plt.title("Latent Space Clusters (Supervised Regression Features)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="True Shape")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig("cluster_visualization_supervised.png")
    print("Saved as 'cluster_visualization_supervised.png'!")
    plt.show()
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

from simple_ae import SimpleAutoencoder, AnnotatedShapeDataset #[cite: 1]

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 32

    model = SimpleAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("simple_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform) #[cite: 1]
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True) #[cite: 1]
    data_iter = iter(dataloader)

    fig, (ax_orig, ax_recon) = plt.subplots(1, 2, figsize=(10, 8)) #[cite: 1]
    plt.subplots_adjust(bottom=0.48) #[cite: 1]

    ax_orig.set_title("Original Image (128x128)") #[cite: 1]
    ax_orig.axis('off') #[cite: 1]
    ax_recon.set_title("Reconstruction")
    ax_recon.axis('off') #[cite: 1]

    blank_img = np.zeros((128, 128, 3)) #[cite: 1]
    img_disp_orig = ax_orig.imshow(blank_img) #[cite: 1]
    img_disp_recon = ax_recon.imshow(blank_img) #[cite: 1]

    current_z = torch.zeros(1, LATENT_DIM, device=DEVICE)
    is_programmatic_update = False

    sliders = []
    NUM_SLIDERS = 8 # Displaying first 8 dimensions to avoid clutter[cite: 1]
    for i in range(NUM_SLIDERS):
        ax_slider = plt.axes([0.15, 0.40 - (i * 0.035), 0.55, 0.02]) #[cite: 1]
        slider = Slider(ax_slider, f"z[{i}]", -4.0, 4.0, valinit=0.0) #[cite: 1]
        sliders.append(slider)

    def trigger_reconstruction():
        with torch.no_grad():
            recon = model.decode(current_z).cpu().numpy()[0]
            recon = np.transpose(recon, (1, 2, 0))
            
            logits = model.classify(current_z)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            classes = ["Circle", "Square", "Triangle"]
            pred_str = f"Pred: {classes[np.argmax(probs)]} ({np.max(probs)*100:.1f}%)"

        img_disp_recon.set_data(recon)
        ax_recon.set_title(f"Reconstruction | {pred_str}")
        fig.canvas.draw_idle()

    def on_slider_change(val):
        global is_programmatic_update
        if is_programmatic_update:
            return
        for i in range(NUM_SLIDERS):
            current_z[0, i] = sliders[i].val
        trigger_reconstruction()

    for s in sliders:
        s.on_changed(on_slider_change)

    ax_btn = plt.axes([0.38, 0.03, 0.24, 0.05]) #[cite: 1]
    btn_load = Button(ax_btn, 'Load Random Image') #[cite: 1]

    def load_new_image(event):
        global is_programmatic_update, data_iter, current_z
        try:
            images, true_cls, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            images, true_cls, _ = next(data_iter)

        images = images.to(DEVICE)
        with torch.no_grad():
            z = model.encode(images)
            current_z.copy_(z)

        orig_np = np.transpose(images.cpu().numpy()[0], (1, 2, 0)) #[cite: 1]
        img_disp_orig.set_data(orig_np) #[cite: 1]

        is_programmatic_update = True
        z_vals = current_z[0].cpu().numpy()
        for i in range(NUM_SLIDERS):
            sliders[i].set_val(float(np.clip(z_vals[i], -4.0, 4.0)))
        is_programmatic_update = False

        trigger_reconstruction()

    btn_load.on_clicked(load_new_image) #[cite: 1]
    load_new_image(None)

    plt.show() #[cite: 1]
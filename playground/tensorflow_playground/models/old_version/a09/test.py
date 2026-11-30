import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

from mrl_ae import MRLAutoencoder, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ACTIVE_DIMS = [2, 4, 8, 16, 32]
    CURRENT_DIM = 4

    model = MRLAutoencoder(max_dim=32, mrl_dims=ACTIVE_DIMS).to(DEVICE)
    model.load_state_dict(torch.load("mrl_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    data_iter = iter(dataloader)

    fig, (ax_orig, ax_recon) = plt.subplots(1, 2, figsize=(10, 8))
    plt.subplots_adjust(bottom=0.48)

    ax_orig.set_title("Original Image (128x128)")
    ax_orig.axis('off')
    ax_recon.set_title(f"MRL Reconstruction (d={CURRENT_DIM})")
    ax_recon.axis('off')

    blank_img = np.zeros((128, 128, 3))
    img_disp_orig = ax_orig.imshow(blank_img)
    img_disp_recon = ax_recon.imshow(blank_img)

    current_z = torch.zeros(1, 32, device=DEVICE)
    is_programmatic_update = False

    # Sliders for first 8 latent coordinates
    sliders = []
    NUM_SLIDERS = 8
    for i in range(NUM_SLIDERS):
        ax_slider = plt.axes([0.15, 0.40 - (i * 0.035), 0.55, 0.02])
        slider = Slider(ax_slider, f"z[{i}]", -4.0, 4.0, valinit=0.0)
        sliders.append(slider)

    # Radio button to select truncation dimension
    ax_radio = plt.axes([0.76, 0.15, 0.18, 0.22])
    radio = RadioButtons(ax_radio, ('2', '4', '8', '16', '32'), active=1)

    def trigger_reconstruction():
        with torch.no_grad():
            recon = model.decode_dim(current_z, CURRENT_DIM).cpu().numpy()[0]
            recon = np.transpose(recon, (1, 2, 0))
            
            logits = model.classify_dim(current_z, CURRENT_DIM)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            classes = ["Circle", "Square", "Triangle"]
            pred_str = f"Pred: {classes[np.argmax(probs)]} ({np.max(probs)*100:.1f}%)"

        img_disp_recon.set_data(recon)
        ax_recon.set_title(f"MRL Recon (d={CURRENT_DIM}) | {pred_str}")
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

    def on_dimension_change(label):
        global CURRENT_DIM
        CURRENT_DIM = int(label)
        trigger_reconstruction()

    radio.on_clicked(on_dimension_change)

    # Button: Load Random Image
    ax_btn = plt.axes([0.38, 0.03, 0.24, 0.05])
    btn_load = Button(ax_btn, 'Load Random Image')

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

        orig_np = np.transpose(images.cpu().numpy()[0], (1, 2, 0))
        img_disp_orig.set_data(orig_np)

        is_programmatic_update = True
        z_vals = current_z[0].cpu().numpy()
        for i in range(NUM_SLIDERS):
            sliders[i].set_val(float(np.clip(z_vals[i], -4.0, 4.0)))
        is_programmatic_update = False

        trigger_reconstruction()

    btn_load.on_clicked(load_new_image)
    load_new_image(None)

    plt.show()
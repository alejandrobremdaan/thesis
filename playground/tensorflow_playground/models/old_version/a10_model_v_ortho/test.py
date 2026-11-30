import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

from ortho_ae import OrthogonalAutoencoder, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 8

    model = OrthogonalAutoencoder(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("ortho_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    data_iter = iter(dataloader)

    fig, (ax_orig, ax_recon) = plt.subplots(1, 2, figsize=(10, 8))
    plt.subplots_adjust(bottom=0.45)

    ax_orig.set_title("Original Image (128x128)")
    ax_orig.axis('off')
    ax_recon.set_title(f"Disentangled Recon")
    ax_recon.axis('off')

    blank_img = np.zeros((128, 128, 3))
    img_disp_orig = ax_orig.imshow(blank_img)
    img_disp_recon = ax_recon.imshow(blank_img)

    current_z = torch.zeros(1, LATENT_DIM, device=DEVICE)
    is_programmatic_update = False

    # Sliders for the orthogonal latent coordinates
    sliders = []
    for i in range(LATENT_DIM):
        ax_slider = plt.axes([0.15, 0.35 - (i * 0.04), 0.7, 0.02])
        slider = Slider(ax_slider, f"Latent z[{i}]", -5.0, 5.0, valinit=0.0)
        sliders.append(slider)

    def trigger_reconstruction():
        with torch.no_grad():
            recon = model.decode(current_z).cpu().numpy()[0]
            recon = np.transpose(recon, (1, 2, 0))
        img_disp_recon.set_data(recon)
        fig.canvas.draw_idle()

    def on_slider_change(val):
        global is_programmatic_update
        if is_programmatic_update:
            return
        for i in range(LATENT_DIM):
            current_z[0, i] = sliders[i].val
        trigger_reconstruction()

    for s in sliders:
        s.on_changed(on_slider_change)

    # Button: Load Random Image
    ax_btn = plt.axes([0.4, 0.02, 0.2, 0.05])
    btn_load = Button(ax_btn, 'Load Random Image')

    def load_new_image(event):
        global is_programmatic_update, data_iter, current_z
        try:
            images, _, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            images, _, _ = next(data_iter)

        images = images.to(DEVICE)
        with torch.no_grad():
            z = model.encode(images)
            current_z.copy_(z)

        orig_np = np.transpose(images.cpu().numpy()[0], (1, 2, 0))
        img_disp_orig.set_data(orig_np)

        is_programmatic_update = True
        z_vals = current_z[0].cpu().numpy()
        for i in range(LATENT_DIM):
            sliders[i].set_val(float(np.clip(z_vals[i], -5.0, 5.0)))
        is_programmatic_update = False

        trigger_reconstruction()

    btn_load.on_clicked(load_new_image)
    load_new_image(None)

    plt.show()
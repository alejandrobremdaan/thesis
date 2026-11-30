import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms

from supervised_debug_ae import SupervisedDebugAE, AnnotatedShapeDataset

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Full Model
    model = SupervisedDebugAE().to(DEVICE)
    model.load_state_dict(torch.load("supervised_debug_ae.pth", map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = AnnotatedShapeDataset(root_dir="../shape_dataset", csv_file="labels.csv", transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    data_iter = iter(dataloader)

    # Initialize UI
    fig, (ax_orig, ax_recon) = plt.subplots(1, 2, figsize=(10, 8))
    plt.subplots_adjust(bottom=0.45)
    
    ax_orig.set_title("Original Image")
    ax_orig.axis('off')
    ax_recon.set_title("Network Reconstruction")
    ax_recon.axis('off')

    # Placeholders for images
    blank_img = np.zeros((128, 128, 3))
    img_disp_orig = ax_orig.imshow(blank_img)
    img_disp_recon = ax_recon.imshow(blank_img)

    # UI State Flag
    is_programmatic_update = False

    # Sliders setup
    sliders = []
    labels = ["Circle Prob", "Square Prob", "Triangle Prob", "Pos X", "Pos Y", "Scale", "Rotation"]
    
    for i, label in enumerate(labels):
        ax_slider = plt.axes([0.15, 0.35 - (i * 0.04), 0.7, 0.02])
        slider = Slider(ax_slider, label, 0.0, 1.0, valinit=0.0)
        sliders.append(slider)

    def update_reconstruction(val):
        """Triggered when a slider is manually moved by the user."""
        global is_programmatic_update
        if is_programmatic_update:
            return # Prevent loop when auto-filling sliders
            
        with torch.no_grad():
            # Explicitly set dtype to float32 to match the model weights
            classes = torch.tensor([[sliders[0].val, sliders[1].val, sliders[2].val]], 
                                   dtype=torch.float32, device=DEVICE)
            regs = torch.tensor([[sliders[3].val, sliders[4].val, sliders[5].val, sliders[6].val]], 
                                dtype=torch.float32, device=DEVICE)
            
            recon = model.generator(classes, regs).cpu().numpy()[0]
            recon = np.transpose(recon, (1, 2, 0))
            
        img_disp_recon.set_data(recon)
        fig.canvas.draw_idle()

    for slider in sliders:
        slider.on_changed(update_reconstruction)

    # Button setup
    ax_btn = plt.axes([0.4, 0.02, 0.2, 0.05])
    btn_load = Button(ax_btn, 'Load Random Image')

    def load_new_image(event):
        """Pulls an image, runs the encoder, and updates the UI."""
        global is_programmatic_update, data_iter
        
        try:
            images, _, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            images, _, _ = next(data_iter)
            
        images = images.to(DEVICE)
        
        with torch.no_grad():
            reconstructed, pred_logits, pred_regs = model(images)
            pred_probs = F.softmax(pred_logits, dim=1)
            
        # Update Displays
        orig_img_np = np.transpose(images.cpu().numpy()[0], (1, 2, 0))
        recon_img_np = np.transpose(reconstructed.cpu().numpy()[0], (1, 2, 0))
        
        img_disp_orig.set_data(orig_img_np)
        img_disp_recon.set_data(recon_img_np)
        
        # Auto-fill sliders without triggering a new forward pass
        is_programmatic_update = True
        
        p = pred_probs[0].cpu().numpy()
        r = pred_regs[0].cpu().numpy()
        
        sliders[0].set_val(p[0])
        sliders[1].set_val(p[1])
        sliders[2].set_val(p[2])
        sliders[3].set_val(r[0])
        sliders[4].set_val(r[1])
        sliders[5].set_val(r[2])
        sliders[6].set_val(r[3])
        
        is_programmatic_update = False
        fig.canvas.draw_idle()

    btn_load.on_clicked(load_new_image)

    # Load initial image on startup
    load_new_image(None)

    plt.show()
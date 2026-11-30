import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
import math

# --- 1. Sorted AE Model Definition ---
class ShapeClusteringAE(nn.Module):
    def __init__(self, latent_dim=5):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc_z = nn.Linear(128 * 8 * 8, latent_dim)
        
        self.decoder_fc = nn.Sequential(nn.Linear(latent_dim, 128 * 8 * 8), nn.ReLU())
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid() 
        )
        
    def forward(self, z):
        # Decoder only for visualization
        fc_out = self.decoder_fc(z)
        reshaped = fc_out.view(-1, 128, 8, 8)
        return self.decoder_conv(reshaped)

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 5
    
    # Load Sorted AE Model
    model = ShapeClusteringAE(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("shape_ae_sorted_5d.pth", map_location=DEVICE))
    model.eval()

    current_z = torch.zeros((1, LATENT_DIM)).to(DEVICE)

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.1, bottom=0.35) 
    
    with torch.no_grad():
        initial_img = model(current_z).cpu().numpy()[0]
        initial_img = np.transpose(initial_img, (1, 2, 0))
    
    img_display = ax.imshow(initial_img)
    ax.set_title("Interactive Sorted 5-Neuron AE Decoder")
    ax.axis('off')

    sliders = []
    # Adjust slider bounds to match the learned standard deviations (sqrt of variance)
    # Variance targets were [1.0, 0.5, 0.25, 0.125, 0.0625]
    for i in range(LATENT_DIM):
        target_std = math.sqrt(1.0 / (2**i))
        bound = target_std * 3.0 # Allow +/- 3 standard deviations of movement
        
        ax_slider = plt.axes([0.15, 0.25 - (i * 0.04), 0.65, 0.02])
        slider = Slider(ax_slider, f'Neuron {i}', -bound, bound, valinit=0.0)
        sliders.append(slider)

    def update(val):
        for i, slider in enumerate(sliders):
            current_z[0, i] = slider.val
            
        with torch.no_grad():
            new_img = model(current_z).cpu().numpy()[0]
            new_img = np.transpose(new_img, (1, 2, 0))
            
        img_display.set_data(new_img)
        fig.canvas.draw_idle()

    for slider in sliders:
        slider.on_changed(update)

    print("Use the 5 dynamically-scaled sliders to interact with the sorted latent space!")
    plt.show()
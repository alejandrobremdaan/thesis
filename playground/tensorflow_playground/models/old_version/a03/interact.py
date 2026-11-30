import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

# --- 1. VAE Model Definition ---
class ShapeClusteringVAE(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(128 * 8 * 8, latent_dim)
        
        self.decoder_fc = nn.Sequential(nn.Linear(latent_dim, 128 * 8 * 8), nn.ReLU())
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid() 
        )
        
    def forward(self, z):
        # Modified to act strictly as a decoder for our interactive script
        fc_out = self.decoder_fc(z)
        reshaped = fc_out.view(-1, 128, 8, 8)
        reconstruction = self.decoder_conv(reshaped)
        return reconstruction

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 16
    
    # Load Model
    model = ShapeClusteringVAE(latent_dim=LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("shape_vae.pth", map_location=DEVICE))
    model.eval()

    # Initialize a latent vector at the exact center of the distribution (all zeros)
    current_z = torch.zeros((1, LATENT_DIM)).to(DEVICE)

    # Setup the plot
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.1, bottom=0.45) # Make room for sliders
    
    # Generate initial image
    with torch.no_grad():
        initial_img = model(current_z).cpu().numpy()[0]
        initial_img = np.transpose(initial_img, (1, 2, 0))
    
    img_display = ax.imshow(initial_img)
    ax.set_title("Interactive VAE Decoder")
    ax.axis('off')

    # Create UI Sliders for the first 8 dimensions
    sliders = []
    for i in range(8):
        ax_slider = plt.axes([0.15, 0.35 - (i * 0.04), 0.65, 0.02])
        # VAE distributions are roughly contained between -3 and 3
        slider = Slider(ax_slider, f'Neuron {i}', -3.0, 3.0, valinit=0.0)
        sliders.append(slider)

    def update(val):
        # Read all slider values and update the latent vector
        for i, slider in enumerate(sliders):
            current_z[0, i] = slider.val
            
        # Decode the new vector
        with torch.no_grad():
            new_img = model(current_z).cpu().numpy()[0]
            new_img = np.transpose(new_img, (1, 2, 0))
            
        # Update the plot
        img_display.set_data(new_img)
        fig.canvas.draw_idle()

    # Attach the update function to every slider
    for slider in sliders:
        slider.on_changed(update)

    print("Use the sliders to interact with the latent space!")
    plt.show()
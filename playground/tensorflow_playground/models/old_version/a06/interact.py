import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np

# Import ONLY the Generator since we are manually providing the latent variables
from supervised_debug_ae import ExplicitGenerator

if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    generator = ExplicitGenerator().to(DEVICE)
    # Load strictly the generator's weights from the full model state_dict
    full_state = torch.load("supervised_debug_ae.pth", map_location=DEVICE)
    gen_state = {k.replace('generator.', ''): v for k, v in full_state.items() if k.startswith('generator.')}
    generator.load_state_dict(gen_state)
    generator.eval()

    # Initial state: 100% Circle, 0% Square, 0% Triangle, Center X, Center Y, Mid Scale, 0 Rotation
    current_classes = torch.tensor([[1.0, 0.0, 0.0]]).to(DEVICE)
    current_regs = torch.tensor([[0.5, 0.5, 0.5, 0.0]]).to(DEVICE)

    fig, ax = plt.subplots(figsize=(8, 9))
    plt.subplots_adjust(left=0.2, bottom=0.45) 
    
    with torch.no_grad():
        initial_img = generator(current_classes, current_regs).cpu().numpy()[0]
        initial_img = np.transpose(initial_img, (1, 2, 0))
    
    img_display = ax.imshow(initial_img)
    ax.set_title("Interactive Supervised Generator")
    ax.axis('off')

    sliders = []
    labels = ["Circle Prob", "Square Prob", "Triangle Prob", "Pos X", "Pos Y", "Scale", "Rotation"]
    initial_vals = [1.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0]

    for i, (label, init_val) in enumerate(zip(labels, initial_vals)):
        ax_slider = plt.axes([0.25, 0.35 - (i * 0.04), 0.55, 0.02])
        # All sliders bounded strictly 0.0 to 1.0 due to our dataset normalization
        slider = Slider(ax_slider, label, 0.0, 1.0, valinit=init_val)
        sliders.append(slider)

    def update(val):
        current_classes[0, 0] = sliders[0].val
        current_classes[0, 1] = sliders[1].val
        current_classes[0, 2] = sliders[2].val
        
        current_regs[0, 0] = sliders[3].val
        current_regs[0, 1] = sliders[4].val
        current_regs[0, 2] = sliders[5].val
        current_regs[0, 3] = sliders[6].val
            
        with torch.no_grad():
            new_img = generator(current_classes, current_regs).cpu().numpy()[0]
            new_img = np.transpose(new_img, (1, 2, 0))
            
        img_display.set_data(new_img)
        fig.canvas.draw_idle()

    for slider in sliders:
        slider.on_changed(update)

    plt.show()
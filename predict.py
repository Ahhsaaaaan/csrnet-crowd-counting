import torch
from model import CSRNet
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
# Path to your downloaded weights
MODEL_PATH = 'weights.pth' 
# Path to the image you want to count
IMAGE_PATH = 'test2.jpg' 

def run_inference():
    # 1. Setup Device (GPU if available, else CPU)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running on: {device}")

    # 2. Load the Model Architecture
    model = CSRNet()
    
    # 3. Load the Weights
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        
        # Sometimes checkpoints are saved as a dict with 'state_dict' key
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
            
        model.to(device)
        model.eval() # Set to evaluation mode (important!)
        print("Weights loaded successfully.")
    else:
        print(f"Error: Weights not found at {MODEL_PATH}")
        return

    # 4. Prepare the Image
    # Standard normalization for VGG-based models (used in CSRNet)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}")
        return
        
    img_original = Image.open(IMAGE_PATH).convert('RGB')
    img_tensor = transform(img_original)
    img_tensor = img_tensor.unsqueeze(0) # Add batch dimension (1, C, H, W)
    img_tensor = img_tensor.to(device)

    # 5. Run Prediction
    with torch.no_grad(): # No need to calculate gradients for inference
        output = model(img_tensor)

    # 6. Process Result
    # The output is a density map. The sum of the map is the count.
    density_map = output.detach().cpu().numpy()[0][0]
    count = density_map.sum()

    print(f"Predicted Count: {int(count)} people")

    # 7. Save just the heatmap (no title, no colorbar, no white background)
    max_val = density_map.max()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(density_map, cmap='rainbow', vmax=max_val * 0.1)
    ax.axis('off')
    
    output_filename = IMAGE_PATH.rsplit('.', 1)[0] + '_heatmap.png'
    plt.savefig(output_filename, dpi=150, bbox_inches='tight', pad_inches=0, 
                facecolor='none', edgecolor='none', transparent=True)
    print(f"Heatmap saved to: {output_filename}")
    plt.close(fig)
    
    # Display side-by-side comparison
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(img_original)
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title(f"Density Map (Count: {int(count)})")
    plt.imshow(density_map, cmap='rainbow', vmax=max_val * 0.1)
    plt.axis('off')
    
    plt.show()

if __name__ == "__main__":
    run_inference()
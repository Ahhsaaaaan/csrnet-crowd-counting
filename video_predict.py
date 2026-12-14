import torch
from model import CSRNet
from torchvision import transforms
from PIL import Image
import os
import cv2
import numpy as np

# --- CONFIGURATION ---
MODEL_PATH = 'weights.pth'
VIDEO_PATH = 'test.mp4'  # Put your video file name here (use 0 for webcam)
OUTPUT_FILENAME = 'output_test.mp4' # Where to save the result

def load_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CSRNet().to(device)
    
    # Load weights with the fix for PyTorch 2.6+
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    
    # Handle the 'module.' prefix issue if it exists
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
        
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.eval()
    return model, device

def run_video():
    model, device = load_model()
    
    # Open Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video {VIDEO_PATH}")
        return

    # Get video properties for saving
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Save overlay video (same dimensions as original frame)
    out = cv2.VideoWriter(OUTPUT_FILENAME, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    # Standard VGG transformation
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("Processing video... Press 'q' to stop early.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Preprocess
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        # 2. Inference
        with torch.no_grad():
            output = model(img_tensor)
            
        density_map = output.detach().cpu().numpy()[0][0]
        count = int(density_map.sum())

        # 3. HIGH-CONTRAST VISUALIZATION
        # Normalize: Avoid divide by zero
        max_val = density_map.max()
        if max_val <= 0: max_val = 1 
        
        # Scale 0-1
        norm_density = density_map / max_val
        
        # GAMMA CORRECTION: This is the magic sauce.
        # Raising to power 0.5 (square root) boosts the faint/dark signals 
        # so you can see people who aren't "bright red".
        norm_density = np.power(norm_density, 0.5) 
        
        # Convert to 0-255 for color mapping
        norm_density = (norm_density * 255).astype(np.uint8)
        
        # Apply Color Map
        heatmap = cv2.applyColorMap(norm_density, cv2.COLORMAP_JET)
        
        # Resize heatmap to match original video size
        heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

        # 4. OVERLAY (Superimpose Heatmap on Video)
        # 60% Video, 40% Heatmap
        combined = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)

        # 5. Add Text
        cv2.rectangle(combined, (10, 10), (250, 60), (0, 0, 0), -1)
        cv2.putText(combined, f"Count: {count}", (20, 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Show and Save
        cv2.imshow('CSRNet Live', combined)
        out.write(combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Video saved to {OUTPUT_FILENAME}")

if __name__ == "__main__":
    run_video()
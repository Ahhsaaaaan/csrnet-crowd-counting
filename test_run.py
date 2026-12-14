import h5py
import scipy.io as io
import PIL.Image as Image
import numpy as np
from matplotlib import pyplot as plt, cm as c
from scipy.ndimage.filters import gaussian_filter 
import scipy
import torchvision.transforms.functional as F
from model import CSRNet
import torch
from torchvision import transforms

transform=transforms.Compose([
                       transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
                   ])

model = CSRNet()

# need to change this from hardcodede to choose one if not another
checkpoint = torch.load('weights.pth', map_location="mps")
model.load_state_dict(checkpoint)

img_path = "test_image.jpg"

img = transform(Image.open(img_path).convert('RGB'))
output = model(img.unsqueeze(0))
print("Predicted Count : ",int(output.detach().cpu().sum().numpy()))
temp = np.asarray(output.detach().cpu().reshape(output.detach().cpu().shape[2],output.detach().cpu().shape[3]))

# Create a figure with two subplots side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Display original image on the left
axes[0].imshow(plt.imread(img_path))
axes[0].set_title("Original Image")
axes[0].axis('off')

# Display predicted density map on the right
axes[1].imshow(temp, cmap=c.jet)
axes[1].set_title(f"Predicted Count: {int(output.detach().cpu().sum().numpy())}")
axes[1].axis('off')

plt.tight_layout()
plt.show()

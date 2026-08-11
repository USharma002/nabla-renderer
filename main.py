import os
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diff_render import load_scene_from_xml, PathTracer

# Determine device and scene file path
device = 'cuda' if torch.cuda.is_available() else 'cpu'
scene_path = os.path.join(os.path.dirname(__file__), "scenes", "box_cubes", "box_cubes.xml")
if not os.path.exists(scene_path):
    scene_path = os.path.join(os.path.dirname(__file__), "scenes", "box_cubes", "scene.xml")

# Load scene & camera
scene, cam, _ = load_scene_from_xml(scene_path, device=device)

# Initialize PathTracer
integrator = PathTracer(max_depth=4, num_samples=512)

# Render image
print("Rendering image...")
with torch.no_grad():
    img = integrator.sample(scene, cam)

img_np = (img.cpu().numpy().clip(0, 1) ** (1 / 2.2) * 255).astype("uint8")
Image.fromarray(img_np).save("test_output.png")
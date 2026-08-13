import torch
from diff_render import load_scene_from_xml, PathTracer

# Load scene and perspective camera
scene, camera, info = load_scene_from_xml("scenes/teapot/teapot.xml", device="cuda", override_res=256)

# Enable gradients for scene parameters (e.g. albedo, roughness, geometry)
mesh = scene.get_mesh("teapot")
teapot_albedo = mesh.albedo.detach().clone().requires_grad_(True)
mesh.albedo = teapot_albedo

# Initialize path tracer and define target image
integrator = PathTracer(max_depth=5, num_samples=128)
target_img = torch.zeros((256, 256, 3), device="cuda")

# Render image & propagate gradients back to scene parameters
rendered_img = integrator.sample(scene, camera)
loss = ((rendered_img - target_img) ** 2).mean()
loss.backward()

print("Albedo gradient:", teapot_albedo.grad.shape)
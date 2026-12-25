"""Loads the subset of the Mitsuba XML format that the scenes in this repository use."""
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh
from PIL import Image
from trimesh.transformations import rotation_matrix, translation_matrix

from .bsdf import BSDFType
from .camera import Camera
from .mesh import Mesh
from .scene import Scene

METALS = {'metallic', 'metal', 'conductor', 'roughconductor', 'plastic', 'roughplastic'}
MIRRORS = {'mirror', 'smoothconductor'}
GLASS = {'dielectric', 'glass', 'roughdielectric'}


# Values

def parse_numbers(text):
    return [float(x) for x in text.replace(',', ' ').split()]


def parse_vector(text):
    """Three numbers. A single number is repeated."""
    vector = parse_numbers(text)
    if len(vector) == 1:
        vector = vector * 3
    return vector


def parse_properties(elem):
    """The named values inside an element, e.g. <float name="fov" value="45"/>."""
    properties = {}
    for child in elem:
        if child.get('value') is not None:
            properties[child.get('name')] = child.get('value')
    return properties


def parse_color(elem, default):
    for child in elem:
        if child.tag in ('color', 'rgb', 'spectrum'):
            return parse_vector(child.get('value'))
    return default


# Transforms

def look_at_matrix(origin, target, up):
    """Camera-to-world matrix with the columns right, up, forward and position."""
    forward = np.subtract(target, origin)
    forward /= np.linalg.norm(forward)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    M = np.eye(4)
    M[:3, 0] = right
    M[:3, 1] = np.cross(right, forward)
    M[:3, 2] = forward
    M[:3, 3] = origin
    return M


def parse_xyz(elem, default):
    """Either value="1 2 3" or x="1" y="2" z="3"."""
    if elem.get('value'):
        return parse_vector(elem.get('value'))

    x = float(elem.get('x', default))
    y = float(elem.get('y', default))
    z = float(elem.get('z', default))
    return [x, y, z]


def parse_transform_step(elem):
    if elem.get('origin'):
        origin = parse_numbers(elem.get('origin'))
        target = parse_numbers(elem.get('target'))
        up = parse_numbers(elem.get('up'))
        return look_at_matrix(origin, target, up)

    if elem.tag == 'matrix':
        return np.reshape(parse_numbers(elem.get('value')), (4, 4))

    if elem.tag == 'translate':
        return translation_matrix(parse_xyz(elem, default=0.0))

    if elem.tag == 'scale':
        x, y, z = parse_xyz(elem, default=1.0)
        return np.diag([x, y, z, 1.0])

    if elem.tag == 'rotate':
        angle = np.radians(float(elem.get('angle')))
        axis = parse_xyz(elem, default=0.0)
        return rotation_matrix(angle, axis)

    raise ValueError(f"Unsupported transform: <{elem.tag}>")


def parse_transform(elem):
    """Combine all steps of a <transform> into one matrix."""
    M = np.eye(4)
    if elem is None:
        return M

    # The look-at can also be written on the <transform> itself
    if elem.get('origin'):
        return parse_transform_step(elem)

    for child in elem:
        M = parse_transform_step(child) @ M
    return M


# Scene objects

def parse_camera(elem, override_res, device):
    if elem is None:
        return Camera(res=override_res or 512, device=device)

    properties = parse_properties(elem)
    for film in elem.findall('film'):
        properties.update(parse_properties(film))

    if override_res:
        res = override_res
    else:
        res = int(properties.get('width', 512)), int(properties.get('height', 512))

    M = parse_transform(elem.find('transform'))
    up = M[:3, 1]
    forward = M[:3, 2]
    position = M[:3, 3]

    return Camera(
        pos=position,
        target=position + forward,
        up=up,
        fov=float(properties.get('fov', 60.0)),
        res=res,
        device=device,
    )


def parse_material(elem):
    """Material arguments for Mesh.from_trimesh."""
    if elem is None:
        return {}

    properties = parse_properties(elem)
    bsdf_type = elem.get('type', 'diffuse').lower()

    if bsdf_type in METALS:
        roughness = properties.get('roughness') or properties.get('alpha') or 0.08
        return {
            'bsdf_type': BSDFType.METALLIC,
            'albedo': parse_color(elem, default=[0.85, 0.85, 0.9]),
            'roughness': float(roughness),
        }

    if bsdf_type in MIRRORS:
        return {
            'bsdf_type': BSDFType.METALLIC,
            'albedo': parse_color(elem, default=[1.0, 1.0, 1.0]),
            'roughness': 0.0,
        }

    if bsdf_type in GLASS:
        ior = properties.get('int_ior') or properties.get('ior') or 1.5
        return {
            'bsdf_type': BSDFType.DIELECTRIC,
            'albedo': [1.0, 1.0, 1.0],
            'ior': float(ior),
        }

    return {
        'bsdf_type': BSDFType.DIFFUSE,
        'albedo': parse_color(elem, default=[0.8, 0.8, 0.8]),
    }


def parse_images(elem, folder, device):
    """Load the texture and normal map of a BSDF, if it has any."""
    if elem is None:
        return {}

    properties = parse_properties(elem)
    for texture in elem.findall('texture'):
        name = texture.get('name', 'texture')
        properties[name] = parse_properties(texture)['filename']

    texture = properties.get('texture') or properties.get('filename')
    normal_map = properties.get('normal') or properties.get('normalmap')

    images = {}
    if texture:
        images['texture'] = load_image(os.path.join(folder, texture), device)
    if normal_map:
        images['normal_map'] = load_image(os.path.join(folder, normal_map), device)
    return images


def load_image(path, device):
    image = np.array(Image.open(path).convert('RGB'))
    return torch.from_numpy(image).float().to(device) / 255.0


def parse_mesh(elem, shared_bsdfs, folder, device):
    # Load the geometry
    path = os.path.join(folder, parse_properties(elem)['filename'])
    geometry = trimesh.load(path, force='mesh', process=False)
    geometry.apply_transform(parse_transform(elem.find('transform')))
    trimesh.repair.fix_winding(geometry)

    # The BSDF is defined here, or shared and referenced by its id
    ref = elem.find('ref')
    if ref is not None:
        bsdf = shared_bsdfs[ref.get('id')]
    else:
        bsdf = elem.find('bsdf')

    material = parse_material(bsdf)
    material.update(parse_images(bsdf, folder, device))

    emitter = elem.find('emitter')
    if emitter is not None:
        material['emission'] = parse_color(emitter, default=[10.0, 10.0, 10.0])

    return Mesh.from_trimesh(geometry, device, **material)


def parse_info(root):
    """Suggested integrator and sample count of the scene."""
    info = {'integrator': 'path', 'sample_count': 128}

    integrator = root.find('integrator')
    if integrator is not None:
        info['integrator'] = integrator.get('type')

    sampler = root.find('sampler')
    if sampler is not None:
        info['sample_count'] = int(parse_properties(sampler).get('sampleCount', 128))

    return info


def load_scene_from_xml(xml_path, device='cuda', override_res=None):
    """Returns the scene, the camera and an info dictionary."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    folder = os.path.dirname(os.path.abspath(xml_path))
    root = ET.parse(xml_path).getroot()

    shared_bsdfs = {}
    for bsdf in root.findall('bsdf'):
        shared_bsdfs[bsdf.get('id')] = bsdf

    scene = Scene()
    for elem in root.findall('mesh') + root.findall('shape'):
        name = elem.get('id') or elem.get('name')
        scene.add_mesh(parse_mesh(elem, shared_bsdfs, folder, device), name)

    camera_elem = root.find('camera')
    if camera_elem is None:
        camera_elem = root.find('sensor')
    camera = parse_camera(camera_elem, override_res, device)

    return scene, camera, parse_info(root)

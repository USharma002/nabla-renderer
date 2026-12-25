# Scene loading

## Description

`load_scene_from_xml` reads scenes in a subset of the [Mitsuba XML format](https://mitsuba.readthedocs.io/en/stable/src/key_topics/scene_format.html):

```python
scene, camera, info = load_scene_from_xml("scenes/teapot/teapot.xml", override_res=256)
```

`override_res` replaces the resolution: a number for a square image, or `(width, height)`. `info` holds the integrator and sample count named in the file.

```xml
<scene>
    <camera type="perspective">
        <float name="fov" value="35"/>
        <integer name="width" value="512"/>
        <integer name="height" value="512"/>
        <transform name="toWorld">
            <lookat origin="0, 1.3, 4.8" target="0, 0, 0" up="0, 1, 0"/>
        </transform>
    </camera>

    <mesh id="teapot" type="ply">
        <string name="filename" value="teapot.ply"/>
        <transform name="toWorld">
            <scale value="0.22"/>
            <rotate x="1" angle="-90"/>
            <translate value="0, 0, 2"/>
        </transform>
        <bsdf type="metallic">
            <color name="albedo" value="0.95 0.95 0.98"/>
            <float name="roughness" value="0.13"/>
        </bsdf>
    </mesh>

    <mesh id="light" type="ply">
        <string name="filename" value="light.ply"/>
        <emitter type="area">
            <color name="radiance" value="15 15 15"/>
        </emitter>
    </mesh>
</scene>
```

The `id` of a mesh becomes the first part of its [parameter names](parameters.md), such as `teapot.albedo`.

## Elements

| Element | Meaning |
|---|---|
| `camera`, `sensor` | `fov` (vertical, in degrees), `width` and `height` |
| `mesh`, `shape` | An OBJ or PLY file, relative to the scene |
| `transform` | `translate`, `rotate`, `scale`, `matrix` and `lookat`, applied from top to bottom |
| `bsdf` | A material: inside a mesh, or at the top level with an `id` |
| `ref` | Uses the material with that `id` |
| `emitter` | Makes the mesh a light that emits from both sides |

## Materials

| XML type | Becomes | Parameters |
|---|---|---|
| `diffuse` | [Diffuse](../bsdfs/diffuse.md) | Colour |
| `metallic`, `conductor`, `roughconductor`, `plastic` | [Metallic](../bsdfs/metallic.md) | Colour, `roughness` |
| `mirror` | [Metallic](../bsdfs/metallic.md) with roughness 0 | Colour |
| `dielectric`, `glass` | [Dielectric](../bsdfs/dielectric.md) | `ior` |

A `color` element sets the colour. A `string` named `texture` or `normal` inside a `bsdf` gives the file of a [texture or normal map](textures.md).

!!! note
    Scenes made for Mitsuba can look different: unknown materials become diffuse, and `alpha` is read as `roughness`.

## Reference

`diff_render/scene_parser.py` · API: [`load_scene_from_xml`](../api/scene.md#api-load_scene_from_xml)

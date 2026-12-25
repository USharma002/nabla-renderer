import math
import os

def write_ply(filename, vertices, normals, faces):
    """Write an ASCII PLY file with positions, normals, and triangular faces."""
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("comment Generated Nabla 3D Mesh\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float nx\n")
        f.write("property float ny\n")
        f.write("property float nz\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v, n in zip(vertices, normals):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

def normalize(v):
    l = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if l < 1e-9:
        return (0.0, 1.0, 0.0)
    return (v[0]/l, v[1]/l, v[2]/l)

def cross(a, b):
    return (
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    )

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def quad_ccw(p0, p1, p2, p3):
    """Generates two CCW triangles for a planar quad [p0, p1, p2, p3]."""
    return [(p0, p1, p2), (p0, p2, p3)]

def build_mesh(raw_faces):
    """
    Given a list of triangles [(p0, p1, p2), ...],
    computes vertex positions, face normals, and triangle indices.
    """
    vertices = []
    normals = []
    faces = []
    
    for tri in raw_faces:
        p0, p1, p2 = tri
        fn = normalize(cross(sub(p1, p0), sub(p2, p0)))
        
        idx = len(vertices)
        vertices.extend([p0, p1, p2])
        normals.extend([fn, fn, fn])
        faces.append([idx, idx+1, idx+2])
        
    return vertices, normals, faces

def create_metal_nabla():
    """
    Builds a precision 3D inverted triangle Nabla symbol with an open through-hole.
    """
    # Outer inverted triangle (X, Y)
    otl = (-1.45, 1.25)  # Top Left
    otr = ( 1.45, 1.25)  # Top Right
    ob  = ( 0.00, -1.30) # Bottom Tip
    
    # Inner inverted triangle (the through-hole)
    itl = (-0.88, 0.78)  # Inner Top Left
    itr = ( 0.88, 0.78)  # Inner Top Right
    ib  = ( 0.00, -0.68) # Inner Bottom Tip
    
    zo = 0.22  # Half-depth
    
    # Front vertices (z = +zo)
    p_otl_f = (otl[0], otl[1], zo)
    p_otr_f = (otr[0], otr[1], zo)
    p_ob_f  = (ob[0],  ob[1],  zo)
    p_itl_f = (itl[0], itl[1], zo)
    p_itr_f = (itr[0], itr[1], zo)
    p_ib_f  = (ib[0],  ib[1],  zo)

    # Back vertices (z = -zo)
    p_otl_b = (otl[0], otl[1], -zo)
    p_otr_b = (otr[0], otr[1], -zo)
    p_ob_b  = (ob[0],  ob[1],  -zo)
    p_itl_b = (itl[0], itl[1], -zo)
    p_itr_b = (itr[0], itr[1], -zo)
    p_ib_b  = (ib[0],  ib[1],  -zo)
    
    raw_tris = []
    
    # 1. Front face triangular frame (+Z)
    raw_tris.extend(quad_ccw(p_otl_f, p_itl_f, p_itr_f, p_otr_f))
    raw_tris.extend(quad_ccw(p_otr_f, p_itr_f, p_ib_f,  p_ob_f))
    raw_tris.extend(quad_ccw(p_ob_f,  p_ib_f,  p_itl_f, p_otl_f))

    # 2. Back face triangular frame (-Z)
    raw_tris.extend(quad_ccw(p_otr_b, p_itr_b, p_itl_b, p_otl_b))
    raw_tris.extend(quad_ccw(p_ob_b,  p_ib_b,  p_itr_b, p_otr_b))
    raw_tris.extend(quad_ccw(p_otl_b, p_itl_b, p_ib_b,  p_ob_b))

    # 3. Outer perimeter boundary walls
    raw_tris.extend(quad_ccw(p_otl_f, p_otr_f, p_otr_b, p_otl_b))  # Top outer wall (+Y)
    raw_tris.extend(quad_ccw(p_otr_f, p_ob_f,  p_ob_b,  p_otr_b))  # Right outer sloping wall
    raw_tris.extend(quad_ccw(p_ob_f,  p_otl_f, p_otl_b, p_ob_b))   # Left outer sloping wall

    # 4. Inner hole perimeter walls (open through-hole)
    raw_tris.extend(quad_ccw(p_itl_f, p_itl_b, p_itr_b, p_itr_f))  # Inner top ceiling (-Y)
    raw_tris.extend(quad_ccw(p_itr_f, p_itr_b, p_ib_b,  p_ib_f))   # Inner right wall
    raw_tris.extend(quad_ccw(p_ib_f,  p_ib_b,  p_itl_b, p_itl_f))  # Inner left wall
    
    return build_mesh(raw_tris)

def create_plane(size=60.0, y=-1.30):
    """Creates a large quad ground plane."""
    s = size / 2.0
    p0 = (-s, y,  s)
    p1 = ( s, y,  s)
    p2 = ( s, y, -s)
    p3 = (-s, y, -s)
    raw_tris = quad_ccw(p0, p1, p2, p3)
    return build_mesh(raw_tris)

def create_backdrop(w=60.0, h=35.0, z=-10.0, y_bottom=-1.30):
    """Creates a vertical studio wall backdrop behind the scene facing +Z."""
    hw = w / 2.0
    p0 = (-hw, y_bottom, z)
    p1 = ( hw, y_bottom, z)
    p2 = ( hw, y_bottom + h, z)
    p3 = (-hw, y_bottom + h, z)
    raw_tris = quad_ccw(p0, p1, p2, p3)
    return build_mesh(raw_tris)

def create_softbox_light(w=1.2, h=1.2):
    """Creates a compact square softbox light panel at z=0 facing +Z."""
    hw, hh = w / 2.0, h / 2.0
    p0 = (-hw, -hh, 0.0)
    p1 = ( hw, -hh, 0.0)
    p2 = ( hw,  hh, 0.0)
    p3 = (-hw,  hh, 0.0)
    raw_tris = quad_ccw(p0, p1, p2, p3)
    return build_mesh(raw_tris)

def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(out_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Metallic Nabla Sign with Hole
    v, n, f = create_metal_nabla()
    write_ply(os.path.join(models_dir, "nabla_metal.ply"), v, n, f)
    print(f"Generated Metallic Nabla (with hole): {len(v)} vertices, {len(f)} triangles")
    
    # 2. Studio Floor
    v, n, f = create_plane(size=60.0, y=-1.30)
    write_ply(os.path.join(out_dir, "floor.ply"), v, n, f)
    print(f"Generated Studio Floor: {len(v)} vertices, {len(f)} triangles")
    
    # 3. Studio Backdrop Wall
    v, n, f = create_backdrop(w=60.0, h=35.0, z=-10.0, y_bottom=-1.30)
    write_ply(os.path.join(out_dir, "backdrop.ply"), v, n, f)
    print(f"Generated Studio Backdrop: {len(v)} vertices, {len(f)} triangles")
    
    # 4. Softbox Lights
    v, n, f = create_softbox_light(w=1.2, h=1.2)
    write_ply(os.path.join(out_dir, "light.ply"), v, n, f)
    print(f"Generated Softbox Light: {len(v)} vertices, {len(f)} triangles")

if __name__ == "__main__":
    main()

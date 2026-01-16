"""
Generate Example PLY Files for 3D Gaussian Splatting

This script creates simple test scenes (sphere, cube, multiple shapes) and saves them
as PLY files that can be loaded by the realistic rendering pipeline.

The generated PLY files contain:
- Positions (x, y, z)
- Colors (red, green, blue) in [0, 255] range
- Optional: scales, rotations, opacities for full Gaussian parameters

Usage:
    python generate_example_ply.py
    
This will create:
    - example_sphere.ply: Single red sphere
    - example_cube.ply: Single blue cube
    - example_scene.ply: Multiple colored shapes (demo scene)
"""

import numpy as np
import os


def write_ply_file(filepath, positions, colors, scales=None, rotations=None, opacities=None):
    """
    Write point cloud data to PLY file.
    
    Args:
        filepath: Output PLY file path
        positions: (N, 3) array of 3D positions
        colors: (N, 3) array of RGB colors in [0, 1] range
        scales: Optional (N, 3) array of scale parameters
        rotations: Optional (N, 4) array of quaternions [qr, qi, qj, qk]
        opacities: Optional (N,) array of opacity values in [0, 1]
    """
    num_points = len(positions)
    
    # Convert colors from [0, 1] to [0, 255]
    colors_uint8 = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8)
    
    # Determine which properties to include
    has_scales = scales is not None
    has_rotations = rotations is not None
    has_opacities = opacities is not None
    
    # Write PLY file
    with open(filepath, 'w') as f:
        # Write header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {num_points}\n")
        
        # Position properties
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        
        # Color properties
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        
        # Optional Gaussian parameters
        if has_scales:
            f.write("property float scale_0\n")
            f.write("property float scale_1\n")
            f.write("property float scale_2\n")
        
        if has_rotations:
            f.write("property float rot_0\n")
            f.write("property float rot_1\n")
            f.write("property float rot_2\n")
            f.write("property float rot_3\n")
        
        if has_opacities:
            f.write("property float opacity\n")
        
        f.write("end_header\n")
        
        # Write vertex data
        for i in range(num_points):
            # Position
            f.write(f"{positions[i, 0]:.6f} {positions[i, 1]:.6f} {positions[i, 2]:.6f} ")
            
            # Color
            f.write(f"{colors_uint8[i, 0]} {colors_uint8[i, 1]} {colors_uint8[i, 2]}")
            
            # Optional parameters
            if has_scales:
                f.write(f" {scales[i, 0]:.6f} {scales[i, 1]:.6f} {scales[i, 2]:.6f}")
            
            if has_rotations:
                f.write(f" {rotations[i, 0]:.6f} {rotations[i, 1]:.6f} {rotations[i, 2]:.6f} {rotations[i, 3]:.6f}")
            
            if has_opacities:
                f.write(f" {opacities[i]:.6f}")
            
            f.write("\n")
    
    print(f"Created {filepath} with {num_points} points")


def generate_sphere_points(center, radius, num_points, color):
    """
    Generate points on a sphere surface.
    
    Args:
        center: (3,) center position
        radius: sphere radius
        num_points: number of points to generate
        color: (3,) RGB color in [0, 1]
    
    Returns:
        positions: (N, 3) positions
        colors: (N, 3) colors
    """
    # Generate points using Fibonacci sphere algorithm for even distribution
    positions = []
    
    phi = np.pi * (3.0 - np.sqrt(5.0))  # Golden angle in radians
    
    for i in range(num_points):
        y = 1 - (i / float(num_points - 1)) * 2  # y goes from 1 to -1
        radius_at_y = np.sqrt(1 - y * y)  # radius at y
        
        theta = phi * i  # golden angle increment
        
        x = np.cos(theta) * radius_at_y
        z = np.sin(theta) * radius_at_y
        
        # Scale by radius and translate to center
        point = np.array([x, y, z]) * radius + center
        positions.append(point)
    
    positions = np.array(positions)
    colors = np.tile(color, (num_points, 1))
    
    return positions, colors


def generate_cube_points(center, size, num_points, color):
    """
    Generate points on a cube surface.
    
    Args:
        center: (3,) center position
        size: cube side length
        num_points: number of points to generate
        color: (3,) RGB color in [0, 1]
    
    Returns:
        positions: (N, 3) positions
        colors: (N, 3) colors
    """
    positions = []
    half_size = size / 2.0
    
    # Distribute points across 6 faces
    points_per_face = num_points // 6
    
    # Face normals and offsets
    faces = [
        ([1, 0, 0], half_size),   # +X face
        ([-1, 0, 0], half_size),  # -X face
        ([0, 1, 0], half_size),   # +Y face
        ([0, -1, 0], half_size),  # -Y face
        ([0, 0, 1], half_size),   # +Z face
        ([0, 0, -1], half_size),  # -Z face
    ]
    
    for normal, offset in faces:
        normal = np.array(normal)
        
        # Generate random points on this face
        for _ in range(points_per_face):
            # Generate random point in [-half_size, half_size] square
            u = np.random.uniform(-half_size, half_size)
            v = np.random.uniform(-half_size, half_size)
            
            # Map to face based on normal direction
            if normal[0] != 0:  # X face
                point = np.array([normal[0] * offset, u, v])
            elif normal[1] != 0:  # Y face
                point = np.array([u, normal[1] * offset, v])
            else:  # Z face
                point = np.array([u, v, normal[2] * offset])
            
            # Translate to center
            point += center
            positions.append(point)
    
    positions = np.array(positions)
    colors = np.tile(color, (len(positions), 1))
    
    return positions, colors


def main():
    """Generate example PLY files."""
    print("Generating example PLY files...")
    print()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # ===================================================================
    # Example 1: Single Sphere
    # ===================================================================
    print("1. Generating sphere...")
    sphere_positions, sphere_colors = generate_sphere_points(
        center=np.array([0.0, 0.0, 0.0]),
        radius=1.0,
        num_points=500,
        color=np.array([1.0, 0.0, 0.0])  # Red
    )
    
    write_ply_file(
        "example_sphere.ply",
        sphere_positions,
        sphere_colors
    )
    
    # ===================================================================
    # Example 2: Single Cube
    # ===================================================================
    print("2. Generating cube...")
    cube_positions, cube_colors = generate_cube_points(
        center=np.array([0.0, 0.0, 0.0]),
        size=2.0,
        num_points=600,
        color=np.array([0.0, 0.0, 1.0])  # Blue
    )
    
    write_ply_file(
        "example_cube.ply",
        cube_positions,
        cube_colors
    )
    
    # ===================================================================
    # Example 3: Multi-Shape Scene
    # ===================================================================
    print("3. Generating multi-shape scene...")
    
    # Red sphere (left)
    sphere1_pos, sphere1_col = generate_sphere_points(
        center=np.array([-2.0, 0.0, 0.0]),
        radius=0.8,
        num_points=300,
        color=np.array([1.0, 0.0, 0.0])  # Red
    )
    
    # Blue cube (right)
    cube_pos, cube_col = generate_cube_points(
        center=np.array([2.0, 0.0, 0.0]),
        size=1.5,
        num_points=300,
        color=np.array([0.0, 0.0, 1.0])  # Blue
    )
    
    # Green sphere (top)
    sphere2_pos, sphere2_col = generate_sphere_points(
        center=np.array([0.0, 1.5, 0.0]),
        radius=0.6,
        num_points=200,
        color=np.array([0.0, 1.0, 0.0])  # Green
    )
    
    # Yellow sphere (bottom)
    sphere3_pos, sphere3_col = generate_sphere_points(
        center=np.array([0.0, -1.5, 0.0]),
        radius=0.5,
        num_points=150,
        color=np.array([1.0, 1.0, 0.0])  # Yellow
    )
    
    # Combine all shapes
    scene_positions = np.vstack([sphere1_pos, cube_pos, sphere2_pos, sphere3_pos])
    scene_colors = np.vstack([sphere1_col, cube_col, sphere2_col, sphere3_col])
    
    write_ply_file(
        "example_scene.ply",
        scene_positions,
        scene_colors
    )
    
    # ===================================================================
    # Example 4: Scene with Full Gaussian Parameters
    # ===================================================================
    print("4. Generating scene with full Gaussian parameters...")
    
    # Use the multi-shape scene but add Gaussian parameters
    num_points = len(scene_positions)
    
    # Generate scales based on local density (simplified)
    # In practice, these would be computed from nearest neighbors
    scales = np.random.uniform(0.05, 0.15, (num_points, 3))
    
    # Identity rotations (no rotation)
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (num_points, 1))
    
    # High opacity for visibility
    opacities = np.full(num_points, 0.9)
    
    write_ply_file(
        "example_scene_full.ply",
        scene_positions,
        scene_colors,
        scales=scales,
        rotations=rotations,
        opacities=opacities
    )
    
    print()
    print("="*70)
    print("Example PLY files generated successfully!")
    print("="*70)
    print()
    print("Files created:")
    print("  - example_sphere.ply: Single red sphere (500 points)")
    print("  - example_cube.ply: Single blue cube (600 points)")
    print("  - example_scene.ply: Multi-shape scene (950 points)")
    print("  - example_scene_full.ply: Scene with full Gaussian parameters (950 points)")
    print()
    print("Usage:")
    print("  python main.py --render-mode realistic --ply-file example_sphere.ply")
    print("  python main.py --render-mode realistic --ply-file example_scene.ply")
    print()


if __name__ == "__main__":
    main()

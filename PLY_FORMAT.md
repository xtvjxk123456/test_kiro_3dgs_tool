# PLY File Format for 3D Gaussian Splatting

This document explains the PLY (Polygon File Format) structure used for storing 3D Gaussian Splatting data.

## Overview

PLY is a simple, flexible format for storing 3D data. Our implementation supports both:
1. **Basic point clouds**: Positions and colors only
2. **Full Gaussian parameters**: Positions, colors, scales, rotations, opacities, and spherical harmonics

## File Structure

A PLY file consists of two parts:

### 1. Header (ASCII)

```
ply
format ascii 1.0
element vertex <count>
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
[optional properties...]
end_header
```

### 2. Data (ASCII or Binary)

```
<x> <y> <z> <red> <green> <blue> [optional values...]
<x> <y> <z> <red> <green> <blue> [optional values...]
...
```

## Property Types

### Required Properties

These properties must be present in all PLY files:

| Property | Type | Range | Description |
|----------|------|-------|-------------|
| `x` | float | any | X coordinate of point position |
| `y` | float | any | Y coordinate of point position |
| `z` | float | any | Z coordinate of point position |
| `red` | uchar | 0-255 | Red color component |
| `green` | uchar | 0-255 | Green color component |
| `blue` | uchar | 0-255 | Blue color component |

### Optional Properties (Basic Gaussian Parameters)

| Property | Type | Range | Description |
|----------|------|-------|-------------|
| `scale_0` | float | > 0 | Scale along first principal axis |
| `scale_1` | float | > 0 | Scale along second principal axis |
| `scale_2` | float | > 0 | Scale along third principal axis |
| `rot_0` | float | any | Quaternion real part (qr) |
| `rot_1` | float | any | Quaternion i component (qi) |
| `rot_2` | float | any | Quaternion j component (qj) |
| `rot_3` | float | any | Quaternion k component (qk) |
| `opacity` | float | 0-1 | Opacity/alpha value |

**Note**: Quaternions should be normalized: `sqrt(qr² + qi² + qj² + qk²) = 1`

### Optional Properties (Spherical Harmonics)

For view-dependent colors, spherical harmonics coefficients can be stored:

#### Degree 0 (Constant Color)
| Property | Type | Description |
|----------|------|-------------|
| `f_dc_0` | float | SH coefficient for red channel |
| `f_dc_1` | float | SH coefficient for green channel |
| `f_dc_2` | float | SH coefficient for blue channel |

#### Degree 1 (Linear Variation)
| Property | Type | Description |
|----------|------|-------------|
| `f_rest_0` to `f_rest_8` | float | 9 additional SH coefficients (3 per channel) |

**Note**: Higher degrees (2, 3, etc.) follow similar patterns with more coefficients.

### Optional Properties (Normals)

| Property | Type | Range | Description |
|----------|------|-------|-------------|
| `nx` | float | -1 to 1 | Normal vector X component |
| `ny` | float | -1 to 1 | Normal vector Y component |
| `nz` | float | -1 to 1 | Normal vector Z component |

**Note**: Normals should be normalized: `sqrt(nx² + ny² + nz²) = 1`

## Example Files

### Example 1: Basic Point Cloud

```ply
ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
0.0 0.0 0.0 255 0 0
1.0 0.0 0.0 0 255 0
0.0 1.0 0.0 0 0 255
```

This defines 3 points:
- Red point at origin (0, 0, 0)
- Green point at (1, 0, 0)
- Blue point at (0, 1, 0)

### Example 2: Full Gaussian Parameters

```ply
ply
format ascii 1.0
element vertex 2
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float opacity
end_header
0.0 0.0 0.0 255 0 0 0.1 0.1 0.1 1.0 0.0 0.0 0.0 0.9
1.0 0.0 0.0 0 255 0 0.15 0.15 0.15 1.0 0.0 0.0 0.0 0.8
```

This defines 2 Gaussians:
- Red Gaussian at origin with scale 0.1, identity rotation, opacity 0.9
- Green Gaussian at (1, 0, 0) with scale 0.15, identity rotation, opacity 0.8

### Example 3: With Spherical Harmonics (Degree 0)

```ply
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float opacity
end_header
0.0 0.0 0.0 0.5 0.3 0.2 0.1 0.1 0.1 1.0 0.0 0.0 0.0 0.9
```

This defines 1 Gaussian with:
- Position at origin
- SH degree 0 coefficients (constant color)
- Scale 0.1 (isotropic)
- Identity rotation
- Opacity 0.9

## Loading Behavior

### Automatic Initialization

When loading a basic point cloud (positions and colors only), the system automatically initializes:

1. **Scales**: Computed from local point density using k-nearest neighbors
   - Ensures appropriate Gaussian size for smooth rendering
   - Typically 0.5-1.0 times the mean distance to 3 nearest neighbors

2. **Rotations**: Identity quaternion `[1, 0, 0, 0]`
   - No rotation (axis-aligned Gaussians)

3. **Opacities**: Default value of 0.9
   - High opacity for visibility
   - Can be adjusted based on scene requirements

### Property Priority

When multiple color representations are present:
1. **Spherical harmonics** (if present) take precedence
2. **RGB colors** used as fallback

## Coordinate System

- **Right-handed coordinate system**
- **Y-axis**: Up direction (default)
- **Z-axis**: Forward direction (camera looks along -Z)
- **X-axis**: Right direction

## Units

- **Positions**: Arbitrary units (typically meters or scene-relative)
- **Colors**: RGB in range [0, 255] (converted to [0, 1] internally)
- **Scales**: Same units as positions
- **Rotations**: Normalized quaternions (unit length)
- **Opacities**: Range [0, 1] where 0=transparent, 1=opaque

## Generating Example Files

Use the provided script to generate example PLY files:

```bash
python generate_example_ply.py
```

This creates:
- `example_sphere.ply`: Single red sphere (500 points)
- `example_cube.ply`: Single blue cube (600 points)
- `example_scene.ply`: Multi-shape scene (950 points)
- `example_scene_full.ply`: Scene with full Gaussian parameters

## Loading PLY Files

### Command Line

```bash
# Load and render a PLY file
python main.py --render-mode realistic --ply-file example_scene.ply

# With custom resolution
python main.py --render-mode realistic --ply-file example_scene.ply --width 1920 --height 1080

# Save output
python main.py --render-mode realistic --ply-file example_scene.ply --output rendered.png
```

### Python API

```python
from ply_loader import PLYLoader

# Load PLY file
loader = PLYLoader()
ply_data = loader.load("example_scene.ply")

# Access loaded data
positions = ply_data['positions']  # (N, 3)
colors = ply_data.get('colors')    # (N, 3) or None
scales = ply_data.get('scales')    # (N, 3) or None
rotations = ply_data.get('rotations')  # (N, 4) or None
opacities = ply_data.get('opacities')  # (N,) or None

# Initialize Gaussians
if 'scales' in ply_data and 'rotations' in ply_data:
    # Full Gaussian parameters available
    gaussians = create_gaussians_from_full_params(ply_data)
else:
    # Initialize from basic point cloud
    gaussians = loader.initialize_gaussians_from_point_cloud(
        positions=ply_data['positions'],
        colors=ply_data.get('colors')
    )
```

## Common Issues

### Issue 1: File Not Found
**Error**: `FileNotFoundError: PLY file not found`
**Solution**: Check file path is correct and file exists

### Issue 2: Invalid Format
**Error**: `ValueError: File is not a valid PLY file`
**Solution**: Ensure file starts with `ply` header and has `end_header` line

### Issue 3: Missing Properties
**Error**: `ValueError: PLY file missing required position coordinates`
**Solution**: Ensure file has `x`, `y`, `z` properties in header

### Issue 4: Negative Scales
**Warning**: Scales automatically converted to positive values
**Solution**: Ensure scale values are positive in source data

### Issue 5: Unnormalized Quaternions
**Warning**: Quaternions automatically normalized
**Solution**: Ensure quaternions have unit length in source data

## References

- [PLY File Format Specification](http://paulbourke.net/dataformats/ply/)
- [3D Gaussian Splatting Paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [Spherical Harmonics for Rendering](https://www.ppsloan.org/publications/StupidSH36.pdf)

## Tools

### Viewing PLY Files

- **MeshLab**: Free 3D mesh viewer/editor
- **CloudCompare**: Point cloud processing software
- **Blender**: 3D modeling software (import PLY addon)

### Creating PLY Files

- **Python**: Use `plyfile` library or custom scripts
- **C++**: Use `tinyply` or `happly` libraries
- **MATLAB**: Built-in `pcwrite` function

### Converting Formats

```python
# Convert XYZ to PLY
import numpy as np

# Load XYZ file (x y z r g b format)
data = np.loadtxt("points.xyz")
positions = data[:, :3]
colors = data[:, 3:6] / 255.0  # Normalize to [0, 1]

# Save as PLY
from generate_example_ply import write_ply_file
write_ply_file("output.ply", positions, colors)
```

## Best Practices

1. **Use ASCII format** for debugging and small files
2. **Use binary format** for large files (faster loading)
3. **Normalize quaternions** before saving
4. **Ensure positive scales** to avoid rendering issues
5. **Include opacity** for semi-transparent effects
6. **Use spherical harmonics** for view-dependent appearance
7. **Validate files** before rendering (check header and data consistency)
8. **Document coordinate system** in comments or separate file
9. **Include scale reference** (e.g., "1 unit = 1 meter")
10. **Test with simple scenes** before complex data

## Future Extensions

Potential additions to the format:
- **Anisotropic scales**: Different scales per axis (already supported)
- **Higher SH degrees**: Degree 2, 3 for more complex lighting
- **Semantic labels**: Object/part labels for segmentation
- **Temporal data**: Time-varying Gaussians for dynamic scenes
- **Confidence values**: Uncertainty estimates for each Gaussian
- **Metadata**: Camera parameters, scene bounds, etc.

"""
Verification script for core rendering functionality.
This script demonstrates that all core components work together.
"""

import numpy as np
from gaussian_model import Gaussian3D
from camera import Camera
from rasterizer import GaussianRasterizer
from tile_renderer import TileBasedRenderer
import matplotlib.pyplot as plt

def verify_core_rendering():
    """Verify that core rendering functionality works end-to-end."""
    
    print("=" * 60)
    print("Core Rendering Functionality Verification")
    print("=" * 60)
    print()
    
    # 1. Create test scene
    print("1. Creating test scene...")
    gaussians = []
    
    # Red Gaussian at center
    gaussians.append(Gaussian3D(
        position=np.array([0.0, 0.0, 0.0]),
        scale=np.array([0.5, 0.5, 0.5]),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        color=np.array([1.0, 0.0, 0.0]),
        opacity=0.8
    ))
    
    # Green Gaussian to the left
    gaussians.append(Gaussian3D(
        position=np.array([-1.0, 0.0, 0.0]),
        scale=np.array([0.3, 0.3, 0.3]),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        color=np.array([0.0, 1.0, 0.0]),
        opacity=0.9
    ))
    
    # Blue Gaussian to the right
    gaussians.append(Gaussian3D(
        position=np.array([1.0, 0.0, 0.0]),
        scale=np.array([0.3, 0.3, 0.3]),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        color=np.array([0.0, 0.0, 1.0]),
        opacity=0.9
    ))
    
    print(f"   Created {len(gaussians)} Gaussians")
    print()
    
    # 2. Set up camera
    print("2. Setting up camera...")
    camera = Camera(
        position=np.array([0.0, 0.0, 3.0]),
        target=np.array([0.0, 0.0, 0.0]),
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=4/3
    )
    print(f"   Camera position: {camera.position}")
    print(f"   Camera target: {camera.target}")
    print(f"   FOV: {camera.fov}°")
    print()
    
    # 3. Test rasterizer
    print("3. Testing rasterizer...")
    rasterizer = GaussianRasterizer(camera, 400, 300)
    
    # Project first Gaussian
    projected = rasterizer.project_gaussian_to_2d(gaussians[0])
    print(f"   Projected Gaussian center: {projected['center_2d']}")
    print(f"   Depth: {projected['depth']:.2f}")
    print(f"   Valid: {projected['valid']}")
    print()
    
    # 4. Test tile-based renderer
    print("4. Testing tile-based renderer...")
    renderer = TileBasedRenderer(400, 300, tile_size=16)
    
    # Render with culling
    print("   Rendering with culling enabled...")
    image_culled = renderer.render(gaussians, camera, enable_culling=True)
    print(f"   Output shape: {image_culled.shape}")
    print(f"   Value range: [{image_culled.min():.3f}, {image_culled.max():.3f}]")
    print()
    
    # Render without culling
    print("   Rendering with culling disabled...")
    image_no_cull = renderer.render(gaussians, camera, enable_culling=False)
    print(f"   Output shape: {image_no_cull.shape}")
    print(f"   Value range: [{image_no_cull.min():.3f}, {image_no_cull.max():.3f}]")
    print()
    
    # 5. Verify output properties
    print("5. Verifying output properties...")
    checks = []
    
    # Check shape
    checks.append(("Image shape is (300, 400, 3)", image_culled.shape == (300, 400, 3)))
    
    # Check value range
    checks.append(("All values in [0, 1]", 
                   np.all(image_culled >= 0) and np.all(image_culled <= 1)))
    
    # Check no NaN or Inf
    checks.append(("No NaN values", not np.any(np.isnan(image_culled))))
    checks.append(("No Inf values", not np.any(np.isinf(image_culled))))
    
    # Check that image has content (not all black)
    checks.append(("Image has content", np.max(image_culled) > 0.1))
    
    # Check that culled and non-culled are similar (since no Gaussians should be culled)
    diff = np.abs(image_culled - image_no_cull).mean()
    checks.append(("Culled and non-culled similar", diff < 0.01))
    
    for check_name, passed in checks:
        status = "✓" if passed else "✗"
        print(f"   {status} {check_name}")
    
    all_passed = all(passed for _, passed in checks)
    print()
    
    # 6. Save visualization
    print("6. Saving visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(image_culled)
    axes[0].set_title("With Culling")
    axes[0].axis('off')
    
    axes[1].imshow(image_no_cull)
    axes[1].set_title("Without Culling")
    axes[1].axis('off')
    
    plt.tight_layout()
    output_path = "verify_core_rendering_output.png"
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"   Saved to: {output_path}")
    print()
    
    # 7. Summary
    print("=" * 60)
    if all_passed:
        print("✓ All core rendering functionality verified successfully!")
    else:
        print("✗ Some checks failed - see details above")
    print("=" * 60)
    
    return all_passed

if __name__ == "__main__":
    success = verify_core_rendering()
    exit(0 if success else 1)

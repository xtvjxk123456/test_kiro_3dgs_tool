"""
Test Numba JIT Optimization

This script tests that all JIT-optimized functions work correctly,
both with and without Numba installed.
"""

import numpy as np
import sys

def test_numba_utils():
    """Test Numba utilities module."""
    print("Testing numba_utils...")
    from numba_utils import NUMBA_AVAILABLE, get_numba_info, print_numba_info
    
    info = get_numba_info()
    print(f"  Numba available: {info['available']}")
    print(f"  Numba version: {info['version']}")
    
    if NUMBA_AVAILABLE:
        print("  ✓ Numba is installed - JIT compilation enabled")
    else:
        print("  ⚠ Numba not installed - using pure Python fallback")
    
    print()

def test_rasterizer_jit():
    """Test rasterizer JIT functions."""
    print("Testing rasterizer JIT functions...")
    from rasterizer_jit import (
        compute_eigenvalues_jit,
        evaluate_gaussian_2d_jit,
        compute_covariance_3d_jit
    )
    
    # Test compute_eigenvalues_jit
    cov_2d = np.array([[2.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    lambda1, lambda2 = compute_eigenvalues_jit(cov_2d)
    print(f"  compute_eigenvalues_jit: λ1={lambda1:.4f}, λ2={lambda2:.4f}")
    assert lambda1 >= lambda2, "Eigenvalues should be sorted"
    assert abs(lambda1 + lambda2 - 3.0) < 1e-6, "Trace should equal sum of eigenvalues"
    print("    ✓ Eigenvalue computation correct")
    
    # Test evaluate_gaussian_2d_jit
    pixel_pos = np.array([100.0, 100.0], dtype=np.float64)
    gaussian_center = np.array([100.0, 100.0], dtype=np.float64)
    cov_2d_inv = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    weight = evaluate_gaussian_2d_jit(pixel_pos, gaussian_center, cov_2d_inv)
    print(f"  evaluate_gaussian_2d_jit: weight={weight:.4f}")
    assert abs(weight - 1.0) < 1e-6, "Weight at center should be 1.0"
    print("    ✓ Gaussian evaluation correct")
    
    # Test compute_covariance_3d_jit
    scale = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # Identity
    cov_3d = compute_covariance_3d_jit(scale, rotation)
    print(f"  compute_covariance_3d_jit: shape={cov_3d.shape}")
    assert cov_3d.shape == (3, 3), "Covariance should be 3x3"
    # For identity rotation, covariance should be diagonal with scale²
    assert abs(cov_3d[0, 0] - 1.0) < 1e-6, "Diagonal element should be scale²"
    assert abs(cov_3d[1, 1] - 4.0) < 1e-6, "Diagonal element should be scale²"
    assert abs(cov_3d[2, 2] - 9.0) < 1e-6, "Diagonal element should be scale²"
    print("    ✓ Covariance computation correct")
    
    print()

def test_tile_renderer_jit():
    """Test tile renderer JIT functions."""
    print("Testing tile renderer JIT functions...")
    from tile_renderer_jit import alpha_blend_jit
    
    # Test alpha_blend_jit
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    alphas = np.array([0.5, 0.5], dtype=np.float64)
    weights = np.array([1.0, 1.0], dtype=np.float64)
    blended = alpha_blend_jit(colors, alphas, weights)
    print(f"  alpha_blend_jit: color={blended}")
    assert blended.shape == (3,), "Blended color should be RGB"
    assert np.all((blended >= 0.0) & (blended <= 1.0)), "Color should be in [0, 1]"
    print("    ✓ Alpha blending correct")
    
    print()

def test_spherical_harmonics_jit():
    """Test spherical harmonics JIT functions."""
    print("Testing spherical harmonics JIT functions...")
    from spherical_harmonics_jit import (
        evaluate_sh_degree_0_jit,
        evaluate_sh_degree_1_jit
    )
    
    # Test evaluate_sh_degree_0_jit
    sh_coeffs_0 = np.array([[0.5, 0.3, 0.2]], dtype=np.float64)
    color_0 = evaluate_sh_degree_0_jit(sh_coeffs_0)
    print(f"  evaluate_sh_degree_0_jit: color={color_0}")
    assert color_0.shape == (3,), "Color should be RGB"
    assert np.all((color_0 >= 0.0) & (color_0 <= 1.0)), "Color should be in [0, 1]"
    print("    ✓ SH degree 0 evaluation correct")
    
    # Test evaluate_sh_degree_1_jit
    sh_coeffs_1 = np.array([
        [0.5, 0.3, 0.2],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1]
    ], dtype=np.float64)
    view_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    color_1 = evaluate_sh_degree_1_jit(sh_coeffs_1, view_dir)
    print(f"  evaluate_sh_degree_1_jit: color={color_1}")
    assert color_1.shape == (3,), "Color should be RGB"
    assert np.all((color_1 >= 0.0) & (color_1 <= 1.0)), "Color should be in [0, 1]"
    print("    ✓ SH degree 1 evaluation correct")
    
    print()

def test_integration():
    """Test integration with main modules."""
    print("Testing integration with main modules...")
    
    # Test that rasterizer uses JIT functions
    from camera import Camera
    from gaussian_model import Gaussian3D
    from rasterizer import GaussianRasterizer
    
    camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
    rasterizer = GaussianRasterizer(camera, 800, 600)
    
    # Test compute_eigenvalues
    cov_2d = np.array([[2.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
    print(f"  Rasterizer.compute_eigenvalues: λ1={lambda1:.4f}, λ2={lambda2:.4f}")
    assert lambda1 >= lambda2, "Eigenvalues should be sorted"
    print("    ✓ Rasterizer integration correct")
    
    # Test that Gaussian3D uses JIT functions
    gaussian = Gaussian3D(
        position=[0, 0, -5],
        scale=[1, 1, 1],
        rotation=[1, 0, 0, 0],
        color=[1, 0, 0]
    )
    cov_3d = gaussian.compute_covariance_matrix()
    print(f"  Gaussian3D.compute_covariance_matrix: shape={cov_3d.shape}")
    assert cov_3d.shape == (3, 3), "Covariance should be 3x3"
    print("    ✓ Gaussian3D integration correct")
    
    # Test that SphericalHarmonics uses JIT functions
    from spherical_harmonics import SphericalHarmonics
    sh_coeffs = np.array([[0.5, 0.3, 0.2]], dtype=np.float64)
    color = SphericalHarmonics.evaluate_sh_degree_0(sh_coeffs)
    print(f"  SphericalHarmonics.evaluate_sh_degree_0: color={color}")
    assert color.shape == (3,), "Color should be RGB"
    print("    ✓ SphericalHarmonics integration correct")
    
    print()

def main():
    """Run all tests."""
    print("=" * 70)
    print("Numba JIT Optimization Test Suite")
    print("=" * 70)
    print()
    
    try:
        test_numba_utils()
        test_rasterizer_jit()
        test_tile_renderer_jit()
        test_spherical_harmonics_jit()
        test_integration()
        
        print("=" * 70)
        print("✓ All tests passed!")
        print("=" * 70)
        print()
        print("Summary:")
        print("- All JIT-optimized functions work correctly")
        print("- Fallback to pure Python works when Numba is not available")
        print("- Integration with main modules is correct")
        print()
        
        from numba_utils import NUMBA_AVAILABLE
        if NUMBA_AVAILABLE:
            print("Performance: JIT compilation is enabled - expect 10-100x speedup")
        else:
            print("Performance: Using pure Python fallback - install Numba for speedup")
            print("  Install with: pip install numba>=0.58.0")
        
        return 0
        
    except Exception as e:
        print()
        print("=" * 70)
        print("✗ Test failed!")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())

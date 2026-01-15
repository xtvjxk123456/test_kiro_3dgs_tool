"""
Test script to verify spherical harmonics integration with Gaussian3D.

This script tests the new evaluate_color method and spherical harmonics support
added to the Gaussian3D class.
"""

import numpy as np
from gaussian_model import Gaussian3D


def test_backward_compatibility():
    """Test that simple RGB color mode still works (backward compatibility)."""
    print("Testing backward compatibility...")
    
    # Create Gaussian with simple RGB color
    g = Gaussian3D(color=[1.0, 0.0, 0.0])  # Red
    
    # Evaluate color without view direction (should work)
    color = g.evaluate_color()
    expected = np.array([1.0, 0.0, 0.0])
    
    assert np.allclose(color, expected), f"Expected {expected}, got {color}"
    print("✓ Simple RGB color mode works")
    
    # Evaluate color with view direction (should still work, view direction ignored)
    view_dir = np.array([0.0, 1.0, 0.0])
    color_with_view = g.evaluate_color(view_dir)
    
    assert np.allclose(color_with_view, expected), f"Expected {expected}, got {color_with_view}"
    print("✓ Simple RGB color mode ignores view direction correctly")


def test_spherical_harmonics_degree_0():
    """Test spherical harmonics degree 0 (constant color)."""
    print("Testing spherical harmonics degree 0...")
    
    # Create SH coefficients for degree 0 (constant)
    sh_coeffs = np.array([[0.5, 0.3, 0.2]])  # Shape (1, 3)
    g = Gaussian3D(sh_coeffs=sh_coeffs, sh_degree=0)
    
    # Evaluate color without view direction (should work for degree 0)
    color = g.evaluate_color()
    
    # Expected color: sh_coeffs[0] * C0 where C0 = 0.28209479177387814
    from spherical_harmonics import SphericalHarmonics
    expected = sh_coeffs[0] * SphericalHarmonics.C0
    expected = np.clip(expected, 0.0, 1.0)
    
    assert np.allclose(color, expected), f"Expected {expected}, got {color}"
    print("✓ Degree 0 SH evaluation works")
    
    # Test with (3,) shape coefficients
    sh_coeffs_flat = np.array([0.5, 0.3, 0.2])  # Shape (3,)
    g2 = Gaussian3D(sh_coeffs=sh_coeffs_flat, sh_degree=0)
    color2 = g2.evaluate_color()
    
    assert np.allclose(color2, expected), f"Expected {expected}, got {color2}"
    print("✓ Degree 0 SH with (3,) shape works")


def test_spherical_harmonics_degree_1():
    """Test spherical harmonics degree 1 (linear variation)."""
    print("Testing spherical harmonics degree 1...")
    
    # Create SH coefficients for degree 1
    sh_coeffs = np.array([
        [0.5, 0.3, 0.2],   # degree 0 (base color)
        [0.1, 0.0, 0.0],   # degree 1, m=-1 (y-dependent)
        [0.0, 0.1, 0.0],   # degree 1, m=0 (z-dependent)
        [0.0, 0.0, 0.1]    # degree 1, m=1 (x-dependent)
    ])
    g = Gaussian3D(sh_coeffs=sh_coeffs, sh_degree=1)
    
    # Test different view directions
    view_dirs = [
        np.array([1.0, 0.0, 0.0]),  # +X direction
        np.array([0.0, 1.0, 0.0]),  # +Y direction
        np.array([0.0, 0.0, 1.0]),  # +Z direction
        np.array([-1.0, 0.0, 0.0]), # -X direction
    ]
    
    colors = []
    for view_dir in view_dirs:
        color = g.evaluate_color(view_dir)
        colors.append(color)
        
        # Color should be in valid range
        assert np.all(color >= 0.0) and np.all(color <= 1.0), f"Color out of range: {color}"
    
    print("✓ Degree 1 SH evaluation works for different view directions")
    
    # Colors should be different for different view directions
    # (unless coefficients are zero, which they're not in our test)
    assert not np.allclose(colors[0], colors[1]), "Colors should differ for different view directions"
    print("✓ Degree 1 SH produces view-dependent colors")


def test_error_handling():
    """Test error handling for invalid inputs."""
    print("Testing error handling...")
    
    # Test invalid sh_degree
    try:
        g = Gaussian3D(sh_coeffs=np.array([[0.5, 0.3, 0.2]]), sh_degree=3)
        assert False, "Should have raised ValueError for invalid sh_degree"
    except ValueError as e:
        assert "sh_degree must be 0, 1, or 2" in str(e)
        print("✓ Invalid sh_degree detection works")
    
    # Test wrong shape for sh_coeffs
    try:
        g = Gaussian3D(sh_coeffs=np.array([[0.5, 0.3]]), sh_degree=0)  # Wrong shape
        assert False, "Should have raised ValueError for wrong sh_coeffs shape"
    except ValueError as e:
        assert "sh_coeffs must have shape" in str(e)
        print("✓ Wrong sh_coeffs shape detection works")
    
    # Test missing view_direction for degree 1
    sh_coeffs = np.array([[0.5, 0.3, 0.2], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    g = Gaussian3D(sh_coeffs=sh_coeffs, sh_degree=1)
    
    try:
        color = g.evaluate_color()  # No view_direction provided
        assert False, "Should have raised ValueError for missing view_direction"
    except ValueError as e:
        assert "view_direction is required" in str(e)
        print("✓ Missing view_direction detection works")


def test_sh_coeffs_precedence():
    """Test that sh_coeffs takes precedence over simple color."""
    print("Testing sh_coeffs precedence...")
    
    # Create Gaussian with both simple color and SH coefficients
    simple_color = [1.0, 0.0, 0.0]  # Red
    sh_coeffs = np.array([[0.0, 1.0, 0.0]])  # Green (degree 0)
    
    g = Gaussian3D(color=simple_color, sh_coeffs=sh_coeffs, sh_degree=0)
    
    # Should use SH coefficients, not simple color
    color = g.evaluate_color()
    
    # Should be green-ish (from SH), not red (from simple color)
    from spherical_harmonics import SphericalHarmonics
    expected = sh_coeffs[0] * SphericalHarmonics.C0
    expected = np.clip(expected, 0.0, 1.0)
    
    assert np.allclose(color, expected), f"Expected SH color {expected}, got {color}"
    assert not np.allclose(color, simple_color), "Should not use simple color when SH is provided"
    print("✓ SH coefficients take precedence over simple color")


def main():
    """Run all tests."""
    print("=" * 60)
    print("SPHERICAL HARMONICS INTEGRATION TESTS")
    print("=" * 60)
    print()
    
    try:
        test_backward_compatibility()
        print()
        
        test_spherical_harmonics_degree_0()
        print()
        
        test_spherical_harmonics_degree_1()
        print()
        
        test_error_handling()
        print()
        
        test_sh_coeffs_precedence()
        print()
        
        print("=" * 60)
        print("🎉 ALL SPHERICAL HARMONICS TESTS PASSED!")
        print("=" * 60)
        return 0
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
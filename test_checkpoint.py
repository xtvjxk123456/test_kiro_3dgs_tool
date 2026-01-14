"""
Checkpoint Test Suite

This script tests all implemented functionality up to checkpoint 4.
Tests cover:
- Task 1: Project structure and core interfaces
- Task 2.1: Gaussian3D data structure and initialization
- Task 2.3: Covariance matrix computation
- Task 2.5: Gaussian function evaluation
- Task 3.1: GaussianPointCloud basic operations
- Task 3.3: Geometric shape generation
"""

import numpy as np
import sys

# Import our modules
from gaussian_model import Gaussian3D
from point_cloud import GaussianPointCloud


def test_gaussian_initialization():
    """Test Gaussian3D initialization with various parameters."""
    print("Testing Gaussian3D initialization...")
    
    # Test default initialization
    g1 = Gaussian3D()
    assert g1.position.shape == (3,), "Position should have shape (3,)"
    assert g1.scale.shape == (3,), "Scale should have shape (3,)"
    assert g1.rotation.shape == (4,), "Rotation should have shape (4,)"
    assert g1.color.shape == (3,), "Color should have shape (3,)"
    assert 0 <= g1.opacity <= 1, "Opacity should be in [0, 1]"
    print("✓ Default initialization works")
    
    # Test custom initialization
    g2 = Gaussian3D(
        position=[1, 2, 3],
        scale=[0.5, 0.5, 0.5],
        rotation=[1, 0, 0, 0],
        color=[1, 0, 0],
        opacity=0.8
    )
    assert np.allclose(g2.position, [1, 2, 3]), "Position not set correctly"
    assert np.allclose(g2.scale, [0.5, 0.5, 0.5]), "Scale not set correctly"
    assert np.allclose(g2.color, [1, 0, 0]), "Color not set correctly"
    assert g2.opacity == 0.8, "Opacity not set correctly"
    print("✓ Custom initialization works")
    
    # Test color clipping
    g3 = Gaussian3D(color=[1.5, -0.5, 0.5])
    assert np.all(g3.color >= 0) and np.all(g3.color <= 1), "Color should be clipped to [0, 1]"
    print("✓ Color clipping works")
    
    # Test opacity clipping
    g4 = Gaussian3D(opacity=1.5)
    assert g4.opacity == 1.0, "Opacity should be clipped to 1.0"
    g5 = Gaussian3D(opacity=-0.5)
    assert g5.opacity == 0.0, "Opacity should be clipped to 0.0"
    print("✓ Opacity clipping works")
    
    # Test invalid scale (should raise ValueError)
    try:
        g_invalid = Gaussian3D(scale=[0, 1, 1])
        assert False, "Should have raised ValueError for zero scale"
    except ValueError:
        print("✓ Invalid scale detection works")
    
    print("✅ Gaussian initialization tests passed!\n")


def test_covariance_matrix():
    """Test covariance matrix computation."""
    print("Testing covariance matrix computation...")
    
    # Test identity rotation and unit scale
    g1 = Gaussian3D(
        position=[0, 0, 0],
        scale=[1, 1, 1],
        rotation=[1, 0, 0, 0]  # Identity quaternion
    )
    cov1 = g1.compute_covariance_matrix()
    expected1 = np.eye(3)
    assert np.allclose(cov1, expected1, atol=1e-10), "Identity rotation and unit scale should give identity matrix"
    print("✓ Identity rotation and unit scale works")
    
    # Test diagonal scaling
    g2 = Gaussian3D(
        position=[0, 0, 0],
        scale=[2, 3, 4],
        rotation=[1, 0, 0, 0]  # Identity rotation
    )
    cov2 = g2.compute_covariance_matrix()
    expected2 = np.diag([4, 9, 16])  # scale^2
    assert np.allclose(cov2, expected2, atol=1e-10), "Diagonal scaling should give diagonal covariance"
    print("✓ Diagonal scaling works")
    
    # Test symmetry
    g3 = Gaussian3D(
        position=[0, 0, 0],
        scale=[1, 2, 3],
        rotation=[0.7071, 0.7071, 0, 0]  # 90 degree rotation around X axis
    )
    cov3 = g3.compute_covariance_matrix()
    assert np.allclose(cov3, cov3.T, atol=1e-10), "Covariance matrix should be symmetric"
    print("✓ Covariance matrix symmetry works")
    
    # Test positive definiteness (all eigenvalues should be positive)
    eigenvalues = np.linalg.eigvals(cov3)
    assert np.all(eigenvalues > 0), "Covariance matrix should be positive definite"
    print("✓ Covariance matrix is positive definite")
    
    print("✅ Covariance matrix tests passed!\n")


def test_gaussian_evaluation():
    """Test Gaussian function evaluation."""
    print("Testing Gaussian function evaluation...")
    
    # Test evaluation at mean (should be close to 1)
    g1 = Gaussian3D(
        position=[1, 2, 3],
        scale=[1, 1, 1],
        rotation=[1, 0, 0, 0]
    )
    value_at_mean = g1.evaluate([1, 2, 3])
    assert 0.99 < value_at_mean <= 1.0, f"Value at mean should be close to 1, got {value_at_mean}"
    print("✓ Evaluation at mean works")
    
    # Test value range [0, 1]
    test_points = [
        [0, 0, 0],
        [1, 2, 3],
        [5, 5, 5],
        [-10, -10, -10]
    ]
    for point in test_points:
        value = g1.evaluate(point)
        assert 0 <= value <= 1, f"Value should be in [0, 1], got {value} at point {point}"
    print("✓ Value range [0, 1] is maintained")
    
    # Test decay with distance
    g2 = Gaussian3D(position=[0, 0, 0], scale=[1, 1, 1])
    value_near = g2.evaluate([0.1, 0, 0])
    value_far = g2.evaluate([5, 0, 0])
    assert value_near > value_far, "Gaussian should decay with distance"
    print("✓ Gaussian decays with distance")
    
    # Test anisotropic scaling
    g3 = Gaussian3D(
        position=[0, 0, 0],
        scale=[1, 2, 3],  # Different scales in each direction
        rotation=[1, 0, 0, 0]
    )
    # Moving along X should decay faster than along Z (smaller scale = faster decay)
    value_x = g3.evaluate([1, 0, 0])
    value_z = g3.evaluate([0, 0, 1])
    assert value_x < value_z, "Anisotropic scaling should affect decay rate differently in each direction"
    print("✓ Anisotropic scaling works")
    
    print("✅ Gaussian evaluation tests passed!\n")


def test_point_cloud_operations():
    """Test GaussianPointCloud basic operations."""
    print("Testing GaussianPointCloud operations...")
    
    # Test initialization
    pc = GaussianPointCloud()
    assert pc.num_points == 0, "New point cloud should be empty"
    print("✓ Initialization works")
    
    # Test adding Gaussians
    g1 = Gaussian3D(position=[0, 0, 0])
    g2 = Gaussian3D(position=[1, 1, 1])
    pc.add_gaussian(g1)
    assert pc.num_points == 1, "Should have 1 Gaussian after adding"
    pc.add_gaussian(g2)
    assert pc.num_points == 2, "Should have 2 Gaussians after adding"
    print("✓ Adding Gaussians works")
    
    # Test get_positions
    positions = pc.get_positions()
    assert positions.shape == (2, 3), "Positions should have shape (2, 3)"
    assert np.allclose(positions[0], [0, 0, 0]), "First position incorrect"
    assert np.allclose(positions[1], [1, 1, 1]), "Second position incorrect"
    print("✓ get_positions() works")
    
    # Test get_colors
    colors = pc.get_colors()
    assert colors.shape == (2, 3), "Colors should have shape (2, 3)"
    print("✓ get_colors() works")
    
    # Test removing Gaussians
    pc.remove_gaussian(0)
    assert pc.num_points == 1, "Should have 1 Gaussian after removing"
    positions_after = pc.get_positions()
    assert np.allclose(positions_after[0], [1, 1, 1]), "Remaining Gaussian should be the second one"
    print("✓ Removing Gaussians works")
    
    # Test invalid removal
    try:
        pc.remove_gaussian(10)
        assert False, "Should have raised IndexError"
    except IndexError:
        print("✓ Invalid removal detection works")
    
    print("✅ Point cloud operations tests passed!\n")


def test_sphere_creation():
    """Test sphere creation."""
    print("Testing sphere creation...")
    
    pc = GaussianPointCloud()
    center = [0, 0, 0]
    radius = 2.0
    num_points = 100
    color = [1, 0, 0]
    
    pc.create_sphere(center, radius, num_points, color)
    
    # Check number of points
    assert pc.num_points == num_points, f"Should have {num_points} points, got {pc.num_points}"
    print("✓ Correct number of points generated")
    
    # Check that points are roughly on the sphere surface
    positions = pc.get_positions()
    center_array = np.array(center)
    distances = np.linalg.norm(positions - center_array, axis=1)
    # Points should be at radius distance (with some tolerance for numerical precision)
    assert np.allclose(distances, radius, atol=0.1), "Points should be on sphere surface"
    print("✓ Points are on sphere surface")
    
    # Check colors
    colors = pc.get_colors()
    assert np.allclose(colors[0], color), "Colors should match input color"
    print("✓ Colors are correct")
    
    # Test invalid parameters
    pc2 = GaussianPointCloud()
    try:
        pc2.create_sphere([0, 0, 0], -1, 10, [1, 0, 0])
        assert False, "Should have raised ValueError for negative radius"
    except ValueError:
        print("✓ Invalid radius detection works")
    
    try:
        pc2.create_sphere([0, 0, 0], 1, 0, [1, 0, 0])
        assert False, "Should have raised ValueError for zero points"
    except ValueError:
        print("✓ Invalid num_points detection works")
    
    print("✅ Sphere creation tests passed!\n")


def test_cube_creation():
    """Test cube creation."""
    print("Testing cube creation...")
    
    pc = GaussianPointCloud()
    center = [0, 0, 0]
    size = 4.0
    num_points = 100
    color = [0, 1, 0]
    
    pc.create_cube(center, size, num_points, color)
    
    # Check number of points
    assert pc.num_points == num_points, f"Should have {num_points} points, got {pc.num_points}"
    print("✓ Correct number of points generated")
    
    # Check that points are within the cube bounds
    positions = pc.get_positions()
    center_array = np.array(center)
    half_size = size / 2.0
    
    # All points should be within [center - half_size, center + half_size] in each dimension
    for i in range(3):
        assert np.all(positions[:, i] >= center_array[i] - half_size), f"Points exceed lower bound in dimension {i}"
        assert np.all(positions[:, i] <= center_array[i] + half_size), f"Points exceed upper bound in dimension {i}"
    print("✓ Points are within cube bounds")
    
    # Check colors
    colors = pc.get_colors()
    assert np.allclose(colors[0], color), "Colors should match input color"
    print("✓ Colors are correct")
    
    print("✅ Cube creation tests passed!\n")


def test_empty_point_cloud():
    """Test operations on empty point cloud."""
    print("Testing empty point cloud...")
    
    pc = GaussianPointCloud()
    
    # Test get_positions on empty cloud
    positions = pc.get_positions()
    assert positions.shape == (0, 3), "Empty cloud should return (0, 3) array"
    print("✓ get_positions() on empty cloud works")
    
    # Test get_colors on empty cloud
    colors = pc.get_colors()
    assert colors.shape == (0, 3), "Empty cloud should return (0, 3) array"
    print("✓ get_colors() on empty cloud works")
    
    print("✅ Empty point cloud tests passed!\n")


def main():
    """Run all tests."""
    print("=" * 50)
    print("CHECKPOINT 4: Running All Tests")
    print("=" * 50)
    print()
    
    try:
        test_gaussian_initialization()
        test_covariance_matrix()
        test_gaussian_evaluation()
        test_point_cloud_operations()
        test_sphere_creation()
        test_cube_creation()
        test_empty_point_cloud()
        
        print("=" * 50)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 50)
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
    sys.exit(main())

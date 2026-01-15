"""
Rasterizer Module

This module implements the core Gaussian splatting rasterization algorithm.
It handles the projection of 3D Gaussians to 2D image space, including:
- 3D to 2D covariance projection
- Eigenvalue computation for influence radius
- 2D Gaussian evaluation

The rasterizer is the heart of the rendering pipeline, transforming 3D Gaussian
primitives into 2D splats that can be rendered to pixels.

Mathematical Background:
-----------------------
The rasterizer implements EWA (Elliptical Weighted Average) splatting, which
projects 3D Gaussian ellipsoids onto the 2D image plane while preserving their
shape characteristics through covariance matrix transformation.

Key operations:
1. Transform 3D Gaussian to view space
2. Compute Jacobian of perspective projection
3. Project 3D covariance to 2D: Σ' = J W Σ W^T J^T
4. Compute eigenvalues for influence radius
5. Evaluate 2D Gaussian at pixel positions

References:
-----------
- "3D Gaussian Splatting for Real-Time Radiance Field Rendering", Kerbl et al., 2023
- "EWA Volume Splatting", Zwicker et al., 2001
"""

import numpy as np
from typing import Dict, Optional
from camera import Camera
from gaussian_model import Gaussian3D


class GaussianRasterizer:
    """
    Rasterizes 3D Gaussians to 2D image space.
    
    This class handles the core mathematical operations for projecting 3D Gaussian
    primitives onto a 2D image plane, including covariance transformation and
    Gaussian evaluation.
    
    Attributes:
        camera (Camera): Camera object defining the viewpoint
        image_width (int): Output image width in pixels
        image_height (int): Output image height in pixels
        focal_x (float): Horizontal focal length in pixels
        focal_y (float): Vertical focal length in pixels
    """
    
    def __init__(self, camera: Camera, image_width: int, image_height: int):
        """
        Initialize the Gaussian rasterizer.
        
        Sets up the rasterizer with camera parameters and image dimensions.
        Computes focal lengths from the camera's field of view.
        
        Args:
            camera: Camera object defining viewpoint and projection parameters
            image_width: Output image width in pixels (must be positive)
            image_height: Output image height in pixels (must be positive)
            
        Raises:
            ValueError: If image dimensions are not positive
            TypeError: If parameters have wrong types
            
        Example:
            >>> camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
            >>> rasterizer = GaussianRasterizer(camera, 800, 600)
        """
        # Validate inputs
        if not isinstance(camera, Camera):
            raise TypeError(f"camera must be a Camera object, got {type(camera)}")
        
        try:
            self.image_width = int(image_width)
            self.image_height = int(image_height)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Image dimensions must be integers: {e}")
        
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(
                f"Image dimensions must be positive, got width={self.image_width}, "
                f"height={self.image_height}"
            )
        
        # Store camera reference
        self.camera = camera
        
        # Compute focal lengths from camera FOV
        # These are used in the projection Jacobian
        self.focal_x, self.focal_y = camera.get_focal_lengths(
            self.image_width, 
            self.image_height
        )

    
    def project_gaussian_to_2d(self, gaussian: Gaussian3D) -> Dict:
        """
        Project a 3D Gaussian to 2D image space.
        
        This method performs the complete projection pipeline:
        1. Compute 3D covariance matrix from scale and rotation
        2. Transform Gaussian position to view space
        3. Compute Jacobian matrix of perspective projection
        4. Project 3D covariance to 2D: Σ' = J W Σ W^T J^T
        5. Extract 2x2 covariance submatrix
        6. Add regularization to ensure numerical stability
        
        Mathematical Details:
        --------------------
        The 3D covariance matrix is computed as:
          Σ_3d = R S S^T R^T
        where R is the rotation matrix (from quaternion) and S is the scale matrix.
        
        The projection uses the chain rule for covariance transformation:
          Σ_2d = J W Σ_3d W^T J^T
        where:
        - W is the view matrix (world to camera transform)
        - J is the Jacobian of perspective projection
        
        The Jacobian captures how 3D perturbations affect 2D screen coordinates:
          J[i,j] = ∂(screen_i) / ∂(view_j)
        
        Finally, we add regularization to prevent singular matrices:
          Σ_2d_reg = Σ_2d + 0.3 * I
        
        This ensures the covariance is invertible for Gaussian evaluation.
        
        Args:
            gaussian: 3D Gaussian primitive to project
            
        Returns:
            Dictionary containing:
            - 'center_2d': (2,) 2D center position in pixel coordinates [x, y]
            - 'cov_2d': (2, 2) 2D covariance matrix (regularized)
            - 'cov_2d_inv': (2, 2) Inverse of 2D covariance (conic matrix)
            - 'depth': float, depth value (z-coordinate in view space)
            - 'valid': bool, True if Gaussian is in front of camera and projectable
            - 'color': (3,) RGB color evaluated for this view direction
            - 'opacity': float, opacity value
            
        Notes:
            - Gaussians behind the camera (depth <= 0) are marked as invalid
            - Gaussians too close to the camera (depth < epsilon) are clamped
            - The conic matrix (cov_2d_inv) is used for efficient Gaussian evaluation
            
        Example:
            >>> gaussian = Gaussian3D(position=[0, 0, -5], scale=[1, 1, 1])
            >>> projected = rasterizer.project_gaussian_to_2d(gaussian)
            >>> if projected['valid']:
            ...     center = projected['center_2d']
            ...     print(f"Projected to pixel ({center[0]}, {center[1]})")
        """
        # Step 1: Compute 3D covariance matrix
        # Σ_3d = R S S^T R^T
        # This describes the shape and orientation of the 3D Gaussian ellipsoid
        cov_3d = gaussian.compute_covariance_matrix()  # (3, 3)
        
        # Step 2: Transform Gaussian position to view/camera space
        # Apply view matrix: point_view = W * point_world
        view_matrix = self.camera.get_view_matrix()  # (4, 4)
        
        # Convert position to homogeneous coordinates [x, y, z, 1]
        position_homogeneous = np.append(gaussian.position, 1.0)  # (4,)
        
        # Transform to view space
        position_view = view_matrix @ position_homogeneous  # (4,)
        
        # Extract 3D coordinates (drop homogeneous w-coordinate)
        position_view_3d = position_view[:3]  # (3,)
        
        # Step 3: Check if Gaussian is in front of camera
        # In view space, camera looks down -Z axis, so valid points have negative z
        # We use the absolute value as depth for sorting purposes
        z_view = position_view_3d[2]
        depth = abs(z_view)  # Depth is always positive for sorting
        
        # Epsilon for numerical stability
        epsilon = 1e-6
        
        # Mark as invalid if behind or at camera
        # Points in front have z_view < 0 (looking down -Z)
        if z_view >= -epsilon:
            return {
                'center_2d': np.array([0.0, 0.0]),
                'cov_2d': np.eye(2),
                'cov_2d_inv': np.eye(2),
                'depth': depth,
                'valid': False,
                'color': np.array([0.0, 0.0, 0.0]),
                'opacity': 0.0
            }
        
        # Step 4: Compute Jacobian matrix of perspective projection
        # J describes how 3D view-space perturbations affect 2D screen coordinates
        # J = [[fx/tz,  0,      -fx*tx/tz²,  0],
        #      [0,      fy/tz,  -fy*ty/tz²,  0],
        #      [0,      0,      0,           0],
        #      [0,      0,      0,           0]]
        jacobian = self.camera.compute_jacobian(
            position_view_3d,
            self.focal_x,
            self.focal_y
        )  # (4, 4)
        
        # Step 5: Project 3D covariance to 2D
        # Formula: Σ' = J W Σ_3d W^T J^T
        # This applies the chain rule for covariance transformation
        
        # First, expand 3D covariance to 4D (add homogeneous coordinate)
        # The homogeneous coordinate doesn't contribute to covariance
        cov_3d_homogeneous = np.zeros((4, 4), dtype=np.float64)
        cov_3d_homogeneous[:3, :3] = cov_3d
        
        # Apply view transformation: Σ_view = W Σ_3d W^T
        # This transforms the covariance from world space to view space
        cov_view = view_matrix @ cov_3d_homogeneous @ view_matrix.T  # (4, 4)
        
        # Apply projection Jacobian: Σ_2d = J Σ_view J^T
        # This projects the view-space covariance to screen space
        cov_projected = jacobian @ cov_view @ jacobian.T  # (4, 4)
        
        # Step 6: Extract 2x2 submatrix
        # We only care about x and y coordinates (first two dimensions)
        # The z and w coordinates are not relevant for 2D projection
        cov_2d = cov_projected[:2, :2]  # (2, 2)
        
        # Step 7: Add regularization to ensure numerical stability
        # Small eigenvalues can cause numerical issues when inverting
        # Adding a small constant to the diagonal ensures positive definiteness
        # Regularization value of 0.3 is empirically chosen (from 3DGS paper)
        regularization = 0.3
        cov_2d_regularized = cov_2d + regularization * np.eye(2)  # (2, 2)
        
        # Step 8: Compute inverse covariance (conic matrix)
        # The inverse is used for efficient Gaussian evaluation
        # G(x) = exp(-0.5 * (x-μ)^T Σ^(-1) (x-μ))
        try:
            cov_2d_inv = np.linalg.inv(cov_2d_regularized)  # (2, 2)
        except np.linalg.LinAlgError:
            # If still singular (very rare with regularization), mark as invalid
            return {
                'center_2d': np.array([0.0, 0.0]),
                'cov_2d': cov_2d_regularized,
                'cov_2d_inv': np.eye(2),
                'depth': depth,
                'valid': False,
                'color': np.array([0.0, 0.0, 0.0]),
                'opacity': 0.0
            }
        
        # Step 9: Project center position to 2D pixel coordinates
        # Apply perspective projection: x_screen = focal * x_view / z_view
        tx, ty, tz = position_view_3d
        
        # Compute screen coordinates (in pixels, origin at top-left)
        # Note: We add image_width/2 and image_height/2 to center the origin
        x_screen = (self.focal_x * tx / tz) + (self.image_width / 2.0)
        y_screen = (self.focal_y * ty / tz) + (self.image_height / 2.0)
        
        center_2d = np.array([x_screen, y_screen], dtype=np.float64)
        
        # Step 10: Evaluate color based on view direction
        # Compute view direction from Gaussian to camera
        # In view space, camera is at origin, so view direction is -position_view_3d
        view_direction = -position_view_3d / np.linalg.norm(position_view_3d)
        
        # Evaluate color (handles both simple RGB and spherical harmonics)
        color = gaussian.evaluate_color(view_direction)
        
        # Return projection result
        return {
            'center_2d': center_2d,
            'cov_2d': cov_2d_regularized,
            'cov_2d_inv': cov_2d_inv,
            'depth': depth,
            'valid': True,
            'color': color,
            'opacity': gaussian.opacity
        }

    
    def compute_eigenvalues(self, cov_2d: np.ndarray) -> tuple:
        """
        Compute eigenvalues of a 2x2 symmetric covariance matrix.
        
        For a 2x2 symmetric matrix, we can compute eigenvalues analytically
        without expensive numerical methods. This is much faster than using
        np.linalg.eigvalsh for 2x2 matrices.
        
        Mathematical Formula:
        --------------------
        For a symmetric 2x2 matrix:
          [[a, b],
           [b, c]]
        
        The eigenvalues are:
          λ₁ = 0.5 * (a + c + sqrt((a-c)² + 4b²))
          λ₂ = 0.5 * (a + c - sqrt((a-c)² + 4b²))
        
        where λ₁ >= λ₂ (λ₁ is the larger eigenvalue).
        
        Derivation:
        -----------
        The characteristic equation is:
          det(M - λI) = 0
          (a-λ)(c-λ) - b² = 0
          λ² - (a+c)λ + (ac-b²) = 0
        
        Using the quadratic formula:
          λ = [(a+c) ± sqrt((a+c)² - 4(ac-b²))] / 2
            = [(a+c) ± sqrt(a² + 2ac + c² - 4ac + 4b²)] / 2
            = [(a+c) ± sqrt(a² - 2ac + c² + 4b²)] / 2
            = [(a+c) ± sqrt((a-c)² + 4b²)] / 2
        
        Properties:
        -----------
        - λ₁ + λ₂ = trace(M) = a + c
        - λ₁ * λ₂ = det(M) = ac - b²
        - For positive semi-definite matrices: λ₁ >= λ₂ >= 0
        
        Geometric Interpretation:
        ------------------------
        The eigenvalues represent the variances along the principal axes
        of the 2D Gaussian ellipse. The larger eigenvalue (λ₁) corresponds
        to the major axis, and the smaller eigenvalue (λ₂) corresponds to
        the minor axis.
        
        Args:
            cov_2d: 2x2 symmetric covariance matrix, shape (2, 2)
                   Should be positive semi-definite (all eigenvalues >= 0)
        
        Returns:
            tuple: (λ₁, λ₂) where λ₁ >= λ₂
                  Both eigenvalues should be non-negative for valid covariance
        
        Raises:
            ValueError: If matrix is not 2x2
            
        Example:
            >>> cov = np.array([[2.0, 0.5], [0.5, 1.0]])
            >>> lambda1, lambda2 = rasterizer.compute_eigenvalues(cov)
            >>> print(f"Major axis variance: {lambda1}")
            >>> print(f"Minor axis variance: {lambda2}")
            >>> print(f"Trace check: {lambda1 + lambda2} == {cov[0,0] + cov[1,1]}")
        """
        # Validate input shape
        if cov_2d.shape != (2, 2):
            raise ValueError(f"Expected 2x2 matrix, got shape {cov_2d.shape}")
        
        # Extract matrix elements
        # For symmetric matrix: [[a, b], [b, c]]
        a = cov_2d[0, 0]  # Top-left element
        b = cov_2d[0, 1]  # Off-diagonal element (should equal cov_2d[1, 0])
        c = cov_2d[1, 1]  # Bottom-right element
        
        # Compute trace: sum of diagonal elements
        # trace = a + c = λ₁ + λ₂
        trace = a + c
        
        # Compute discriminant: (a-c)² + 4b²
        # This is always non-negative, ensuring real eigenvalues
        diff = a - c
        discriminant = diff * diff + 4.0 * b * b
        
        # Take square root of discriminant
        # For numerical stability, ensure discriminant is non-negative
        discriminant = max(0.0, discriminant)
        sqrt_discriminant = np.sqrt(discriminant)
        
        # Compute eigenvalues using analytical formula
        # λ₁ = 0.5 * (trace + sqrt_discriminant)  [larger eigenvalue]
        # λ₂ = 0.5 * (trace - sqrt_discriminant)  [smaller eigenvalue]
        lambda1 = 0.5 * (trace + sqrt_discriminant)
        lambda2 = 0.5 * (trace - sqrt_discriminant)
        
        # Ensure λ₁ >= λ₂ (should always be true by construction)
        # This is a sanity check
        if lambda1 < lambda2:
            lambda1, lambda2 = lambda2, lambda1
        
        # For positive semi-definite matrices, eigenvalues should be non-negative
        # Clamp to zero if slightly negative due to numerical errors
        lambda1 = max(0.0, lambda1)
        lambda2 = max(0.0, lambda2)
        
        return lambda1, lambda2

    
    def compute_influence_radius(self, eigenvalue_max: float) -> float:
        """
        Compute the influence radius of a 2D Gaussian.
        
        The influence radius determines how far from the Gaussian's center
        we need to evaluate it. Beyond this radius, the Gaussian's contribution
        is negligible and can be safely ignored.
        
        Mathematical Formula:
        --------------------
        radius = 3 * sqrt(λ_max)
        
        where λ_max is the largest eigenvalue of the 2D covariance matrix.
        
        The 3σ Rule:
        -----------
        For a Gaussian distribution, approximately 99.7% of the probability mass
        lies within 3 standard deviations (3σ) of the mean. Since the eigenvalue
        represents the variance (σ²) along the principal axis, we have:
        
          σ = sqrt(λ)
          3σ = 3 * sqrt(λ)
        
        This means that within a radius of 3*sqrt(λ_max), we capture 99.7% of
        the Gaussian's contribution. Beyond this radius, the Gaussian value
        drops below 0.3% of its peak value, which is negligible for rendering.
        
        Geometric Interpretation:
        ------------------------
        The influence radius defines a circular region around the Gaussian center.
        Any pixel outside this circle will have a negligible contribution from
        this Gaussian and can be skipped during rendering.
        
        For an elliptical Gaussian, we use the maximum eigenvalue (major axis)
        to ensure we capture the entire ellipse. This gives a conservative
        (slightly larger) circular bound.
        
        Numerical Details:
        -----------------
        - For λ_max = 1.0: radius = 3.0 pixels
        - For λ_max = 4.0: radius = 6.0 pixels
        - For λ_max = 9.0: radius = 9.0 pixels
        
        The Gaussian value at distance r = 3σ is:
          G(3σ) = exp(-0.5 * (3σ/σ)²) = exp(-4.5) ≈ 0.011 (1.1% of peak)
        
        Args:
            eigenvalue_max: Maximum eigenvalue of the 2D covariance matrix
                           Should be positive for valid covariance
        
        Returns:
            float: Influence radius in pixels
                  Returns 0.0 if eigenvalue is non-positive
        
        Example:
            >>> cov_2d = np.array([[4.0, 0.0], [0.0, 1.0]])
            >>> lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
            >>> radius = rasterizer.compute_influence_radius(lambda1)
            >>> print(f"Influence radius: {radius} pixels")  # Should be 6.0
            >>> print(f"Gaussian covers approximately {2*radius}x{2*radius} pixel region")
        """
        # Validate input
        if eigenvalue_max <= 0:
            # Non-positive eigenvalue indicates degenerate or invalid covariance
            # Return zero radius (Gaussian has no influence)
            return 0.0
        
        # Compute standard deviation along major axis
        # σ = sqrt(λ_max)
        sigma = np.sqrt(eigenvalue_max)
        
        # Apply 3σ rule
        # radius = 3 * σ = 3 * sqrt(λ_max)
        # This captures 99.7% of the Gaussian's probability mass
        radius = 3.0 * sigma
        
        return radius

    
    def evaluate_gaussian_2d(self, pixel_pos: np.ndarray, 
                            gaussian_center: np.ndarray,
                            cov_2d_inv: np.ndarray) -> float:
        """
        Evaluate a 2D Gaussian function at a pixel position.
        
        This method computes the Gaussian weight at a given pixel, which determines
        how much this Gaussian contributes to that pixel's color. The weight is
        based on the Mahalanobis distance from the pixel to the Gaussian center.
        
        Mathematical Formula:
        --------------------
        G(x) = exp(-0.5 * (x - μ)ᵀ Σ⁻¹ (x - μ))
        
        where:
        - x is the pixel position [x, y]
        - μ is the Gaussian center [μx, μy]
        - Σ⁻¹ is the inverse covariance matrix (conic matrix)
        - (x - μ)ᵀ Σ⁻¹ (x - μ) is the squared Mahalanobis distance
        
        Mahalanobis Distance:
        ---------------------
        The Mahalanobis distance is a generalization of Euclidean distance that
        accounts for the covariance structure. For a 2D Gaussian:
        
          d²_M = (x - μ)ᵀ Σ⁻¹ (x - μ)
        
        This can be expanded as:
          d²_M = [dx, dy] * [[a, b], [b, c]] * [dx, dy]ᵀ
               = a*dx² + 2*b*dx*dy + c*dy²
        
        where dx = x - μx, dy = y - μy, and Σ⁻¹ = [[a, b], [b, c]].
        
        Geometric Interpretation:
        ------------------------
        - For circular Gaussians (Σ = σ²I): Mahalanobis distance = Euclidean distance / σ
        - For elliptical Gaussians: Mahalanobis distance accounts for ellipse orientation
        - Contours of constant Mahalanobis distance form ellipses
        - d²_M = 1 corresponds to 1σ ellipse (contains ~39% of mass)
        - d²_M = 4 corresponds to 2σ ellipse (contains ~86% of mass)
        - d²_M = 9 corresponds to 3σ ellipse (contains ~99% of mass)
        
        Numerical Stability:
        -------------------
        We clip the exponent to prevent numerical overflow/underflow:
        - exp(-50) ≈ 1.9e-22 (effectively zero)
        - exp(50) ≈ 5.2e21 (very large, but we don't expect positive exponents)
        
        For rendering, values below exp(-50) are negligible and can be treated as zero.
        
        Normalization Note:
        ------------------
        The standard Gaussian PDF includes a normalization factor:
          G(x) = (1 / (2π|Σ|^0.5)) * exp(-0.5 * d²_M)
        
        However, in 3D Gaussian Splatting, we omit this factor because:
        1. The trained opacity values already account for it
        2. We only care about relative weights, not absolute probabilities
        3. It simplifies computation
        
        Args:
            pixel_pos: Pixel position [x, y], shape (2,)
                      Coordinates in pixel space (origin at top-left)
            gaussian_center: Gaussian center [μx, μy], shape (2,)
                           Coordinates in pixel space
            cov_2d_inv: Inverse of 2D covariance matrix (conic matrix), shape (2, 2)
                       Should be positive definite for valid Gaussian
        
        Returns:
            float: Gaussian weight at the pixel position, range [0, 1]
                  - 1.0 at the center (maximum)
                  - Decreases exponentially with distance
                  - ~0.61 at 1σ distance
                  - ~0.14 at 2σ distance
                  - ~0.01 at 3σ distance
        
        Example:
            >>> # Evaluate Gaussian at its center
            >>> center = np.array([100.0, 100.0])
            >>> cov_inv = np.array([[1.0, 0.0], [0.0, 1.0]])
            >>> weight = rasterizer.evaluate_gaussian_2d(center, center, cov_inv)
            >>> print(f"Weight at center: {weight}")  # Should be 1.0
            
            >>> # Evaluate at a nearby pixel
            >>> pixel = np.array([103.0, 100.0])  # 3 pixels away
            >>> weight = rasterizer.evaluate_gaussian_2d(pixel, center, cov_inv)
            >>> print(f"Weight at 3σ: {weight}")  # Should be ~0.01
        """
        # Step 1: Compute offset from Gaussian center
        # diff = x - μ
        diff = pixel_pos - gaussian_center  # (2,)
        
        # Step 2: Compute squared Mahalanobis distance
        # d²_M = (x - μ)ᵀ Σ⁻¹ (x - μ)
        # This is a scalar value representing the "distance" in the Gaussian's space
        
        # Method 1: Using matrix multiplication (clear but slightly slower)
        # mahalanobis_sq = diff.T @ cov_2d_inv @ diff
        
        # Method 2: Explicit computation (faster, equivalent)
        # For 2D: d²_M = [dx, dy] * [[a, b], [b, c]] * [dx, dy]ᵀ
        #              = a*dx² + 2*b*dx*dy + c*dy²
        a = cov_2d_inv[0, 0]
        b = cov_2d_inv[0, 1]
        c = cov_2d_inv[1, 1]
        dx = diff[0]
        dy = diff[1]
        
        mahalanobis_sq = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy
        
        # Step 3: Compute Gaussian exponent
        # exponent = -0.5 * d²_M
        # The factor of 0.5 comes from the Gaussian formula
        exponent = -0.5 * mahalanobis_sq
        
        # Step 4: Clip exponent for numerical stability
        # Prevent overflow: exp(x) for large x can overflow
        # Prevent underflow: exp(x) for very negative x is effectively zero
        # Range [-50, 50] is safe for float64:
        # - exp(-50) ≈ 1.9e-22 (negligible)
        # - exp(50) ≈ 5.2e21 (large but representable)
        exponent = np.clip(exponent, -50.0, 50.0)
        
        # Step 5: Compute Gaussian value
        # G(x) = exp(exponent)
        weight = np.exp(exponent)
        
        # Step 6: Ensure output is in valid range [0, 1]
        # Should always be true for properly computed Gaussian, but clip for safety
        weight = np.clip(weight, 0.0, 1.0)
        
        return float(weight)

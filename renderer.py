"""
Renderer Module

This module defines the Renderer class which implements the
Gaussian splatting rendering algorithm.
"""

import numpy as np


class Renderer:
    """
    Implements Gaussian splatting rendering algorithm.
    """
    
    def __init__(self):
        """Initialize the renderer."""
        pass
    
    def render(self, point_cloud, camera, resolution=(800, 600)):
        """
        Render the point cloud from the camera's perspective.
        
        This method integrates depth sorting, weight calculation, and alpha blending
        to produce a rendered image of the Gaussian point cloud.
        
        Args:
            point_cloud: GaussianPointCloud object
            camera: Camera object
            resolution: Tuple (width, height) for output image, default (800, 600)
            
        Returns:
            np.ndarray: Rendered image array, shape (height, width, 3), values in [0, 1]
            
        Raises:
            TypeError: If arguments have incorrect types
            ValueError: If resolution is invalid
        """
        # Validate point_cloud type
        from point_cloud import GaussianPointCloud
        if not isinstance(point_cloud, GaussianPointCloud):
            raise TypeError(f"point_cloud must be GaussianPointCloud, got {type(point_cloud)}")
        
        # Validate camera type
        from camera import Camera
        if not isinstance(camera, Camera):
            raise TypeError(f"camera must be Camera, got {type(camera)}")
        
        # Validate resolution
        if not isinstance(resolution, (tuple, list)) or len(resolution) != 2:
            raise ValueError(f"resolution must be a tuple/list of 2 integers, got {resolution}")
        
        try:
            width, height = int(resolution[0]), int(resolution[1])
        except (ValueError, TypeError) as e:
            raise TypeError(f"resolution values must be integers: {e}")
        
        if width <= 0 or height <= 0:
            raise ValueError(f"resolution must have positive dimensions, got ({width}, {height})")
        
        # Initialize output image with background color (black)
        image = np.zeros((height, width, 3), dtype=np.float64)
        
        # Handle empty point cloud
        if point_cloud.num_points == 0:
            return image
        
        # Step 1: Sort Gaussians by depth (back to front)
        sorted_gaussians = self.sort_by_depth(point_cloud.gaussians, camera)
        
        # Step 2: Create pixel grid in 3D space
        # For simplicity, we'll render in a plane perpendicular to the view direction
        # at the target distance from the camera
        
        # Get camera parameters
        view_dir = camera.get_view_direction()
        distance = camera.get_distance_to_target()
        
        # Compute camera coordinate system
        forward = view_dir
        right = np.cross(forward, camera.up)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-10:
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        up = np.cross(right, forward)
        up_norm = np.linalg.norm(up)
        if up_norm > 1e-10:
            up = up / up_norm
        else:
            # Fallback: normalize camera.up
            up_norm_orig = np.linalg.norm(camera.up)
            if up_norm_orig > 1e-10:
                up = camera.up / up_norm_orig
            else:
                # Ultimate fallback
                up = np.array([0, 1, 0], dtype=np.float64)
        
        # Compute image plane dimensions based on FOV
        fov_rad = np.radians(camera.fov)
        
        # Protect against extreme FOV values that could cause numerical issues
        fov_rad = np.clip(fov_rad, np.radians(1.0), np.radians(179.0))
        
        # Protect against zero or negative distance
        if distance < 1e-6:
            distance = 1.0  # Use default distance
        
        plane_height = 2.0 * distance * np.tan(fov_rad / 2.0)
        plane_width = plane_height * camera.aspect_ratio
        
        # Render each pixel
        for y in range(height):
            for x in range(width):
                # Convert pixel coordinates to normalized device coordinates [-1, 1]
                ndc_x = (2.0 * x / width) - 1.0
                ndc_y = 1.0 - (2.0 * y / height)  # Flip y-axis
                
                # Compute 3D position on image plane
                pixel_pos = (camera.target + 
                           ndc_x * (plane_width / 2.0) * right + 
                           ndc_y * (plane_height / 2.0) * up)
                
                # Step 3: Compute Gaussian weights for this pixel
                weights = self.compute_gaussian_weights(sorted_gaussians, pixel_pos)
                
                # Step 4: Collect colors and alphas for blending
                colors = []
                alphas = []
                
                for i, gaussian in enumerate(sorted_gaussians):
                    weight = weights[i]
                    
                    # Skip Gaussians with negligible contribution
                    if weight < 1e-6:
                        continue
                    
                    # Combine Gaussian weight with opacity
                    alpha = weight * gaussian.opacity
                    
                    colors.append(gaussian.color)
                    alphas.append(alpha)
                
                # Step 5: Alpha blend the colors
                if len(colors) > 0:
                    colors_array = np.array(colors, dtype=np.float64)
                    alphas_array = np.array(alphas, dtype=np.float64)
                    blended_color = self.alpha_blend(colors_array, alphas_array)
                    image[y, x] = blended_color
        
        return image
    
    def sort_by_depth(self, gaussians, camera):
        """
        Sort Gaussians by depth from camera (back to front).
        
        Args:
            gaussians: List of Gaussian3D objects
            camera: Camera object
            
        Returns:
            List[Gaussian3D]: Sorted list of Gaussians
            
        Raises:
            TypeError: If arguments have incorrect types
        """
        # Validate gaussians type
        if not isinstance(gaussians, list):
            raise TypeError(f"gaussians must be a list, got {type(gaussians)}")
        
        # Validate camera type
        from camera import Camera
        if not isinstance(camera, Camera):
            raise TypeError(f"camera must be Camera, got {type(camera)}")
        
        if not gaussians:
            return []
        
        # Compute distance from each Gaussian to camera
        distances = []
        for gaussian in gaussians:
            # Calculate Euclidean distance from Gaussian position to camera position
            distance = np.linalg.norm(gaussian.position - camera.position)
            distances.append(distance)
        
        # Sort by distance (largest to smallest = back to front)
        # Use enumerate to keep track of original indices
        sorted_indices = sorted(range(len(distances)), key=lambda i: distances[i], reverse=True)
        
        # Return sorted list of Gaussians
        sorted_gaussians = [gaussians[i] for i in sorted_indices]
        
        return sorted_gaussians
    
    def compute_gaussian_weights(self, gaussians, pixels):
        """
        Compute Gaussian weights for each pixel.
        
        Args:
            gaussians: List of Gaussian3D objects
            pixels: Array of pixel positions, shape (num_pixels, 3) or (3,) for single pixel
            
        Returns:
            np.ndarray: Weight array, shape (num_gaussians, num_pixels) or (num_gaussians,) for single pixel
            
        Raises:
            TypeError: If arguments have incorrect types
            ValueError: If pixels have invalid shape
        """
        # Validate gaussians type
        if not isinstance(gaussians, list):
            raise TypeError(f"gaussians must be a list, got {type(gaussians)}")
        
        # Validate and convert pixels
        try:
            pixels = np.atleast_2d(pixels)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert pixels to array: {e}")
        
        if not gaussians:
            # No Gaussians, return empty array
            return np.zeros((0, pixels.shape[0]), dtype=np.float64)
        
        if pixels.shape[1] != 3:
            raise ValueError(f"Pixels must have shape (num_pixels, 3), got {pixels.shape}")
        
        num_gaussians = len(gaussians)
        num_pixels = pixels.shape[0]
        
        # Initialize weight array
        weights = np.zeros((num_gaussians, num_pixels), dtype=np.float64)
        
        # Compute weight for each Gaussian at each pixel
        for i, gaussian in enumerate(gaussians):
            for j in range(num_pixels):
                pixel = pixels[j]
                # Evaluate Gaussian function at pixel position
                weight = gaussian.evaluate(pixel)
                weights[i, j] = weight
        
        # If single pixel was provided, return 1D array
        if num_pixels == 1:
            return weights[:, 0]
        
        return weights
    
    def alpha_blend(self, colors, alphas):
        """
        Perform alpha blending of colors.
        
        Applies the formula: C = Σ(ci * αi * Π(1 - αj)) for j < i
        This is the standard front-to-back alpha compositing formula.
        
        Args:
            colors: Array of colors, shape (num_layers, 3) where each row is RGB
            alphas: Array of alpha values, shape (num_layers,)
            
        Returns:
            np.ndarray: Blended color, shape (3,)
            
        Raises:
            TypeError: If arguments cannot be converted to arrays
            ValueError: If shapes are invalid or mismatched
        """
        # Convert to numpy arrays with validation
        try:
            colors = np.atleast_2d(colors)
            alphas = np.atleast_1d(alphas)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert colors/alphas to arrays: {e}")
        
        if colors.shape[0] != alphas.shape[0]:
            raise ValueError(f"Number of colors ({colors.shape[0]}) must match number of alphas ({alphas.shape[0]})")
        
        if colors.shape[1] != 3:
            raise ValueError(f"Colors must have shape (num_layers, 3), got {colors.shape}")
        
        # Handle empty case
        if len(alphas) == 0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        
        # Initialize blended color and accumulated transparency
        blended_color = np.zeros(3, dtype=np.float64)
        accumulated_alpha = 0.0
        
        # Apply alpha blending formula: C = Σ(ci * αi * Π(1 - αj)) for j < i
        # This is equivalent to: C = Σ(ci * αi * (1 - accumulated_alpha_before_i))
        for i in range(len(alphas)):
            # Clip alpha to [0, 1] range
            alpha = np.clip(alphas[i], 0.0, 1.0)
            
            # Weight for this layer: alpha * (1 - accumulated_alpha)
            # This represents the contribution of this layer considering occlusion by previous layers
            weight = alpha * (1.0 - accumulated_alpha)
            
            # Add weighted color contribution
            blended_color += colors[i] * weight
            
            # Update accumulated alpha (transparency accumulation)
            accumulated_alpha += weight
            
            # Early exit if fully opaque
            if accumulated_alpha >= 0.999:
                break
        
        # Clip final color to [0, 1] range
        blended_color = np.clip(blended_color, 0.0, 1.0)
        
        return blended_color

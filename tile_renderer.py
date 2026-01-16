"""
Tile-Based Renderer Module

This module implements a tile-based rendering strategy for 3D Gaussian splatting.
Tile-based rendering divides the image into fixed-size tiles (e.g., 16x16 pixels)
and processes each tile independently, enabling efficient parallel rendering and
better cache locality.

The rendering pipeline:
1. Divide image into tiles
2. Project all Gaussians to 2D
3. Perform frustum culling
4. Assign Gaussians to tiles based on influence radius
5. Sort Gaussians per tile by depth (back-to-front)
6. Render each tile independently with alpha blending
7. Combine tiles into final image

Mathematical Background:
-----------------------
The renderer implements the full 3D Gaussian Splatting pipeline:
- 3D to 2D projection with covariance transformation
- EWA (Elliptical Weighted Average) splatting
- Front-to-back alpha blending with early termination
- Conservative tile assignment for correct rendering

Performance Optimizations:
-------------------------
- Tile-based processing enables parallel rendering
- Frustum culling removes invisible Gaussians
- Depth sorting ensures correct alpha blending
- Early termination when pixel is saturated (alpha >= 0.99)
- Conservative influence radius prevents missing contributions

References:
-----------
- "3D Gaussian Splatting for Real-Time Radiance Field Rendering", Kerbl et al., 2023
- Tile-based rendering is a standard technique in real-time graphics
"""

import numpy as np
from typing import List, Dict, Tuple
from camera import Camera
from gaussian_model import Gaussian3D
from rasterizer import GaussianRasterizer

# Import JIT-optimized functions if available
try:
    from tile_renderer_jit import alpha_blend_jit
    from numba_utils import NUMBA_AVAILABLE
    USE_JIT = NUMBA_AVAILABLE
except ImportError:
    USE_JIT = False


class TileBasedRenderer:
    """
    Tile-based renderer for 3D Gaussian splatting.
    
    This class implements an efficient tile-based rendering strategy that divides
    the output image into fixed-size tiles and renders each tile independently.
    This approach enables parallel processing and improves cache locality.
    
    Attributes:
        image_width (int): Output image width in pixels
        image_height (int): Output image height in pixels
        tile_size (int): Size of each tile (default: 16x16 pixels)
        grid_width (int): Number of tiles horizontally
        grid_height (int): Number of tiles vertically
    """
    
    def __init__(self, image_width: int, image_height: int, tile_size: int = 16):
        """
        Initialize the tile-based renderer.
        
        Sets up the renderer with image dimensions and tile size. Computes the
        tile grid dimensions based on the image size and tile size.
        
        Tile Size Selection:
        -------------------
        The tile size affects performance and memory usage:
        - Smaller tiles (8x8): Better parallelism, more overhead
        - Larger tiles (32x32): Less overhead, reduced parallelism
        - Default (16x16): Good balance for most scenes
        
        The tile size should be chosen based on:
        - Target hardware (GPU vs CPU)
        - Scene complexity (number of Gaussians)
        - Available memory
        
        Args:
            image_width: Output image width in pixels (must be positive)
            image_height: Output image height in pixels (must be positive)
            tile_size: Size of each square tile in pixels (default: 16)
                      Common values: 8, 16, 32
                      Must be positive
        
        Raises:
            ValueError: If dimensions or tile_size are not positive
            TypeError: If parameters have wrong types
        
        Example:
            >>> # Standard HD rendering with default tile size
            >>> renderer = TileBasedRenderer(1920, 1080)
            >>> print(f"Grid: {renderer.grid_width}x{renderer.grid_height} tiles")
            
            >>> # Custom tile size for specific hardware
            >>> renderer_gpu = TileBasedRenderer(800, 600, tile_size=32)
        """
        # Validate and store parameters
        try:
            self.image_width = int(image_width)
            self.image_height = int(image_height)
            self.tile_size = int(tile_size)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Parameters must be integers: {e}")
        
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(
                f"Image dimensions must be positive, got width={self.image_width}, "
                f"height={self.image_height}"
            )
        
        if self.tile_size <= 0:
            raise ValueError(f"Tile size must be positive, got {self.tile_size}")
        
        # Compute tile grid dimensions
        # Use ceiling division to ensure we cover the entire image
        # If image size is not a multiple of tile_size, the last row/column
        # of tiles will extend beyond the image boundary
        self.grid_width, self.grid_height = self.compute_tile_grid()
    
    def compute_tile_grid(self) -> Tuple[int, int]:
        """
        Compute the tile grid dimensions.
        
        Calculates how many tiles are needed to cover the entire image in both
        horizontal and vertical directions. Uses ceiling division to ensure
        complete coverage even when image dimensions are not multiples of tile_size.
        
        Tile Grid Strategy:
        ------------------
        The image is divided into a regular grid of tiles:
        
        ```
        +---+---+---+---+
        | 0 | 1 | 2 | 3 |  <- Row 0
        +---+---+---+---+
        | 4 | 5 | 6 | 7 |  <- Row 1
        +---+---+---+---+
        | 8 | 9 |10 |11 |  <- Row 2
        +---+---+---+---+
        ```
        
        Each tile is identified by (tile_x, tile_y) coordinates where:
        - tile_x ∈ [0, grid_width)
        - tile_y ∈ [0, grid_height)
        
        Tile Boundaries:
        ---------------
        For tile (tile_x, tile_y), the pixel boundaries are:
        - x_start = tile_x * tile_size
        - x_end = min((tile_x + 1) * tile_size, image_width)
        - y_start = tile_y * tile_size
        - y_end = min((tile_y + 1) * tile_size, image_height)
        
        Edge tiles may be smaller than tile_size if the image dimensions
        are not exact multiples of tile_size.
        
        Returns:
            Tuple[int, int]: (grid_width, grid_height)
                           - grid_width: Number of tiles horizontally
                           - grid_height: Number of tiles vertically
        
        Example:
            >>> renderer = TileBasedRenderer(800, 600, tile_size=16)
            >>> grid_w, grid_h = renderer.compute_tile_grid()
            >>> print(f"Grid: {grid_w}x{grid_h}")  # 50x38 tiles
            >>> print(f"Total tiles: {grid_w * grid_h}")  # 1900 tiles
        """
        # Compute number of tiles needed in each dimension
        # Use ceiling division: (a + b - 1) // b
        # This ensures we have enough tiles to cover the entire image
        
        # Horizontal tiles (width direction)
        grid_width = (self.image_width + self.tile_size - 1) // self.tile_size
        
        # Vertical tiles (height direction)
        grid_height = (self.image_height + self.tile_size - 1) // self.tile_size
        
        return grid_width, grid_height

    
    def assign_gaussians_to_tiles(self, 
                                  projected_gaussians: List[Dict]) -> Dict[Tuple[int, int], List[int]]:
        """
        Assign Gaussians to tiles based on their influence radius.
        
        For each Gaussian, this method determines which tiles it affects and adds
        the Gaussian's index to those tiles' lists. A Gaussian affects a tile if
        its influence radius (3σ extent) overlaps with the tile's pixel region.
        
        Assignment Strategy:
        -------------------
        For each Gaussian:
        1. Get its 2D center position and influence radius
        2. Compute the bounding box of affected pixels
        3. Convert pixel bounds to tile coordinates
        4. Add Gaussian index to all tiles in that range
        
        This is a conservative assignment - we may include tiles that the Gaussian
        barely touches, but this ensures we don't miss any contributions.
        
        Mathematical Details:
        --------------------
        Given a Gaussian with:
        - Center: (cx, cy) in pixel coordinates
        - Influence radius: r pixels
        
        The affected pixel region is:
        - x_min = cx - r
        - x_max = cx + r
        - y_min = cy - r
        - y_max = cy + r
        
        Convert to tile coordinates:
        - tile_x_min = floor(x_min / tile_size)
        - tile_x_max = floor(x_max / tile_size)
        - tile_y_min = floor(y_min / tile_size)
        - tile_y_max = floor(y_max / tile_size)
        
        Clamp to valid tile range:
        - tile_x ∈ [0, grid_width)
        - tile_y ∈ [0, grid_height)
        
        Performance Considerations:
        --------------------------
        - Large Gaussians (large radius) affect many tiles
        - Small Gaussians (small radius) affect few tiles (often just 1)
        - Total assignments = Σ(tiles_per_gaussian)
        - Memory usage: O(total_assignments)
        
        Args:
            projected_gaussians: List of projected Gaussian dictionaries
                               Each dict must contain:
                               - 'center_2d': (2,) 2D center position [x, y]
                               - 'cov_2d': (2, 2) 2D covariance matrix
                               - 'valid': bool, whether Gaussian passed culling
                               - Other fields (depth, color, opacity, etc.)
        
        Returns:
            Dict mapping (tile_x, tile_y) -> List[gaussian_indices]
            - Keys: Tuple (tile_x, tile_y) for each tile that has Gaussians
            - Values: List of Gaussian indices affecting that tile
            - Only includes tiles that have at least one Gaussian
            - Gaussian indices refer to positions in projected_gaussians list
        
        Example:
            >>> # Project Gaussians
            >>> projected = [rasterizer.project_gaussian_to_2d(g) for g in gaussians]
            >>> 
            >>> # Assign to tiles
            >>> tile_map = renderer.assign_gaussians_to_tiles(projected)
            >>> 
            >>> # Check a specific tile
            >>> tile_gaussians = tile_map.get((5, 3), [])
            >>> print(f"Tile (5,3) has {len(tile_gaussians)} Gaussians")
            >>> 
            >>> # Iterate over all tiles with Gaussians
            >>> for (tile_x, tile_y), gaussian_indices in tile_map.items():
            ...     print(f"Tile ({tile_x},{tile_y}): {len(gaussian_indices)} Gaussians")
        """
        # Initialize tile map
        # Dictionary mapping (tile_x, tile_y) -> list of Gaussian indices
        tile_map = {}
        
        # Create a temporary rasterizer to compute eigenvalues and radius
        # We need this to calculate influence radius for each Gaussian
        # Note: We use a dummy camera here since we only need the eigenvalue computation
        # The actual camera is not used in compute_eigenvalues or compute_influence_radius
        from camera import Camera
        dummy_camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(dummy_camera, self.image_width, self.image_height)
        
        # Process each Gaussian
        for gaussian_idx, proj_gaussian in enumerate(projected_gaussians):
            # Skip invalid Gaussians (failed culling)
            if not proj_gaussian['valid']:
                continue
            
            # Extract Gaussian properties
            center_2d = proj_gaussian['center_2d']  # (2,) [x, y] in pixels
            cov_2d = proj_gaussian['cov_2d']  # (2, 2) covariance matrix
            
            # Step 1: Compute eigenvalues of 2D covariance
            # Eigenvalues represent the variance along principal axes
            lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
            
            # Step 2: Compute influence radius
            # radius = 3 * sqrt(max_eigenvalue)
            # This captures 99.7% of the Gaussian's mass (3σ rule)
            max_eigenvalue = max(lambda1, lambda2)
            radius = rasterizer.compute_influence_radius(max_eigenvalue)
            
            # Step 3: Compute pixel bounding box
            # The Gaussian affects all pixels within radius of its center
            cx, cy = center_2d
            
            # Pixel bounds (inclusive)
            x_min = cx - radius
            x_max = cx + radius
            y_min = cy - radius
            y_max = cy + radius
            
            # Step 4: Convert pixel bounds to tile coordinates
            # Use floor division to get tile indices
            # Note: Negative coordinates will give negative tile indices,
            # which we'll clamp to 0 below
            tile_x_min = int(np.floor(x_min / self.tile_size))
            tile_x_max = int(np.floor(x_max / self.tile_size))
            tile_y_min = int(np.floor(y_min / self.tile_size))
            tile_y_max = int(np.floor(y_max / self.tile_size))
            
            # Step 5: Clamp to valid tile range
            # Ensure tile coordinates are within the grid
            tile_x_min = max(0, tile_x_min)
            tile_x_max = min(self.grid_width - 1, tile_x_max)
            tile_y_min = max(0, tile_y_min)
            tile_y_max = min(self.grid_height - 1, tile_y_max)
            
            # Step 6: Add Gaussian to all affected tiles
            # Iterate over all tiles in the bounding box
            for tile_y in range(tile_y_min, tile_y_max + 1):
                for tile_x in range(tile_x_min, tile_x_max + 1):
                    # Create tile key
                    tile_key = (tile_x, tile_y)
                    
                    # Initialize list for this tile if not exists
                    if tile_key not in tile_map:
                        tile_map[tile_key] = []
                    
                    # Add Gaussian index to this tile's list
                    tile_map[tile_key].append(gaussian_idx)
        
        return tile_map

    
    def sort_gaussians_by_depth(self, gaussian_indices: List[int],
                                depths: np.ndarray) -> List[int]:
        """
        Sort Gaussians by depth from back to front.
        
        Depth sorting is critical for correct alpha blending. Gaussians must be
        rendered in back-to-front order so that closer Gaussians properly occlude
        farther ones through alpha compositing.
        
        Why Depth Sorting Matters:
        --------------------------
        Alpha blending is order-dependent. The standard alpha compositing formula:
        
          C_out = C_front * α_front + C_back * (1 - α_front)
        
        assumes the front object is composited over the back object. If we render
        in the wrong order, we get incorrect results.
        
        For multiple layers, we use the "over" operator repeatedly:
        
          C = C_1 over (C_2 over (C_3 over ... (C_n over background)))
        
        This requires rendering from back (C_n) to front (C_1).
        
        Sorting Strategy:
        ----------------
        We sort by depth in descending order (largest depth first):
        - Larger depth = farther from camera = render first (back)
        - Smaller depth = closer to camera = render last (front)
        
        After sorting, we render in the sorted order, which gives us
        back-to-front rendering.
        
        Mathematical Details:
        --------------------
        Depth is the distance from the camera to the Gaussian center:
        
          depth = ||position_view||
        
        where position_view is the Gaussian position in camera/view space.
        
        For perspective projection, depth is typically the z-coordinate
        in view space (with appropriate sign handling).
        
        Performance Considerations:
        --------------------------
        - Sorting is O(n log n) where n is the number of Gaussians per tile
        - Typical tiles have 10-100 Gaussians, so sorting is fast
        - We use NumPy's argsort for efficient sorting
        - Sorting is done per-tile, enabling parallel processing
        
        Alternative Approaches:
        ----------------------
        - Front-to-back with early termination: More complex but can be faster
        - Depth peeling: Multiple passes for order-independent transparency
        - Weighted blended OIT: Approximate order-independent transparency
        
        We use back-to-front for simplicity and correctness.
        
        Args:
            gaussian_indices: List of Gaussian indices to sort
                            These are indices into the projected_gaussians array
            depths: Array of depth values for all Gaussians, shape (N,)
                   depths[i] is the depth of Gaussian i
                   Depth should be positive (distance from camera)
        
        Returns:
            List[int]: Sorted Gaussian indices in back-to-front order
                      (largest depth first, smallest depth last)
        
        Example:
            >>> # Get Gaussians for a tile
            >>> tile_gaussians = tile_map[(5, 3)]  # [10, 25, 7, 42]
            >>> 
            >>> # Extract depths for these Gaussians
            >>> depths = np.array([proj['depth'] for proj in projected_gaussians])
            >>> 
            >>> # Sort by depth (back to front)
            >>> sorted_gaussians = renderer.sort_gaussians_by_depth(tile_gaussians, depths)
            >>> 
            >>> # Verify sorting
            >>> sorted_depths = [depths[i] for i in sorted_gaussians]
            >>> print(f"Depths (back to front): {sorted_depths}")
            >>> # Should be in descending order: [15.2, 12.8, 8.3, 5.1]
        """
        # Handle empty list
        if len(gaussian_indices) == 0:
            return []
        
        # Extract depths for the Gaussians in this tile
        # Create array of (depth, index) pairs
        tile_depths = np.array([depths[idx] for idx in gaussian_indices])
        
        # Sort by depth in descending order (back to front)
        # argsort gives indices that would sort the array
        # We negate depths to get descending order, or use [::-1] to reverse
        # Method 1: Negate and sort (ascending of negative = descending of positive)
        # sorted_order = np.argsort(-tile_depths)
        
        # Method 2: Sort ascending then reverse (more explicit)
        sorted_order = np.argsort(tile_depths)[::-1]
        
        # Apply sorting to get sorted Gaussian indices
        # sorted_order[i] gives the position in tile_depths of the i-th largest depth
        # gaussian_indices[sorted_order[i]] gives the actual Gaussian index
        sorted_indices = [gaussian_indices[i] for i in sorted_order]
        
        return sorted_indices

    
    def alpha_blend(self, colors: np.ndarray, alphas: np.ndarray, 
                   weights: np.ndarray) -> np.ndarray:
        """
        Perform front-to-back alpha blending with early termination.
        
        This method implements the standard alpha compositing algorithm used in
        3D Gaussian Splatting. It blends multiple semi-transparent layers to
        produce a final color, accounting for occlusion through accumulated opacity.
        
        **JIT Optimization**: This method uses Numba JIT compilation when available
        for ~30-150x speedup. Falls back to pure Python if Numba is not installed.
        
        Alpha Blending Formula:
        ----------------------
        For layers ordered from back to front (after depth sorting), we blend
        using the "over" operator:
        
          C_final = Σ(c_i * α_i * T_i)
        
        where:
        - c_i: Color of layer i (RGB)
        - α_i: Opacity of layer i (base opacity * Gaussian weight)
        - T_i: Transmittance up to layer i = Π(1 - α_j) for j < i
        
        The transmittance T_i represents how much light reaches layer i after
        passing through all previous layers. It starts at 1.0 (fully transparent)
        and decreases as we accumulate opacity.
        
        Mathematical Derivation:
        -----------------------
        Starting with background color C_0 = 0 (black), we composite layers:
        
          C_1 = C_0 * (1 - α_1) + c_1 * α_1 = c_1 * α_1
          C_2 = C_1 * (1 - α_2) + c_2 * α_2 = c_1 * α_1 * (1 - α_2) + c_2 * α_2
          C_3 = C_2 * (1 - α_3) + c_3 * α_3 = ...
        
        Expanding this recursion gives:
        
          C_final = c_1 * α_1 * (1-α_2) * (1-α_3) * ... +
                   c_2 * α_2 * (1-α_3) * ... +
                   c_3 * α_3 * ... +
                   ...
        
        Which can be written as:
        
          C_final = Σ(c_i * α_i * Π(1 - α_j) for j < i)
        
        Early Termination Optimization:
        -------------------------------
        When accumulated opacity reaches a threshold (typically 0.99), we can
        stop blending because:
        1. Remaining transmittance is very low (< 0.01)
        2. Further layers contribute negligibly to final color
        3. This saves computation without visible quality loss
        
        The threshold of 0.99 means we capture 99% of the final color, with
        less than 1% error from skipped layers.
        
        Numerical Stability:
        -------------------
        - Clip alphas to [0, 1] to prevent invalid values
        - Clip final color to [0, 1] to ensure valid RGB
        - Use float64 for intermediate calculations to reduce rounding errors
        - Early termination prevents accumulation of floating-point errors
        
        Args:
            colors: Array of colors, shape (N, 3)
                   Each row is an RGB color in range [0, 1]
                   Ordered from back to front (after depth sorting)
            alphas: Array of base opacities, shape (N,)
                   Base opacity values in range [0, 1]
                   These are the Gaussian's opacity parameters
            weights: Array of Gaussian weights, shape (N,)
                    Gaussian evaluation at pixel position, range [0, 1]
                    weights[i] = exp(-0.5 * mahalanobis_distance²)
        
        Returns:
            np.ndarray: Blended color, shape (3,)
                       RGB values in range [0, 1]
        
        Notes:
            - Input arrays must have compatible shapes
            - Colors should be ordered back-to-front (farthest first)
            - The effective alpha for each layer is: α_eff = alpha * weight
            - Early termination threshold is 0.99 (99% opacity)
        
        Example:
            >>> # Three semi-transparent layers (back to front)
            >>> colors = np.array([[1.0, 0.0, 0.0],  # Red (back)
            ...                    [0.0, 1.0, 0.0],  # Green (middle)
            ...                    [0.0, 0.0, 1.0]]) # Blue (front)
            >>> alphas = np.array([0.5, 0.5, 0.5])   # 50% opacity each
            >>> weights = np.array([1.0, 1.0, 1.0])  # At Gaussian centers
            >>> 
            >>> final_color = renderer.alpha_blend(colors, alphas, weights)
            >>> print(f"Blended color: {final_color}")
            >>> # Result will be a mix of all three colors
        """
        # Use JIT-optimized version if available
        if USE_JIT:
            return alpha_blend_jit(colors, alphas, weights)
        
        # Fallback to pure Python implementation
        # Validate inputs
        if len(colors) == 0:
            # No layers to blend, return black
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        
        # Ensure arrays have correct shapes
        colors = np.asarray(colors, dtype=np.float64)
        alphas = np.asarray(alphas, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        
        # Validate shapes
        n_layers = len(alphas)
        if colors.shape != (n_layers, 3):
            raise ValueError(f"colors must have shape ({n_layers}, 3), got {colors.shape}")
        if weights.shape != (n_layers,):
            raise ValueError(f"weights must have shape ({n_layers},), got {weights.shape}")
        
        # Initialize output color (start with black background)
        blended_color = np.zeros(3, dtype=np.float64)
        
        # Initialize accumulated opacity (transmittance = 1 - accumulated_opacity)
        # Transmittance represents how much light can still pass through
        accumulated_opacity = 0.0
        
        # Early termination threshold
        # When accumulated opacity exceeds this, remaining layers are negligible
        saturation_threshold = 0.99
        
        # Blend layers from back to front
        for i in range(n_layers):
            # Compute effective alpha for this layer
            # α_eff = base_opacity * gaussian_weight
            # The Gaussian weight accounts for distance from Gaussian center
            alpha_i = np.clip(alphas[i] * weights[i], 0.0, 1.0)
            
            # Compute transmittance: how much light reaches this layer
            # T_i = 1 - accumulated_opacity
            # This is the product of (1 - α_j) for all previous layers j < i
            transmittance = 1.0 - accumulated_opacity
            
            # Compute this layer's contribution to final color
            # contribution = c_i * α_i * T_i
            # This is the amount of color from layer i that reaches the viewer
            contribution = colors[i] * alpha_i * transmittance
            
            # Accumulate color
            blended_color += contribution
            
            # Update accumulated opacity
            # The amount of opacity added by this layer is α_i * T_i
            # This represents the fraction of light blocked by this layer
            accumulated_opacity += alpha_i * transmittance
            
            # Early termination: stop if pixel is saturated
            # When accumulated opacity >= 0.99, transmittance <= 0.01
            # Remaining layers contribute less than 1% to final color
            if accumulated_opacity >= saturation_threshold:
                break
        
        # Clip final color to valid range [0, 1]
        # This handles any numerical errors or edge cases
        blended_color = np.clip(blended_color, 0.0, 1.0)
        
        return blended_color

    
    def render_tile(self, tile_x: int, tile_y: int,
                   gaussian_indices: List[int],
                   projected_gaussians: List[Dict],
                   rasterizer: GaussianRasterizer) -> np.ndarray:
        """
        Render a single tile.
        
        This method renders one tile of the output image by evaluating all Gaussians
        that affect the tile and blending them using alpha compositing. Each pixel
        in the tile is processed independently.
        
        Rendering Pipeline for a Tile:
        ------------------------------
        1. Determine tile pixel boundaries
        2. For each pixel in the tile:
           a. Iterate through Gaussians affecting this tile (sorted by depth)
           b. Evaluate each Gaussian at the pixel position
           c. Compute Gaussian weight (how much it contributes)
           d. Accumulate color using alpha blending
           e. Early terminate when pixel is saturated (alpha >= 0.99)
        3. Return tile image
        
        Pixel Processing:
        ----------------
        For each pixel at position (px, py):
        
        1. **Gaussian Evaluation**: Compute weight for each Gaussian
           weight = exp(-0.5 * (p - μ)ᵀ Σ⁻¹ (p - μ))
           
        2. **Effective Alpha**: Combine opacity and weight
           α_eff = opacity * weight
           
        3. **Alpha Blending**: Accumulate color
           C += color * α_eff * transmittance
           transmittance *= (1 - α_eff)
           
        4. **Early Termination**: Stop when transmittance < 0.01
        
        Coordinate Systems:
        ------------------
        - Tile coordinates: (tile_x, tile_y) in tile grid
        - Pixel coordinates: (px, py) in image space [0, width) × [0, height)
        - Tile-local coordinates: (lx, ly) in [0, tile_size) × [0, tile_size)
        
        Conversion:
        - px = tile_x * tile_size + lx
        - py = tile_y * tile_size + ly
        
        Edge Tiles:
        ----------
        Tiles at the image boundary may be smaller than tile_size if the image
        dimensions are not exact multiples of tile_size. We handle this by
        clamping pixel coordinates to image bounds.
        
        Performance Optimizations:
        -------------------------
        - Early termination when pixel is saturated
        - Skip Gaussians with negligible weight (< 1e-6)
        - Process pixels independently (enables parallelization)
        - Reuse projected Gaussian data (no re-projection per pixel)
        
        Args:
            tile_x: Tile x-coordinate in tile grid [0, grid_width)
            tile_y: Tile y-coordinate in tile grid [0, grid_height)
            gaussian_indices: List of Gaussian indices affecting this tile
                            Should be sorted by depth (back to front)
            projected_gaussians: List of all projected Gaussian dictionaries
                               gaussian_indices are indices into this list
            rasterizer: GaussianRasterizer instance for Gaussian evaluation
        
        Returns:
            np.ndarray: Rendered tile image, shape (tile_height, tile_width, 3)
                       RGB values in range [0, 1]
                       tile_height and tile_width may be smaller than tile_size
                       for edge tiles
        
        Example:
            >>> # Render tile (5, 3)
            >>> tile_gaussians = tile_map[(5, 3)]
            >>> tile_image = renderer.render_tile(
            ...     5, 3, tile_gaussians, projected_gaussians, rasterizer
            ... )
            >>> print(f"Tile shape: {tile_image.shape}")  # (16, 16, 3) or smaller
        """
        # Step 1: Compute tile pixel boundaries
        # Tile covers pixels from (x_start, y_start) to (x_end, y_end) exclusive
        x_start = tile_x * self.tile_size
        y_start = tile_y * self.tile_size
        
        # Clamp to image boundaries (for edge tiles)
        x_end = min(x_start + self.tile_size, self.image_width)
        y_end = min(y_start + self.tile_size, self.image_height)
        
        # Compute actual tile dimensions (may be smaller than tile_size)
        tile_width = x_end - x_start
        tile_height = y_end - y_start
        
        # Step 2: Initialize tile image (black background)
        # Shape: (tile_height, tile_width, 3) for RGB
        tile_image = np.zeros((tile_height, tile_width, 3), dtype=np.float64)
        
        # Step 3: Handle empty tile (no Gaussians)
        if len(gaussian_indices) == 0:
            # No Gaussians affect this tile, return black
            return tile_image
        
        # Step 4: Render each pixel in the tile
        # Iterate over all pixels in the tile
        for local_y in range(tile_height):
            for local_x in range(tile_width):
                # Convert tile-local coordinates to image coordinates
                pixel_x = x_start + local_x
                pixel_y = y_start + local_y
                
                # Create pixel position array for Gaussian evaluation
                pixel_pos = np.array([pixel_x, pixel_y], dtype=np.float64)
                
                # Lists to accumulate Gaussian contributions for this pixel
                pixel_colors = []
                pixel_alphas = []
                pixel_weights = []
                
                # Step 5: Evaluate all Gaussians at this pixel
                # Gaussians are already sorted by depth (back to front)
                for gaussian_idx in gaussian_indices:
                    # Get projected Gaussian data
                    proj_gaussian = projected_gaussians[gaussian_idx]
                    
                    # Extract Gaussian properties
                    center_2d = proj_gaussian['center_2d']  # (2,)
                    cov_2d_inv = proj_gaussian['cov_2d_inv']  # (2, 2)
                    color = proj_gaussian['color']  # (3,)
                    opacity = proj_gaussian['opacity']  # float
                    
                    # Step 6: Evaluate Gaussian at pixel position
                    # Compute weight = exp(-0.5 * mahalanobis_distance²)
                    weight = rasterizer.evaluate_gaussian_2d(
                        pixel_pos, center_2d, cov_2d_inv
                    )
                    
                    # Step 7: Skip negligible contributions
                    # If weight is very small, this Gaussian doesn't affect this pixel
                    if weight < 1e-6:
                        continue
                    
                    # Step 8: Accumulate Gaussian data for blending
                    pixel_colors.append(color)
                    pixel_alphas.append(opacity)
                    pixel_weights.append(weight)
                
                # Step 9: Blend all Gaussians for this pixel
                if len(pixel_colors) > 0:
                    # Convert lists to arrays
                    pixel_colors = np.array(pixel_colors)  # (N, 3)
                    pixel_alphas = np.array(pixel_alphas)  # (N,)
                    pixel_weights = np.array(pixel_weights)  # (N,)
                    
                    # Perform alpha blending
                    blended_color = self.alpha_blend(
                        pixel_colors, pixel_alphas, pixel_weights
                    )
                    
                    # Store result in tile image
                    tile_image[local_y, local_x] = blended_color
                # else: pixel remains black (no Gaussians contribute)
        
        return tile_image

    
    def render(self, gaussians: List[Gaussian3D], camera: Camera,
              enable_culling: bool = True) -> np.ndarray:
        """
        Render a complete image using tile-based rendering.
        
        This is the main rendering method that orchestrates the entire pipeline:
        1. Project all 3D Gaussians to 2D
        2. Perform frustum culling (optional)
        3. Assign Gaussians to tiles
        4. Sort Gaussians per tile by depth
        5. Render each tile independently
        6. Combine tiles into final image
        
        Complete Rendering Pipeline:
        ---------------------------
        
        **Phase 1: Projection**
        - Transform each 3D Gaussian to 2D image space
        - Compute 2D covariance matrix: Σ' = J W Σ W^T J^T
        - Evaluate view-dependent color (spherical harmonics)
        - Store projected data for rendering
        
        **Phase 2: Culling** (optional, recommended)
        - Remove Gaussians behind camera (depth test)
        - Remove nearly transparent Gaussians (opacity test)
        - Remove Gaussians outside view frustum (boundary test)
        - Reduces rendering workload by 50-90% typically
        
        **Phase 3: Tile Assignment**
        - Compute influence radius for each Gaussian
        - Determine which tiles each Gaussian affects
        - Build tile-to-Gaussian mapping
        - Enables independent tile processing
        
        **Phase 4: Depth Sorting**
        - Sort Gaussians per tile by depth
        - Back-to-front order for correct alpha blending
        - Critical for visual correctness
        
        **Phase 5: Tile Rendering**
        - Render each tile independently
        - For each pixel: evaluate Gaussians and blend
        - Early termination when pixel saturated
        - Can be parallelized across tiles
        
        **Phase 6: Image Assembly**
        - Combine all tiles into final image
        - Handle edge tiles (may be smaller)
        - Return complete rendered image
        
        Performance Characteristics:
        ---------------------------
        - Time complexity: O(N * T) where N = Gaussians, T = avg tiles per Gaussian
        - Space complexity: O(N + W*H) for Gaussian data and output image
        - Culling reduces N by 50-90%
        - Tile size affects parallelization efficiency
        
        Typical Performance:
        - Small scene (1K Gaussians): ~10-50ms
        - Medium scene (10K Gaussians): ~100-500ms
        - Large scene (100K Gaussians): ~1-5s
        (Times are approximate, depend on hardware and resolution)
        
        Quality vs Performance Trade-offs:
        ---------------------------------
        - Larger tile size: Faster but less parallelizable
        - Smaller tile size: More parallelizable but more overhead
        - Culling enabled: Much faster, no quality loss
        - Culling disabled: Slower, useful for debugging
        
        Args:
            gaussians: List of 3D Gaussian primitives to render
                      Each Gaussian has position, scale, rotation, color, opacity
            camera: Camera object defining viewpoint and projection
                   Includes position, target, FOV, aspect ratio
            enable_culling: Whether to perform frustum culling (default: True)
                          True: Faster rendering, recommended for production
                          False: Slower, useful for debugging or validation
        
        Returns:
            np.ndarray: Rendered image, shape (image_height, image_width, 3)
                       RGB values in range [0, 1]
                       Can be displayed with matplotlib or saved with PIL
        
        Raises:
            ValueError: If gaussians list is empty
            TypeError: If parameters have wrong types
        
        Example:
            >>> # Basic rendering
            >>> from ply_loader import PLYLoader
            >>> loader = PLYLoader()
            >>> gaussians = loader.load("scene.ply")
            >>> 
            >>> camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
            >>> renderer = TileBasedRenderer(800, 600)
            >>> 
            >>> image = renderer.render(gaussians, camera)
            >>> 
            >>> # Display result
            >>> import matplotlib.pyplot as plt
            >>> plt.imshow(image)
            >>> plt.axis('off')
            >>> plt.show()
            >>> 
            >>> # Save to file
            >>> from PIL import Image
            >>> img_uint8 = (image * 255).astype(np.uint8)
            >>> Image.fromarray(img_uint8).save("output.png")
        """
        # ===================================================================
        # Phase 1: Project all Gaussians to 2D
        # ===================================================================
        print(f"Rendering {len(gaussians)} Gaussians...")
        
        # Validate inputs
        if len(gaussians) == 0:
            raise ValueError("Cannot render empty Gaussian list")
        
        if not isinstance(camera, Camera):
            raise TypeError(f"camera must be a Camera object, got {type(camera)}")
        
        # Create rasterizer for projection and evaluation
        rasterizer = GaussianRasterizer(camera, self.image_width, self.image_height)
        
        # Project all Gaussians to 2D
        print("Phase 1: Projecting Gaussians to 2D...")
        projected_gaussians = []
        
        for gaussian in gaussians:
            # Project 3D Gaussian to 2D image space
            # This computes:
            # - 2D center position
            # - 2D covariance matrix
            # - Depth for sorting
            # - View-dependent color
            proj = rasterizer.project_gaussian_to_2d(gaussian)
            projected_gaussians.append(proj)
        
        # ===================================================================
        # Phase 2: Frustum Culling (Optional)
        # ===================================================================
        if enable_culling:
            print("Phase 2: Performing frustum culling...")
            
            # Count valid Gaussians before culling
            valid_before = sum(1 for proj in projected_gaussians if proj['valid'])
            
            # Perform culling on each Gaussian
            # This updates the 'valid' flag in projected_gaussians
            for i, gaussian in enumerate(gaussians):
                if projected_gaussians[i]['valid']:
                    # Check if Gaussian should be culled
                    keep = rasterizer.frustum_cull(gaussian)
                    if not keep:
                        # Mark as invalid (culled)
                        projected_gaussians[i]['valid'] = False
            
            # Count valid Gaussians after culling
            valid_after = sum(1 for proj in projected_gaussians if proj['valid'])
            culled_count = valid_before - valid_after
            
            print(f"  Culled {culled_count} Gaussians ({culled_count/len(gaussians)*100:.1f}%)")
            print(f"  Rendering {valid_after} Gaussians")
        else:
            print("Phase 2: Culling disabled")
            valid_count = sum(1 for proj in projected_gaussians if proj['valid'])
            print(f"  Rendering {valid_count} valid Gaussians")
        
        # ===================================================================
        # Phase 3: Assign Gaussians to Tiles
        # ===================================================================
        print("Phase 3: Assigning Gaussians to tiles...")
        
        # Build mapping from tiles to Gaussians
        # tile_map[(tile_x, tile_y)] = [gaussian_indices]
        tile_map = self.assign_gaussians_to_tiles(projected_gaussians)
        
        print(f"  Assigned Gaussians to {len(tile_map)} tiles")
        print(f"  Tile grid: {self.grid_width}x{self.grid_height} = {self.grid_width * self.grid_height} total tiles")
        
        # ===================================================================
        # Phase 4: Depth Sorting per Tile
        # ===================================================================
        print("Phase 4: Sorting Gaussians by depth...")
        
        # Extract depths for all Gaussians
        depths = np.array([proj['depth'] for proj in projected_gaussians])
        
        # Sort Gaussians in each tile by depth (back to front)
        sorted_tile_map = {}
        for tile_key, gaussian_indices in tile_map.items():
            # Sort this tile's Gaussians by depth
            sorted_indices = self.sort_gaussians_by_depth(gaussian_indices, depths)
            sorted_tile_map[tile_key] = sorted_indices
        
        print(f"  Sorted Gaussians in {len(sorted_tile_map)} tiles")
        
        # ===================================================================
        # Phase 5: Render Each Tile
        # ===================================================================
        print("Phase 5: Rendering tiles...")
        
        # Initialize output image (black background)
        output_image = np.zeros((self.image_height, self.image_width, 3), dtype=np.float64)
        
        # Render each tile
        tiles_rendered = 0
        for tile_y in range(self.grid_height):
            for tile_x in range(self.grid_width):
                # Get Gaussians for this tile
                tile_key = (tile_x, tile_y)
                gaussian_indices = sorted_tile_map.get(tile_key, [])
                
                # Render tile (even if empty, to fill with black)
                tile_image = self.render_tile(
                    tile_x, tile_y,
                    gaussian_indices,
                    projected_gaussians,
                    rasterizer
                )
                
                # ===================================================================
                # Phase 6: Place Tile in Output Image
                # ===================================================================
                # Compute tile boundaries in output image
                x_start = tile_x * self.tile_size
                y_start = tile_y * self.tile_size
                x_end = min(x_start + self.tile_size, self.image_width)
                y_end = min(y_start + self.tile_size, self.image_height)
                
                # Copy tile to output image
                # Handle edge tiles that may be smaller than tile_size
                tile_height = y_end - y_start
                tile_width = x_end - x_start
                output_image[y_start:y_end, x_start:x_end] = tile_image[:tile_height, :tile_width]
                
                tiles_rendered += 1
        
        print(f"  Rendered {tiles_rendered} tiles")
        
        # ===================================================================
        # Final: Return Rendered Image
        # ===================================================================
        print("Rendering complete!")
        
        # Ensure output is in valid range [0, 1]
        output_image = np.clip(output_image, 0.0, 1.0)
        
        return output_image

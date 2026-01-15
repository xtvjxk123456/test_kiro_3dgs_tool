"""
PLY Loader Module

This module handles loading point cloud data from PLY (Polygon File Format) files
and initializing 3D Gaussian primitives from the loaded data.

PLY Format Support:
- Positions (x, y, z)
- Colors (red, green, blue) or spherical harmonics coefficients
- Normals (nx, ny, nz) - optional
- Scales (scale_0, scale_1, scale_2) - optional
- Rotations (rot_0, rot_1, rot_2, rot_3) - quaternion, optional
- Opacity (opacity) - optional

References:
- PLY file format specification
- 3D Gaussian Splatting data format
"""

import numpy as np
from typing import Dict, List, Optional
from gaussian_model import Gaussian3D


class PLYLoader:
    """
    Loader for PLY format point cloud files.
    
    Supports loading standard point cloud data and Gaussian Splatting parameters.
    """
    
    def __init__(self):
        """Initialize the PLY loader."""
        pass
    
    def load(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load PLY file and extract point cloud data.
        
        This method supports both standard point cloud PLY files and 3D Gaussian Splatting
        PLY files with additional parameters like scales, rotations, and spherical harmonics.
        
        PLY File Format Overview:
        ------------------------
        PLY (Polygon File Format) is a simple format for storing 3D data. It consists of:
        1. Header: Describes the data structure
        2. Data: The actual vertex/face data
        
        Standard Properties (always expected):
        - x, y, z: 3D position coordinates
        
        Optional Properties (detected automatically):
        - red, green, blue: RGB color values (0-255)
        - nx, ny, nz: Normal vectors
        - scale_0, scale_1, scale_2: Gaussian scale parameters
        - rot_0, rot_1, rot_2, rot_3: Rotation quaternion (qr, qi, qj, qk)
        - opacity: Opacity/alpha value
        - f_dc_0, f_dc_1, f_dc_2: Spherical harmonics degree 0 coefficients
        - f_rest_*: Higher degree spherical harmonics coefficients
        
        Args:
            filepath: Path to PLY file
            
        Returns:
            Dictionary containing:
            - 'positions': (N, 3) 3D positions - always present
            - 'colors': (N, 3) RGB colors in [0, 1] range - if RGB data found
            - 'sh_coeffs': (N, K, 3) spherical harmonics coefficients - if SH data found
            - 'scales': (N, 3) scales - if scale data found
            - 'rotations': (N, 4) quaternions [qr, qi, qj, qk] - if rotation data found
            - 'opacities': (N,) opacities in [0, 1] range - if opacity data found
            - 'normals': (N, 3) normals - if normal data found
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is invalid or required data is missing
            IOError: If file cannot be read
        """
        import os
        
        # Check if file exists
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"PLY file not found: {filepath}")
        
        try:
            # Try to use plyfile library first (more robust)
            return self._load_with_plyfile(filepath)
        except ImportError:
            # Fall back to custom parser if plyfile is not available
            print("Warning: plyfile library not available, using custom parser")
            return self._load_with_custom_parser(filepath)
        except Exception as e:
            # If plyfile fails, try custom parser as backup
            print(f"Warning: plyfile failed ({e}), trying custom parser")
            return self._load_with_custom_parser(filepath)
    
    def _load_with_plyfile(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load PLY file using the plyfile library.
        
        This is the preferred method as plyfile handles various PLY format variations
        and edge cases more robustly than a custom parser.
        
        Args:
            filepath: Path to PLY file
            
        Returns:
            Dictionary with loaded data
        """
        from plyfile import PlyData
        
        # Load PLY file
        try:
            ply_data = PlyData.read(filepath)
        except Exception as e:
            raise ValueError(f"Failed to read PLY file {filepath}: {e}")
        
        # Extract vertex data (PLY files typically store points as vertices)
        if 'vertex' not in ply_data:
            raise ValueError(f"PLY file {filepath} does not contain vertex data")
        
        vertices = ply_data['vertex']
        num_points = len(vertices)
        
        if num_points == 0:
            raise ValueError(f"PLY file {filepath} contains no vertices")
        
        result = {}
        
        # Extract positions (required)
        try:
            positions = np.column_stack([
                vertices['x'].astype(np.float64),
                vertices['y'].astype(np.float64),
                vertices['z'].astype(np.float64)
            ])
            result['positions'] = positions
        except KeyError as e:
            raise ValueError(f"PLY file missing required position coordinate: {e}")
        
        # Extract colors (optional)
        # Try RGB first (standard point cloud format)
        if all(prop in vertices.dtype.names for prop in ['red', 'green', 'blue']):
            colors = np.column_stack([
                vertices['red'].astype(np.float64),
                vertices['green'].astype(np.float64),
                vertices['blue'].astype(np.float64)
            ])
            # Convert from [0, 255] to [0, 1] range
            colors = colors / 255.0
            colors = np.clip(colors, 0.0, 1.0)
            result['colors'] = colors
        
        # Extract spherical harmonics coefficients (optional)
        # Check for degree 0 coefficients (f_dc_0, f_dc_1, f_dc_2)
        sh_degree_0_props = ['f_dc_0', 'f_dc_1', 'f_dc_2']
        if all(prop in vertices.dtype.names for prop in sh_degree_0_props):
            # Start with degree 0 coefficients
            sh_coeffs_list = []
            
            # Degree 0: 1 coefficient per color channel
            degree_0 = np.column_stack([
                vertices['f_dc_0'].astype(np.float64),
                vertices['f_dc_1'].astype(np.float64),
                vertices['f_dc_2'].astype(np.float64)
            ])
            sh_coeffs_list.append(degree_0)
            
            # Check for degree 1 coefficients (f_rest_0 to f_rest_8)
            # Degree 1 has 3 additional coefficients per channel (9 total)
            degree_1_props = [f'f_rest_{i}' for i in range(9)]
            if all(prop in vertices.dtype.names for prop in degree_1_props):
                # Reshape degree 1 coefficients: 9 values -> 3 coeffs x 3 channels
                degree_1_data = np.column_stack([
                    vertices[prop].astype(np.float64) for prop in degree_1_props
                ])
                # Reshape from (N, 9) to (N, 3, 3) then transpose to (N, 3, 3)
                degree_1 = degree_1_data.reshape(num_points, 3, 3)
                
                # Combine degree 0 and degree 1: (N, 1, 3) + (N, 3, 3) = (N, 4, 3)
                degree_0_expanded = degree_0.reshape(num_points, 1, 3)
                sh_coeffs = np.concatenate([degree_0_expanded, degree_1], axis=1)
                result['sh_coeffs'] = sh_coeffs
            else:
                # Only degree 0 available: (N, 3) -> (N, 1, 3)
                sh_coeffs = degree_0.reshape(num_points, 1, 3)
                result['sh_coeffs'] = sh_coeffs
        
        # Extract scales (optional)
        scale_props = ['scale_0', 'scale_1', 'scale_2']
        if all(prop in vertices.dtype.names for prop in scale_props):
            scales = np.column_stack([
                vertices['scale_0'].astype(np.float64),
                vertices['scale_1'].astype(np.float64),
                vertices['scale_2'].astype(np.float64)
            ])
            # Ensure scales are positive (take absolute value and add small epsilon)
            scales = np.abs(scales) + 1e-6
            result['scales'] = scales
        
        # Extract rotations (optional)
        # Quaternion format: [qr, qi, qj, qk] where qr is the real part
        rotation_props = ['rot_0', 'rot_1', 'rot_2', 'rot_3']
        if all(prop in vertices.dtype.names for prop in rotation_props):
            rotations = np.column_stack([
                vertices['rot_0'].astype(np.float64),  # qr (real part)
                vertices['rot_1'].astype(np.float64),  # qi
                vertices['rot_2'].astype(np.float64),  # qj
                vertices['rot_3'].astype(np.float64)   # qk
            ])
            # Normalize quaternions to unit length
            norms = np.linalg.norm(rotations, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)  # Prevent division by zero
            rotations = rotations / norms
            result['rotations'] = rotations
        
        # Extract opacities (optional)
        if 'opacity' in vertices.dtype.names:
            opacities = vertices['opacity'].astype(np.float64)
            # Clip to [0, 1] range
            opacities = np.clip(opacities, 0.0, 1.0)
            result['opacities'] = opacities
        
        # Extract normals (optional)
        normal_props = ['nx', 'ny', 'nz']
        if all(prop in vertices.dtype.names for prop in normal_props):
            normals = np.column_stack([
                vertices['nx'].astype(np.float64),
                vertices['ny'].astype(np.float64),
                vertices['nz'].astype(np.float64)
            ])
            # Normalize normal vectors
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            # Only normalize if norm > 0 (avoid division by zero)
            valid_normals = norms > 1e-10
            normals[valid_normals.flatten()] /= norms[valid_normals]
            result['normals'] = normals
        
        return result
    
    def _load_with_custom_parser(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load PLY file using a custom parser.
        
        This is a fallback method when plyfile library is not available.
        It implements a basic PLY parser that handles the most common formats.
        
        PLY File Structure:
        ------------------
        ply
        format ascii 1.0
        element vertex <count>
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        end_header
        <vertex data>
        
        Args:
            filepath: Path to PLY file
            
        Returns:
            Dictionary with loaded data
        """
        result = {}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except Exception as e:
            raise IOError(f"Failed to read PLY file {filepath}: {e}")
        
        if not lines:
            raise ValueError(f"PLY file {filepath} is empty")
        
        # Parse header
        if not lines[0].strip().lower().startswith('ply'):
            raise ValueError(f"File {filepath} is not a valid PLY file (missing 'ply' header)")
        
        header_end = -1
        vertex_count = 0
        properties = []
        
        for i, line in enumerate(lines):
            line = line.strip().lower()
            
            if line == 'end_header':
                header_end = i
                break
            elif line.startswith('element vertex'):
                try:
                    vertex_count = int(line.split()[-1])
                except (ValueError, IndexError):
                    raise ValueError(f"Invalid vertex count in PLY header: {line}")
            elif line.startswith('property'):
                # Parse property definition: "property <type> <name>"
                parts = line.split()
                if len(parts) >= 3:
                    prop_type = parts[1]
                    prop_name = parts[2]
                    properties.append((prop_name, prop_type))
        
        if header_end == -1:
            raise ValueError(f"PLY file {filepath} missing 'end_header'")
        
        if vertex_count == 0:
            raise ValueError(f"PLY file {filepath} contains no vertices")
        
        if not properties:
            raise ValueError(f"PLY file {filepath} has no vertex properties")
        
        # Check for required position properties
        prop_names = [prop[0] for prop in properties]
        if not all(coord in prop_names for coord in ['x', 'y', 'z']):
            raise ValueError(f"PLY file {filepath} missing required position coordinates (x, y, z)")
        
        # Parse vertex data
        data_lines = lines[header_end + 1:header_end + 1 + vertex_count]
        
        if len(data_lines) < vertex_count:
            raise ValueError(f"PLY file {filepath} has insufficient vertex data")
        
        # Parse all vertex data into a structured array
        vertex_data = []
        for line_num, line in enumerate(data_lines):
            values = line.strip().split()
            if len(values) != len(properties):
                raise ValueError(
                    f"PLY file {filepath} line {header_end + 2 + line_num}: "
                    f"expected {len(properties)} values, got {len(values)}"
                )
            
            # Convert values to appropriate types
            row = []
            for (prop_name, prop_type), value_str in zip(properties, values):
                try:
                    if prop_type in ['float', 'float32', 'float64']:
                        value = float(value_str)
                    elif prop_type in ['int', 'int32', 'uint', 'uint32', 'uchar', 'uint8']:
                        value = int(value_str)
                    else:
                        # Default to float for unknown types
                        value = float(value_str)
                    row.append(value)
                except ValueError:
                    raise ValueError(
                        f"PLY file {filepath} line {header_end + 2 + line_num}: "
                        f"invalid {prop_type} value '{value_str}' for property '{prop_name}'"
                    )
            
            vertex_data.append(row)
        
        # Convert to numpy array
        vertex_array = np.array(vertex_data, dtype=np.float64)
        num_points = vertex_array.shape[0]  # Get number of points for later use
        
        # Create property name to column index mapping
        prop_to_col = {prop_name: i for i, (prop_name, _) in enumerate(properties)}
        
        # Extract positions (required)
        positions = np.column_stack([
            vertex_array[:, prop_to_col['x']],
            vertex_array[:, prop_to_col['y']],
            vertex_array[:, prop_to_col['z']]
        ])
        result['positions'] = positions
        
        # Extract colors (optional)
        if all(prop in prop_to_col for prop in ['red', 'green', 'blue']):
            colors = np.column_stack([
                vertex_array[:, prop_to_col['red']],
                vertex_array[:, prop_to_col['green']],
                vertex_array[:, prop_to_col['blue']]
            ])
            # Convert from [0, 255] to [0, 1] range
            colors = colors / 255.0
            colors = np.clip(colors, 0.0, 1.0)
            result['colors'] = colors
        
        # Extract other optional properties using the same pattern as plyfile version
        # (scales, rotations, opacities, normals, spherical harmonics)
        
        # Extract scales (optional)
        if all(prop in prop_to_col for prop in ['scale_0', 'scale_1', 'scale_2']):
            scales = np.column_stack([
                vertex_array[:, prop_to_col['scale_0']],
                vertex_array[:, prop_to_col['scale_1']],
                vertex_array[:, prop_to_col['scale_2']]
            ])
            scales = np.abs(scales) + 1e-6  # Ensure positive
            result['scales'] = scales
        
        # Extract rotations (optional)
        if all(prop in prop_to_col for prop in ['rot_0', 'rot_1', 'rot_2', 'rot_3']):
            rotations = np.column_stack([
                vertex_array[:, prop_to_col['rot_0']],
                vertex_array[:, prop_to_col['rot_1']],
                vertex_array[:, prop_to_col['rot_2']],
                vertex_array[:, prop_to_col['rot_3']]
            ])
            # Normalize quaternions
            norms = np.linalg.norm(rotations, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            rotations = rotations / norms
            result['rotations'] = rotations
        
        # Extract opacities (optional)
        if 'opacity' in prop_to_col:
            opacities = vertex_array[:, prop_to_col['opacity']]
            opacities = np.clip(opacities, 0.0, 1.0)
            result['opacities'] = opacities
        
        # Extract spherical harmonics coefficients (optional)
        sh_degree_0_props = ['f_dc_0', 'f_dc_1', 'f_dc_2']
        if all(prop in prop_to_col for prop in sh_degree_0_props):
            # Start with degree 0 coefficients
            degree_0 = np.column_stack([
                vertex_array[:, prop_to_col['f_dc_0']],
                vertex_array[:, prop_to_col['f_dc_1']],
                vertex_array[:, prop_to_col['f_dc_2']]
            ])
            
            # Check for degree 1 coefficients (f_rest_0 to f_rest_8)
            degree_1_props = [f'f_rest_{i}' for i in range(9)]
            if all(prop in prop_to_col for prop in degree_1_props):
                # Reshape degree 1 coefficients: 9 values -> 3 coeffs x 3 channels
                degree_1_data = np.column_stack([
                    vertex_array[:, prop_to_col[prop]] for prop in degree_1_props
                ])
                degree_1 = degree_1_data.reshape(num_points, 3, 3)
                
                # Combine degree 0 and degree 1
                degree_0_expanded = degree_0.reshape(num_points, 1, 3)
                sh_coeffs = np.concatenate([degree_0_expanded, degree_1], axis=1)
                result['sh_coeffs'] = sh_coeffs
            else:
                # Only degree 0 available
                sh_coeffs = degree_0.reshape(num_points, 1, 3)
                result['sh_coeffs'] = sh_coeffs
        
        # Extract normals (optional)
        if all(prop in prop_to_col for prop in ['nx', 'ny', 'nz']):
            normals = np.column_stack([
                vertex_array[:, prop_to_col['nx']],
                vertex_array[:, prop_to_col['ny']],
                vertex_array[:, prop_to_col['nz']]
            ])
            # Normalize normal vectors
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            valid_normals = norms > 1e-10
            normals[valid_normals.flatten()] /= norms[valid_normals]
            result['normals'] = normals
        
        return result
    
    def initialize_gaussians_from_point_cloud(
        self, 
        positions: np.ndarray,
        colors: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None
    ) -> List[Gaussian3D]:
        """
        Initialize Gaussian primitives from point cloud data.
        
        This method creates 3D Gaussian primitives from basic point cloud data,
        suitable for rendering with the Gaussian Splatting pipeline. It implements
        a standard initialization strategy used in 3D Gaussian Splatting.
        
        Initialization Strategy:
        -----------------------
        1. **Position**: Use point positions directly as Gaussian centers
        2. **Color**: Use point colors if available, otherwise default to white
        3. **Scale**: Compute based on local point density (k-nearest neighbors)
        4. **Rotation**: Initialize to identity quaternion (no rotation)
        5. **Opacity**: Initialize to high value (0.9) for visibility
        
        Scale Computation:
        -----------------
        The initial scale is crucial for good rendering quality. We compute it based
        on the local point density using k-nearest neighbor distances:
        
        scale = mean(distances_to_k_nearest_neighbors) * scale_factor
        
        This ensures that each Gaussian covers an appropriate local region without
        excessive overlap or gaps.
        
        Args:
            positions: (N, 3) point positions - required
            colors: (N, 3) point colors in [0, 1] range - optional
                   If not provided, all Gaussians will be white
            normals: (N, 3) point normals - optional
                    Currently not used for initialization, but could be used
                    to orient Gaussians in future versions
            
        Returns:
            List of Gaussian3D objects, one per input point
            
        Raises:
            ValueError: If positions array has invalid shape or contains invalid values
            TypeError: If input arrays cannot be converted to numpy arrays
            
        Examples:
            >>> loader = PLYLoader()
            >>> positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            >>> colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            >>> gaussians = loader.initialize_gaussians_from_point_cloud(positions, colors)
            >>> len(gaussians)
            3
            >>> gaussians[0].position
            array([0., 0., 0.])
        """
        # Validate input positions
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3), got {positions.shape}")
        
        num_points = positions.shape[0]
        if num_points == 0:
            raise ValueError("Cannot initialize Gaussians from empty point cloud")
        
        # Validate colors if provided
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float64)
            if colors.ndim != 2 or colors.shape != (num_points, 3):
                raise ValueError(f"colors must have shape ({num_points}, 3), got {colors.shape}")
            # Ensure colors are in [0, 1] range
            colors = np.clip(colors, 0.0, 1.0)
        else:
            # Default to white color for all points
            colors = np.ones((num_points, 3), dtype=np.float64)
        
        # Validate normals if provided (currently not used but validated for future use)
        if normals is not None:
            normals = np.asarray(normals, dtype=np.float64)
            if normals.ndim != 2 or normals.shape != (num_points, 3):
                raise ValueError(f"normals must have shape ({num_points}, 3), got {normals.shape}")
        
        # Compute initial scales based on local point density
        print(f"Computing initial scales for {num_points} points...")
        initial_scales = self._compute_initial_scales(positions)
        
        # Initialize rotation to identity quaternion [qr=1, qi=0, qj=0, qk=0]
        # This means no rotation - the Gaussian is axis-aligned initially
        identity_rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        
        # Initialize opacity to a high value for visibility
        # In 3D Gaussian Splatting, opacity is typically learned during training
        # For initialization from point clouds, we use a high value so points are visible
        default_opacity = 0.9
        
        # Create Gaussian3D objects
        gaussians = []
        print(f"Creating {num_points} Gaussian primitives...")
        
        for i in range(num_points):
            # Create Gaussian with computed parameters
            gaussian = Gaussian3D(
                position=positions[i].copy(),           # 3D position from point cloud
                scale=initial_scales[i].copy(),         # Computed from local density
                rotation=identity_rotation.copy(),      # Identity quaternion
                color=colors[i].copy(),                 # Point color or default white
                opacity=default_opacity                 # High opacity for visibility
            )
            gaussians.append(gaussian)
        
        print(f"Successfully initialized {len(gaussians)} Gaussians")
        return gaussians
    
    def _compute_initial_scales(self, positions: np.ndarray, k: int = 3) -> np.ndarray:
        """
        Compute initial scales based on local point density.
        
        This method estimates appropriate Gaussian scales by analyzing the local
        neighborhood of each point. The scale determines how "spread out" each
        Gaussian appears in the rendering.
        
        Algorithm:
        ---------
        1. For each point, find its k nearest neighbors
        2. Compute the mean distance to these neighbors
        3. Use this distance as a base scale, with some adjustments:
           - Apply a scale factor to control overlap (typically 0.5-1.0)
           - Ensure minimum scale to avoid degenerate Gaussians
           - Use isotropic scaling (same scale in all directions)
        
        Mathematical Background:
        -----------------------
        The scale represents the standard deviation of the Gaussian distribution.
        For a 3D Gaussian with scale σ:
        - ~68% of the mass is within 1σ of the center
        - ~95% of the mass is within 2σ of the center
        - ~99.7% of the mass is within 3σ of the center
        
        By setting the scale to the mean nearest neighbor distance, we ensure
        that neighboring Gaussians have appropriate overlap for smooth rendering.
        
        Args:
            positions: (N, 3) point positions
            k: Number of nearest neighbors to consider (default: 3)
               Higher k gives smoother scale estimates but is more expensive
               Lower k is more sensitive to local variations
            
        Returns:
            (N, 3) initial scales for each point
            Each row contains [scale_x, scale_y, scale_z] - currently isotropic
            
        Raises:
            ValueError: If k is invalid or positions array is malformed
            
        Notes:
            - For very small point clouds (N <= k), uses all available neighbors
            - Uses isotropic scaling (same scale in all directions)
            - Could be extended to anisotropic scaling using normal information
        """
        positions = np.asarray(positions, dtype=np.float64)
        num_points = positions.shape[0]
        
        # Validate k parameter
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        
        # For very small point clouds, use all available neighbors
        effective_k = min(k, num_points - 1)
        if effective_k <= 0:
            # Single point case - use default scale
            default_scale = 0.1
            return np.full((num_points, 3), default_scale, dtype=np.float64)
        
        # Compute pairwise distances between all points
        # This is O(N²) but acceptable for typical point cloud sizes
        # For very large point clouds, could use approximate nearest neighbors
        print(f"Computing pairwise distances for {num_points} points...")
        
        # Use broadcasting to compute all pairwise distances efficiently
        # positions: (N, 3), positions[:, None, :]: (N, 1, 3), positions[None, :, :]: (1, N, 3)
        # diff: (N, N, 3), distances: (N, N)
        diff = positions[:, None, :] - positions[None, :, :]
        distances = np.linalg.norm(diff, axis=2)
        
        # For each point, find the k+1 nearest neighbors (including itself)
        # We'll exclude the point itself (distance 0) and take the next k
        scales = np.zeros((num_points, 3), dtype=np.float64)
        
        for i in range(num_points):
            # Get distances from point i to all other points
            point_distances = distances[i]
            
            # Sort distances and take the k+1 smallest (including self at distance 0)
            sorted_indices = np.argsort(point_distances)
            
            # Skip the first index (self, distance=0) and take the next effective_k
            neighbor_distances = point_distances[sorted_indices[1:effective_k + 1]]
            
            # Compute mean distance to neighbors
            if len(neighbor_distances) > 0:
                mean_distance = np.mean(neighbor_distances)
            else:
                # Fallback for edge cases
                mean_distance = 0.1
            
            # Apply scale factor and minimum scale constraints
            # Scale factor of 0.6 provides good overlap without excessive blurring
            scale_factor = 0.6
            min_scale = 0.01  # Prevent degenerate Gaussians
            max_scale = 10.0  # Prevent excessively large Gaussians
            
            computed_scale = mean_distance * scale_factor
            computed_scale = np.clip(computed_scale, min_scale, max_scale)
            
            # Use isotropic scaling (same scale in all directions)
            # Future enhancement: could use anisotropic scaling based on local geometry
            scales[i] = [computed_scale, computed_scale, computed_scale]
        
        print(f"Scale statistics: min={np.min(scales):.4f}, "
              f"max={np.max(scales):.4f}, mean={np.mean(scales):.4f}")
        
        return scales
    
    def load_and_initialize(self, filepath: str) -> List[Gaussian3D]:
        """
        Convenience method to load PLY file and initialize Gaussians in one step.
        
        This method combines the load() and initialize_gaussians_from_point_cloud()
        methods for common use cases where you want to go directly from a PLY file
        to a list of Gaussian3D objects.
        
        Args:
            filepath: Path to PLY file
            
        Returns:
            List of Gaussian3D objects initialized from the PLY data
            
        Raises:
            Same exceptions as load() and initialize_gaussians_from_point_cloud()
            
        Examples:
            >>> loader = PLYLoader()
            >>> gaussians = loader.load_and_initialize("scene.ply")
            >>> print(f"Loaded {len(gaussians)} Gaussians")
        """
        # Load PLY data
        data = self.load(filepath)
        
        # Extract required and optional data
        positions = data['positions']
        colors = data.get('colors', None)
        normals = data.get('normals', None)
        
        # If PLY contains Gaussian Splatting parameters, use them directly
        if 'scales' in data and 'rotations' in data:
            print("PLY file contains Gaussian Splatting parameters, using them directly...")
            return self._initialize_from_gaussian_data(data)
        else:
            print("PLY file contains basic point cloud data, computing Gaussian parameters...")
            return self.initialize_gaussians_from_point_cloud(positions, colors, normals)
    
    def _initialize_from_gaussian_data(self, data: Dict[str, np.ndarray]) -> List[Gaussian3D]:
        """
        Initialize Gaussians from PLY data that already contains Gaussian parameters.
        
        This method handles PLY files that were exported from trained Gaussian Splatting
        models and already contain optimized scales, rotations, opacities, etc.
        
        Args:
            data: Dictionary from load() method containing Gaussian parameters
            
        Returns:
            List of Gaussian3D objects with parameters from PLY file
        """
        positions = data['positions']
        num_points = positions.shape[0]
        
        # Extract or default parameters
        scales = data.get('scales', np.ones((num_points, 3)) * 0.1)
        rotations = data.get('rotations', np.tile([1.0, 0.0, 0.0, 0.0], (num_points, 1)))
        opacities = data.get('opacities', np.ones(num_points) * 0.9)
        
        # Handle colors vs spherical harmonics
        if 'sh_coeffs' in data:
            # Use spherical harmonics for view-dependent colors
            sh_coeffs = data['sh_coeffs']
            # Determine SH degree from coefficient count
            num_coeffs = sh_coeffs.shape[1]
            if num_coeffs == 1:
                sh_degree = 0
            elif num_coeffs == 4:
                sh_degree = 1
            elif num_coeffs == 9:
                sh_degree = 2
            else:
                raise ValueError(f"Unsupported number of SH coefficients: {num_coeffs}")
            
            gaussians = []
            for i in range(num_points):
                gaussian = Gaussian3D(
                    position=positions[i],
                    scale=scales[i],
                    rotation=rotations[i],
                    opacity=opacities[i],
                    sh_coeffs=sh_coeffs[i],
                    sh_degree=sh_degree
                )
                gaussians.append(gaussian)
        else:
            # Use simple RGB colors
            colors = data.get('colors', np.ones((num_points, 3)))
            
            gaussians = []
            for i in range(num_points):
                gaussian = Gaussian3D(
                    position=positions[i],
                    scale=scales[i],
                    rotation=rotations[i],
                    color=colors[i],
                    opacity=opacities[i]
                )
                gaussians.append(gaussian)
        
        print(f"Initialized {len(gaussians)} Gaussians from PLY Gaussian Splatting data")
        return gaussians

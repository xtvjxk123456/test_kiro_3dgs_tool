"""
Camera Controller Module

This module defines the Camera class which manages camera parameters
and transformations for viewing the 3D scene.
"""

import numpy as np


class Camera:
    """
    Manages camera parameters and transformations.
    
    Attributes:
        position (np.ndarray): Camera position, shape (3,)
        target (np.ndarray): Look-at target, shape (3,)
        up (np.ndarray): Up direction, shape (3,)
        fov (float): Field of view in degrees
        aspect_ratio (float): Aspect ratio (width/height)
    """
    
    def __init__(self, position=None, target=None, up=None, fov=60.0, aspect_ratio=1.0):
        """
        Initialize the camera.
        
        Args:
            position: Camera position [x, y, z], default [0, 0, 5]
                     Can be list, tuple, or numpy array - automatically converted
            target: Look-at target [x, y, z], default [0, 0, 0]
                   Can be list, tuple, or numpy array - automatically converted
            up: Up direction [x, y, z], default [0, 1, 0]
               Can be list, tuple, or numpy array - automatically converted
            fov: Field of view in degrees, default 60.0
            aspect_ratio: Aspect ratio, default 1.0
            
        Raises:
            ValueError: If parameters have invalid shapes or values
            TypeError: If parameters cannot be converted to arrays
        """
        # Use property setters for automatic type conversion and validation
        self.position = position if position is not None else [0, 0, 5]
        self.target = target if target is not None else [0, 0, 0]
        self.up = up if up is not None else [0, 1, 0]
        
        # Validate FOV
        try:
            self.fov = float(fov)
        except (ValueError, TypeError) as e:
            raise TypeError(f"FOV must be a number: {e}")
        
        if self.fov <= 0 or self.fov >= 180:
            raise ValueError(f"FOV must be in range (0, 180) degrees, got {self.fov}")
        
        # Validate aspect ratio
        try:
            self.aspect_ratio = float(aspect_ratio)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Aspect ratio must be a number: {e}")
        
        if self.aspect_ratio <= 0:
            raise ValueError(f"Aspect ratio must be positive, got {self.aspect_ratio}")
    
    # Position property with automatic type conversion
    @property
    def position(self):
        """Get camera position as numpy array."""
        return self._position
    
    @position.setter
    def position(self, value):
        """Set camera position with automatic type conversion and validation."""
        try:
            self._position = np.array(value, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert position to numeric array: {e}")
        
        if self._position.shape != (3,):
            raise ValueError(f"Camera position must have shape (3,), got {self._position.shape}")
    
    # Target property with automatic type conversion
    @property
    def target(self):
        """Get camera target as numpy array."""
        return self._target
    
    @target.setter
    def target(self, value):
        """Set camera target with automatic type conversion and validation."""
        try:
            self._target = np.array(value, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert target to numeric array: {e}")
        
        if self._target.shape != (3,):
            raise ValueError(f"Camera target must have shape (3,), got {self._target.shape}")
    
    # Up property with automatic type conversion and normalization
    @property
    def up(self):
        """Get camera up vector as normalized numpy array."""
        return self._up
    
    @up.setter
    def up(self, value):
        """Set camera up vector with automatic type conversion, validation, and normalization."""
        try:
            up_array = np.array(value, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert up vector to numeric array: {e}")
        
        if up_array.shape != (3,):
            raise ValueError(f"Camera up vector must have shape (3,), got {up_array.shape}")
        
        # Validate up vector is not zero
        up_norm = np.linalg.norm(up_array)
        if up_norm < 1e-10:
            raise ValueError("Camera up vector cannot be zero")
        
        # Normalize and store
        self._up = up_array / up_norm
    
    def get_view_direction(self):
        """
        Compute the normalized view direction.
        
        Returns:
            np.ndarray: Normalized view direction vector
        """
        direction = self.target - self.position
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            # If camera is at target, return default forward direction
            return np.array([0, 0, -1], dtype=np.float64)
        return direction / norm
    
    def get_distance_to_target(self):
        """
        Compute the distance from camera to target.
        
        Returns:
            float: Distance to target
        """
        return np.linalg.norm(self.target - self.position)
    
    def rotate(self, azimuth, elevation):
        """
        Rotate the camera around the target using spherical coordinates.
        
        Args:
            azimuth: Azimuth angle in radians (rotation around vertical axis)
            elevation: Elevation angle in radians (rotation around horizontal axis)
            
        Raises:
            TypeError: If angles cannot be converted to numbers
        """
        # Validate input types
        try:
            azimuth = float(azimuth)
            elevation = float(elevation)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Rotation angles must be numbers: {e}")
        
        # Get current position relative to target
        relative_pos = self.position - self.target
        distance = np.linalg.norm(relative_pos)
        
        if distance < 1e-10:
            # Camera is at target, can't rotate
            return
        
        # Convert current position to spherical coordinates
        # x = r * cos(elevation) * cos(azimuth)
        # y = r * sin(elevation)
        # z = r * cos(elevation) * sin(azimuth)
        current_elevation = np.arcsin(relative_pos[1] / distance)
        current_azimuth = np.arctan2(relative_pos[2], relative_pos[0])
        
        # Apply rotation
        new_azimuth = current_azimuth + azimuth
        new_elevation = np.clip(current_elevation + elevation, -np.pi/2 + 0.01, np.pi/2 - 0.01)
        
        # Convert back to Cartesian coordinates
        self.position[0] = self.target[0] + distance * np.cos(new_elevation) * np.cos(new_azimuth)
        self.position[1] = self.target[1] + distance * np.sin(new_elevation)
        self.position[2] = self.target[2] + distance * np.cos(new_elevation) * np.sin(new_azimuth)
    
    def zoom(self, factor):
        """
        Zoom the camera by changing distance to target.
        
        Args:
            factor: Zoom factor (>1 zooms in, <1 zooms out)
            
        Raises:
            ValueError: If zoom factor is not positive
            TypeError: If factor cannot be converted to a number
        """
        # Validate input type
        try:
            factor = float(factor)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Zoom factor must be a number: {e}")
        
        if factor <= 0:
            raise ValueError(f"Zoom factor must be positive, got {factor}")
        
        # Get direction from target to camera
        direction = self.position - self.target
        distance = np.linalg.norm(direction)
        
        if distance < 1e-10:
            # Camera is at target, can't zoom
            return
        
        # Normalize direction
        direction = direction / distance
        
        # Calculate new distance (inverse factor because zooming in means getting closer)
        new_distance = distance / factor
        
        # Prevent camera from getting too close or too far
        new_distance = np.clip(new_distance, 0.1, 1000.0)
        
        # Update position
        self.position = self.target + direction * new_distance
    
    def pan(self, dx, dy):
        """
        Pan the camera and target together.
        
        Args:
            dx: Horizontal pan amount
            dy: Vertical pan amount
            
        Raises:
            TypeError: If pan amounts cannot be converted to numbers
        """
        # Validate input types
        try:
            dx = float(dx)
            dy = float(dy)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Pan amounts must be numbers: {e}")
        
        # Get camera coordinate system
        view_dir = self.get_view_direction()
        right = np.cross(view_dir, self.up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 1e-10:
            # View direction is parallel to up vector, use default right
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        # Recompute up to ensure orthogonality
        up = np.cross(right, view_dir)
        up_norm = np.linalg.norm(up)
        if up_norm > 1e-10:
            up = up / up_norm
        else:
            # Fallback: use normalized self.up
            up_norm_orig = np.linalg.norm(self.up)
            if up_norm_orig > 1e-10:
                up = self.up / up_norm_orig
            else:
                up = np.array([0, 1, 0], dtype=np.float64)
        
        # Calculate pan vector
        pan_vector = right * dx + up * dy
        
        # Move both camera and target by the same amount
        self.position += pan_vector
        self.target += pan_vector
    
    def get_view_matrix(self):
        """
        Compute the view transformation matrix (look-at matrix).
        
        The view matrix transforms world coordinates to camera/view coordinates.
        It is constructed from the camera's position and orientation.
        
        Mathematical formulation:
        - Let R be the rotation matrix formed by [right, up, -forward] as rows
        - Let t be the camera position
        - View matrix V = [R | -R*t]
        -                 [0 |  1  ]
        
        This is equivalent to the inverse of the camera's world transformation.
        
        Returns:
            np.ndarray: View matrix W, shape (4, 4)
                       Transforms world space to view/camera space
        """
        # Compute camera coordinate system (orthonormal basis)
        # Forward vector: direction from camera to target (z-axis in camera space)
        forward = self.get_view_direction()
        
        # Right vector: perpendicular to forward and up (x-axis in camera space)
        # Computed using cross product: right = forward × up
        right = np.cross(forward, self.up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 1e-10:
            # View direction is parallel to up vector, use default right
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        # Recompute up vector to ensure orthogonality (y-axis in camera space)
        # up = right × forward ensures orthogonality
        up = np.cross(right, forward)
        up_norm = np.linalg.norm(up)
        if up_norm > 1e-10:
            up = up / up_norm
        else:
            # Fallback: normalize the original up vector
            up_norm_orig = np.linalg.norm(self.up)
            if up_norm_orig > 1e-10:
                up = self.up / up_norm_orig
            else:
                # Ultimate fallback: use default up
                up = np.array([0, 1, 0], dtype=np.float64)
        
        # Build view matrix (inverse of camera transform)
        # This transforms world coordinates to camera coordinates
        # Camera looks down -Z axis, so we negate forward
        view_matrix = np.eye(4, dtype=np.float64)
        
        # Rotation part: transpose of camera orientation matrix
        # [right_x  right_y  right_z  0]
        # [up_x     up_y     up_z     0]
        # [-fwd_x  -fwd_y   -fwd_z   0]
        # [0        0        0        1]
        view_matrix[0, :3] = right
        view_matrix[1, :3] = up
        view_matrix[2, :3] = -forward  # Negative because we look down -z in camera space
        
        # Translation part: -R^T * position
        # This moves the world so that the camera is at the origin
        view_matrix[0, 3] = -np.dot(right, self.position)
        view_matrix[1, 3] = -np.dot(up, self.position)
        view_matrix[2, 3] = np.dot(forward, self.position)
        
        return view_matrix
    
    def get_projection_matrix(self):
        """
        Compute the perspective projection matrix.
        
        The projection matrix transforms view/camera coordinates to clip space.
        It implements perspective projection with a symmetric frustum.
        
        Mathematical formulation:
        - f = 1 / tan(fov/2) is the focal length factor
        - aspect = width / height
        - near, far are the clipping plane distances
        
        Projection matrix P:
        [f/aspect   0      0                    0              ]
        [0          f      0                    0              ]
        [0          0      (far+near)/(near-far) 2*far*near/(near-far)]
        [0          0      -1                   0              ]
        
        After multiplication by P, points are in clip space [-w, w]³
        Perspective division (x/w, y/w, z/w) yields normalized device coordinates [-1, 1]³
        
        Returns:
            np.ndarray: Projection matrix P, shape (4, 4)
                       Transforms view space to clip space
        """
        # Convert FOV to radians and clip to safe range
        # FOV is the vertical field of view angle
        fov_rad = np.radians(self.fov)
        fov_rad = np.clip(fov_rad, np.radians(1.0), np.radians(179.0))
        
        # Set near and far clipping planes
        # Objects closer than 'near' or farther than 'far' are clipped
        near = 0.1
        far = 1000.0
        
        # Compute projection parameters
        # tan(fov/2) relates the vertical extent to depth
        tan_half_fov = np.tan(fov_rad / 2.0)
        if abs(tan_half_fov) < 1e-10:
            tan_half_fov = 1e-10  # Prevent division by zero
        
        # f is the focal length factor (in normalized units)
        f = 1.0 / tan_half_fov
        
        # Build perspective projection matrix
        projection_matrix = np.zeros((4, 4), dtype=np.float64)
        
        # Protect against zero aspect ratio
        aspect = self.aspect_ratio if abs(self.aspect_ratio) > 1e-10 else 1.0
        
        # Scale x by aspect ratio to account for non-square pixels
        projection_matrix[0, 0] = f / aspect
        # Scale y by focal length factor
        projection_matrix[1, 1] = f
        # Map z from [near, far] to [-1, 1] (with perspective)
        projection_matrix[2, 2] = (far + near) / (near - far)
        projection_matrix[2, 3] = (2.0 * far * near) / (near - far)
        # Enable perspective division (w = -z)
        projection_matrix[3, 2] = -1.0
        
        return projection_matrix
    
    def get_focal_lengths(self, image_width, image_height):
        """
        Compute the focal lengths in pixel units.
        
        The focal length determines how much the scene is "zoomed in".
        It relates the field of view angle to the image dimensions.
        
        Mathematical formulation:
        - For vertical FOV θ_y and image height h:
          focal_y = h / (2 * tan(θ_y / 2))
        
        - For horizontal FOV θ_x and image width w:
          focal_x = w / (2 * tan(θ_x / 2))
        
        - Horizontal FOV is derived from vertical FOV and aspect ratio:
          tan(θ_x / 2) = aspect_ratio * tan(θ_y / 2)
        
        These focal lengths are used in the projection Jacobian for
        converting 3D coordinates to pixel coordinates.
        
        Args:
            image_width (int): Image width in pixels
            image_height (int): Image height in pixels
        
        Returns:
            tuple: (focal_x, focal_y) focal lengths in pixels
        
        Raises:
            ValueError: If image dimensions are not positive
            TypeError: If image dimensions cannot be converted to numbers
        """
        # Validate input types and values
        try:
            image_width = float(image_width)
            image_height = float(image_height)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Image dimensions must be numbers: {e}")
        
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Image dimensions must be positive, got width={image_width}, height={image_height}")
        
        # Convert FOV to radians (FOV is the vertical field of view)
        fov_rad = np.radians(self.fov)
        fov_rad = np.clip(fov_rad, np.radians(1.0), np.radians(179.0))
        
        # Compute tan of half FOV
        tan_half_fov_y = np.tan(fov_rad / 2.0)
        if abs(tan_half_fov_y) < 1e-10:
            tan_half_fov_y = 1e-10  # Prevent division by zero
        
        # Compute vertical focal length
        # focal_y = image_height / (2 * tan(fov_y / 2))
        focal_y = image_height / (2.0 * tan_half_fov_y)
        
        # Compute horizontal focal length using aspect ratio
        # aspect_ratio = width / height
        # tan(fov_x / 2) = aspect_ratio * tan(fov_y / 2)
        # focal_x = image_width / (2 * tan(fov_x / 2))
        #         = image_width / (2 * aspect_ratio * tan(fov_y / 2))
        #         = focal_y * (image_width / image_height) / aspect_ratio
        #
        # However, if aspect_ratio is already width/height, then:
        # focal_x = focal_y * aspect_ratio
        focal_x = focal_y * self.aspect_ratio
        
        return focal_x, focal_y
    
    def compute_jacobian(self, point_view_space, focal_x, focal_y):
        """
        Compute the Jacobian matrix of the perspective projection.
        
        The Jacobian describes how small changes in 3D view-space coordinates
        affect the 2D projected pixel coordinates. It is essential for projecting
        the 3D covariance matrix to 2D in Gaussian Splatting.
        
        Mathematical formulation:
        For perspective projection:
          x_screen = focal_x * tx / tz
          y_screen = focal_y * ty / tz
        
        where (tx, ty, tz) is the point in view/camera space.
        
        The Jacobian J is the matrix of partial derivatives:
        J[i,j] = ∂(screen_i) / ∂(view_j)
        
        Explicitly:
        J = [[∂x_screen/∂tx,  ∂x_screen/∂ty,  ∂x_screen/∂tz,  0],
             [∂y_screen/∂tx,  ∂y_screen/∂ty,  ∂y_screen/∂tz,  0],
             [0,              0,              0,              0],
             [0,              0,              0,              0]]
        
        Computing the partial derivatives:
        ∂x_screen/∂tx = focal_x / tz
        ∂x_screen/∂ty = 0
        ∂x_screen/∂tz = -focal_x * tx / tz²
        
        ∂y_screen/∂tx = 0
        ∂y_screen/∂ty = focal_y / tz
        ∂y_screen/∂tz = -focal_y * ty / tz²
        
        Therefore:
        J = [[focal_x/tz,  0,           -focal_x*tx/tz²,  0],
             [0,           focal_y/tz,  -focal_y*ty/tz²,  0],
             [0,           0,           0,                0],
             [0,           0,           0,                0]]
        
        This Jacobian is used in covariance projection: Σ_2d = J * Σ_3d * J^T
        
        Args:
            point_view_space (np.ndarray): Point in view/camera space, shape (3,) or (4,)
                                          Format: [tx, ty, tz] or [tx, ty, tz, 1]
            focal_x (float): Horizontal focal length in pixels
            focal_y (float): Vertical focal length in pixels
        
        Returns:
            np.ndarray: Jacobian matrix J, shape (4, 4)
                       Maps view-space perturbations to screen-space perturbations
        
        Raises:
            ValueError: If point is behind or too close to camera (tz <= epsilon)
            TypeError: If inputs have wrong types
        
        Notes:
            - The third and fourth rows are zero because we only care about x, y projection
            - The fourth column is zero because homogeneous w-coordinate doesn't affect derivatives
            - We use epsilon = 1e-6 to prevent division by zero when tz is very small
        """
        # Validate and extract view-space coordinates
        try:
            point_view_space = np.asarray(point_view_space, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Point must be convertible to numeric array: {e}")
        
        if point_view_space.shape not in [(3,), (4,)]:
            raise ValueError(f"Point must have shape (3,) or (4,), got {point_view_space.shape}")
        
        # Extract coordinates
        tx = point_view_space[0]
        ty = point_view_space[1]
        tz = point_view_space[2]
        
        # Validate focal lengths
        try:
            focal_x = float(focal_x)
            focal_y = float(focal_y)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Focal lengths must be numbers: {e}")
        
        # Prevent division by zero: ensure tz is not too small
        # Points behind or at the camera (tz <= 0) cannot be projected
        epsilon = 1e-6
        if tz < epsilon:
            # Clamp to epsilon to prevent division by zero
            # In practice, such points should be culled before projection
            tz = epsilon
        
        # Compute Jacobian matrix elements
        # First row: derivatives of x_screen
        J_00 = focal_x / tz                    # ∂x_screen/∂tx
        J_02 = -focal_x * tx / (tz * tz)       # ∂x_screen/∂tz
        
        # Second row: derivatives of y_screen
        J_11 = focal_y / tz                    # ∂y_screen/∂ty
        J_12 = -focal_y * ty / (tz * tz)       # ∂y_screen/∂tz
        
        # Build the Jacobian matrix
        # Format: 4x4 matrix with only the top-left 2x3 block non-zero
        J = np.array([
            [J_00,  0.0,   J_02,  0.0],
            [0.0,   J_11,  J_12,  0.0],
            [0.0,   0.0,   0.0,   0.0],
            [0.0,   0.0,   0.0,   0.0]
        ], dtype=np.float64)
        
        return J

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
        
        Returns:
            np.ndarray: View matrix, shape (4, 4)
        """
        # Compute camera coordinate system
        forward = self.get_view_direction()  # z-axis (pointing towards target)
        
        # Compute right vector (x-axis)
        right = np.cross(forward, self.up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 1e-10:
            # View direction is parallel to up vector, use default right
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        # Recompute up vector to ensure orthogonality (y-axis)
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
        view_matrix = np.eye(4, dtype=np.float64)
        
        # Rotation part (transpose of camera orientation)
        view_matrix[0, :3] = right
        view_matrix[1, :3] = up
        view_matrix[2, :3] = -forward  # Negative because we look down -z in camera space
        
        # Translation part
        view_matrix[0, 3] = -np.dot(right, self.position)
        view_matrix[1, 3] = -np.dot(up, self.position)
        view_matrix[2, 3] = np.dot(forward, self.position)
        
        return view_matrix
    
    def get_projection_matrix(self):
        """
        Compute the perspective projection matrix.
        
        Returns:
            np.ndarray: Projection matrix, shape (4, 4)
        """
        # Convert FOV to radians and clip to safe range
        fov_rad = np.radians(self.fov)
        fov_rad = np.clip(fov_rad, np.radians(1.0), np.radians(179.0))
        
        # Set near and far clipping planes
        near = 0.1
        far = 1000.0
        
        # Compute projection parameters
        # Protect against division by zero with tan
        tan_half_fov = np.tan(fov_rad / 2.0)
        if abs(tan_half_fov) < 1e-10:
            tan_half_fov = 1e-10  # Prevent division by zero
        
        f = 1.0 / tan_half_fov
        
        # Build perspective projection matrix
        projection_matrix = np.zeros((4, 4), dtype=np.float64)
        
        # Protect against zero aspect ratio
        aspect = self.aspect_ratio if abs(self.aspect_ratio) > 1e-10 else 1.0
        
        projection_matrix[0, 0] = f / aspect
        projection_matrix[1, 1] = f
        projection_matrix[2, 2] = (far + near) / (near - far)
        projection_matrix[2, 3] = (2.0 * far * near) / (near - far)
        projection_matrix[3, 2] = -1.0
        
        return projection_matrix

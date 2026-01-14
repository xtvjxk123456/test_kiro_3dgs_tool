"""
Visualizer Module

This module defines the Visualizer class which creates interactive
3D visualizations using Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class Visualizer:
    """
    Creates interactive 3D visualizations using Matplotlib.
    
    Attributes:
        fig: Matplotlib figure
        ax: 3D axes
    """
    
    def __init__(self):
        """Initialize the visualizer."""
        self.fig = None
        self.ax = None
        self.camera = None
        self.point_cloud = None
        self._mouse_pressed = False
        self._last_mouse_pos = None
    
    def initialize_plot(self):
        """
        Set up the Matplotlib 3D figure and axes.
        
        Creates a 3D figure with configured axes, labels, title, and grid.
        """
        # Create figure and 3D axes
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Configure axes labels
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        
        # Set title
        self.ax.set_title('3D Gaussian Splatting Visualization')
        
        # Enable grid
        self.ax.grid(True)
        
        # Set equal aspect ratio for better visualization
        # Set initial view limits
        self.ax.set_xlim([-5, 5])
        self.ax.set_ylim([-5, 5])
        self.ax.set_zlim([-5, 5])
    
    def update_display(self, point_cloud):
        """
        Update the display with the current point cloud.
        
        Clears previous plot and draws the Gaussian points with colors and sizes.
        
        Args:
            point_cloud: GaussianPointCloud object
            
        Raises:
            RuntimeError: If plot is not initialized
            TypeError: If point_cloud is not a GaussianPointCloud
        """
        if self.ax is None:
            raise RuntimeError("Plot not initialized. Call initialize_plot() first.")
        
        # Validate point_cloud type
        from point_cloud import GaussianPointCloud
        if not isinstance(point_cloud, GaussianPointCloud):
            raise TypeError(f"point_cloud must be GaussianPointCloud, got {type(point_cloud)}")
        
        # Store point cloud reference
        self.point_cloud = point_cloud
        
        # Clear previous plot
        self.ax.cla()
        
        # Reconfigure axes after clearing
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('3D Gaussian Splatting Visualization')
        self.ax.grid(True)
        
        # Get positions and colors from point cloud
        positions = point_cloud.get_positions()
        colors = point_cloud.get_colors()
        
        if len(positions) > 0:
            # Extract x, y, z coordinates
            x = positions[:, 0]
            y = positions[:, 1]
            z = positions[:, 2]
            
            # Compute sizes based on Gaussian scales
            # Use average scale as marker size
            sizes = []
            for gaussian in point_cloud.gaussians:
                avg_scale = np.mean(gaussian.scale)
                # Scale to reasonable marker size (multiply by constant for visibility)
                sizes.append((avg_scale * 100) ** 2)  # Square for scatter size parameter
            
            # Apply opacity to colors
            rgba_colors = []
            for i, gaussian in enumerate(point_cloud.gaussians):
                rgba = np.append(colors[i], gaussian.opacity)
                rgba_colors.append(rgba)
            
            # Draw Gaussians using scatter3D
            self.ax.scatter(x, y, z, c=rgba_colors, s=sizes, alpha=0.6, edgecolors='none')
            
            # Auto-adjust view limits based on data
            margin = 1.0
            self.ax.set_xlim([x.min() - margin, x.max() + margin])
            self.ax.set_ylim([y.min() - margin, y.max() + margin])
            self.ax.set_zlim([z.min() - margin, z.max() + margin])
        else:
            # Empty point cloud - set default limits
            self.ax.set_xlim([-5, 5])
            self.ax.set_ylim([-5, 5])
            self.ax.set_zlim([-5, 5])
        
        # Redraw the canvas
        self.fig.canvas.draw_idle()
    
    def setup_event_handlers(self, camera=None):
        """
        Configure mouse and keyboard event handlers.
        
        Connects mouse drag events to camera rotation, mouse wheel to zoom,
        and keyboard events to camera pan and other operations.
        
        Args:
            camera: Camera object to control (optional)
            
        Raises:
            RuntimeError: If plot is not initialized
            TypeError: If camera is provided but not a Camera object
        """
        if self.fig is None:
            raise RuntimeError("Plot not initialized. Call initialize_plot() first.")
        
        # Validate camera type if provided
        if camera is not None:
            from camera import Camera
            if not isinstance(camera, Camera):
                raise TypeError(f"camera must be Camera, got {type(camera)}")
        
        # Store camera reference
        if camera is not None:
            self.camera = camera
        
        # Connect mouse button press event
        self.fig.canvas.mpl_connect('button_press_event', self._on_mouse_press)
        
        # Connect mouse button release event
        self.fig.canvas.mpl_connect('button_release_event', self._on_mouse_release)
        
        # Connect mouse motion event
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        
        # Connect mouse scroll event
        self.fig.canvas.mpl_connect('scroll_event', self._on_scroll)
        
        # Connect keyboard event
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
    
    def _on_mouse_press(self, event):
        """Handle mouse button press event."""
        if event.button == 1:  # Left mouse button
            self._mouse_pressed = True
            self._last_mouse_pos = (event.x, event.y)
    
    def _on_mouse_release(self, event):
        """Handle mouse button release event."""
        if event.button == 1:  # Left mouse button
            self._mouse_pressed = False
            self._last_mouse_pos = None
    
    def _on_mouse_move(self, event):
        """Handle mouse motion event for camera rotation."""
        if self._mouse_pressed and self._last_mouse_pos is not None and self.camera is not None:
            # Calculate mouse movement
            dx = event.x - self._last_mouse_pos[0]
            dy = event.y - self._last_mouse_pos[1]
            
            # Update last position
            self._last_mouse_pos = (event.x, event.y)
            
            # Convert pixel movement to rotation angles
            # Sensitivity factor for rotation
            sensitivity = 0.005
            azimuth = -dx * sensitivity
            elevation = dy * sensitivity
            
            # Rotate camera
            self.camera.rotate(azimuth, elevation)
            
            # Update display
            if self.point_cloud is not None:
                self.update_display(self.point_cloud)
    
    def _on_scroll(self, event):
        """Handle mouse scroll event for camera zoom."""
        if self.camera is not None:
            # Determine zoom direction
            if event.button == 'up':
                zoom_factor = 1.1  # Zoom in
            elif event.button == 'down':
                zoom_factor = 0.9  # Zoom out
            else:
                return
            
            # Zoom camera
            self.camera.zoom(zoom_factor)
            
            # Update display
            if self.point_cloud is not None:
                self.update_display(self.point_cloud)
    
    def _on_key_press(self, event):
        """Handle keyboard event for camera pan and other operations."""
        if self.camera is None:
            return
        
        # Pan sensitivity
        pan_amount = 0.5
        
        if event.key == 'left':
            # Pan left
            self.camera.pan(-pan_amount, 0)
        elif event.key == 'right':
            # Pan right
            self.camera.pan(pan_amount, 0)
        elif event.key == 'up':
            # Pan up
            self.camera.pan(0, pan_amount)
        elif event.key == 'down':
            # Pan down
            self.camera.pan(0, -pan_amount)
        elif event.key == 'r':
            # Reset camera to default position
            self.camera.position = np.array([0, 0, 5], dtype=np.float64)
            self.camera.target = np.array([0, 0, 0], dtype=np.float64)
            self.camera.up = np.array([0, 1, 0], dtype=np.float64)
        elif event.key == 's':
            # Save screenshot (will be handled by save_screenshot method)
            self.save_screenshot('screenshot.png')
            print("Screenshot saved as 'screenshot.png'")
            return  # Don't update display for screenshot
        else:
            return  # Unknown key, don't update
        
        # Update display after camera change
        if self.point_cloud is not None:
            self.update_display(self.point_cloud)
    
    def save_screenshot(self, filename):
        """
        Save the current view as an image file.
        
        Supports PNG and JPEG formats. Handles file I/O errors gracefully.
        
        Args:
            filename: Output filename (supports PNG, JPEG)
            
        Raises:
            RuntimeError: If plot is not initialized
            ValueError: If filename has unsupported format
        """
        if self.fig is None:
            raise RuntimeError("Plot not initialized. Call initialize_plot() first.")
        
        # Validate filename
        if not isinstance(filename, str):
            raise TypeError(f"Filename must be a string, got {type(filename)}")
        
        # Check file extension
        import os
        _, ext = os.path.splitext(filename)
        ext = ext.lower()
        
        # Supported formats
        supported_formats = ['.png', '.jpg', '.jpeg']
        
        if ext not in supported_formats:
            # Default to PNG if format not recognized
            print(f"Warning: Unsupported format '{ext}', defaulting to PNG")
            if not filename.endswith('.png'):
                filename = filename + '.png'
        
        try:
            # Save the figure
            self.fig.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"Screenshot saved successfully: {filename}")
        except PermissionError:
            print(f"Error: Permission denied when writing to '{filename}'")
            print("Please choose a different location or check file permissions.")
        except OSError as e:
            print(f"Error: Failed to save screenshot: {e}")
            print("Please check the file path and try again.")
        except Exception as e:
            print(f"Unexpected error while saving screenshot: {e}")
    
    def animate(self):
        """
        Create an animation loop for real-time updates.
        
        Displays the plot and enters the interactive event loop.
        """
        if self.fig is None:
            raise RuntimeError("Plot not initialized. Call initialize_plot() first.")
        
        # Show the plot (this will block until window is closed)
        plt.show()

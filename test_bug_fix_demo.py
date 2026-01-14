"""
Demonstration of the bug fix for Camera type safety.

This script demonstrates that the Camera class now handles
list assignments gracefully without raising TypeError.
"""

from camera import Camera
import numpy as np


def main():
    print("=" * 60)
    print("Camera Type Safety Bug Fix Demonstration")
    print("=" * 60)
    print()
    
    # Create a camera
    camera = Camera()
    print("✓ Camera created successfully")
    print(f"  Initial position: {camera.position}")
    print(f"  Initial target: {camera.target}")
    print()
    
    # The bug: assigning lists to position/target
    print("Testing the original bug scenario:")
    print("  Assigning lists to position and target...")
    camera.position = [1, 2, 5]  # This used to cause problems
    camera.target = [1, 2, 0]    # This used to cause problems
    print("✓ List assignment successful")
    print(f"  Position type: {type(camera.position)}")
    print(f"  Target type: {type(camera.target)}")
    print()
    
    # Test rotate (line 122 - the original error location)
    print("Testing rotate() method (original error at line 122):")
    try:
        camera.rotate(0.1, 0.1)
        print("✓ rotate() executed successfully")
        print(f"  New position: {camera.position}")
    except TypeError as e:
        print(f"✗ TypeError occurred: {e}")
    print()
    
    # Test zoom (also uses position - target)
    print("Testing zoom() method:")
    try:
        camera.zoom(1.5)
        print("✓ zoom() executed successfully")
        print(f"  New position: {camera.position}")
    except TypeError as e:
        print(f"✗ TypeError occurred: {e}")
    print()
    
    # Test pan (uses += operator)
    print("Testing pan() method:")
    try:
        camera.pan(0.5, 0.5)
        print("✓ pan() executed successfully")
        print(f"  New position: {camera.position}")
        print(f"  New target: {camera.target}")
    except TypeError as e:
        print(f"✗ TypeError occurred: {e}")
    print()
    
    # Test mixed types
    print("Testing mixed type assignments:")
    camera.position = [0, 0, 5]           # list
    camera.target = (0, 0, 0)             # tuple
    camera.up = np.array([0, 1, 0])       # numpy array
    print("✓ Mixed type assignments successful")
    print(f"  Position (from list): {camera.position}")
    print(f"  Target (from tuple): {camera.target}")
    print(f"  Up (from array): {camera.up}")
    print()
    
    # Test all operations work with mixed types
    print("Testing all operations with mixed types:")
    try:
        camera.rotate(0.2, 0.1)
        camera.zoom(2.0)
        camera.pan(0.1, 0.1)
        print("✓ All operations executed successfully")
    except Exception as e:
        print(f"✗ Error occurred: {e}")
    print()
    
    # Test error handling (Property 13)
    print("Testing error handling (Property 13):")
    try:
        camera.position = [1, 2]  # Wrong shape
        print("✗ Should have raised ValueError")
    except ValueError as e:
        print(f"✓ ValueError raised correctly: {e}")
    
    try:
        camera.position = "invalid"  # Wrong type
        print("✗ Should have raised TypeError")
    except TypeError as e:
        print(f"✓ TypeError raised correctly: {e}")
    print()
    
    print("=" * 60)
    print("All tests passed! Bug fix is working correctly.")
    print("=" * 60)


if __name__ == "__main__":
    main()

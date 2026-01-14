"""
Verify that the original issue is fixed.

This script reproduces the exact scenario that caused the original error:
TypeError: unsupported operand type(s) for -: 'list' and 'list'
at line 122 in camera.py
"""

from camera import Camera

print("Reproducing the original issue scenario...")
print()

# Create a camera
camera = Camera()
print(f"1. Created camera")
print(f"   position type: {type(camera.position)}")
print(f"   target type: {type(camera.target)}")
print()

# Simulate external code assigning lists (the problematic scenario)
print("2. Simulating external code assigning lists to position and target...")
camera.position = [0, 0, 5]
camera.target = [0, 0, 0]
print(f"   position = [0, 0, 5]")
print(f"   target = [0, 0, 0]")
print(f"   position type after assignment: {type(camera.position)}")
print(f"   target type after assignment: {type(camera.target)}")
print()

# Try the operation that caused the error at line 122
print("3. Calling rotate() which executes line 122:")
print("   relative_pos = self.position - self.target")
print()

try:
    camera.rotate(0.1, 0.1)
    print("   ✓ SUCCESS! No TypeError occurred.")
    print(f"   Result: position = {camera.position}")
    print()
    print("=" * 60)
    print("ISSUE FIXED! The original error no longer occurs.")
    print("=" * 60)
except TypeError as e:
    print(f"   ✗ FAILED! TypeError still occurs: {e}")
    print()
    print("=" * 60)
    print("ISSUE NOT FIXED!")
    print("=" * 60)

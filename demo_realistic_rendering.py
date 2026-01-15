"""
Demo Script for Realistic 3D Gaussian Splatting Rendering

This script demonstrates the new realistic rendering mode with various configurations.
It showcases:
1. Rendering procedurally generated scenes
2. Loading and rendering PLY files
3. Different rendering configurations
4. Performance benchmarking

Usage:
    python demo_realistic_rendering.py
"""

import subprocess
import sys
import os


def run_command(description, command):
    """
    Run a command and display its description.
    
    Args:
        description: Description of what the command does
        command: Command to execute (as list)
    """
    print(f"\n{'='*70}")
    print(f"Demo: {description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(command)}")
    print()
    
    try:
        result = subprocess.run(command, check=True, capture_output=False, text=True)
        print(f"\n✓ Success!")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Failed with exit code {e.returncode}")
        print(f"Error: {e}")
    except KeyboardInterrupt:
        print(f"\n✗ Interrupted by user")
        sys.exit(1)


def main():
    """Run all demo scenarios."""
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║     3D Gaussian Splatting - Realistic Rendering Demo                ║
║                                                                      ║
║  This demo showcases the new realistic rendering mode that          ║
║  implements the full 3D Gaussian Splatting pipeline.                ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Demo 1: Simple sphere with realistic rendering
    run_command(
        "Render a simple sphere (20 Gaussians)",
        [
            sys.executable, "main.py",
            "--render-mode", "realistic",
            "--shape", "sphere",
            "--num-points", "20",
            "--width", "400",
            "--height", "300",
            "--output", "demo_sphere.png",
            "--benchmark"
        ]
    )
    
    # Demo 2: Demo scene with multiple shapes
    run_command(
        "Render demo scene with multiple shapes (200 Gaussians)",
        [
            sys.executable, "main.py",
            "--render-mode", "realistic",
            "--shape", "demo",
            "--num-points", "50",
            "--width", "800",
            "--height", "600",
            "--output", "demo_scene.png",
            "--benchmark"
        ]
    )
    
    # Demo 3: Load from PLY file (if available)
    if os.path.exists("test_simple.ply"):
        run_command(
            "Render from PLY file (test_simple.ply)",
            [
                sys.executable, "main.py",
                "--render-mode", "realistic",
                "--ply-file", "test_simple.ply",
                "--width", "800",
                "--height", "600",
                "--output", "demo_ply.png",
                "--benchmark"
            ]
        )
    else:
        print("\n⚠ Skipping PLY demo - test_simple.ply not found")
    
    # Demo 4: Custom tile size
    run_command(
        "Render with custom tile size (32x32)",
        [
            sys.executable, "main.py",
            "--render-mode", "realistic",
            "--shape", "cube",
            "--num-points", "30",
            "--width", "400",
            "--height", "300",
            "--tile-size", "32",
            "--output", "demo_tile32.png",
            "--benchmark"
        ]
    )
    
    # Demo 5: Disable culling (for comparison)
    run_command(
        "Render with culling disabled (slower)",
        [
            sys.executable, "main.py",
            "--render-mode", "realistic",
            "--shape", "sphere",
            "--num-points", "15",
            "--width", "400",
            "--height", "300",
            "--no-culling",
            "--output", "demo_no_culling.png",
            "--benchmark"
        ]
    )
    
    # Demo 6: Legacy mode for comparison
    run_command(
        "Legacy mode (Matplotlib visualization)",
        [
            sys.executable, "main.py",
            "--render-mode", "legacy",
            "--shape", "sphere",
            "--num-points", "20",
            "--output", "demo_legacy.png"
        ]
    )
    
    print(f"\n{'='*70}")
    print("Demo Complete!")
    print(f"{'='*70}")
    print("\nGenerated images:")
    for filename in ["demo_sphere.png", "demo_scene.png", "demo_ply.png", 
                     "demo_tile32.png", "demo_no_culling.png", "demo_legacy.png"]:
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} (not created)")
    
    print("\nYou can view these images with any image viewer.")
    print("Compare the realistic mode outputs with the legacy mode to see the difference!")


if __name__ == "__main__":
    main()

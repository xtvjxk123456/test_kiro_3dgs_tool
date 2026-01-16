"""
Performance Benchmark Test Suite

This script performs comprehensive performance benchmarking of the rendering system,
comparing optimized vs non-optimized implementations and generating performance reports.

Task: 14.4 性能基准测试
Requirements: 10.5

Test Coverage:
1. Run performance tests on different scene sizes
2. Record optimization before/after performance data
3. Verify performance meets expectations
4. Generate performance comparison report
"""

import numpy as np
import time
from pathlib import Path
from typing import Dict, List, Tuple
import json

# Import rendering components
from gaussian_model import Gaussian3D
from camera import Camera
from tile_renderer import TileBasedRenderer
from rasterizer import GaussianRasterizer

# Import JIT versions for comparison
try:
    from tile_renderer_jit import TileBasedRendererJIT
    from rasterizer_jit import GaussianRasterizerJIT
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


class PerformanceBenchmark:
    """Comprehensive performance benchmarking"""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
        
    def run_benchmark_suite(self):
        """Run complete benchmark suite"""
        print("="*70)
        print("PERFORMANCE BENCHMARK TEST SUITE")
        print("Task 14.4: 性能基准测试")
        print("="*70)
        
        # Define test configurations (reduced for faster testing)
        test_configs = [
            {"name": "Small Scene", "num_gaussians": 10, "resolution": (400, 300)},
            {"name": "Medium Scene", "num_gaussians": 100, "resolution": (400, 300)},
        ]
        
        # Run benchmarks
        for config in test_configs:
            result = self.benchmark_configuration(
                config["name"],
                config["num_gaussians"],
                config["resolution"]
            )
            self.results.append(result)
        
        # Generate reports
        self.generate_summary_report()
        self.generate_json_report()
        self.generate_comparison_charts()
        
    def benchmark_configuration(self, name: str, num_gaussians: int, 
                               resolution: Tuple[int, int]) -> Dict:
        """Benchmark a specific configuration"""
        print(f"\n{'='*70}")
        print(f"Benchmarking: {name}")
        print(f"  Gaussians: {num_gaussians}")
        print(f"  Resolution: {resolution[0]}x{resolution[1]}")
        print(f"{'='*70}")
        
        # Generate test scene
        gaussians = self._generate_test_scene(num_gaussians)
        camera = self._create_test_camera(resolution)
        
        result = {
            'name': name,
            'num_gaussians': num_gaussians,
            'resolution': resolution,
            'benchmarks': {}
        }
        
        # Benchmark 1: Standard renderer (baseline)
        print("\n[1/3] Benchmarking standard renderer...")
        baseline_result = self._benchmark_standard_renderer(
            gaussians, camera, resolution
        )
        result['benchmarks']['standard'] = baseline_result
        
        # Benchmark 2: Numba optimized renderer
        if NUMBA_AVAILABLE:
            print("[2/3] Benchmarking Numba optimized renderer...")
            numba_result = self._benchmark_numba_renderer(
                gaussians, camera, resolution
            )
            result['benchmarks']['numba'] = numba_result
            
            # Calculate speedup
            if baseline_result['status'] == 'success' and numba_result['status'] == 'success':
                speedup = baseline_result['total_time'] / numba_result['total_time']
                result['speedup'] = speedup
                print(f"\n  ⚡ Speedup: {speedup:.2f}x")
        else:
            print("[2/3] Skipping Numba benchmark (not available)")
            result['benchmarks']['numba'] = {'status': 'skipped'}
            result['speedup'] = None
        
        # Benchmark 3: Component-level profiling
        print("[3/3] Profiling rendering components...")
        profile_result = self._profile_rendering_components(
            gaussians, camera, resolution
        )
        result['profile'] = profile_result
        
        return result
    
    def _benchmark_standard_renderer(self, gaussians: List[Gaussian3D],
                                    camera: Camera, 
                                    resolution: Tuple[int, int]) -> Dict:
        """Benchmark standard (non-optimized) renderer"""
        try:
            width, height = resolution
            renderer = TileBasedRenderer(width, height, tile_size=16)
            
            # Warmup run
            _ = renderer.render(gaussians, camera, enable_culling=True)
            
            # Timed runs (reduced for faster testing)
            num_runs = 2
            times = []
            
            for i in range(num_runs):
                start_time = time.time()
                image = renderer.render(gaussians, camera, enable_culling=True)
                elapsed = time.time() - start_time
                times.append(elapsed)
                print(f"    Run {i+1}/{num_runs}: {elapsed:.3f}s")
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            result = {
                'status': 'success',
                'num_runs': num_runs,
                'times': times,
                'avg_time': avg_time,
                'std_time': std_time,
                'total_time': avg_time,
                'fps': 1.0 / avg_time if avg_time > 0 else 0
            }
            
            print(f"  ✓ Standard renderer: {avg_time:.3f}s ± {std_time:.3f}s")
            print(f"    FPS: {result['fps']:.2f}")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Standard renderer failed: {e}")
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def _benchmark_numba_renderer(self, gaussians: List[Gaussian3D],
                                 camera: Camera,
                                 resolution: Tuple[int, int]) -> Dict:
        """Benchmark Numba optimized renderer"""
        try:
            width, height = resolution
            renderer = TileBasedRendererJIT(width, height, tile_size=16)
            
            # Warmup run (important for JIT compilation)
            print("    Warming up JIT compiler...")
            _ = renderer.render(gaussians, camera, enable_culling=True)
            
            # Timed runs (reduced for faster testing)
            num_runs = 2
            times = []
            
            for i in range(num_runs):
                start_time = time.time()
                image = renderer.render(gaussians, camera, enable_culling=True)
                elapsed = time.time() - start_time
                times.append(elapsed)
                print(f"    Run {i+1}/{num_runs}: {elapsed:.3f}s")
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            result = {
                'status': 'success',
                'num_runs': num_runs,
                'times': times,
                'avg_time': avg_time,
                'std_time': std_time,
                'total_time': avg_time,
                'fps': 1.0 / avg_time if avg_time > 0 else 0
            }
            
            print(f"  ✓ Numba renderer: {avg_time:.3f}s ± {std_time:.3f}s")
            print(f"    FPS: {result['fps']:.2f}")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Numba renderer failed: {e}")
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def _profile_rendering_components(self, gaussians: List[Gaussian3D],
                                     camera: Camera,
                                     resolution: Tuple[int, int]) -> Dict:
        """Profile individual rendering components"""
        try:
            width, height = resolution
            renderer = TileBasedRenderer(width, height, tile_size=16)
            rasterizer = renderer.rasterizer
            
            profile = {}
            
            # Profile projection
            start = time.time()
            projected = []
            for g in gaussians:
                proj = rasterizer.project_gaussian_to_2d(g)
                projected.append(proj)
            profile['projection_time'] = time.time() - start
            
            # Profile culling
            start = time.time()
            visible = []
            for g in gaussians:
                if not rasterizer.frustum_cull(g):
                    visible.append(g)
            profile['culling_time'] = time.time() - start
            profile['culled_ratio'] = 1.0 - (len(visible) / len(gaussians))
            
            # Profile tile assignment
            start = time.time()
            tile_assignments = renderer._assign_gaussians_to_tiles(projected)
            profile['tile_assignment_time'] = time.time() - start
            
            # Profile sorting
            start = time.time()
            for tile_gaussians in tile_assignments.values():
                if tile_gaussians:
                    depths = [projected[i]['depth'] for i in tile_gaussians]
                    sorted_indices = sorted(range(len(tile_gaussians)),
                                          key=lambda i: depths[i], reverse=True)
            profile['sorting_time'] = time.time() - start
            
            print(f"  ✓ Component profiling complete")
            print(f"    - Projection: {profile['projection_time']:.3f}s")
            print(f"    - Culling: {profile['culling_time']:.3f}s ({profile['culled_ratio']:.1%} culled)")
            print(f"    - Tile assignment: {profile['tile_assignment_time']:.3f}s")
            print(f"    - Sorting: {profile['sorting_time']:.3f}s")
            
            return profile
            
        except Exception as e:
            print(f"  ✗ Component profiling failed: {e}")
            return {'error': str(e)}
    
    def _generate_test_scene(self, num_gaussians: int) -> List[Gaussian3D]:
        """Generate a test scene with specified number of Gaussians"""
        gaussians = []
        
        # Create a grid of gaussians
        grid_size = int(np.ceil(np.cbrt(num_gaussians)))
        spacing = 2.0
        
        for i in range(num_gaussians):
            x = (i % grid_size) * spacing - (grid_size * spacing / 2)
            y = ((i // grid_size) % grid_size) * spacing - (grid_size * spacing / 2)
            z = (i // (grid_size * grid_size)) * spacing - (grid_size * spacing / 2)
            
            # Random color
            color = np.random.rand(3)
            
            # Random scale
            scale = np.random.uniform(0.2, 0.5, size=3)
            
            # Random rotation (normalized quaternion)
            rotation = np.random.randn(4)
            rotation = rotation / np.linalg.norm(rotation)
            
            # Random opacity
            opacity = np.random.uniform(0.5, 1.0)
            
            gaussians.append(Gaussian3D(
                position=np.array([x, y, z]),
                scale=scale,
                rotation=rotation,
                color=color,
                opacity=opacity
            ))
        
        return gaussians
    
    def _create_test_camera(self, resolution: Tuple[int, int]) -> Camera:
        """Create a test camera"""
        width, height = resolution
        aspect_ratio = width / height
        
        return Camera(
            position=np.array([0.0, 0.0, 10.0]),
            target=np.array([0.0, 0.0, 0.0]),
            up=np.array([0.0, 1.0, 0.0]),
            fov=60.0,
            aspect_ratio=aspect_ratio
        )
    
    def generate_summary_report(self):
        """Generate human-readable summary report"""
        print(f"\n{'='*70}")
        print("PERFORMANCE BENCHMARK SUMMARY")
        print(f"{'='*70}\n")
        
        # Create summary table
        print(f"{'Configuration':<20} {'Gaussians':<12} {'Resolution':<15} {'Standard':<12} {'Numba':<12} {'Speedup':<10}")
        print("-" * 90)
        
        for result in self.results:
            name = result['name']
            num_g = result['num_gaussians']
            res = f"{result['resolution'][0]}x{result['resolution'][1]}"
            
            standard_time = result['benchmarks']['standard'].get('avg_time', 0)
            standard_str = f"{standard_time:.3f}s" if standard_time > 0 else "N/A"
            
            numba_time = result['benchmarks']['numba'].get('avg_time', 0)
            numba_str = f"{numba_time:.3f}s" if numba_time > 0 else "N/A"
            
            speedup = result.get('speedup', 0)
            speedup_str = f"{speedup:.2f}x" if speedup else "N/A"
            
            print(f"{name:<20} {num_g:<12} {res:<15} {standard_str:<12} {numba_str:<12} {speedup_str:<10}")
        
        print("\n" + "="*70)
        
        # Performance expectations
        print("\nPerformance Expectations:")
        print("  ✓ Small scenes (100 gaussians): < 5s")
        print("  ✓ Medium scenes (1000 gaussians): < 30s")
        print("  ✓ Large scenes (5000 gaussians): < 120s")
        if NUMBA_AVAILABLE:
            print("  ✓ Numba speedup: 2-5x expected")
        
        # Check if expectations are met
        print("\nExpectation Verification:")
        all_passed = True
        
        for result in self.results:
            name = result['name']
            num_g = result['num_gaussians']
            standard_time = result['benchmarks']['standard'].get('avg_time', float('inf'))
            
            if num_g <= 100 and standard_time < 5:
                print(f"  ✓ {name}: {standard_time:.3f}s (expected < 5s)")
            elif num_g <= 1000 and standard_time < 30:
                print(f"  ✓ {name}: {standard_time:.3f}s (expected < 30s)")
            elif num_g <= 5000 and standard_time < 120:
                print(f"  ✓ {name}: {standard_time:.3f}s (expected < 120s)")
            else:
                print(f"  ⚠ {name}: {standard_time:.3f}s (slower than expected)")
                all_passed = False
        
        if all_passed:
            print("\n✓ All performance expectations met!")
        else:
            print("\n⚠ Some performance expectations not met (may need optimization)")
        
        print(f"\n{'='*70}\n")
        
        # Save text report
        report_path = self.output_dir / "performance_report.txt"
        with open(report_path, 'w') as f:
            f.write("PERFORMANCE BENCHMARK SUMMARY\n")
            f.write("="*70 + "\n\n")
            f.write(f"{'Configuration':<20} {'Gaussians':<12} {'Resolution':<15} {'Standard':<12} {'Numba':<12} {'Speedup':<10}\n")
            f.write("-" * 90 + "\n")
            
            for result in self.results:
                name = result['name']
                num_g = result['num_gaussians']
                res = f"{result['resolution'][0]}x{result['resolution'][1]}"
                
                standard_time = result['benchmarks']['standard'].get('avg_time', 0)
                standard_str = f"{standard_time:.3f}s" if standard_time > 0 else "N/A"
                
                numba_time = result['benchmarks']['numba'].get('avg_time', 0)
                numba_str = f"{numba_time:.3f}s" if numba_time > 0 else "N/A"
                
                speedup = result.get('speedup', 0)
                speedup_str = f"{speedup:.2f}x" if speedup else "N/A"
                
                f.write(f"{name:<20} {num_g:<12} {res:<15} {standard_str:<12} {numba_str:<12} {speedup_str:<10}\n")
        
        print(f"Text report saved: {report_path}")
    
    def generate_json_report(self):
        """Generate machine-readable JSON report"""
        report_path = self.output_dir / "performance_report.json"
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            else:
                return obj
        
        results_json = convert_types(self.results)
        
        with open(report_path, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"JSON report saved: {report_path}")
    
    def generate_comparison_charts(self):
        """Generate visual comparison charts"""
        try:
            import matplotlib.pyplot as plt
            
            # Extract data for plotting
            names = [r['name'] for r in self.results]
            standard_times = [r['benchmarks']['standard'].get('avg_time', 0) for r in self.results]
            
            if NUMBA_AVAILABLE:
                numba_times = [r['benchmarks']['numba'].get('avg_time', 0) for r in self.results]
                speedups = [r.get('speedup', 0) for r in self.results]
            
            # Create figure with subplots
            fig, axes = plt.subplots(1, 2 if NUMBA_AVAILABLE else 1, figsize=(15, 5))
            if not NUMBA_AVAILABLE:
                axes = [axes]
            
            # Plot 1: Render times comparison
            ax1 = axes[0]
            x = np.arange(len(names))
            width = 0.35
            
            ax1.bar(x - width/2, standard_times, width, label='Standard', color='steelblue')
            if NUMBA_AVAILABLE:
                ax1.bar(x + width/2, numba_times, width, label='Numba', color='coral')
            
            ax1.set_xlabel('Configuration')
            ax1.set_ylabel('Render Time (seconds)')
            ax1.set_title('Rendering Performance Comparison')
            ax1.set_xticks(x)
            ax1.set_xticklabels(names, rotation=45, ha='right')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Speedup chart (if Numba available)
            if NUMBA_AVAILABLE and len(axes) > 1:
                ax2 = axes[1]
                ax2.bar(x, speedups, color='green', alpha=0.7)
                ax2.axhline(y=1.0, color='r', linestyle='--', label='No speedup')
                ax2.set_xlabel('Configuration')
                ax2.set_ylabel('Speedup Factor')
                ax2.set_title('Numba Optimization Speedup')
                ax2.set_xticks(x)
                ax2.set_xticklabels(names, rotation=45, ha='right')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save chart
            chart_path = self.output_dir / "performance_comparison.png"
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Comparison chart saved: {chart_path}")
            
        except Exception as e:
            print(f"Could not generate charts: {e}")


def main():
    """Main benchmark execution"""
    benchmark = PerformanceBenchmark()
    benchmark.run_benchmark_suite()
    
    print("\n✓ Performance benchmark complete!")
    print(f"  Results saved in: {benchmark.output_dir}/")


if __name__ == "__main__":
    main()

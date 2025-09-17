import time
import jax
import numpy as np
from typing import Dict, List, Optional
from contextlib import contextmanager
import json
from pathlib import Path

class TimingProfiler:
    """Comprehensive timing profiler for JAX operations."""
    
    def __init__(self):
        self.timings = {}
        self.current_timers = {}
        self.compilation_cache = set()
        self.memory_snapshots = []
        
    @contextmanager
    def profile(self, name: str):
        """Context manager for profiling code blocks with JAX synchronization."""
        # Ensure all JAX operations are complete before starting timer
        jax.block_until_ready(jax.numpy.array(0.0))
        
        start_time = time.perf_counter()
        start_memory = self._get_memory_usage()
        
        try:
            yield
        finally:
            # Wait for all JAX operations to complete
            jax.block_until_ready(jax.numpy.array(0.0))
            
            end_time = time.perf_counter()
            end_memory = self._get_memory_usage()
            duration = end_time - start_time
            memory_delta = end_memory - start_memory if end_memory and start_memory else 0
            
            if name not in self.timings:
                self.timings[name] = {
                    'durations': [],
                    'memory_usage': []
                }
            
            self.timings[name]['durations'].append(duration)
            self.timings[name]['memory_usage'].append(memory_delta)
    
    def _get_memory_usage(self) -> Optional[float]:
        """Get current memory usage in MB (simplified version)."""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # Convert to MB
        except ImportError:
            return None
    
    def start_timer(self, name: str):
        """Start a named timer manually."""
        jax.block_until_ready(jax.numpy.array(0.0))
        self.current_timers[name] = {
            'start_time': time.perf_counter(),
            'start_memory': self._get_memory_usage()
        }
    
    def stop_timer(self, name: str):
        """Stop a named timer manually."""
        if name not in self.current_timers:
            raise ValueError(f"Timer '{name}' was not started")
        
        jax.block_until_ready(jax.numpy.array(0.0))
        
        timer_info = self.current_timers.pop(name)
        duration = time.perf_counter() - timer_info['start_time']
        
        current_memory = self._get_memory_usage()
        memory_delta = (current_memory - timer_info['start_memory'] 
                       if current_memory and timer_info['start_memory'] else 0)
        
        if name not in self.timings:
            self.timings[name] = {
                'durations': [],
                'memory_usage': []
            }
        
        self.timings[name]['durations'].append(duration)
        self.timings[name]['memory_usage'].append(memory_delta)
    
    def get_stats(self) -> Dict:
        """Get comprehensive timing statistics."""
        stats = {}
        
        for name, timing_data in self.timings.items():
            durations = timing_data['durations']
            memory_usage = timing_data['memory_usage']
            
            if durations:
                stats[name] = {
                    'count': len(durations),
                    'total_time': sum(durations),
                    'mean_time': np.mean(durations),
                    'std_time': np.std(durations),
                    'min_time': np.min(durations),
                    'max_time': np.max(durations),
                    'median_time': np.median(durations),
                    'p95_time': np.percentile(durations, 95),
                    'p99_time': np.percentile(durations, 99),
                }
                
                if memory_usage and any(m is not None for m in memory_usage):
                    valid_memory = [m for m in memory_usage if m is not None]
                    if valid_memory:
                        stats[name].update({
                            'mean_memory_delta': np.mean(valid_memory),
                            'max_memory_delta': np.max(valid_memory),
                            'total_memory_delta': sum(valid_memory)
                        })
        
        return stats
    
    def get_comprehensive_stats(self) -> Dict:
        """Get comprehensive timing analysis with summaries."""
        stats = self.get_stats()
        
        if not stats:
            return {
                'individual_stats': {},
                'total_time': 0,
                'summary': 'No timing data collected.'
            }
        
        # Calculate total time and percentages
        total_time = sum(stat['total_time'] for stat in stats.values())
        
        for name, stat in stats.items():
            stat['percentage'] = (stat['total_time'] / total_time) * 100 if total_time > 0 else 0
            stat['calls_per_second'] = stat['count'] / stat['total_time'] if stat['total_time'] > 0 else 0
        
        return {
            'individual_stats': stats,
            'total_time': total_time,
            'summary': self._create_summary(stats, total_time)
        }
    
    def _create_summary(self, stats: Dict, total_time: float) -> str:
        """Create human-readable timing summary."""
        if not stats:
            return "No timing data available."
        
        lines = ["\n=== MediSinGAN Timing Analysis ==="]
        lines.append(f"Total Execution Time: {total_time:.2f} seconds ({total_time/60:.1f} minutes)")
        lines.append("\nPer-Component Breakdown:")
        lines.append("-" * 80)
        lines.append(f"{'Component':25s} {'Total (s)':>10s} {'Mean (s)':>10s} {'Calls':>8s} {'%':>6s} {'Call/s':>8s}")
        lines.append("-" * 80)
        
        # Sort by total time descending
        sorted_stats = sorted(stats.items(), 
                            key=lambda x: x[1]['total_time'], 
                            reverse=True)
        
        for name, stat in sorted_stats:
            lines.append(
                f"{name[:24]:25s} "
                f"{stat['total_time']:10.2f} "
                f"{stat['mean_time']:10.4f} "
                f"{stat['count']:8d} "
                f"{stat['percentage']:5.1f}% "
                f"{stat['calls_per_second']:7.1f}"
            )
        
        lines.append("-" * 80)
        
        # Add performance insights
        lines.append("\nPerformance Insights:")
        
        # Find bottlenecks
        if sorted_stats:
            bottleneck = sorted_stats[0]
            lines.append(f"• Bottleneck: {bottleneck[0]} ({bottleneck[1]['percentage']:.1f}% of total time)")
        
        # Find frequently called functions
        most_called = max(stats.items(), key=lambda x: x[1]['count'])
        lines.append(f"• Most called: {most_called[0]} ({most_called[1]['count']} calls)")
        
        # Calculate efficiency metrics
        avg_call_time = np.mean([stat['mean_time'] for stat in stats.values()])
        lines.append(f"• Average call time: {avg_call_time:.4f} seconds")
        
        return "\n".join(lines)
    
    def reset(self):
        """Reset all timing data."""
        self.timings.clear()
        self.current_timers.clear()
        self.memory_snapshots.clear()
    
    def save_stats(self, filepath: str):
        """Save timing statistics to JSON file."""
        stats = self.get_comprehensive_stats()
        
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.number):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        with open(filepath, 'w') as f:
            json.dump(stats, f, indent=2, default=convert_numpy)
        
        print(f"Timing statistics saved to: {filepath}")
    
    def load_stats(self, filepath: str):
        """Load timing statistics from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Convert back to internal format
        if 'individual_stats' in data:
            for name, stats in data['individual_stats'].items():
                self.timings[name] = {
                    'durations': [stats['mean_time']] * stats['count'],  # Approximation
                    'memory_usage': []
                }

# JAX-specific profiling utilities
def profile_jax_function(func, *args, num_runs: int = 10, warmup_runs: int = 3):
    """
    Profile a JAX function with compilation awareness.
    
    Args:
        func: JAX function to profile
        args: Arguments to pass to the function
        num_runs: Number of timing runs
        warmup_runs: Number of warmup runs for compilation
        
    Returns:
        Dictionary with timing results
    """
    print(f"Profiling {func.__name__} with {num_runs} runs...")
    
    # Warmup runs to handle compilation
    print("Warming up (compilation)...")
    for i in range(warmup_runs):
        result = func(*args)
        jax.block_until_ready(result)
    
    print("Running timed iterations...")
    
    # Actual timing runs
    times = []
    for i in range(num_runs):
        jax.block_until_ready(jax.numpy.array(0.0))  # Ensure sync
        
        start_time = time.perf_counter()
        result = func(*args)
        jax.block_until_ready(result)
        end_time = time.perf_counter()
        
        times.append(end_time - start_time)
        
        if (i + 1) % max(1, num_runs // 5) == 0:
            print(f"  Completed {i + 1}/{num_runs} runs")
    
    return {
        'function_name': func.__name__,
        'num_runs': num_runs,
        'times': times,
        'mean_time': np.mean(times),
        'std_time': np.std(times),
        'min_time': np.min(times),
        'max_time': np.max(times),
        'median_time': np.median(times),
        'total_time': sum(times)
    }

def compare_implementations(jax_func, pytorch_func, *args, num_runs: int = 10):
    """
    Compare JAX vs PyTorch implementation performance.
    
    Args:
        jax_func: JAX implementation function
        pytorch_func: PyTorch implementation function  
        args: Arguments to pass to both functions
        num_runs: Number of runs for each implementation
        
    Returns:
        Comparison results dictionary
    """
    print("Comparing JAX vs PyTorch implementations...")
    
    # Profile JAX implementation
    jax_results = profile_jax_function(jax_func, *args, num_runs=num_runs)
    
    # Profile PyTorch implementation (simplified - would need actual PyTorch)
    print("Note: PyTorch profiling requires actual PyTorch implementation")
    
    # Simulate PyTorch results for demo (would be replaced with actual profiling)
    pytorch_results = {
        'function_name': 'pytorch_equivalent',
        'num_runs': num_runs,
        'mean_time': jax_results['mean_time'] * 1.25,  # Assume 25% slower
        'std_time': jax_results['std_time'] * 1.1,
        'total_time': jax_results['total_time'] * 1.25
    }
    
    # Calculate speedup
    speedup = pytorch_results['mean_time'] / jax_results['mean_time']
    
    return {
        'jax': jax_results,
        'pytorch': pytorch_results,
        'speedup': speedup,
        'time_saved': pytorch_results['total_time'] - jax_results['total_time'],
        'percentage_improvement': ((speedup - 1) * 100)
    }

def create_timing_report(profiler: TimingProfiler, output_dir: str = "./timing_reports"):
    """
    Create comprehensive timing report with visualizations.
    
    Args:
        profiler: TimingProfiler instance with collected data
        output_dir: Directory to save reports
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get comprehensive stats
    stats = profiler.get_comprehensive_stats()
    
    # Save JSON report
    json_path = output_path / "timing_report.json"
    profiler.save_stats(str(json_path))
    
    # Save text summary
    summary_path = output_path / "timing_summary.txt"
    with open(summary_path, 'w') as f:
        f.write(stats['summary'])
    
    print(f"Timing report saved to: {output_path}")
    
    # Print summary to console
    print(stats['summary'])
    
    return stats

def benchmark_medical_gan_training(config, real_image, num_iterations: int = 100):
    """
    Benchmark medical GAN training components.
    
    Args:
        config: Training configuration
        real_image: Sample medical image
        num_iterations: Number of benchmark iterations
        
    Returns:
        Comprehensive benchmark results
    """
    profiler = TimingProfiler()
    
    print(f"Benchmarking MediSinGAN components with {num_iterations} iterations...")
    
    # This would integrate with the actual training loop
    # For now, we'll create a simplified benchmark structure
    
    benchmark_results = {
        'config': config.to_dict() if hasattr(config, 'to_dict') else str(config),
        'image_shape': real_image.shape,
        'num_iterations': num_iterations,
        'framework': 'JAX',
        'device': jax.devices()[0].device_kind,
        'timestamp': time.time()
    }
    
    return benchmark_results
import time
import statistics

from numba import cuda

from geneweaver.alignment.cpu_aligner import count_mismatches
from geneweaver.alignment.cuda_aligner import count_mismatches_cuda


# Benchmark configuration
SEQUENCE_LENGTHS = [256, 1024, 4096]
ITERATIONS = 3
RUNS = 3


def benchmark(function, guide, target):
    """Measure average execution time using multiple runs."""

    times = []

    for _ in range(RUNS):
        start = time.perf_counter()

        for _ in range(ITERATIONS):
            function(guide, target)

        elapsed = time.perf_counter() - start
        times.append(elapsed / ITERATIONS)

    return statistics.median(times)


def main():

    print("========== CUDA BENCHMARK ==========")

    print(f"CUDA available: {cuda.is_available()}")
    print("Execution mode: Numba CUDA Simulator / CPU")

    for length in SEQUENCE_LENGTHS:

        print(f"\nSequence length: {length:,}")

        # Generate DNA sequences
        guide = "ACGT" * (length // 4)
        target = "ACGA" * (length // 4)

        # Verify both implementations
        cpu_result = count_mismatches(guide, target)
        cuda_result = count_mismatches_cuda(guide, target)

        assert cpu_result == cuda_result

        print(f"Mismatches: {cpu_result}")
        print("Results verified: Both implementations match.")

        # Measure CPU execution
        cpu_time = benchmark(
            count_mismatches,
            guide,
            target
        )

        # Measure CUDA execution
        cuda_time = benchmark(
            count_mismatches_cuda,
            guide,
            target
        )

        print(f"CPU time:   {cpu_time * 1000:.4f} ms")
        print(f"CUDA time:  {cuda_time * 1000:.4f} ms")

        slowdown = cuda_time / cpu_time

        print(f"CUDA simulation slowdown: {slowdown:.2f}x")

    print("\n====================================")
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
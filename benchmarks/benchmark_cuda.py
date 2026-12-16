import time
import statistics

from numba import cuda

from geneweaver.alignment.cpu_aligner import count_mismatches
from geneweaver.alignment.cuda_aligner import count_mismatches_cuda


# Benchmark configuration
SEQUENCE_LENGTHS = [256, 1024, 4096]
THREAD_CONFIGURATIONS = [64, 128, 256, 512]

ITERATIONS = 3
RUNS = 3


def benchmark(function, guide, target, threads=None):
    """Measure median execution time."""

    times = []

    for _ in range(RUNS):
        start = time.perf_counter()

        for _ in range(ITERATIONS):
            if threads is None:
                function(guide, target)
            else:
                function(
                    guide,
                    target,
                    threads_per_block=threads
                )

        elapsed = time.perf_counter() - start
        times.append(elapsed / ITERATIONS)

    return statistics.median(times)


def main():

    print("========== CUDA OPTIMIZATION BENCHMARK ==========")

    print(f"CUDA available: {cuda.is_available()}")
    print("Execution mode: Numba CUDA Simulator / CPU")

    for length in SEQUENCE_LENGTHS:

        print(f"\nSequence length: {length:,}")

        guide = "ACGT" * (length // 4)
        target = "ACGA" * (length // 4)

        cpu_result = count_mismatches(guide, target)

        cpu_time = benchmark(
            count_mismatches,
            guide,
            target
        )

        print(f"CPU mismatches: {cpu_result}")
        print(f"CPU time: {cpu_time * 1000:.4f} ms")

        print("\nCUDA thread configuration results:")

        for threads in THREAD_CONFIGURATIONS:

            cuda_result = count_mismatches_cuda(
                guide,
                target,
                threads_per_block=threads
            )

            assert cpu_result == cuda_result

            cuda_time = benchmark(
                count_mismatches_cuda,
                guide,
                target,
                threads=threads
            )

            slowdown = cuda_time / cpu_time

            print(
                f"Threads: {threads:3d} | "
                f"CUDA time: {cuda_time * 1000:.4f} ms | "
                f"Slowdown: {slowdown:.2f}x"
            )

    print("\n=================================================")
    print("Optimization benchmark completed.")


if __name__ == "__main__":
    main()
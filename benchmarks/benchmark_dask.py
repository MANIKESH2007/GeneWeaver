import random
import statistics
import time

from geneweaver.alignment.cpu_aligner import align_sequence
from geneweaver.distributed.dask_aligner import distributed_align


# Benchmark configuration
GUIDE_LENGTH = 20
SEQUENCE_LENGTHS = [10_000, 50_000, 100_000]

CHUNK_SIZE = 5_000
WORKER_CONFIGURATIONS = [1, 2, 4]

RUNS = 3
MAX_MISMATCHES = 0


def generate_dna(length: int) -> str:
    """Generate a reproducible random DNA sequence."""

    rng = random.Random(42)

    return "".join(
        rng.choices("ACGT", k=length)
    )


def benchmark(function, runs: int = RUNS) -> float:
    """Measure median execution time in seconds."""

    execution_times = []

    for _ in range(runs):
        start = time.perf_counter()

        function()

        elapsed = time.perf_counter() - start
        execution_times.append(elapsed)

    return statistics.median(execution_times)


def run_benchmark():

    print("\n========== DASK DISTRIBUTED BENCHMARK ==========")

    for sequence_length in SEQUENCE_LENGTHS:

        print(f"\nTarget sequence length: {sequence_length:,}")

        # Generate identical input for all implementations
        target = generate_dna(sequence_length)
        guide = target[:GUIDE_LENGTH]

        # CPU baseline
        cpu_results = sorted(
            align_sequence(
                guide,
                target,
                MAX_MISMATCHES
            ),
            key=lambda result: (result["start"], result["strand"])
        )

        cpu_time = benchmark(
            lambda: align_sequence(
                guide,
                target,
                MAX_MISMATCHES
            )
        )

        print(f"\nCPU time: {cpu_time * 1000:.4f} ms")
        print(f"CPU matches: {len(cpu_results)}")

        # Dask configurations
        for workers in WORKER_CONFIGURATIONS:

            dask_function = lambda: distributed_align(
                guide,
                target,
                chunk_size=CHUNK_SIZE,
                max_mismatches=MAX_MISMATCHES,
                n_workers=workers
            )

            # Verify correctness before benchmarking
            dask_results = dask_function()

            assert dask_results == cpu_results, (
                f"Results differ with {workers} Dask workers!"
            )

            dask_time = benchmark(dask_function)

            speedup = cpu_time / dask_time

            print(
                f"Dask ({workers} workers): "
                f"{dask_time * 1000:.4f} ms | "
                f"Speedup: {speedup:.2f}x | "
                f"Matches: {len(dask_results)}"
            )

    print("\n=================================================")
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    run_benchmark()
import time
import statistics

from geneweaver.alignment.cpu_aligner import count_mismatches
from geneweaver.alignment.numba_aligner import count_mismatches_numba


# Benchmark configuration
SEQUENCE_LENGTH = 100_000
ITERATIONS = 20
RUNS = 5


# Generate DNA sequences
guide = "ACGT" * (SEQUENCE_LENGTH // 4)
target = "ACGA" * (SEQUENCE_LENGTH // 4)


# Warm up Numba (exclude compilation time)
count_mismatches_numba(guide, target)


# Verify both implementations produce identical results
python_result = count_mismatches(guide, target)
numba_result = count_mismatches_numba(guide, target)

assert python_result == numba_result

print("Both implementations produced identical results.")
print(f"Mismatches found: {python_result}")


# Benchmark Python implementation
python_times = []

for _ in range(RUNS):
    start = time.perf_counter()

    for _ in range(ITERATIONS):
        count_mismatches(guide, target)

    elapsed = time.perf_counter() - start
    python_times.append(elapsed / ITERATIONS)


# Benchmark Numba implementation
numba_times = []

for _ in range(RUNS):
    start = time.perf_counter()

    for _ in range(ITERATIONS):
        count_mismatches_numba(guide, target)

    elapsed = time.perf_counter() - start
    numba_times.append(elapsed / ITERATIONS)


# Calculate median execution times
python_time = statistics.median(python_times)
numba_time = statistics.median(numba_times)

speedup = python_time / numba_time


# Display results
print("\n========== BENCHMARK RESULTS ==========")

print(f"Sequence length: {SEQUENCE_LENGTH:,}")

print(f"Python time: {python_time * 1000:.4f} ms")
print(f"Numba time:  {numba_time * 1000:.4f} ms")

print(f"Speedup: {speedup:.2f}x")

if speedup > 1:
    print("Numba is faster for this benchmark.")
else:
    print("Python is faster for this benchmark.")

print("=======================================")
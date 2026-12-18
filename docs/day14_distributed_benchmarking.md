# Day 14 – Distributed Alignment Benchmarking

## Objective

Compare sequential CPU alignment with Dask distributed alignment using different worker configurations and target sequence sizes.

## Benchmark Configuration

| Parameter | Value |
|---|---:|
| Guide length | 20 bases |
| Target sequence lengths | 10,000; 50,000; 100,000 |
| Chunk size | 5,000 |
| Dask workers | 1, 2, 4 |
| Benchmark runs | 3 |
| Maximum mismatches | 0 |

## Benchmark Results

| Target Size | CPU (ms) | Dask 1 Worker (ms) | Dask 2 Workers (ms) | Dask 4 Workers (ms) |
|---|---:|---:|---:|---:|
| 10,000 | 81.4250 | 236.2691 | 288.9127 | 355.2223 |
| 50,000 | 485.7341 | 683.0721 | 710.4587 | 817.5102 |
| 100,000 | 1081.7525 | 1492.7788 | 1386.0431 | 1692.8388 |

Execution times represent median measurements across three runs.

## Correctness Verification

Before measuring Dask performance, its alignment results were compared against the CPU implementation.

All configurations produced identical alignment results.

Each benchmark configuration found one exact matching region.

## Performance Analysis

### 1. CPU Performance

Sequential CPU alignment achieved the lowest execution time for all tested sequence sizes.

### 2. Dask Performance

Dask was slower than CPU alignment in all tested configurations.

The additional overhead includes:
- Local cluster initialization.
- Task scheduling.
- Worker communication.
- Result collection.
- Cluster shutdown.

### 3. Worker Comparison

Increasing the worker count did not consistently improve execution time.

For the 100,000-base target, two workers performed better than one and four workers.

### 4. Speedup

Speedup is calculated using:

`Speedup = CPU execution time / Dask execution time`

A speedup below 1 indicates that Dask is slower than sequential CPU execution.

## Observations and Limitations

- Dask distributed execution was functionally verified.
- No consistent performance improvement was observed.
- The implementation uses a local cluster rather than multiple machines.
- Workers use one thread each with processes disabled.
- Python's Global Interpreter Lock can limit parallel execution of CPU-bound tasks.
- Benchmark results depend on the local machine and runtime conditions.
- A Dask worker heartbeat communication warning appeared during one benchmark run, although the benchmark completed successfully.
- Further optimization and repeated testing are needed before drawing broader performance conclusions.

## Conclusion

Day 14 successfully established a benchmark for comparing CPU and Dask distributed DNA alignment.

The results demonstrate that distributed execution introduces overhead and does not necessarily outperform sequential execution for the tested workloads.

The benchmark provides a baseline for future optimization.

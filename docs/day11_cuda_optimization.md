# Day 11 – CUDA Kernel Optimization

## 1. Objective

Study CUDA thread and block configurations and make the DNA mismatch-counting kernel configurable.

## 2. Implementation

Modified `cuda_aligner.py` to support configurable threads per block.

Tested configurations:
- 64 threads
- 128 threads
- 256 threads
- 512 threads

The number of CUDA blocks is calculated dynamically according to sequence length.

## 3. Benchmark Results

| Sequence Length | 64 Threads | 128 Threads | 256 Threads | 512 Threads |
|---|---:|---:|---:|---:|
| 256 | 123.0279 ms | 134.1483 ms | 102.8156 ms | 253.0853 ms |
| 1024 | 517.7564 ms | 427.5922 ms | 446.0316 ms | 467.0358 ms |
| 4096 | 1970.5271 ms | 1996.3928 ms | 1950.0569 ms | 1779.8392 ms |

## 4. Correctness Verification

All tested configurations produced the same mismatch counts as the CPU implementation.

## 5. Observations

- Different block configurations produced different simulation timings.
- No single configuration was consistently fastest.
- CUDA Simulator introduces substantial CPU-based emulation overhead.
- These results cannot determine optimal NVIDIA GPU configurations.

## 6. Conclusion

The CUDA mismatch-counting implementation now supports configurable thread-block sizes.

Functional testing confirms that all four configurations produce correct results.

Actual GPU performance optimization requires NVIDIA CUDA-compatible hardware.

## 7. Day 11 Status

- Configurable CUDA thread blocks implemented.
- Four thread configurations tested.
- Benchmark updated.
- Correctness verified.
- Optimization findings documented.
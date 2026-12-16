# Day 10 – CUDA Performance Benchmark Report

## 1. Objective

Compare CPU-based DNA mismatch counting with CUDA-based mismatch counting and understand execution-time differences.

## 2. Benchmark Environment

- Programming Language: Python 3.13.7
- CUDA Framework: Numba
- CPU Implementation: Python
- CUDA Implementation: Numba CUDA
- Execution Mode: Numba CUDA Simulator
- Hardware: Intel integrated graphics (No NVIDIA GPU available)

## 3. Benchmark Configuration

- Sequence lengths: 256, 1,024, 4,096
- Iterations per run: 3
- Number of runs: 3
- Measurement: Median execution time

## 4. Benchmark Results

| Sequence Length | CPU Time (ms) | Simulated CUDA Time (ms) | Slowdown |
|---|---:|---:|---:|
| 256 | 0.0424 | 288.2649 | 6798.70x |
| 1024 | 0.1720 | 1188.9800 | 6914.01x |
| 4096 | 0.6429 | 2259.5316 | 3514.41x |

## 5. Correctness Verification

Both implementations produced identical mismatch counts:

- 256 bases: 64 mismatches
- 1,024 bases: 256 mismatches
- 4,096 bases: 1,024 mismatches

All correctness assertions passed.

## 6. Performance Analysis

The CUDA Simulator executes CUDA kernels through CPU-based simulation rather than actual GPU hardware.

Its execution overhead includes:

- Simulated CUDA thread execution.
- Array allocation.
- Host-to-device memory operations.
- Device-to-host memory operations.
- Kernel simulation overhead.

Therefore, simulated CUDA execution was significantly slower than the Python CPU implementation.

These measurements do not represent actual NVIDIA GPU performance.

## 7. Conclusion

The benchmark successfully verified the correctness of both CPU and CUDA implementations.

The experiment demonstrated the importance of measuring memory-transfer overhead and understanding the difference between CUDA simulation and actual GPU execution.

Actual GPU benchmarking requires compatible NVIDIA hardware.

## 8. Day 10 Status

- CUDA benchmark script created.
- Multiple sequence lengths tested.
- CPU and CUDA results verified.
- Execution times measured.
- Performance findings documented.
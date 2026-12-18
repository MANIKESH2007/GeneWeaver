@'
# Day 13 – Dask Distributed Computing Setup

## Objective

Implement distributed DNA sequence alignment using Dask. The target DNA sequence is divided into overlapping chunks, and multiple Dask workers process those chunks independently.

## Implementation

### 1. Dask Distributed Setup

The implementation uses:
- `LocalCluster` to create a local Dask cluster.
- `Client` to submit alignment tasks and collect their results.
- Multiple workers to process DNA chunks.

The cluster uses one thread per worker and disables the Dask dashboard.

### 2. Sequence Chunking

The target sequence is divided using the existing `chunk_sequence()` function.

The overlap is:

`overlap = len(guide) - 1`

This ensures that potential guide matches crossing chunk boundaries are not missed.

### 3. Chunk Alignment

The `align_chunk()` function:
- Aligns the guide against an individual chunk.
- Uses the existing CPU alignment implementation.
- Converts local match coordinates into original target coordinates by adding the chunk start position.

### 4. Distributed Execution

The `distributed_align()` function:
1. Normalizes and validates the guide and target sequences.
2. Validates worker count, chunk size, and mismatch limit.
3. Divides the target into overlapping chunks.
4. Creates a local Dask cluster.
5. Submits each chunk as a separate task.
6. Collects results from the workers.
7. Closes the cluster after execution.

### 5. Duplicate Removal

Overlapping chunks can produce duplicate matches.

Duplicates are removed using the following key:

`(start, end, strand)`

The final results are sorted by starting position and strand.

## Input Validation

The implementation checks:
- Empty guide sequences.
- Invalid DNA sequences.
- Invalid worker counts.
- Invalid chunk sizes.
- Chunk sizes smaller than the guide length.
- Negative mismatch limits.
- Guide sequences longer than the target.

## Testing

Run the Dask-specific tests:

```powershell
python -m pytest tests/test_dask_aligner.py -v
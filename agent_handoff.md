# Euler k=6 Search — GPU Implementation Handoff

## Project Summary

We are searching for counterexamples to **Euler's Sum of Powers Conjecture for k=6**: no one has found n sixth powers summing to a sixth power with n < 6. Disproven for k=4 (1988) and k=5 (1966), but **open for k=6** since 1769.

Three sub-problems, any counterexample disproves the conjecture:
- **n=3**: `a^6 + b^6 + c^6 = d^6`
- **n=4**: `a^6 + b^6 + c^6 + d^6 = e^6`
- **n=5**: `a^6 + b^6 + c^6 + d^6 + e^6 = f^6`

## Current State

Working CPU implementation in `/scratch1/alex/math/euler6.c`:
- C with OpenMP, `__int128` arithmetic, modular filtering (mod 6552 = 7×8×9×13)
- Meet-in-the-middle: hash set of pair sums for n=4 and n=5; direct perfect-6th-power check for n=3
- ~585 M checks/sec on 50 CPU threads

### Performance at 50 CPU cores

| Case | Algorithm | Scaling | Achieved rate |
|------|-----------|---------|---------------|
| n=3 | Iterate (d,c,b), check if remainder is perfect 6th power | O(B³) | 585 M/s |
| n=4 | Iterate (e,d,c), hash lookup for pair sum | O(B³) + O(B²) memory | 730 M/s |
| n=5 | Iterate (f,e,d,c), hash lookup for pair sum | O(B⁴) + O(B²) memory | 675 M/s |

### Projected CPU search bounds (50 cores, ~2 weeks each)

- n=3: B = 500,000 (~15 days)
- n=4: B = 100,000 (~2.5 days, 160 GB hash table)
- n=5: B = 10,000 (~6.5 days)

## GPU Implementation Plan

### Priority: n=5 (biggest speedup potential)

n=5 is the bottleneck — O(B⁴) scaling means CPUs can only reach B~10K. A GPU implementation could push this 10-50x further.

#### Architecture

```
Host:
  1. Precompute pow6[] table (fits in GPU global memory easily)
  2. Build pair-sum hash table on host, copy to GPU
  3. Launch kernels that partition the (f, e, d, c) space

Kernel (one per f value, or per (f, e) pair):
  - Each thread handles a range of c values for a fixed (f, e, d)
  - Compute remainder = f^6 - e^6 - d^6 - c^6
  - Apply modular filter (mod 6552): table lookup in shared memory
  - On filter pass: probe hash table in global memory
  - On hash hit: verify by reconstructing the pair (write to output buffer)
```

#### Key GPU considerations

1. **128-bit arithmetic**: CUDA has no native `__int128`. Options:
   - Use `uint2` (two `uint64_t`) with manual add/mul. Multiplication needs `__umul64hi()` intrinsic.
   - Use PTX inline assembly for 128-bit multiply.
   - For B < 1M, max value is B⁶ < 10³⁶ < 2¹²⁰, so 128 bits suffice.
   - Alternative: use `unsigned long long` pairs with carry propagation.

   Recommended approach — define a simple `u128` struct:
   ```cuda
   struct u128 { uint64_t lo, hi; };
   
   __device__ u128 mul64(uint64_t a, uint64_t b) {
       u128 r;
       r.lo = a * b;
       r.hi = __umul64hi(a, b);
       return r;
   }
   
   __device__ u128 add128(u128 a, u128 b) {
       u128 r;
       r.lo = a.lo + b.lo;
       r.hi = a.hi + b.hi + (r.lo < a.lo);
       return r;
   }
   ```

2. **Hash table on GPU**: 
   - Open-addressing with linear probing works well on GPUs (coalesced access patterns in probe chains).
   - Use the same hash function as the CPU version: `lo * 0x9E3779B97F4A7C15 ^ hi * 0x517CC1B727220A95`.
   - Store 128-bit keys, empty = 0 (min pair sum is 2).
   - For B = 100K: ~5B pair sums × 32 bytes (16 key + 16 padding for alignment) = 160 GB. **Too large for single GPU VRAM.**
   
   Solutions for GPU memory limits:
   - **Bloom filter on GPU** (primary screen) + CPU verification of hits. A Bloom filter with 1% FPR needs ~10 bits/element. For 5B elements: 6.25 GB. Fits on a 16GB+ GPU.
   - **Segmented search**: process pair sums in value-range segments. Each segment's hash table fits in VRAM.
   - **Multi-GPU**: split the hash table across GPUs.

3. **Modular filter in shared memory**:
   - `valid_pair_residue[6552]` is 6.4 KB — fits perfectly in shared memory.
   - Load once per thread block, use for all threads.

4. **Work distribution**:
   - Outer loop over f: one CUDA stream per f value.
   - For each f: launch a 3D grid over (e, d, c). 
   - Grid dimensions: `dim3 grid(e_range, d_range, 1)`, threads handle c values.
   - Alternative: flatten (e, d) into a 1D grid, each thread block handles all c values for a given (e, d).

#### Pseudocode for n=5 kernel

```cuda
__global__ void search_n5_kernel(
    const uint64_t *pow6,      // pow6 table (device)
    const u128 *hash_table,    // pair sum hash table (device)
    uint64_t hash_mask,
    const uint8_t *pair_residue, // shared-memory-friendly filter table
    int f, int B,
    Result *results,           // output buffer for any hits
    int *result_count
) {
    __shared__ uint8_t s_filter[6552];
    // Cooperative load of filter table into shared memory
    for (int i = threadIdx.x; i < 6552; i += blockDim.x)
        s_filter[i] = pair_residue[i];
    __syncthreads();

    // Map blockIdx to (e, d), threadIdx to c range
    int e = f - 1 - blockIdx.x;  // e from f-1 down
    if (e < 1) return;
    int d = blockIdx.y + 1;      // d from 1 up to e
    if (d > e) return;

    u128 f6 = make_pow6(f);  // or lookup
    u128 fed = sub128(sub128(f6, pow6[e]), pow6[d]);
    
    for (int c = threadIdx.x + 1; c <= d; c += blockDim.x) {
        u128 rem = sub128(fed, pow6[c]);
        if (is_negative(rem) || is_zero(rem)) continue;

        // Modular filter
        int rem_mod = mod6552(rem);
        if (!s_filter[rem_mod]) continue;

        // Hash table probe
        if (hash_contains(hash_table, hash_mask, rem)) {
            // Atomic write to results buffer
            int idx = atomicAdd(result_count, 1);
            results[idx] = {f, e, d, c, rem};
        }
    }
}
```

#### Expected GPU speedup

- An A100 (80GB) has ~6912 CUDA cores at 1.4 GHz. For simple integer workloads: ~10 TOPS.
- The inner loop (subtract, mod, compare) is ~10-20 int64 ops → ~500M-1B iterations/sec.
- But with the hash table in global memory (high latency), effective throughput drops to ~100-500M/sec per GPU due to memory bandwidth.
- With Bloom filter in shared/L2 cache: potentially 2-5B/sec per GPU.
- **Net speedup over 50 CPU cores: 5-10x per GPU.** Four A100s ≈ 20-40x speedup.

This would push n=5 from B=10K to **B=30K-50K** in a 2-week run.

### Secondary: n=3 and n=4 on GPU

n=3 and n=4 are less memory-bound and would benefit more directly:
- **n=3**: No hash table needed. Pure compute. GPU speedup could be 20-50x. Would push B from 500K to potentially **2M+**.
- **n=4**: Same hash table challenge as n=5 but with O(B³) instead of O(B⁴), so the hash table is the bottleneck, not compute.

### Recommended GPU implementation order

1. **n=3 on GPU first** — simplest (no hash table), biggest absolute search bound improvement, easiest to verify against CPU results.
2. **n=5 with Bloom filter** — most impactful for the paper (n=5 is the "expected" case for a counterexample per heuristic arguments).
3. **n=4 with segmented hash** — moderate impact.

## Files

| File | Description |
|------|-------------|
| `euler6.c` | Production CPU search. Compile: `gcc -O3 -march=native -fopenmp -o euler6 euler6.c -lm` |
| `euler_prototype.py` | Python prototype. Validates algorithm on k=5 (finds 27⁵+84⁵+110⁵+133⁵=144⁵). |
| `bench.c` | Minimal single-threaded benchmark for n=3. |

## Usage

```bash
# Run n=3 search up to d=300000 on 50 cores
OMP_NUM_THREADS=50 ./euler6 --n3 300000

# Resume n=3 from d=150000
OMP_NUM_THREADS=50 ./euler6 --n3 300000 --start 150000

# Run all three searches
OMP_NUM_THREADS=50 ./euler6 --all 10000

# Production run with logging (survives disconnects)
nohup env OMP_NUM_THREADS=50 ./euler6 --n3 500000 2>n3_progress.log &
```

## Publication target

- **Venue**: Journal of Integer Sequences, Experimental Mathematics, or Mathematics of Computation
- **Result**: "No counterexample to Euler's conjecture for k=6 exists with n ≤ 5 terms and max base ≤ B" where B is the largest bound we achieve.
- Even a negative result is publishable — the last known computational bound is from ~2002 and predates GPU computing.

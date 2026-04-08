/*
 * euler6.c — Search for counterexamples to Euler's Sum of Powers Conjecture, k=6
 *
 * Euler conjectured (1769) that n k-th powers summing to a k-th power requires
 * n >= k. Disproven for k=4 (1988, Frye) and k=5 (1966, Lander & Parkin).
 * For k=6, no counterexample is known.
 *
 * We search for:
 *   n=3: a^6 + b^6 + c^6 = d^6             (O(B^3) time, O(B) memory)
 *   n=4: a^6 + b^6 + c^6 + d^6 = e^6       (O(B^3) time, O(B^2) memory)
 *   n=5: a^6 + b^6 + c^6 + d^6 + e^6 = f^6 (O(B^4) time, O(B^2) memory)
 *
 * Compile:
 *   gcc -O3 -march=native -fopenmp -o euler6 euler6.c -lm
 *
 * Usage:
 *   ./euler6 --n3 <bound>    Search n=3 case up to d=bound
 *   ./euler6 --n4 <bound>    Search n=4 case up to e=bound
 *   ./euler6 --n5 <bound>    Search n=5 case up to f=bound
 *   ./euler6 --all <bound>   Run all three searches
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

typedef unsigned __int128 u128;
typedef uint64_t u64;

/* ---------- Precomputed 6th powers ---------- */
static u128 *pow6;
static int pow6_size;

static void precompute_pow6(int N) {
    pow6_size = N + 1;
    pow6 = (u128 *)calloc(pow6_size, sizeof(u128));
    if (!pow6) { fprintf(stderr, "Failed to allocate pow6 table\n"); exit(1); }
    for (int i = 0; i <= N; i++) {
        u128 x = (u128)i;
        u128 x2 = x * x;
        u128 x3 = x2 * x;
        pow6[i] = x3 * x3;
    }
}

/* ---------- Fast perfect 6th power check ---------- */
/* Uses floating-point approximation + table verification.
 * Correct for all values where the root fits in pow6 table. */
static inline u64 check_perfect_6th(u128 x, int max_root) {
    if (x == 0) return 0;
    u64 r = (u64)(pow((double)x, 1.0 / 6.0) + 0.5);
    /* Check r and neighbors (float can be off by 1) */
    if (r >= 1 && r <= (u64)max_root && pow6[r] == x) return r;
    if (r > 1 && (r - 1) <= (u64)max_root && pow6[r - 1] == x) return r - 1;
    if ((r + 1) <= (u64)max_root && pow6[r + 1] == x) return r + 1;
    return 0;
}

/* ---------- Modular filter ---------- */
/*
 * x^6 mod m has few residues: mod 7: {0,1}, mod 8: {0,1}, mod 9: {0,1}, mod 13: {0,1,12}
 * Combined M = 7*8*9*13 = 6552. We precompute valid residue bitmasks.
 */
#define MOD_FILTER 6552

static uint8_t valid_6th_residue[MOD_FILTER];
static uint8_t valid_pair_residue[MOD_FILTER];

/* Precomputed pow6 residues mod M for fast lookup */
static int pow6_mod[4000001]; /* pow6[i] % MOD_FILTER, filled up to pow6_size */

static void precompute_mod_filter(int N) {
    memset(valid_6th_residue, 0, sizeof(valid_6th_residue));
    for (int x = 0; x < MOD_FILTER; x++) {
        u64 x2 = (u64)x * x;
        u64 x3 = x2 * x;
        int x6 = (int)((x3 * x3) % MOD_FILTER);
        valid_6th_residue[x6] = 1;
    }

    int n6th = 0;
    for (int i = 0; i < MOD_FILTER; i++) if (valid_6th_residue[i]) n6th++;

    memset(valid_pair_residue, 0, sizeof(valid_pair_residue));
    for (int r1 = 0; r1 < MOD_FILTER; r1++) {
        if (!valid_6th_residue[r1]) continue;
        for (int r2 = 0; r2 < MOD_FILTER; r2++) {
            if (!valid_6th_residue[r2]) continue;
            valid_pair_residue[(r1 + r2) % MOD_FILTER] = 1;
        }
    }

    int npair = 0;
    for (int i = 0; i < MOD_FILTER; i++) if (valid_pair_residue[i]) npair++;

    fprintf(stderr, "  Mod filter: %d 6th-power residues, %d pair-sum residues (%.1f%% filter)\n",
            n6th, npair, 100.0 * (1.0 - (double)npair / MOD_FILTER));

    /* Precompute pow6 mod M */
    for (int i = 0; i <= N && i <= 4000000; i++) {
        pow6_mod[i] = (int)(pow6[i] % MOD_FILTER);
    }
}

/* ---------- Print u128 ---------- */
static void fprint_u128(FILE *f, u128 x) {
    if (x == 0) { fprintf(f, "0"); return; }
    char buf[40];
    int pos = 39;
    buf[pos] = '\0';
    while (x > 0) {
        buf[--pos] = '0' + (int)(x % 10);
        x /= 10;
    }
    fprintf(f, "%s", buf + pos);
}

/* ---------- Hash set for pair sums ---------- */
typedef struct {
    u128 *table;
    u64 mask;
    u64 count;
    u64 table_size;
} hashset_t;

static inline u64 hash128(u128 x) {
    u64 lo = (u64)x;
    u64 hi = (u64)(x >> 64);
    return lo * 0x9E3779B97F4A7C15ULL ^ hi * 0x517CC1B727220A95ULL;
}

static hashset_t *hashset_create(u64 expected) {
    hashset_t *hs = (hashset_t *)malloc(sizeof(hashset_t));
    u64 size = 1;
    while (size < 2 * expected) size <<= 1;

    double gb = (double)(size * sizeof(u128)) / (1024.0*1024*1024);
    fprintf(stderr, "  Allocating hash table: %lu slots (%.1f GB)\n", (unsigned long)size, gb);

    hs->table = (u128 *)calloc(size, sizeof(u128));
    if (!hs->table) {
        fprintf(stderr, "  ERROR: Failed to allocate %.1f GB for hash table\n", gb);
        exit(1);
    }
    hs->table_size = size;
    hs->mask = size - 1;
    hs->count = 0;
    return hs;
}

static inline void hashset_insert(hashset_t *hs, u128 key) {
    /* key is never 0 (minimum pair sum is 1^6+1^6 = 2) */
    u64 idx = hash128(key) & hs->mask;
    while (hs->table[idx] != 0) {
        if (hs->table[idx] == key) return;
        idx = (idx + 1) & hs->mask;
    }
    hs->table[idx] = key;
    hs->count++;
}

static inline int hashset_contains(const hashset_t *hs, u128 key) {
    u64 idx = hash128(key) & hs->mask;
    while (hs->table[idx] != 0) {
        if (hs->table[idx] == key) return 1;
        idx = (idx + 1) & hs->mask;
    }
    return 0;
}

static void hashset_destroy(hashset_t *hs) {
    free(hs->table);
    free(hs);
}

/* ---------- Search: n=3 ---------- */
static void search_n3(int B, int start_d) {
    fprintf(stderr, "\n=== n=3: a^6 + b^6 + c^6 = d^6, d in [%d, %d] ===\n", start_d, B);
    double t0 = omp_get_wtime();
    volatile int found = 0;
    volatile long long shared_checked = 0;
    volatile int max_d_done = start_d - 1;
    double last_report = t0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        long long my_count = 0;

        for (int d = start_d + tid; d <= B && !found; d += nthreads) {
            u128 d6 = pow6[d];
            int d_mod = pow6_mod[d];

            for (int c = d - 1; c >= 1; c--) {
                u128 c6 = pow6[c];
                u128 dc = d6 - c6;
                int dc_mod = (d_mod - pow6_mod[c] + MOD_FILTER) % MOD_FILTER;

                for (int b = 1; b <= c; b++) {
                    u128 b6 = pow6[b];
                    if (b6 >= dc) break;
                    u128 rem = dc - b6;
                    if (rem > b6) continue;
                    my_count++;

                    int rem_mod = (dc_mod - pow6_mod[b] + MOD_FILTER) % MOD_FILTER;
                    if (!valid_6th_residue[rem_mod]) continue;

                    u64 a = check_perfect_6th(rem, b);
                    if (a >= 1) {
                        #pragma omp critical
                        {
                            fprintf(stderr, "\n*** COUNTEREXAMPLE FOUND ***\n");
                            fprintf(stderr, "  %lu^6 + %d^6 + %d^6 = %d^6\n",
                                    (unsigned long)a, b, c, d);
                            fprintf(stderr, "  LHS = ");
                            fprint_u128(stderr, pow6[a] + pow6[b] + pow6[c]);
                            fprintf(stderr, "\n  RHS = ");
                            fprint_u128(stderr, d6);
                            fprintf(stderr, "\n");
                            found = 1;
                        }
                    }
                }
            }

            /* Progress: thread 0 reports every 30 seconds */
            if (tid == 0) {
                double now = omp_get_wtime();
                if (now - last_report >= 30.0) {
                    #pragma omp atomic write
                    shared_checked = my_count * nthreads; /* approximate */
                    #pragma omp atomic write
                    max_d_done = d;
                    double elapsed = now - t0;
                    double pct = 100.0 * (d - start_d + 1) / (B - start_d + 1);
                    double eta_sec = elapsed / pct * (100.0 - pct);
                    fprintf(stderr, "  [n=3] d=%d/%-d (%.1f%%)  ~%.0f M checks  %.1f M/s  "
                            "elapsed %.0f min  ETA %.0f min\n",
                            d, B, pct, my_count * nthreads / 1e6,
                            my_count * nthreads / elapsed / 1e6,
                            elapsed / 60, eta_sec / 60);
                    last_report = now;
                }
            }
        }

        #pragma omp atomic
        shared_checked += my_count;
    }

    double elapsed = omp_get_wtime() - t0;
    fprintf(stderr, "  n=3 done: d in [%d,%d], %lld triples, %.1f sec (%.1f M/sec)\n",
            start_d, B, shared_checked, elapsed,
            elapsed > 0 ? shared_checked / elapsed / 1e6 : 0);
    if (!found) fprintf(stderr, "  No counterexample found.\n");
}

/* ---------- Helper: build pair sum hash table ---------- */
static hashset_t *build_pair_sums(int B) {
    u64 est = (u64)B * B / 2;
    if (est > 500000000ULL) est = 500000000ULL; /* Cap at 500M for memory */
    hashset_t *hs = hashset_create(est);

    fprintf(stderr, "  Building pair sum table...\n");
    u128 B6 = pow6[B];
    for (int a = 1; a < B; a++) {
        u128 a6 = pow6[a];
        if (2 * a6 > B6) break;
        for (int b = a; b < B; b++) {
            u128 s = a6 + pow6[b];
            if (s > B6) break;
            hashset_insert(hs, s);
        }
        if (a % 5000 == 0)
            fprintf(stderr, "    a=%d, %lu sums\n", a, (unsigned long)hs->count);
    }
    return hs;
}

/* ---------- Search: n=4 ---------- */
static void search_n4(int B, int start_e) {
    fprintf(stderr, "\n=== n=4: a^6 + b^6 + c^6 + d^6 = e^6, e in [%d, %d] ===\n", start_e, B);
    double t0 = omp_get_wtime();

    hashset_t *hs = build_pair_sums(B);
    fprintf(stderr, "  %lu pair sums built in %.1f sec\n",
            (unsigned long)hs->count, omp_get_wtime() - t0);

    volatile int found = 0;
    volatile long long shared_checked = 0;
    double t1 = omp_get_wtime();
    double last_report = t1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        long long my_count = 0;

        for (int e = start_e + tid; e <= B && !found; e += nthreads) {
            u128 e6 = pow6[e];

            for (int d = e - 1; d >= 1; d--) {
                u128 d6 = pow6[d];
                u128 ed = e6 - d6;

                for (int c = 1; c <= d; c++) {
                    u128 c6 = pow6[c];
                    if (c6 >= ed) break;
                    u128 rem = ed - c6;
                    my_count++;

                    int rem_mod = (int)(rem % MOD_FILTER);
                    if (!valid_pair_residue[rem_mod]) continue;

                    if (hashset_contains(hs, rem)) {
                        for (int a = 1; a <= c; a++) {
                            u128 a6_inner = pow6[a];
                            if (2 * a6_inner > rem) break;
                            u128 b6 = rem - a6_inner;
                            u64 b = check_perfect_6th(b6, c);
                            if (b >= (u64)a && b <= (u64)c) {
                                #pragma omp critical
                                {
                                    fprintf(stderr, "\n*** COUNTEREXAMPLE FOUND ***\n");
                                    fprintf(stderr, "  %d^6 + %lu^6 + %d^6 + %d^6 = %d^6\n",
                                            a, (unsigned long)b, c, d, e);
                                    found = 1;
                                }
                            }
                        }
                    }
                }
            }

            if (tid == 0) {
                double now = omp_get_wtime();
                if (now - last_report >= 30.0) {
                    double elapsed = now - t1;
                    double pct = 100.0 * (e - start_e + 1) / (B - start_e + 1);
                    double eta = elapsed / pct * (100.0 - pct);
                    fprintf(stderr, "  [n=4] e=%d/%-d (%.1f%%)  ~%.0f M checks  %.1f M/s  "
                            "elapsed %.0f min  ETA %.0f min\n",
                            e, B, pct, my_count * nthreads / 1e6,
                            my_count * nthreads / elapsed / 1e6,
                            elapsed / 60, eta / 60);
                    last_report = now;
                }
            }
        }

        #pragma omp atomic
        shared_checked += my_count;
    }

    double elapsed = omp_get_wtime() - t0;
    fprintf(stderr, "  n=4 done: e in [%d,%d], %lld checks, %.1f sec\n",
            start_e, B, shared_checked, elapsed);
    if (!found) fprintf(stderr, "  No counterexample found.\n");
    hashset_destroy(hs);
}

/* ---------- Search: n=5 ---------- */
static void search_n5(int B, int start_f) {
    fprintf(stderr, "\n=== n=5: a^6+b^6+c^6+d^6+e^6 = f^6, f in [%d, %d] ===\n", start_f, B);
    double t0 = omp_get_wtime();

    hashset_t *hs = build_pair_sums(B);
    fprintf(stderr, "  %lu pair sums built in %.1f sec\n",
            (unsigned long)hs->count, omp_get_wtime() - t0);

    volatile int found = 0;
    volatile long long shared_checked = 0;
    double t1 = omp_get_wtime();
    double last_report = t1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        long long my_count = 0;

        for (int f = start_f + tid; f <= B && !found; f += nthreads) {
            u128 f6 = pow6[f];

            for (int e = f - 1; e >= 1; e--) {
                u128 e6 = pow6[e];
                u128 fe = f6 - e6;

                for (int d = 1; d <= e; d++) {
                    u128 d6 = pow6[d];
                    if (d6 >= fe) break;
                    u128 fed = fe - d6;

                    for (int c = 1; c <= d; c++) {
                        u128 c6 = pow6[c];
                        if (c6 >= fed) break;
                        u128 rem = fed - c6;
                        my_count++;

                        int rem_mod = (int)(rem % MOD_FILTER);
                        if (!valid_pair_residue[rem_mod]) continue;

                        if (hashset_contains(hs, rem)) {
                            for (int a = 1; a <= c; a++) {
                                u128 a6_inner = pow6[a];
                                if (2 * a6_inner > rem) break;
                                u128 b6 = rem - a6_inner;
                                u64 b = check_perfect_6th(b6, c);
                                if (b >= (u64)a && b <= (u64)c) {
                                    #pragma omp critical
                                    {
                                        fprintf(stderr, "\n*** COUNTEREXAMPLE FOUND ***\n");
                                        fprintf(stderr, "  %d^6 + %lu^6 + %d^6 + %d^6 + %d^6 = %d^6\n",
                                                a, (unsigned long)b, c, d, e, f);
                                        found = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (tid == 0) {
                double now = omp_get_wtime();
                if (now - last_report >= 30.0) {
                    double elapsed = now - t1;
                    double pct = 100.0 * (f - start_f + 1) / (B - start_f + 1);
                    double eta = elapsed / pct * (100.0 - pct);
                    fprintf(stderr, "  [n=5] f=%d/%-d (%.1f%%)  ~%.0f M checks  %.1f M/s  "
                            "elapsed %.0f min  ETA %.0f min\n",
                            f, B, pct, my_count * nthreads / 1e6,
                            my_count * nthreads / elapsed / 1e6,
                            elapsed / 60, eta / 60);
                    last_report = now;
                }
            }
        }

        #pragma omp atomic
        shared_checked += my_count;
    }

    double elapsed = omp_get_wtime() - t0;
    fprintf(stderr, "  n=5 done: f in [%d,%d], %lld checks, %.1f sec\n",
            start_f, B, shared_checked, elapsed);
    if (!found) fprintf(stderr, "  No counterexample found.\n");
    hashset_destroy(hs);
}

/* ---------- Main ---------- */
static void usage(const char *prog) {
    fprintf(stderr, "Usage: %s [--n3 B] [--n4 B] [--n5 B] [--all B] [--start S]\n", prog);
    fprintf(stderr, "  --n3 B     Search a^6+b^6+c^6 = d^6 for d <= B\n");
    fprintf(stderr, "  --n4 B     Search a^6+b^6+c^6+d^6 = e^6 for e <= B\n");
    fprintf(stderr, "  --n5 B     Search a^6+b^6+c^6+d^6+e^6 = f^6 for f <= B\n");
    fprintf(stderr, "  --all B    Run all three searches with bound B\n");
    fprintf(stderr, "  --start S  Resume search from S (default: beginning)\n");
    exit(1);
}

int main(int argc, char **argv) {
    int do_n3 = 0, do_n4 = 0, do_n5 = 0;
    int B_n3 = 0, B_n4 = 0, B_n5 = 0;
    int start = 0;

    if (argc < 3) usage(argv[0]);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--start") == 0 && i + 1 < argc) {
            start = atoi(argv[++i]);
        } else if (i + 1 < argc) {
            int B = atoi(argv[i + 1]);
            if (B < 1 || B > 4000000) {
                fprintf(stderr, "Bound must be 1..4000000\n");
                exit(1);
            }
            if (strcmp(argv[i], "--n3") == 0) { do_n3 = 1; B_n3 = B; }
            else if (strcmp(argv[i], "--n4") == 0) { do_n4 = 1; B_n4 = B; }
            else if (strcmp(argv[i], "--n5") == 0) { do_n5 = 1; B_n5 = B; }
            else if (strcmp(argv[i], "--all") == 0) {
                do_n3 = do_n4 = do_n5 = 1;
                B_n3 = B_n4 = B_n5 = B;
            }
            else usage(argv[0]);
            i++;
        } else usage(argv[0]);
    }

    int max_B = B_n3;
    if (B_n4 > max_B) max_B = B_n4;
    if (B_n5 > max_B) max_B = B_n5;

    fprintf(stderr, "Euler's Sum of Powers Conjecture — k=6 Search\n");
    fprintf(stderr, "=============================================\n");
    fprintf(stderr, "Threads: %d\n", omp_get_max_threads());
    fprintf(stderr, "Max bound: %d\n", max_B);
    if (start > 0) fprintf(stderr, "Resuming from: %d\n", start);
    fprintf(stderr, "\n");

    fprintf(stderr, "Precomputing 6th powers...\n");
    precompute_pow6(max_B);
    fprintf(stderr, "  pow6[%d] = ", max_B);
    fprint_u128(stderr, pow6[max_B]);
    fprintf(stderr, "\n");

    precompute_mod_filter(max_B);

    int s3 = start > 4 ? start : 4;
    int s4 = start > 5 ? start : 5;
    int s5 = start > 6 ? start : 6;

    if (do_n3) search_n3(B_n3, s3);
    if (do_n4) search_n4(B_n4, s4);
    if (do_n5) search_n5(B_n5, s5);

    fprintf(stderr, "\nAll searches complete.\n");
    return 0;
}

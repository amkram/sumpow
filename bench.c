#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef unsigned __int128 u128;

static u128 pow6[1001];

int main(void) {
    for (int i = 0; i <= 1000; i++) {
        u128 x = (u128)i;
        u128 x2 = x*x, x3 = x2*x;
        pow6[i] = x3*x3;
    }
    fprintf(stderr, "pow6 computed\n");

    /* Simple n=3 search: no iroot6, just check against table */
    clock_t t0 = clock();
    long long count = 0;
    int found = 0;

    for (int d = 4; d <= 1000; d++) {
        u128 d6 = pow6[d];
        for (int c = d-1; c >= 1; c--) {
            u128 dc = d6 - pow6[c];
            for (int b = 1; b <= c; b++) {
                u128 rem = dc - pow6[b];
                if (pow6[b] >= dc) break;  /* rem would be <= 0 */
                count++;
                /* Check if rem is pow6[a] for some a in [1, b] */
                /* Quick: rem must be <= pow6[b], and we can compute approx root */
                if (rem > pow6[b]) continue; /* a would be > b */
                uint64_t a_approx = (uint64_t)(pow((double)rem, 1.0/6.0) + 0.5);
                if (a_approx >= 1 && a_approx <= (uint64_t)b && pow6[a_approx] == rem) {
                    fprintf(stderr, "FOUND: %lu^6 + %d^6 + %d^6 = %d^6\n",
                            (unsigned long)a_approx, b, c, d);
                    found = 1;
                }
                /* Check neighbors in case float was off */
                if (!found && a_approx > 1 && pow6[a_approx-1] == rem) {
                    fprintf(stderr, "FOUND: %lu^6 + %d^6 + %d^6 = %d^6\n",
                            (unsigned long)(a_approx-1), b, c, d);
                }
                if (!found && a_approx+1 <= (uint64_t)b && pow6[a_approx+1] == rem) {
                    fprintf(stderr, "FOUND: %lu^6 + %d^6 + %d^6 = %d^6\n",
                            (unsigned long)(a_approx+1), b, c, d);
                }
            }
        }
        if (d % 100 == 0) {
            double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
            fprintf(stderr, "d=%d, %lld triples, %.2f cpu-sec, %.1f M/sec\n",
                    d, count, elapsed, count/elapsed/1e6);
        }
    }
    double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "Done: %lld triples in %.2f sec (%.1f M/sec)\n",
            count, elapsed, count/elapsed/1e6);
    return 0;
}

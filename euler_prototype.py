#!/usr/bin/env python3
"""
Prototype: Search for counterexamples to Euler's sum of powers conjecture.

For exponent k, the conjecture states that you need at least k k-th powers
to sum to a k-th power. Disproven for k=4 (1988) and k=5 (1966). Open for k>=6.

We validate this code on k=5 where the known counterexample is:
  27^5 + 84^5 + 110^5 + 133^5 = 144^5

For k=6, we search for:
  n=3: a^6 + b^6 + c^6 = d^6           (O(B^3), no memory)
  n=4: a^6 + b^6 + c^6 + d^6 = e^6     (O(B^3), O(B^2) memory)
  n=5: a^6 + b^6 + c^6 + d^6 + e^6 = f^6  (O(B^4), O(B^2) memory)
"""

import math
import time
import sys


def isqrt(n):
    """Integer square root."""
    if n < 0:
        raise ValueError
    if n == 0:
        return 0
    x = int(math.isqrt(n))
    # Verify (isqrt can be off by 1 for very large n)
    while x * x > n:
        x -= 1
    while (x + 1) * (x + 1) <= n:
        x += 1
    return x


def iroot(n, k):
    """Integer k-th root of n (floor)."""
    if n <= 0:
        return 0
    # Initial guess via floating point
    x = int(round(n ** (1.0 / k)))
    # Refine (float precision can be off for large n)
    for candidate in range(max(0, x - 2), x + 3):
        if candidate ** k == n:
            return candidate
        if candidate ** k > n:
            return candidate - 1
    # Fallback: Newton's method
    x = int(n ** (1.0 / k)) + 1
    while True:
        x1 = ((k - 1) * x + n // (x ** (k - 1))) // k
        if x1 >= x:
            break
        x = x1
    return x


def is_perfect_power(n, k):
    """Check if n is a perfect k-th power."""
    if n <= 0:
        return False
    r = iroot(n, k)
    return r ** k == n


# =============================================================================
# k=5 validation: find 27^5 + 84^5 + 110^5 + 133^5 = 144^5
# Uses meet-in-the-middle: split 4 terms into 2+2
# =============================================================================

def search_k5(B):
    """
    Search for a1^5 + a2^5 + a3^5 + a4^5 = b^5 with ai < b <= B.
    Meet-in-the-middle: hash all pair sums, then for each b check if
    b^5 - (pair sum) is also a pair sum.
    """
    print(f"k=5 search up to b={B}")
    t0 = time.time()

    # Build hash of pair sums: a^5 + b^5 -> list of (a, b)
    pair_sums = {}
    for a in range(1, B):
        a5 = a ** 5
        if 2 * a5 > B ** 5:
            break
        for b in range(a, B):
            s = a5 + b ** 5
            if s > B ** 5:
                break
            if s not in pair_sums:
                pair_sums[s] = []
            pair_sums[s].append((a, b))

    print(f"  Built {len(pair_sums)} pair sums in {time.time() - t0:.1f}s")

    # For each target b, check if b^5 - pair_sum is also a pair sum
    for target_b in range(2, B + 1):
        T = target_b ** 5
        for s1, pairs1 in pair_sums.items():
            if s1 >= T:
                continue
            remainder = T - s1
            if remainder in pair_sums:
                # Found! Reconstruct
                for (a1, a2) in pairs1:
                    for (a3, a4) in pair_sums[remainder]:
                        if a2 <= a3:  # Ensure ordering
                            print(f"\n  FOUND: {a1}^5 + {a2}^5 + {a3}^5 + {a4}^5 = {target_b}^5")
                            lhs = a1**5 + a2**5 + a3**5 + a4**5
                            print(f"  Verify: {lhs} = {T} -> {lhs == T}")
                            return True

    print(f"  No counterexample found up to b={B}")
    return False


# =============================================================================
# k=6, n=3: a^6 + b^6 + c^6 = d^6
# Just check if remainder is a perfect 6th power
# =============================================================================

def search_k6_n3(B):
    """Search for a^6 + b^6 + c^6 = d^6 with a <= b <= c < d <= B."""
    print(f"\nk=6, n=3 search up to d={B}")
    t0 = time.time()
    count = 0

    for d in range(4, B + 1):
        d6 = d ** 6
        for c in range(1, d):
            c6 = c ** 6
            if c6 >= d6:
                break
            for b in range(1, c + 1):
                b6 = b ** 6
                remainder = d6 - c6 - b6
                if remainder <= 0:
                    break
                count += 1
                if is_perfect_power(remainder, 6):
                    a = iroot(remainder, 6)
                    if a <= b:
                        print(f"\n  FOUND: {a}^6 + {b}^6 + {c}^6 = {d}^6")
                        return True

        if d % 100 == 0:
            elapsed = time.time() - t0
            rate = count / elapsed if elapsed > 0 else 0
            print(f"  d={d}, checked {count:,} triples, {rate:,.0f}/sec, {elapsed:.1f}s", end='\r')

    elapsed = time.time() - t0
    print(f"\n  No counterexample found. Checked {count:,} triples in {elapsed:.1f}s")
    return False


# =============================================================================
# k=6, n=4: a^6 + b^6 + c^6 + d^6 = e^6
# Meet-in-the-middle: hash pair sums, iterate over pairs
# =============================================================================

def search_k6_n4(B):
    """Search for a^6+b^6+c^6+d^6 = e^6 with all < e <= B."""
    print(f"\nk=6, n=4 search up to e={B}")
    t0 = time.time()

    # Build hash of pair sums
    pair_sums = set()
    for a in range(1, B):
        a6 = a ** 6
        if 2 * a6 > B ** 6:
            break
        for b in range(a, B):
            s = a6 + b ** 6
            if s > B ** 6:
                break
            pair_sums.add(s)

    print(f"  Built {len(pair_sums):,} pair sums in {time.time() - t0:.1f}s")

    count = 0
    for e in range(2, B + 1):
        e6 = e ** 6
        for d in range(1, e):
            d6 = d ** 6
            if d6 >= e6:
                break
            for c in range(1, d + 1):
                c6 = c ** 6
                remainder = e6 - d6 - c6
                if remainder <= 0:
                    break
                count += 1
                if remainder in pair_sums:
                    # Reconstruct the pair
                    for a in range(1, c + 1):
                        a6 = a ** 6
                        b6 = remainder - a6
                        if b6 < a6:
                            break
                        if b6 > 0 and is_perfect_power(b6, 6):
                            b = iroot(b6, 6)
                            print(f"\n  FOUND: {a}^6 + {b}^6 + {c}^6 + {d}^6 = {e}^6")
                            return True

        if e % 50 == 0:
            elapsed = time.time() - t0
            print(f"  e={e}, checked {count:,}, {elapsed:.1f}s", end='\r')

    elapsed = time.time() - t0
    print(f"\n  No counterexample found. Checked {count:,} in {elapsed:.1f}s")
    return False


# =============================================================================
# k=6, n=5: a^6+b^6+c^6+d^6+e^6 = f^6
# Meet-in-the-middle: hash pair sums, iterate over triples
# =============================================================================

def search_k6_n5(B):
    """Search for a^6+b^6+c^6+d^6+e^6 = f^6 with all < f <= B."""
    print(f"\nk=6, n=5 search up to f={B}")
    t0 = time.time()

    # Build hash of pair sums
    pair_sums = set()
    for a in range(1, B):
        a6 = a ** 6
        if 2 * a6 > B ** 6:
            break
        for b in range(a, B):
            s = a6 + b ** 6
            if s > B ** 6:
                break
            pair_sums.add(s)

    print(f"  Built {len(pair_sums):,} pair sums in {time.time() - t0:.1f}s")

    count = 0
    for f in range(2, B + 1):
        f6 = f ** 6
        for e in range(1, f):
            e6 = e ** 6
            if e6 >= f6:
                break
            for d in range(1, e + 1):
                d6 = d ** 6
                for c in range(1, d + 1):
                    c6 = c ** 6
                    remainder = f6 - e6 - d6 - c6
                    if remainder <= 0:
                        break
                    count += 1
                    if remainder in pair_sums:
                        # Reconstruct
                        for a in range(1, c + 1):
                            a6 = a ** 6
                            b6 = remainder - a6
                            if b6 < a6:
                                break
                            if b6 > 0 and is_perfect_power(b6, 6):
                                b = iroot(b6, 6)
                                print(f"\n  FOUND: {a}^6 + {b}^6 + {c}^6 + {d}^6 + {e}^6 = {f}^6")
                                return True

        if f % 20 == 0:
            elapsed = time.time() - t0
            print(f"  f={f}, checked {count:,}, {elapsed:.1f}s", end='\r')

    elapsed = time.time() - t0
    print(f"\n  No counterexample found. Checked {count:,} in {elapsed:.1f}s")
    return False


if __name__ == "__main__":
    print("=" * 60)
    print("Euler's Sum of Powers Conjecture - Prototype")
    print("=" * 60)

    # Step 1: Validate on k=5 (should find 27^5+84^5+110^5+133^5=144^5)
    print("\n--- Validation: k=5 ---")
    search_k5(200)

    # Step 2: Small k=6 searches
    print("\n--- k=6 searches ---")
    search_k6_n3(1000)
    search_k6_n4(500)
    search_k6_n5(200)

    print("\n\nDone.")

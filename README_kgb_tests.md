∏# KGB Python Translation — Unit Tests and C++ Comparison

This document describes the Python translation of the KGB (K\G/B orbit) implementation
from the [Atlas of Lie Groups and Representations](http://www.liegroups.org/) C++ library,
along with the test infrastructure used to validate it.

---

## Background

### What is the KGB set?

In the representation theory of real reductive Lie groups, the **KGB set** parametrizes
the orbits of the maximal compact subgroup K on the flag variety G/B.  Each KGB element x 
corresponds to one component of the x-part of a standard representation parameter (x, λ, γ).

Concretely, the KGB set is a directed graph where:
- **Cross actions** `cross(s, x)` apply a simple reflection s to x; they are involutions.
- **Cayley transforms** `cayley(s, x)` move from a compact Cartan to a more split one;
  defined only when root s is *ImaginaryNoncompact* at x.
- **Inverse Cayley transforms** `inverseCayley(s, x)` reverse a Cayley transform; defined
  when root s is *Real* at x. The number of preimages (1 or 2) determines the *type*
  (type II or type I) of the inverse Cayley.

Each simple root s at each element x has one of four **status** values:

| Status | Meaning | Descent? | Cross | Cayley | Inv. Cayley |
|--------|---------|----------|-------|--------|-------------|
| `ImaginaryCompact` | imaginary, no Cayley | No | stays in packet | – | – |
| `ImaginaryNoncompact` | imaginary, Cayley exists | No | stays in packet | → split Cartan | – |
| `Real` | real root | **Yes** | stays in packet | – | → fundamental Cartan |
| `Complex` | complex root | depends | changes involution | – | – |

Elements with the same twisted involution form a **tau-packet** (fiber over the involution).
The **involution length** (number of Cayley steps from the fundamental fiber) induces the
**Bruhat order** on the KGB set.

### Source files

| File | Description |
|------|-------------|
| `sources/gkmod/kgb.h` | C++ class declarations (`KGB_base`, `global_KGB`, `KGB`) |
| `sources/gkmod/kgb.cpp` | C++ implementation |
| `kgb.py` | Python translation (this work) |
| `kgb_compute.py` | Pure-Python KGB construction from first principles (Tits coset BFS) |
| `test_kgb.py` | Unit tests for `kgb.py` and `kgb_compute.py` (213 tests) |
| `compare_kgb.py` | End-to-end comparison against the `atlas` binary (13 test cases) |

---

## Python Translation (`kgb.py`)

The Python code mirrors the C++ class hierarchy:

```
KGBBase         — stores graph tables; cross / Cayley / inverseCayley / Bruhat
  ├─ KGB        — KGB for a single real form
  └─ GlobalKGB  — KGB covering all real forms of an inner class simultaneously
```

Key design choices:
- `KGB.from_tables()` accepts pre-computed tables so tests need no Atlas infrastructure.
- Inverse Cayley links are derived automatically from forward Cayley links (mirroring
  the final pass in `KGB::KGB` in `kgb.cpp`).
- The Bruhat/Hasse diagram is computed lazily via `bruhat_order()` using the
  Richardson–Springer algorithm (same as `makeHasse()` in the C++).

### Concrete examples built in `kgb.py`

| Builder | Group | Size | Description |
|---------|-------|------|-------------|
| `make_compact_a1()` | SU(2) | 1 | single ImaginaryCompact element |
| `make_split_a1_adjoint()` | PSL(2,R) | 2 | type-II Cayley (one preimage) |
| `make_split_a1_sc()` | SL(2,R) | 3 | type-I Cayley (two preimages) |
| `make_a1_times_a1()` | A1×A1 adjoint split | 4 | diamond Bruhat poset |
| `make_global_a1()` | GlobalKGB for A1 | 3 | two real forms combined |

---

## Quick-start: running all tests

```bash
cd /Users/dungnv/atlasofliegroups

# 1. Unit tests (no atlas binary needed) — 213 tests, ~2 s
python3 test_kgb.py

# 2. End-to-end comparison against the C++ atlas binary — 13 test cases
python3 compare_kgb.py

# 3. Demo: compute KGBs from first principles and print them
python3 kgb_compute.py
```

Expected final lines:

```
# test_kgb.py
Ran 213 tests in 2.0s
OK

# compare_kgb.py
  All 13/13 test cases PASSED
```

---

## Unit Tests (`test_kgb.py`)

### Running the tests

```bash
cd /Users/dungnv/atlasofliegroups
python3 test_kgb.py                     # plain unittest output
python3 -m unittest -v test_kgb         # verbose (test names listed)
python3 -m unittest test_kgb.TestKGBSplitA1SC -v   # single class
python3 -m unittest test_kgb.TestKGBSplitA1SC.test_x2_inverse_cayley_type_i  # single test
```

### Test suite summary (213 tests total)

#### 1. `TestKGBCompactA1` — SU(2), 1 element (15 tests)
Tests the simplest possible KGB: a single element whose only simple root is ImaginaryCompact.

- Size = 1, rank = 1, num_involutions = 1
- `cross(0, 0) == 0` (cross fixes the only element)
- `cayley(0, 0) == UNDEF_KGB` (no Cayley for compact imaginary)
- `inverseCayley(0, 0) == (UNDEF_KGB, UNDEF_KGB)`
- `is_descent(0, 0) == False` and `is_ascent(0, 0) == False` (compact imaginary is neither)
- `length(0) == 0`
- Bruhat Hasse diagram: `hasse[0] == []` (minimal element)

#### 2. `TestKGBSplitA1Adj` — PSL(2,R), 2 elements (19 tests)
Tests the adjoint split A1 real form with a **type-II inverse Cayley** (one preimage).

- x=0: `ImaginaryNoncompact`, `cross(0,0)==0`, `cayley(0,0)==1`, length=0
- x=1: `Real`, `cross(0,1)==1`, `cayley(0,1)==UNDEF`, length=1
- `inverseCayley(0, 1) == (0, UNDEF_KGB)` — **type II**: only one preimage
- `is_ascent(0, 0) == True`; `is_descent(0, 1) == True`
- Bruhat: `hasse[1] == [0]` (x=1 covers x=0)
- `any_cayley`: on imaginary → forward Cayley; on real → first inverse Cayley

#### 3. `TestKGBSplitA1SC` — SL(2,R), 3 elements (21 tests)
Tests the simply-connected split A1 real form with a **type-I inverse Cayley** (two preimages).

- x=0: `ImaginaryNoncompact`, `cross(0,0)==1`, `cayley(0,0)==2`, length=0
- x=1: `ImaginaryNoncompact`, `cross(0,1)==0`, `cayley(0,1)==2`, length=0
- x=2: `Real`, `cross(0,2)==2`, `cayley(0,2)==UNDEF`, length=1
- `inverseCayley(0, 2)` is `(0, 1)` in some order — **type I**: two preimages
- Fundamental fiber = tau-packet `[0, 2)` = {x=0, x=1}; split fiber = `[2, 3)`
- Bruhat: `hasse[2] == [0, 1]`; x=0 and x=1 are **incomparable** (same tau-packet)

#### 4. `TestKGBStructural` — Algebraic invariants (14 tests)
Invariants that every valid KGB must satisfy, tested against all three rank-1 KGBs:

- **Cross is an involution**: `cross(s, cross(s, x)) == x`
- **Cayley / inverseCayley consistency**: `cayley(s, x) == y ⟹ x ∈ inverseCayley(s, y)`
- **Forward Cayley** defined only for `ImaginaryNoncompact` roots
- **Inverse Cayley** defined only for `Real` roots
- **Real ⟹ descent**; **Imaginary ⟹ not a descent**
- **ImaginaryCompact** is neither ascent nor descent
- **Cayley increases length**: `length(cayley(s, x)) > length(x)`
- **Cross preserves tau-packet** for imaginary roots
- `first_of_tau` is sorted, starts at 0, ends at `size`

#### 5. `TestBruhatOrder` — Bruhat / Hasse diagram (8 tests)

- Hasse diagram has correct size; covered elements have strictly smaller length
- **Reflexivity**: `bruhat_leq(x, x) == True`
- **Antisymmetry**: `x ≤ y` and `y ≤ x` implies `x == y`
- **Transitivity**: `x ≤ y` and `y ≤ z` implies `x ≤ z`
- **Cayley image is above**: if `cayley(s, x) == y` then `bruhat_leq(x, y)`
- Elements at length 0 are Bruhat-minimal

#### 6. `TestTauPackets` — Tau-packet structure (4 tests)

- Every KGB element belongs to exactly one tau-packet
- `cross(s, x)` stays in x's tau-packet for imaginary roots
- `cayley(s, x)` crosses to a *different* (higher) tau-packet

#### 7. `TestEdgeCases` — Boundary conditions (12 tests)

- Rank-0 KGB with one trivial element
- `cross_word([], x) == x` (empty word is identity)
- `cross_word([s, s], x) == x` (double reflection cancels)
- `bruhat_order()` returns the same cached object on repeated calls
- `any_cayley` on ImaginaryCompact returns UNDEF_KGB

#### 8. `TestKGBRank2A1xA1` — Rank-2 diamond (26 tests)
Tests the rank-2 A1×A1 adjoint split KGB (pedagogical diamond with 4 elements):

```
        x=3  (both Real)
       /   \
      x=1  x=2   (one direction Real each)
       \   /
        x=0  (both ImaginaryNoncompact)
```

- Independent Cayley transforms in two directions (s=0 and s=1)
- `inverseCayley(0, x=3) == (x=2, UNDEF_KGB)` — type II
- `inverseCayley(1, x=3) == (x=1, UNDEF_KGB)` — type II
- x=1 and x=2 are **Bruhat-incomparable** (neither x=1 ≤ x=2 nor x=2 ≤ x=1)
- Bruhat diamond: `hasse[3] == [1, 2]`; `hasse[0] == []`
- `inv_lengths == [0, 1, 1, 2]` — two involutions share length 1

#### 9. `TestGlobalKGB` — GlobalKGB for A1 (18 tests)
Tests the GlobalKGB covering both real forms of A1 (SU(2) and PSL(2,R)):

- x=0: real_form=0 (compact SU(2)), ImaginaryCompact
- x=1: real_form=1 (split PSL(2,R)), ImaginaryNoncompact
- x=2: real_form=1, Real
- `cross(0, x=0) == x=1` — cross action can **swap** between real forms in GlobalKGB
- `restrict_to_real_form(0)` returns a 1-element KGB (SU(2))
- `restrict_to_real_form(1)` returns a 2-element KGB (PSL(2,R)) with correct Cayley
- Inter-form cross actions become self-loops after restriction

#### 10. `TestAllBuildersStructural` — Cross-builder invariants (10 tests)
Runs all structural invariants from `TestKGBStructural` against every builder including
the rank-2 and GlobalKGB examples.

#### 11. `TestKGBSU21` — SU(2,1), 6 elements with Complex roots (22 tests)
First example with `Complex`-status roots (quasisplit A2, non-trivial Weyl involutions).

#### 12. `TestSUPQ` — `kgb_compute.su(p,q)` for all real forms (22 tests)
Tests `su()` from `kgb_compute.py` across compact, quasisplit, and non-quasisplit forms:

- **Sizes**: `su(1,0)`=1, `su(1,1)`=3, `su(2,1)`=6, `su(3,1)`=10, `su(2,2)`=21,
  `su(4,1)`=15, `su(3,2)`=55, `su(4,2)`=120
- **Ranks**: `su(2,1).rank`=2, `su(3,1).rank`=3, `su(4,2).rank`=5
- **Invalid inputs**: `ValueError` for `p<q`, negative values, or `p+q=0`
- **Structural invariants**: cross involution, Cayley length increase, Cayley/inverse-Cayley
  consistency, Real↔descent, Imaginary→not-descent — verified on non-quasisplit forms

---

## `kgb_compute.py` — pure-Python KGB construction

`kgb_compute.py` builds the KGB from first principles via a Tits-coset BFS, with no calls
to the `atlas` binary.  It mirrors `atlas::kgb::KGB::KGB` and the `TitsCoset` machinery in
`sources/gkmod/kgb.cpp`.

### Demo

```bash
python3 kgb_compute.py
```

Prints the KGB tables for SU(2), SU(1,1), SU(2,1), SU(2,2), SU(3,2).

### API

```python
from kgb_compute import compute_kgb, lie_type, cartan_product, su, print_kgb

kgb = su(2, 1)           # SU(2,1) — quasisplit A2, 6 elements
kgb = su(3, 1)           # SU(3,1) — non-quasisplit A3, 10 elements
kgb = su(4, 2)           # SU(4,2) — non-quasisplit A5, 120 elements

# Print in Atlas print_KGB format
print_kgb(su(3, 1))

# Lower level: supply Cartan matrix + twist + base grading directly
kgb = compute_kgb(lie_type("A2"))                      # quasisplit SU(2,1)
kgb = compute_kgb(lie_type("A2"), base_grading=[0,0])  # compact SU(3)
kgb = compute_kgb(cartan_product(lie_type("A1"), lie_type("A1")))  # SL(2,R)×SL(2,R)
```

### `print_kgb` output format

`print_kgb(kgb)` produces output in the same column layout as `atlas print_KGB`:

```
kgbsize: 10
Base grading: [110].
0:  0  [n,n,c]  3  1  0    4  5  *  (0,0,0)#0 e
1:  0  [c,n,n]  1  0  2    *  5  6  (0,1,0)#0 e
2:  0  [c,c,n]  2  2  1    *  *  6  (0,1,1)#0 e
3:  0  [n,c,c]  0  3  3    4  *  *  (1,0,0)#0 e
4:  1  [r,C,c]  4  7  4    *  *  *  (0,0,0)#1 1^e
5:  1  [C,r,C]  7  5  8    *  *  *  (0,0,0)#2 2^e
6:  1  [c,C,r]  6  8  6    *  *  *  (0,1,0)#3 3^e
7:  2  [C,C,C]  5  4  9    *  *  *  (0,0,0)#4 1x2^e
8:  2  [C,C,C]  9  6  5    *  *  *  (0,0,1)#5 2x3^e
9:  3  [C,c,C]  8  9  7    *  *  *  (0,0,1)#6 1x2x3^e
```

Columns:

| Column | Content | Matches Atlas? |
|--------|---------|----------------|
| `x` | element index | different numbering within tau-packets |
| `length` | involution length | ✓ |
| `[s0,s1,…]` | root status: `c/n/r/C` | ✓ (up to element renumbering) |
| cross columns | `cross(s, x)` per generator | ✓ (up to renumbering) |
| Cayley columns | `cayley(s, x)`, `*` = undefined | ✓ (up to renumbering) |
| `(fiber)` | Z/2Z torus part of TitsElt | ✓ |
| `#N` | tau-packet index | Atlas uses coarser Cartan-class numbers |
| `word^e` | canonical involution expression (`s^` = Cayley, `sx` = cross) | ✓ |

### Supported `su(p, q)` inputs

All SU(p, q) with p ≥ q ≥ 0 and p + q ≥ 1 are supported.  The base grading has
`min(2*q, p+q-1)` ones followed by zeros — a formula verified empirically against
the `atlas` binary across all A_n ranks tested.

| Call | Group | Size | Notes |
|------|-------|------|-------|
| `su(p, 0)` | SU(p) compact | 1 | base grading all zeros |
| `su(1, 1)` | SL(2,R) | 3 | quasisplit A1 |
| `su(2, 1)` | SU(2,1) | 6 | quasisplit A2 |
| `su(3, 1)` | SU(3,1) | 10 | non-quasisplit A3 |
| `su(2, 2)` | SU(2,2) | 21 | quasisplit A3 |
| `su(4, 1)` | SU(4,1) | 15 | non-quasisplit A4 |
| `su(3, 2)` | SU(3,2) | 55 | quasisplit A4 |
| `su(5, 1)` | SU(5,1) | 21 | non-quasisplit A5 |
| `su(4, 2)` | SU(4,2) | 120 | non-quasisplit A5 |
| `su(n, n)` or `su(n+1, n)` | quasisplit A_{2n-1} / A_{2n} | varies | base grading all ones |

`ValueError` is raised only for invalid inputs: `p < q`, negative values, or `p + q = 0`.

### Key implementation notes

- **Involution length**: computed as `(l_W(w) + rank(M_w − M_δ)) / 2`, where `M_w` is
  the matrix of the Weyl element and `M_δ` is the permutation matrix of the twist.
  Using `l_W` alone is wrong for rank > 1 (e.g. `w_0` in A2 has `l_W = 3` but KGB
  involution length 2).
- **Base grading formula**: for SU(p, q) with n = p+q−1 simple roots, the base grading
  has `ones = min(2*q, n)` generators set to 1 (starting from index 0) and the rest 0.
  This encodes the real form within the equal-rank (trivial twist) inner class of A_n.

---

## C++ Comparison (`compare_kgb.py`)

`compare_kgb.py` validates both the hand-crafted builders in `kgb.py` **and** the
algorithmic `compute_kgb()` in `kgb_compute.py` **directly against the C++ `atlas` binary**.

### How it works

```
atlas binary  ──(axis code)──>  print_KGB output  ──(parser)──>  atlas KGB
kgb.py        ──(builder)────>  KGB object         ──────────────┐
kgb_compute   ──(BFS)─────────> KGB object         ──────────────┴─> compare
                                                     field-by-field (hand-crafted)
                                                     or isomorphism (compute_kgb)
```

### Running the comparison

```bash
cd /Users/dungnv/atlasofliegroups
python3 compare_kgb.py
```

Expected output:
```
  All 13/13 test cases PASSED
```

### Test cases

#### Hand-crafted builders vs atlas (element-by-element)

| Name | Atlas axis code | Python builder | Size |
|------|-----------------|----------------|------|
| SU(2) compact | `SU(2)` | `make_compact_a1()` | 1 |
| SL(2,R) sc split | `SL_R(2)` | `make_split_a1_sc()` | 3 |
| PSL(2,R) adj split | `real_form(inner_class(adj,"s"), 1)` | `make_split_a1_adjoint()` | 2 |
| SL(2,R)×SL(2,R) split | `quasisplit_form(A1_inner_class(2,0,"ss"))` | `_make_sl2r_x_sl2r()` | 9 |

#### `compute_kgb()` vs atlas (graph isomorphism)

Element ordering may differ; comparison checks that there exists a length-/status-/
cross-/cayley-preserving bijection between the two KGBs.

| Name | Atlas axis code | `compute_kgb()` call | Size |
|------|-----------------|----------------------|------|
| SU(2) compact | `SU(2)` | `su(2, 0)` | 1 |
| SL(2,R) | `SL_R(2)` | `su(1, 1)` | 3 |
| SU(2,1) | `SU(2,1)` | `su(2, 1)` | 6 |
| SU(2,2) | `SU(2,2)` | `su(2, 2)` | 21 |
| SU(3,2) | `SU(3,2)` | `su(3, 2)` | 55 |
| SU(3,1) | `SU(3,1)` | `su(3, 1)` | 10 |
| SU(4,1) | `SU(4,1)` | `su(4, 1)` | 15 |
| SU(4,2) | `SU(4,2)` | `su(4, 2)` | 120 |
| SL(4,R) | `SL_R(4)` | `compute_kgb(A3, twist=[2,1,0])` | 13 |

### Fields compared

For each element x:

| Field | Source | Python |
|-------|--------|--------|
| Length | Column 2 of `print_KGB` output | `kgb.length(x)` |
| Status per s | `[c/n/r/C,...]` bracket | `kgb.status(s, x)` |
| Cross per s | Next `rank` columns | `kgb.cross(s, x)` |
| Cayley per s | Next `rank` columns (`*`=UNDEF) | `kgb.cayley(s, x)` |

### Atlas `print_KGB` output format

```
kgbsize: N
Base grading: [...].
x:  length  [s0,s1,...]  cross0 [cross1...]  cayley0 [cayley1...]  (fiber)[#]cartan  twisted_inv
```

Example (SL(2,R)):
```
kgbsize: 3
Base grading: [1].
0:  0  [n]   1    2  (0)#0 e
1:  0  [n]   0    2  (1)#0 e
2:  1  [r]   2    *  (0)#1 1^e
```

Fields not compared (out of scope for this translation):
- `(fiber)` — torus part / fiber coordinate
- `#cartan` — Cartan class number
- `twisted_inv` — twisted involution as Weyl word

---

## Using Python KGB and Atlas KGB together

### Computing a KGB from Python

```python
from kgb_compute import su, compute_kgb, lie_type, print_kgb

# High-level: by real form name
k = su(3, 1)        # SU(3,1), 10 elements
k = su(2, 2)        # SU(2,2) quasisplit, 21 elements
k = su(4, 2)        # SU(4,2), 120 elements

# Print in Atlas-style format
print_kgb(su(3, 1))

# Inspect the result programmatically
print(k.size)                    # number of KGB elements
print(k.rank)                    # semisimple rank

for x in range(k.size):
    print(x, k.length(x), k.descent_generators(x))
    for s in range(k.rank):
        print(f"  s={s}: status={k.status(s,x)}, cross={k.cross(s,x)}, cayley={k.cayley(s,x)}")

# Low-level: supply Cartan matrix + base grading directly
k = compute_kgb(lie_type("A3"), base_grading=[1, 1, 0])   # SU(3,1)
k = compute_kgb(lie_type("A3"), base_grading=[0, 0, 0])   # SU(4) compact
```

### Computing the same KGB from Atlas

Run the `atlas` binary interactively or pipe axis code:

```bash
# Interactive
./atlas --path=atlas-scripts atlas-scripts/groups.at

# Then at the Atlas prompt:
print_KGB(SU(3,1))
print_KGB(SU(2,2))
```

Or pipe non-interactively:

```bash
printf 'print_KGB(SU(3,1))\n' | ./atlas --path=atlas-scripts atlas-scripts/groups.at
```

### Reading Atlas `print_KGB` output

```
kgbsize: 10
Base grading: [110].
 0:  0  [n,n,c]   1   0   0    5   4   *  (1,1,0)#0 e
 1:  0  [n,c,n]   0   1   2    5   *   6  (1,1,0)#0 e
...
```

Columns (1-indexed after the element number):
1. **length** — involution length (number of Cayley steps from fiber 0)
2. **[s0,s1,…]** — root status per generator: `c`=ImaginaryCompact, `n`=ImaginaryNoncompact, `r`=Real, `C`=Complex
3. **cross columns** — `cross(s, x)` for each s
4. **Cayley columns** — `cayley(s, x)` for each s; `*` means undefined
5. **(fiber)#cartan** — torus fiber coordinate and Cartan class (not compared by Python)
6. **twisted involution** — Weyl word for the twisted involution

### Printing side by side with Atlas

```python
from kgb_compute import su, print_kgb

print("=== Python ===")
print_kgb(su(2, 1))
```

```bash
# Atlas
printf 'print_KGB(SU(2,1))\n' | ./atlas --path=atlas-scripts atlas-scripts/groups.at
```

Both produce the same `kgbsize`, `Base grading`, lengths, and `c/n/r/C` status pattern.
Element indices and the trailing `word^e` may differ — see the `print_kgb` format table above.

### Comparing Python vs Atlas

```bash
python3 compare_kgb.py
```

This runs 13 test cases.  Each `compute_kgb()` test checks graph isomorphism: it finds a
bijection between Atlas elements and Python elements that preserves length, root status,
cross actions, and Cayley transforms.  Element numbering may differ.

### Checking a new group

To validate a new real form not yet in the test suite:

```python
# 1. Compute from Python
from kgb_compute import su
py_kgb = su(5, 2)

# 2. Get Atlas output
import subprocess
out = subprocess.run(
    ["./atlas", "--path=atlas-scripts", "atlas-scripts/groups.at"],
    input="print_KGB(SU(5,2))",
    capture_output=True, text=True
).stdout

# 3. Parse and compare (using compare_kgb infrastructure)
from compare_kgb import parse_atlas_kgb, kgb_is_isomorphic
atlas_elts = parse_atlas_kgb(out)
ok, msg = kgb_is_isomorphic(atlas_elts, py_kgb)
print("PASS" if ok else f"FAIL: {msg}")
```

---

## Questions for expert review

1. **Bruhat order algorithm**: The Python `make_hasse()` uses the Richardson–Springer
   algorithm from `makeHasse()` in `kgb.cpp`.  Is the algorithm correct as translated,
   particularly the handling of `any_Cayley` (using `inverseCayley.first` when descending)?

2. **GlobalKGB cross actions**: In the C++ `global_KGB`, the cross action at the
   fundamental fiber can swap elements belonging to *different* real forms.  The Python
   `restrict_to_real_form()` converts such inter-form cross links to self-loops.  Is this
   the correct semantic for the per-real-form KGB?

3. **Inverse Cayley derivation**: Inverse Cayley links are derived in a final pass from
   the forward Cayley table (mirroring `KGB::KGB`'s final loop in `kgb.cpp`).  The
   current logic fills `(x, UNDEF)` for the first preimage and `(first, x)` for the
   second.  Does this correctly reproduce the C++ type I / type II distinction in all cases?

4. **inv_lengths for rank > 1**: For the rank-2 A1×A1 example, two involutions share
   the same length (1), but the local involution index (position in `inv_nrs`) differs.
   An explicit `inv_lengths` list is required.  Is this the correct way to separate
   the global involution length from the local generation order?

5. **Complex roots**: The current test suite has no cases with `Complex`-status roots
   (which require a non-trivial diagram automorphism / inner class).  All tested examples
   use only `ImaginaryCompact`, `ImaginaryNoncompact`, and `Real`.  What small example
   would exercise the Complex case?

---

## File layout

```
atlasofliegroups/
├── kgb.py               Python translation of kgb.h / kgb.cpp
├── kgb_compute.py       Pure-Python KGB construction (Tits-coset BFS)
├── test_kgb.py          213-test unit test suite (stdlib unittest)
├── compare_kgb.py       End-to-end comparison against C++ atlas binary (13 cases)
├── README_kgb_tests.md  This document
├── sources/
│   └── gkmod/
│       ├── kgb.h        C++ header (KGB_base, global_KGB, KGB)
│       └── kgb.cpp      C++ implementation
├── atlas-scripts/       Axis script library (groups.at, basic.at, …)
└── atlas                Pre-built C++ binary (arm64, macOS)
```

## Dependencies

- Python 3.9+ (uses `__future__` annotations, `dataclasses`, `enum`)
- No third-party packages required for any of the Python files
- `compare_kgb.py` requires the `atlas` binary and the `atlas-scripts/` directory
  (both present in this repository)

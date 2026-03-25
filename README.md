# Python KGB Implementation

A pure-Python implementation of the **KGB set** (K\\G/B orbit decomposition) for real reductive Lie groups, independent of the [Atlas of Lie Groups and Representations](http://www.liegroups.org/) C++ library.

The KGB set parametrizes the orbits of the maximal compact subgroup K on the flag variety G/B. It is the central combinatorial object in the Langlands classification of irreducible representations of real reductive groups.

---

## Files

| File | Description |
|------|-------------|
| `kgb.py` | Python translation of the Atlas `KGB` C++ class. Stores cross actions, Cayley transforms, root status, Bruhat order, and tau-packets. |
| `kgb_compute.py` | Pure-Python KGB construction via Tits-coset BFS. Computes KGBs from a Cartan matrix, diagram automorphism, and base grading — no C++ required. |
| `test_kgb.py` | Unit test suite (213 tests, stdlib `unittest`). Runs without the Atlas binary. |
| `compare_kgb.py` | End-to-end validation against the C++ `atlas` binary (13 test cases). Requires the Atlas binary. |

---

## Requirements

- Python 3.8 or later
- No third-party packages (stdlib only)
- The `atlas` binary is needed only for `compare_kgb.py`

---

## Setup

### Standalone use (`kgb.py`, `kgb_compute.py`, `test_kgb.py`)

These three files have no dependencies. Clone anywhere and run:

```bash
git clone https://github.com/your-username/kgb-python
cd kgb-python
python3 test_kgb.py
```

### With Atlas validation (`compare_kgb.py`)

`compare_kgb.py` calls the C++ `atlas` binary. The simplest setup is to place this repo **inside your Atlas installation directory**:

```
atlasofliegroups/          ← Atlas installation root
├── atlas                  ← Atlas binary (build with: make)
├── atlas-scripts/         ← Atlas scripts directory
├── kgb.py                 ← clone this repo's files here
├── kgb_compute.py
├── test_kgb.py
└── compare_kgb.py
```

To get Atlas: [www.liegroups.org/software/download](http://www.liegroups.org/software/download).

Alternatively, keep the files anywhere and edit the two constants at the top of `compare_kgb.py`:

```python
ATLAS_BIN     = "/path/to/your/atlas"
ATLAS_SCRIPTS = "/path/to/your/atlas-scripts"
```

---

## Quick Start

```bash
# Unit tests — no atlas binary needed (~2 s)
python3 test_kgb.py

# Compute and print a KGB
python3 -c "
from kgb_compute import su, print_kgb
print_kgb(su(3, 1))
"

# Validate against the atlas binary
python3 compare_kgb.py
```

---

## Computing KGBs

### Unitary groups `su(p, q)`

```python
from kgb_compute import su, print_kgb

k = su(2, 1)    # SU(2,1) quasisplit, 6 elements
k = su(3, 1)    # SU(3,1) non-quasisplit, 10 elements
k = su(2, 2)    # SU(2,2) quasisplit, 21 elements
k = su(4, 2)    # SU(4,2), 120 elements

print(k.size)   # number of KGB elements
print(k.rank)   # semisimple rank

# Print in Atlas print_KGB format
print_kgb(su(3, 1))
```

All SU(p, q) with p ≥ q ≥ 0 and p + q ≥ 1 are supported.

| Call | Group | KGB size |
|------|-------|---------|
| `su(p, 0)` | SU(p) compact | 1 |
| `su(1, 1)` | SL(2,R) | 3 |
| `su(2, 1)` | SU(2,1) | 6 |
| `su(2, 2)` | SU(2,2) | 21 |
| `su(3, 1)` | SU(3,1) | 10 |
| `su(3, 2)` | SU(3,2) | 55 |
| `su(4, 1)` | SU(4,1) | 15 |
| `su(4, 2)` | SU(4,2) | 120 |

### Lower-level API

```python
from kgb_compute import compute_kgb, lie_type, cartan_product

# Supply Cartan matrix + base grading directly
kgb = compute_kgb(lie_type("A2"))                      # quasisplit SU(2,1)
kgb = compute_kgb(lie_type("A2"), base_grading=[0,0])  # compact SU(3)
kgb = compute_kgb(lie_type("A3"), base_grading=[1,1,0])  # SU(3,1)

# Non-standard twist (diagram automorphism)
kgb = compute_kgb(lie_type("A3"), twist=[2,1,0])       # SL(4,R) split form

# Product groups
kgb = compute_kgb(cartan_product(lie_type("A1"), lie_type("A1")))  # SL(2,R)×SL(2,R)
```

### Inspecting elements

```python
from kgb import RootStatus, UNDEF_KGB

for x in range(k.size):
    print(x, k.length(x))
    for s in range(k.rank):
        status = k.status(s, x)       # ImaginaryCompact/ImaginaryNoncompact/Real/Complex
        cross  = k.cross(s, x)        # cross action: another element index
        cayley = k.cayley(s, x)       # Cayley transform, or UNDEF_KGB
        print(f"  s={s}: {status.name}, cross→{cross}, cayley→{cayley}")

# Bruhat order
order = k.bruhat_order()
print(order.hasse(5))        # elements covered by x=5
print(k.bruhat_leq(2, 5))    # True if x=2 ≤ x=5 in Bruhat order
```

---

## Printed output

`print_kgb(kgb)` produces the same column layout as `atlas print_KGB`:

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

Columns: `index : length  [status per root]  cross actions  Cayley transforms  (fiber)#tau-packet  involution-word`

**What matches Atlas exactly:** kgbsize, base grading, length, root status (`c/n/r/C`), cross actions, Cayley transforms, involution words (canonical form `s^` = Cayley step, `sx` = cross step).

**What differs from Atlas:** element numbering within tau-packets, and fiber (torus part) coordinates. Both differences trace to Atlas using a real-form-specific seed torus element (`x0_torus_part`) rather than the zero vector. The abstract KGB graph is identical.

---

## Tests

```bash
# Run all 213 unit tests
python3 test_kgb.py

# Verbose output
python3 -m unittest -v test_kgb

# Single test class
python3 -m unittest test_kgb.TestSUPQ -v
```

Test coverage includes:
- Rank-1 KGBs (compact, split simply-connected, split adjoint)
- Rank-2 KGBs (A1×A1 diamond, SU(2,1))
- All SU(p,q) forms: sizes, ranks, structural invariants
- Bruhat order, tau-packet structure, inverse Cayley types
- Edge cases and boundary conditions

---

## Validation against Atlas

`compare_kgb.py` runs the `atlas` binary, parses its `print_KGB` output, and checks graph isomorphism against the Python KGB. Requires the Atlas binary at `./atlas` with `atlas-scripts/` alongside.

```bash
python3 compare_kgb.py
```

| Group | Atlas axis code | Python call | Size | Check |
|-------|-----------------|-------------|------|-------|
| SU(2) | `SU(2)` | `su(2,0)` | 1 | element-by-element |
| SL(2,R) | `SL_R(2)` | `su(1,1)` | 3 | element-by-element |
| PSL(2,R) | `real_form(ic,"s")` | `make_split_a1_adjoint()` | 2 | element-by-element |
| SL(2,R)×SL(2,R) | `quasisplit_form(A1_ic)` | `_make_sl2r_x_sl2r()` | 9 | element-by-element |
| SU(2,1) | `SU(2,1)` | `su(2,1)` | 6 | isomorphism |
| SU(2,2) | `SU(2,2)` | `su(2,2)` | 21 | isomorphism |
| SU(3,2) | `SU(3,2)` | `su(3,2)` | 55 | isomorphism |
| SU(3,1) | `SU(3,1)` | `su(3,1)` | 10 | isomorphism |
| SU(4,1) | `SU(4,1)` | `su(4,1)` | 15 | isomorphism |
| SU(4,2) | `SU(4,2)` | `su(4,2)` | 120 | isomorphism |
| SL(4,R) | `SL_R(4)` | `compute_kgb(A3, twist=[2,1,0])` | 13 | isomorphism |

---

## Background

The KGB set for a real reductive group G(R) is the set of K-orbits on the flag variety G/B, where K is the complexified maximal compact subgroup. Each element x has:

- A **root status** for each simple root s: ImaginaryCompact, ImaginaryNoncompact, Real, or Complex
- A **cross action** `cross(s, x)`: applies reflection s, stays at the same Cartan class
- A **Cayley transform** `cayley(s, x)`: defined when s is ImaginaryNoncompact, moves to a more split Cartan

The implementation follows the Tits group / Tits coset approach described in the Atlas papers. The algorithm is essentially a BFS through the Tits group starting from a seed element determined by the base grading (which simple imaginary roots are noncompact at the most compact Cartan subalgebra).

**Reference:** J. Adams, D. Barbasch, D. Vogan, *The Langlands Classification and Irreducible Characters for Real Reductive Groups*, Birkhäuser, 1992.

---

## Related

- [Atlas of Lie Groups software](http://www.liegroups.org/software/) — the C++ implementation this translates
- Full documentation: [README_kgb_tests.md](README_kgb_tests.md)
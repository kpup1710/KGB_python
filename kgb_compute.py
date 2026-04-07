"""
kgb_compute.py — Pure-Python KGB construction.

Computes the KGB set for a real reductive group from first principles,
using only the Cartan matrix, a diagram automorphism (inner class), and
a base grading (which imaginary simple roots are noncompact at the seed).

No calls to the atlas binary are made.

Algorithm mirrors atlas::kgb::KGB::KGB and the TitsCoset BFS in
sources/gkmod/kgb.cpp, using Z/2Z torus parts (binary vectors).

Usage
-----
    from kgb_compute import compute_kgb, lie_type

    kgb = compute_kgb(lie_type("A2"), twist=[1, 0], base_grading=[1, 1])
    print(kgb.size())          # 6 for su(2,1)
    print(kgb.status(0, 0))    # RootStatus.ImaginaryNoncompact
    print(kgb.cross(0, 0))     # 1
    print(kgb.cayley(0, 0))    # 4

    # Convenience wrappers for common groups
    from kgb_compute import su
    kgb = su(2, 1)   # SU(2,1), the quasisplit real form of type A2
    kgb = su(3, 2)   # SU(3,2), type A4
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from kgb import KGB, RootStatus, UNDEF_KGB

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# An n×n integer matrix stored as a tuple of ROW tuples.
# M[i][j] = entry in row i, column j.
Mat = Tuple[Tuple[int, ...], ...]

# Binary torus part: n-tuple with entries in {0, 1}.
TBin = Tuple[int, ...]

# A TitsElt is (binary torus part, Weyl element as matrix).
TitsElt = Tuple[TBin, Mat]


# ---------------------------------------------------------------------------
# Integer matrix helpers
# ---------------------------------------------------------------------------

def _mat_id(n: int) -> Mat:
    return tuple(tuple(1 if i == j else 0 for j in range(n)) for i in range(n))


def _mat_mul(A: Mat, B: Mat) -> Mat:
    n = len(A)
    return tuple(
        tuple(sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n))
        for i in range(n)
    )


def _mat_vec(M: Mat, v: Tuple[int, ...]) -> Tuple[int, ...]:
    """Multiply matrix M by column vector v."""
    n = len(M)
    return tuple(sum(M[i][k] * v[k] for k in range(n)) for i in range(n))


def _reflection_mat(cartan: Mat, s: int) -> Mat:
    """
    Integer matrix of simple reflection s acting on the simple root basis.
    s_i(α_j) = α_j - A[i][j] * α_i
    Column j of R_s: e_j - A[s][j] * e_s
    R_s[row][col] = δ_{row,col} - A[s][col] * δ_{row,s}
    """
    n = len(cartan)
    return tuple(
        tuple(
            (1 if i == j else 0) - (cartan[s][j] if i == s else 0)
            for j in range(n)
        )
        for i in range(n)
    )


def _reflect_root_vec(cartan: Mat, v: Tuple[int, ...], s: int) -> Tuple[int, ...]:
    """Apply simple reflection s to a root vector v in the simple root basis."""
    n = len(cartan)
    pairing = sum(cartan[s][j] * v[j] for j in range(n))  # ⟨α_s^∨, v⟩
    return tuple(v[i] - (pairing if i == s else 0) for i in range(n))


# ---------------------------------------------------------------------------
# Weyl group
# ---------------------------------------------------------------------------

class WeylGroup:
    """
    Finite Weyl group with all elements enumerated as integer matrices.

    Attributes
    ----------
    cartan : Mat            n×n Cartan matrix
    n      : int            semisimple rank
    elts   : list[Mat]      all Weyl group elements (matrices), index = element id
    id_elt : int            index of the identity
    ref    : list[int]      ref[s] = index of simple reflection s
    inv    : list[int]      inv[i] = index of the inverse of element i
    length : list[int]      length[i] = length of element i
    pos_roots : list[tuple] all positive roots as integer vectors
    """

    def __init__(self, cartan: Mat):
        n = len(cartan)
        self.cartan = cartan
        self.n = n

        # Build the reflection matrices for each generator.
        self._R: List[Mat] = [_reflection_mat(cartan, s) for s in range(n)]

        # Enumerate positive roots.
        self.pos_roots = self._enumerate_pos_roots()

        # Enumerate all Weyl group elements via BFS.
        identity = _mat_id(n)
        seen: Dict[Mat, int] = {identity: 0}
        queue = [identity]
        self.elts: List[Mat] = [identity]

        while queue:
            w = queue.pop(0)
            for s in range(n):
                nw = _mat_mul(self._R[s], w)
                if nw not in seen:
                    seen[nw] = len(self.elts)
                    self.elts.append(nw)
                    queue.append(nw)

        self.id_elt = 0  # identity is always index 0
        self._idx: Dict[Mat, int] = seen

        # Compute ref, inv, length.
        self.ref = [self._idx[self._R[s]] for s in range(n)]

        self.inv = [
            self._idx[self._invert(self.elts[i])]
            for i in range(len(self.elts))
        ]

        self.length = [self._compute_length(w) for w in self.elts]

    # -- internal helpers --

    def _enumerate_pos_roots(self) -> List[Tuple[int, ...]]:
        n = self.n
        positive: set = set()
        for s in range(n):
            positive.add(tuple(1 if i == s else 0 for i in range(n)))
        changed = True
        while changed:
            changed = False
            for r in list(positive):
                for s in range(n):
                    nr = _reflect_root_vec(self.cartan, r, s)
                    if all(c >= 0 for c in nr) and nr not in positive:
                        positive.add(nr)
                        changed = True
        return list(positive)

    def _compute_length(self, w: Mat) -> int:
        """Number of positive roots sent to negative by w."""
        count = 0
        for r in self.pos_roots:
            wr = _mat_vec(w, r)
            if any(c < 0 for c in wr):
                count += 1
        return count

    def _invert(self, w: Mat) -> Mat:
        """
        Compute the inverse of a Weyl group element.
        For a Weyl group element, w^{-1}(α_i) can be found by solving w*v = e_i.
        We find it by right-descents: repeatedly right-multiply by descents until identity.
        """
        n = self.n
        result = _mat_id(n)
        current = w
        while current != _mat_id(n):
            # Find a right descent: column s of current has a negative entry
            for s in range(n):
                col = tuple(current[i][s] for i in range(n))
                if any(c < 0 for c in col):
                    current = _mat_mul(current, self._R[s])
                    result = _mat_mul(self._R[s], result)
                    break
        return result

    # -- public API --

    def idx(self, w: Mat) -> int:
        return self._idx[w]

    def left_multiply(self, w_idx: int, s: int) -> Tuple[int, int]:
        """
        Left-multiply Weyl element w by simple reflection s.
        Returns (new_index, length_change) where length_change ∈ {-1, +1}.
        """
        new_w = _mat_mul(self._R[s], self.elts[w_idx])
        new_idx = self._idx[new_w]
        dl = self.length[new_idx] - self.length[w_idx]
        return new_idx, dl

    def right_multiply(self, w_idx: int, s: int) -> Tuple[int, int]:
        """
        Right-multiply Weyl element w by simple reflection s.
        Returns (new_index, length_change).
        """
        new_w = _mat_mul(self.elts[w_idx], self._R[s])
        new_idx = self._idx[new_w]
        dl = self.length[new_idx] - self.length[w_idx]
        return new_idx, dl

    def has_right_descent(self, w_idx: int, s: int) -> bool:
        """True if s is a right descent of w: l(w*s) < l(w)."""
        _, dl = self.right_multiply(w_idx, s)
        return dl < 0

    def has_left_descent(self, w_idx: int, s: int) -> bool:
        """True if s is a left descent of w: l(s*w) < l(w)."""
        _, dl = self.left_multiply(w_idx, s)
        return dl < 0

    def twisted_conjugate(self, tw_idx: int, s: int, twist: List[int]) -> Tuple[int, int]:
        """
        Perform twisted conjugation: tw → s * tw * δ(s).
        Returns (new_tw_idx, total_length_change).
        Mirrors TwistedWeylGroup::twistedConjugate in weyl.h.
        """
        new_idx, d1 = self.left_multiply(tw_idx, s)
        new_idx, d2 = self.right_multiply(new_idx, twist[s])
        return new_idx, d1 + d2

    def word(self, w_idx: int) -> List[int]:
        """
        Return a reduced word for w as a list of generator indices.
        The word is read left-to-right: w = R[word[0]] * R[word[1]] * ...
        """
        result = []
        current = w_idx
        while current != self.id_elt:
            for s in range(self.n):
                new_idx, dl = self.left_multiply(current, s)
                if dl < 0:  # s is a left descent
                    result.append(s)
                    current = new_idx
                    break
        return result  # w = R[result[0]] * R[result[1]] * ... * I


# ---------------------------------------------------------------------------
# Binary torus operations
# ---------------------------------------------------------------------------

def _int_null_space_mod2(A_rows: List[List[int]], n: int) -> List[TBin]:
    """
    Compute the mod-2 image of the INTEGER null space of matrix A.

    Mirrors lattice::kernel(M - lambda*I) via integer column echelon
    (matreduc::column_echelon in C++), then reduces generators mod 2.

    A_rows : m×n integer matrix (list of rows).
    Returns F_2 basis vectors {x mod 2 : x ∈ Z^n, Ax = 0}.
    """
    m = len(A_rows)
    if n == 0:
        return []

    # A[col][row] = column-major storage for Euclidean column operations.
    A = [[A_rows[i][j] for i in range(m)] for j in range(n)]
    # T[col][row] = identity n×n; accumulates column operations.
    T = [[1 if i == j else 0 for i in range(n)] for j in range(n)]

    rank = 0
    for row in range(m):
        if rank >= n:
            break
        # Reduce this row to a single non-zero (GCD) using Euclidean column ops.
        while True:
            nz = sorted(
                ((abs(A[c][row]), c) for c in range(rank, n) if A[c][row] != 0)
            )
            if not nz:
                break  # row is all zero
            if len(nz) == 1:
                # Single non-zero: we have a pivot.
                c = nz[0][1]
                if c != rank:
                    A[rank], A[c] = A[c], A[rank]
                    T[rank], T[c] = T[c], T[rank]
                if A[rank][row] < 0:
                    A[rank] = [-x for x in A[rank]]
                    T[rank] = [-x for x in T[rank]]
                rank += 1
                break
            # Subtract multiple of smallest from second-smallest (Euclidean step).
            _, c0 = nz[0]
            _, c1 = nz[1]
            q = A[c1][row] // A[c0][row]
            A[c1] = [A[c1][r] - q * A[c0][r] for r in range(m)]
            T[c1] = [T[c1][r] - q * T[c0][r] for r in range(n)]

    # Columns rank..n-1 of T span the integer kernel; reduce mod 2.
    result = []
    seen: set = set()
    for c in range(rank, n):
        v = tuple(T[c][r] % 2 for r in range(n))
        if any(v) and v not in seen:
            seen.add(v)
            result.append(v)
    return result


def _reflect_torus(t: TBin, s: int, sR: List[TBin], sCR: List[TBin]) -> TBin:
    """
    Apply simple reflection s to a binary torus part t.
    sR[s]  = simpleRoot[s]  mod 2
    sCR[s] = simpleCoroot[s] mod 2
    reflect(t, s): if sR[s] · t is odd → t ^= sCR[s]
    """
    dot = sum(sR[s][i] * t[i] for i in range(len(t))) % 2
    if dot:
        return tuple((t[i] + sCR[s][i]) % 2 for i in range(len(t)))
    return t


def _left_add(t: TBin, v: TBin) -> TBin:
    """XOR (add mod 2) vector v into torus part t."""
    return tuple((t[i] + v[i]) % 2 for i in range(len(t)))


def _rank_int(A: List[List[int]], n: int) -> int:
    """Rank of an n×n integer matrix via integer Gaussian elimination (exact)."""
    if n == 0:
        return 0
    M = [list(row) for row in A]
    rank = 0
    for col in range(n):
        pivot = next((r for r in range(rank, n) if M[r][col] != 0), None)
        if pivot is None:
            continue
        if pivot != rank:
            M[rank], M[pivot] = M[pivot], M[rank]
        p = M[rank][col]
        for row in range(n):
            if row != rank and M[row][col] != 0:
                q = M[row][col]
                M[row] = [M[row][j] * p - q * M[rank][j] for j in range(n)]
        rank += 1
    return rank


def _pull_across(w_word: List[int], t: TBin, sR: List[TBin], sCR: List[TBin]) -> TBin:
    """
    Compute pull_across(w, t): apply reflections of w's word in reverse order.
    Mirrors TitsGroup::pull_across in tits.cpp.
    """
    for s in reversed(w_word):
        t = _reflect_torus(t, s, sR, sCR)
    return t


def _right_add(w_word: List[int], t: TBin, v: TBin,
               sR: List[TBin], sCR: List[TBin]) -> TBin:
    """
    right_add(a, v): adds v on the right, converting to left torus addition.
    right_add = left_add(pull_across(w, v)).
    Mirrors TitsGroup::right_add in tits.cpp.
    """
    v_pulled = _pull_across(w_word, v, sR, sCR)
    return _left_add(t, v_pulled)


# ---------------------------------------------------------------------------
# TitsCoset operations
# ---------------------------------------------------------------------------

class TitsCoset:
    """
    Tits coset for a based real form (mirrors C++ TitsCoset).

    Stores the Weyl group, binary simpleRoot/simpleCoroot vectors,
    and the grading_offset (base grading of δ-fixed simple roots).
    """

    def __init__(self, W: WeylGroup, twist: List[int], base_grading: List[int],
                 simple_roots_int: Optional[List[List[int]]] = None,
                 simple_coroots_int: Optional[List[List[int]]] = None):
        """
        Parameters
        ----------
        W                  : WeylGroup
        twist              : permutation of generators (diagram automorphism δ)
        base_grading       : grading_offset[s] = 1 iff root s is noncompact in base
        simple_roots_int   : integer simple root vectors (columns of root matrix)
                             If None, uses row s of Cartan mod 2 (default SC form)
        simple_coroots_int : integer simple coroot vectors
                             If None, uses e_s (default SC form)
        """
        self.W = W
        self.n = W.n
        self.twist = twist

        if simple_roots_int is not None:
            self.sR = [tuple(x % 2 for x in simple_roots_int[s]) for s in range(self.n)]
            self._sR_int = simple_roots_int
        else:
            self.sR = [tuple(int(W.cartan[s][j]) % 2 for j in range(self.n))
                       for s in range(self.n)]
            self._sR_int = None

        if simple_coroots_int is not None:
            self.sCR = [tuple(x % 2 for x in simple_coroots_int[s]) for s in range(self.n)]
            self._sCR_int = simple_coroots_int
        else:
            self.sCR = [tuple(1 if j == s else 0 for j in range(self.n))
                        for s in range(self.n)]
            self._sCR_int = None

        self.grading_offset: List[int] = list(base_grading)

        # Precompute fiber subspace for each Weyl group element.
        # fiber_basis[w_idx] = list of F_2 basis vectors spanning the
        # -θ-fixed subspace of X*/2X* (where θ = w*δ acts on torus parts).
        self._fiber_basis: List[List[TBin]] = [
            self._compute_fiber_basis(i)
            for i in range(len(W.elts))
        ]

    def _compute_fiber_basis(self, w_idx: int) -> List[TBin]:
        """
        Compute the mod-2 reduction of the integral -1 eigenspace of M_cow(θ),
        where M_cow(θ) is the integer matrix of the twisted involution θ = w·δ
        acting on the coroot lattice X_*(T).

        Mirrors tits::fiber_denom(theta) in C++:
          eigen_lattice(theta.transposed(), -1) reduced mod 2.

        M_cow(w) = R(s0)*R(s1)*... where word(w) = [s0,s1,...].
        M_cow(θ) = P_δ * M_cow(w), P_δ[i][j] = 1 iff i == twist[j].
        Fiber = integer null space of (M_cow(θ) + I), reduced mod 2.
        """
        n = self.n
        cartan = self.W.cartan

        # Build integer M_cow(w) = product of coweight reflection matrices.
        # For a root datum with explicit simple roots/coroots:
        #   R_s[i][j] = δ_{ij} - coroot_s[i] * root_s[j]
        # For default SC form: coroot_s = e_s, root_s = row s of Cartan
        #   => R_s[i][j] = δ_{ij} - δ_{is} * Cartan[s][j]
        M: List[List[int]] = [[1 if i == j else 0 for j in range(n)]
                               for i in range(n)]
        for s in self.W.word(w_idx):
            if self._sR_int is not None and self._sCR_int is not None:
                rs = self._sR_int[s]
                crs = self._sCR_int[s]
                R = [[(1 if i == j else 0) - crs[i] * rs[j]
                      for j in range(n)]
                     for i in range(n)]
            else:
                R = [[(1 if i == j else 0) - (int(cartan[s][j]) if i == s else 0)
                      for j in range(n)]
                     for i in range(n)]
            M = [[sum(M[i][k] * R[k][j] for k in range(n)) for j in range(n)]
                 for i in range(n)]

        # Apply twist permutation: M_theta[i][j] = M[twist[i]][j].
        M_theta = [[M[self.twist[i]][j] for j in range(n)] for i in range(n)]

        # A = M_theta + I
        A = [[M_theta[i][j] + (1 if i == j else 0) for j in range(n)]
             for i in range(n)]

        return _int_null_space_mod2(A, n)

    def reduce_torus(self, t: TBin, w_idx: int) -> TBin:
        """
        Reduce torus part t to its canonical representative modulo the
        fiber subspace at w.  The canonical rep is the lex-smallest coset member.
        Mirrors i_tab.reduce(a) in kgb.cpp.
        """
        basis = self._fiber_basis[w_idx]
        best = t
        # Enumerate all coset elements (2^dim possibilities).
        for mask in range(1, 1 << len(basis)):
            candidate = t
            for bit, b in enumerate(basis):
                if mask >> bit & 1:
                    candidate = _left_add(candidate, b)
            if candidate < best:
                best = candidate
        return best

    def simple_grading(self, t: TBin, s: int) -> bool:
        """
        True iff simple root s is ImaginaryNoncompact at torus part t.
        grading(a, s) = grading_offset[s] XOR (dual_m_alpha[s] · t)
                      = grading_offset[s] XOR (sR[s] · t mod 2)
        For adjoint: sR[s] = e_s, so this is grading_offset[s] XOR t[s].
        Mirrors TitsCoset::simple_grading in tits.h.
        """
        dot = sum(self.sR[s][i] * t[i] for i in range(self.n)) % 2
        return bool(self.grading_offset[s] ^ dot)

    def sigma_mult(self, s: int, t: TBin, w_idx: int) -> Tuple[TBin, int]:
        """
        Left-multiply TitsElt by σ_s.
        sigma_mult(s, (t, w)):
          1. reflect torus part by s
          2. left-multiply Weyl part by s
          3. if length decreased: left_add simpleCoroot[s]
        Returns (new_t, new_w_idx).
        Mirrors TitsGroup::sigma_mult in tits.cpp.
        """
        t2 = _reflect_torus(t, s, self.sR, self.sCR)
        new_w, dl = self.W.left_multiply(w_idx, s)
        if dl < 0:
            t2 = _left_add(t2, self.sCR[s])
        return t2, new_w

    def mult_sigma_inv(self, s: int, t: TBin, w_idx: int) -> Tuple[TBin, int]:
        """
        Right-multiply TitsElt by σ_s^{-1}.
        mult_sigma_inv(s, (t, w)):
          1. right-multiply Weyl part by s
          2. if length increased: right_add simpleCoroot[s]
        Returns (new_t, new_w_idx).
        Mirrors TitsGroup::mult_sigma_inv in tits.cpp.
        """
        new_w, dl = self.W.right_multiply(w_idx, s)
        if dl > 0:
            w_word = self.W.word(new_w)
            t = _right_add(w_word, t, self.sCR[s], self.sR, self.sCR)
        return t, new_w

    def based_twisted_conjugate(self, s: int, t: TBin, w_idx: int) -> Tuple[TBin, int, int]:
        """
        Apply the cross action (basedTwistedConjugate) for generator s.
        Returns (new_t, new_w_idx, length_change) where length_change ∈ {-2, 0, +2}.
        Mirrors TitsCoset::basedTwistedConjugate in tits.h.
        """
        # Step 1: twistedConjugate = sigma_mult(s) then mult_sigma_inv(twist[s])
        t2, w2 = self.sigma_mult(s, t, w_idx)
        t3, w3 = self.mult_sigma_inv(self.twist[s], t2, w2)

        # Step 2: if grading_offset[s]: left_add m_alpha[s] = sCR[s]
        if self.grading_offset[s]:
            t3 = _left_add(t3, self.sCR[s])

        length_change = self.W.length[w3] - self.W.length[w_idx]
        return t3, w3, length_change

    def cayley_transform(self, s: int, t: TBin, w_idx: int) -> Tuple[TBin, int]:
        """
        Apply Cayley transform for ImaginaryNoncompact generator s.
        Cayley_transform = sigma_mult(s).
        Returns (new_t, new_w_idx).
        Mirrors TitsCoset::Cayley_transform in tits.h.
        """
        return self.sigma_mult(s, t, w_idx)


# ---------------------------------------------------------------------------
# Cartan class canonicalization (mirrors InnerClass::canonicalize)
# ---------------------------------------------------------------------------

def _all_positive_roots(W: WeylGroup) -> List[Tuple[int, ...]]:
    """
    Enumerate all positive roots as weight vectors in the simple root basis.
    Simple root s = unit vector e_s.  All positive roots are non-negative
    integer combinations of simple roots.
    Uses BFS: start with simple roots; apply all simple reflections that
    increase the root (i.e., don't make any entry negative to a larger degree).
    """
    n = W.n
    # Simple root s = e_s as tuple
    roots: List[Tuple[int, ...]] = []
    seen: set = set()
    queue: List[Tuple[int, ...]] = [tuple(1 if i == s else 0 for i in range(n))
                                     for s in range(n)]
    for r in queue:
        if r not in seen:
            seen.add(r)
            roots.append(r)
    i = 0
    while i < len(queue):
        alpha = queue[i]; i += 1
        for s in range(n):
            # s-reflection: alpha - <coroot_s, alpha> * alpha_s
            # <coroot_s, alpha> = sum_j Cartan[s][j] * alpha[j]
            dot = sum(int(W.cartan[s][j]) * alpha[j] for j in range(n))
            new_alpha = tuple(alpha[j] - (dot * (1 if j == s else 0)) for j in range(n))
            # positive root = all entries >= 0 and at least one > 0
            if all(x >= 0 for x in new_alpha) and any(x > 0 for x in new_alpha):
                if new_alpha not in seen:
                    seen.add(new_alpha)
                    roots.append(new_alpha)
                    queue.append(new_alpha)
    return roots


def _canonicalize_involution(w_idx: int, W: WeylGroup, twist: List[int]) -> int:
    """
    Apply Atlas's canonicalize algorithm to a twisted involution.
    Returns the w_idx of the canonical representative.

    Mirrors InnerClass::canonicalize (innerclass.cpp line 740).

    For trivial twist: theta(alpha) = M_w * alpha in simple root basis.
    Real root: theta(alpha) = -alpha.
    Imaginary root: theta(alpha) = alpha.
    """
    n = W.n
    pos_roots = _all_positive_roots(W)
    cartan = W.cartan
    sigma = w_idx  # current involution (will be modified by twisted conjugations)

    def twisted_conjugate(s: int, w: int) -> int:
        """s · w · twist(s) twisted conjugation."""
        w2, _ = W.left_multiply(w, s)
        w3, _ = W.right_multiply(w2, twist[s])
        return w3

    def root_sum(root_type: str) -> List[int]:
        """Sum of positive roots of given type ('real' or 'imaginary')."""
        M = W.elts[sigma]
        total = [0] * n
        for alpha in pos_roots:
            # theta(alpha) = M * alpha
            t_alpha = tuple(sum(M[i][j] * alpha[j] for j in range(n)) for i in range(n))
            if root_type == 'real' and t_alpha == tuple(-x for x in alpha):
                for i in range(n): total[i] += alpha[i]
            elif root_type == 'imaginary' and t_alpha == alpha:
                for i in range(n): total[i] += alpha[i]
        return total

    def coroot_dot(s: int, v: List[int]) -> int:
        """<simpleCoroot(s), v> = sum_j Cartan[s][j] * v[j]"""
        return sum(int(cartan[s][j]) * v[j] for j in range(n))

    def theta_of_simple(s: int) -> Tuple[int, ...]:
        """theta(alpha_s) = M_sigma * e_s = column s of M_sigma."""
        M = W.elts[sigma]
        return tuple(M[i][s] for i in range(n))

    def is_neg_root(alpha: Tuple[int, ...]) -> bool:
        return all(x <= 0 for x in alpha) and any(x < 0 for x in alpha)

    # Phase 1: make rrs dominant, then irs for generators orthogonal to rrs.
    gens = list(range(n))
    changed = True
    while changed:
        changed = False
        for s in gens:
            rrs = root_sum('real')
            irs = root_sum('imaginary')
            c_rrs = coroot_dot(s, rrs)
            c_irs = coroot_dot(s, irs)
            if c_rrs < 0 or (c_rrs == 0 and c_irs < 0):
                sigma = twisted_conjugate(s, sigma)
                changed = True
                break  # restart

    # Reduce gens to those orthogonal to both rrs and irs
    rrs = root_sum('real')
    irs = root_sum('imaginary')
    gens = [s for s in gens if coroot_dot(s, rrs) == 0 and coroot_dot(s, irs) == 0]

    # Phase 2: make theta fix the dominant chamber for complex roots.
    changed = True
    while changed:
        changed = False
        for s in gens:
            t_alpha_s = theta_of_simple(twist[s])  # theta(delta(alpha_s))
            if is_neg_root(t_alpha_s):
                sigma = twisted_conjugate(s, sigma)
                changed = True
                break  # restart

    return sigma


# ---------------------------------------------------------------------------
# Canonical involution expression  (mirrors weyl.cpp canonical_involution_expr)
# ---------------------------------------------------------------------------

def _has_twisted_commutation(W: WeylGroup, tw_idx: int, s: int,
                              twist: List[int]) -> bool:
    """
    True if generator s twisted-commutes with the twisted involution tw_idx,
    i.e. s * tw * δ(s) == tw  (length-preserving conjugation).

    Mirrors TwistedWeylGroup::hasTwistedCommutation in weyl.cpp:
        x = tw * δ(s)
        return (l(tw * δ(s)) - l(tw) > 0) == has_left_descent(s, x)
    """
    x_idx, m = W.right_multiply(tw_idx, twist[s])   # x = tw · δ(s), m = length change
    has_ldc, _ = W.left_multiply(x_idx, s)          # check l(s·x) vs l(x)
    has_left_desc = (W.length[has_ldc] < W.length[x_idx])
    return (m > 0) == has_left_desc


def _canonical_involution_expr(tw_idx: int, W: WeylGroup,
                                twist: List[int]) -> List[int]:
    """
    Canonical involution expression for a twisted involution.

    Returns a list of signed integers:
      v >= 0 : Cayley step by generator v   → printed as "(v+1)^"
      v <  0 : cross  step by generator ~v  → printed as "(~v+1)x"

    Algorithm (mirrors canonical_involution_expr in weyl.cpp):
      Repeatedly find the first left descent s, then either
        * left-multiply by s (hasTwistedCommutation → Cayley, records s), or
        * twisted-conjugate by s (otherwise          → cross,  records ~s).
      until tw reaches the identity.
    """
    result: List[int] = []
    current = tw_idx
    while current != W.id_elt:
        s = next(
            (g for g in range(W.n) if W.has_left_descent(current, g)),
            None,
        )
        if s is None:
            break
        if _has_twisted_commutation(W, current, s, twist):
            result.append(s)
            current, _ = W.left_multiply(current, s)
        else:
            result.append(~s)
            current, _ = W.twisted_conjugate(current, s, twist)
    return result


def _format_inv_word(expr: List[int]) -> str:
    """Format a canonical involution expression the way Atlas prints it.

    Each positive entry v → "(v+1)^" (Cayley step).
    Each negative entry v → "(~v+1)x" (cross step).
    Ends with "e".

    Examples:  [] → "e",  [0] → "1^e",  [~0, 1] → "1x2^e"
    """
    if not expr:
        return "e"
    parts = []
    for v in expr:
        if v >= 0:
            parts.append(str(v + 1) + "^")
        else:
            parts.append(str(~v + 1) + "x")
    return "".join(parts) + "e"


# ---------------------------------------------------------------------------
# KGB construction via BFS
# ---------------------------------------------------------------------------

def _compute_kgb_bfs(tc: TitsCoset, seed: TitsElt,
                     base_grading: Optional[List[int]] = None) -> KGB:
    """
    Build the KGB by BFS starting from the seed TitsElt.

    Each element is uniquely identified by its (torus, weyl) pair.
    We grow the set by applying cross actions and Cayley transforms.
    Finally we sort by involution length and pack into KGB.from_tables().
    """
    n = tc.n
    W = tc.W

    # Map (t, w_idx) → KGB element index (before sorting)
    elt_map: Dict[Tuple[TBin, int], int] = {}
    elts: List[Tuple[TBin, int]] = []   # (torus, w_idx)

    def intern(t: TBin, w_idx: int) -> int:
        key = (t, w_idx)
        if key not in elt_map:
            elt_map[key] = len(elts)
            elts.append(key)
        return elt_map[key]

    seed_t, seed_mat = seed
    seed_w = W.idx(seed_mat)
    intern(seed_t, seed_w)

    # Cross links and Cayley links (before sorting).
    cross_pre: List[List[int]] = []   # cross_pre[s][x]
    cayley_pre: List[List[int]] = []  # cayley_pre[s][x]
    status_pre: List[List[RootStatus]] = []
    desc_pre: List[List[bool]] = []

    # Process in BFS order (queue is implicit: elts grows).
    x = 0
    while x < len(elts):
        t, w_idx = elts[x]

        # Ensure per-element lists are long enough.
        while len(cross_pre) < n:
            cross_pre.append([])
            cayley_pre.append([])
            status_pre.append([])
            desc_pre.append([])
        for s in range(n):
            while len(cross_pre[s]) <= x:
                cross_pre[s].append(UNDEF_KGB)
                cayley_pre[s].append(UNDEF_KGB)
                status_pre[s].append(RootStatus.ImaginaryCompact)
                desc_pre[s].append(False)

        for s in range(n):
            t2, new_w, dl = tc.based_twisted_conjugate(s, t, w_idx)
            t2 = tc.reduce_torus(t2, new_w)
            cx = intern(t2, new_w)
            cross_pre[s][x] = cx

            if dl != 0:
                # Complex root
                st = RootStatus.Complex
                desc = dl < 0
            elif W.has_left_descent(w_idx, s):
                # Real root: twisted conjugation is stable AND s is a descent
                st = RootStatus.Real
                desc = True
            else:
                # Imaginary root
                noncompact = tc.simple_grading(t, s)
                if noncompact:
                    st = RootStatus.ImaginaryNoncompact
                    # Cayley transform + fiber reduction
                    ct, cw = tc.cayley_transform(s, t, w_idx)
                    ct = tc.reduce_torus(ct, cw)
                    cy = intern(ct, cw)
                    cayley_pre[s][x] = cy
                else:
                    st = RootStatus.ImaginaryCompact
                desc = False

            status_pre[s][x] = st
            desc_pre[s][x] = desc

        x += 1

    size = len(elts)

    # ----------------------------------------------------------------
    # Sort elements by involution length, then pack tau-packets.
    # ----------------------------------------------------------------
    # Correct KGB involution length: (l_W(w) + rank(M_w - M_δ)) // 2.
    # Using l_W alone is wrong for rank > 1 (e.g. w_0 in A2 has l_W=3 but
    # involution length 2, because rank(M_{w_0} - I) = 1, not 3).
    M_delta = [[1 if i == tc.twist[j] else 0 for j in range(n)] for i in range(n)]

    def _inv_len(w_idx: int) -> int:
        w_mat = W.elts[w_idx]
        diff = [[w_mat[i][j] - M_delta[i][j] for j in range(n)] for i in range(n)]
        return (W.length[w_idx] + _rank_int(diff, n)) // 2

    inv_len_of = [_inv_len(w_idx) for (_, w_idx) in elts]

    # Group elements by (w_idx): same w = same tau-packet.
    from itertools import groupby

    # Build a canonical ordering: sort by (inv_len, W_length, -w_idx, bfs_index).
    # This replicates Atlas's involution ordering: first by involution length,
    # then by Weyl length, then by Atlas WeylElt comparison (which reverses w_idx
    # for BFS-generated Weyl groups), then by BFS discovery order within tau-packet.
    sorted_order = sorted(range(size), key=lambda i: (inv_len_of[i], W.length[elts[i][1]], -elts[i][1], i))
    # sorted_order[new_x] = old_x

    old_to_new = [0] * size
    for new_x, old_x in enumerate(sorted_order):
        old_to_new[old_x] = new_x

    def remap(x: int) -> int:
        return old_to_new[x] if x != UNDEF_KGB else UNDEF_KGB

    # Remap cross and cayley tables.
    cross_table = [
        [remap(cross_pre[s][sorted_order[new_x]]) for new_x in range(size)]
        for s in range(n)
    ]
    cayley_table = [
        [remap(cayley_pre[s][sorted_order[new_x]]) for new_x in range(size)]
        for s in range(n)
    ]
    status_table = [
        [status_pre[s][sorted_order[new_x]] for new_x in range(size)]
        for s in range(n)
    ]
    desc_table = [
        [desc_pre[s][sorted_order[new_x]] for new_x in range(size)]
        for s in range(n)
    ]

    # ----------------------------------------------------------------
    # Build tau-packet boundaries (first_of_tau) and inv_nrs/inv_lengths.
    # ----------------------------------------------------------------
    # Collect distinct w values in order.
    inv_nrs: List[int] = []     # distinct w_idx values in generation order
    inv_loc: Dict[int, int] = {}
    first_of_tau: List[int] = [0]
    inv_lengths_list: List[int] = []

    for new_x in range(size):
        _, w_idx = elts[sorted_order[new_x]]
        if w_idx not in inv_loc:
            inv_loc[w_idx] = len(inv_nrs)
            inv_nrs.append(w_idx)
            inv_lengths_list.append(_inv_len(w_idx))
            if new_x > 0:
                first_of_tau.append(new_x)

    first_of_tau.append(size)

    # Save per-element torus parts and per-involution Weyl words before returning.
    torus_sorted = [elts[sorted_order[new_x]][0] for new_x in range(size)]
    actual_w_idxs = inv_nrs[:]          # copy before inv_nrs name is reused below
    inv_words_sorted = [
        _format_inv_word(_canonical_involution_expr(w, W, tc.twist))
        for w in actual_w_idxs
    ]

    # ----------------------------------------------------------------
    # Compute Cartan classes using Atlas canonicalize algorithm.
    # Two tau-packets are in the same Cartan class iff their canonical
    # involutions (via _canonicalize_involution) are equal.
    # ----------------------------------------------------------------
    canonical_of_w: Dict[int, int] = {
        w_idx_cc: _canonicalize_involution(w_idx_cc, W, tc.twist)
        for w_idx_cc in actual_w_idxs
    }

    # Assign Cartan class numbers in first-seen order of canonical w_idx.
    cartan_class_of_w: Dict[int, int] = {}
    next_cc = 0
    canon_to_cc: Dict[int, int] = {}
    for w_idx_cc in actual_w_idxs:
        canon = canonical_of_w[w_idx_cc]
        if canon not in canon_to_cc:
            canon_to_cc[canon] = next_cc
            next_cc += 1
        cartan_class_of_w[w_idx_cc] = canon_to_cc[canon]

    # Per-element Cartan class.
    cartan_class_of_x = [
        cartan_class_of_w[elts[sorted_order[new_x]][1]]
        for new_x in range(size)
    ]

    # Mark canonical tau-packet of each Cartan class.
    # Atlas marks with '#' the element(s) whose involution equals
    # involution_of_Cartan(cc) = the canonical representative of the class.
    is_canonical_inv: List[bool] = [
        (w_idx_cc == canonical_of_w[w_idx_cc])
        for w_idx_cc in actual_w_idxs
    ]

    kgb_obj = KGB.from_tables(
        rank=n,
        cross_table=cross_table,
        cayley_table=cayley_table,
        status_table=status_table,
        desc_table=desc_table,
        inv_nrs=list(range(len(inv_nrs))),
        first_of_tau=first_of_tau,
        inv_lengths=inv_lengths_list,
    )

    # Attach display metadata used by print_kgb().
    kgb_obj._base_grading    = list(base_grading)
    kgb_obj._torus_parts     = torus_sorted
    kgb_obj._inv_words       = inv_words_sorted   # one entry per tau-packet
    kgb_obj._cartan_class_x  = cartan_class_of_x  # one entry per KGB element
    kgb_obj._is_canonical_inv = is_canonical_inv  # one entry per tau-packet

    return kgb_obj


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def lie_type(name: str) -> Mat:
    """
    Return the Cartan matrix for a simple Lie type.

    Supported types: A1..A8, B2..B4, C2..C4, D4..D5, G2.
    For products (e.g. A1xA1) see cartan_product().

    Examples
    --------
    >>> lie_type("A2")
    ((2, -1), (-1, 2))
    >>> lie_type("B2")
    ((2, -1), (-2, 2))
    """
    _types: Dict[str, List[List[int]]] = {
        "A1": [[2]],
        "A2": [[2, -1], [-1, 2]],
        "A3": [[2, -1, 0], [-1, 2, -1], [0, -1, 2]],
        "A4": [[2,-1,0,0],[-1,2,-1,0],[0,-1,2,-1],[0,0,-1,2]],
        "A5": [[2,-1,0,0,0],[-1,2,-1,0,0],[0,-1,2,-1,0],[0,0,-1,2,-1],[0,0,0,-1,2]],
        "B2": [[2, -1], [-2, 2]],
        "B3": [[2,-1,0],[-1,2,-2],[0,-1,2]],
        "C2": [[2, -2], [-1, 2]],
        "C3": [[2,-1,0],[-1,2,-1],[0,-2,2]],
        "D4": [[2,-1,0,0],[-1,2,-1,-1],[0,-1,2,0],[0,-1,0,2]],
        "G2": [[2, -1], [-3, 2]],
    }
    key = name.upper().replace(" ", "")
    if key not in _types:
        raise ValueError(
            f"Unknown Lie type {name!r}. "
            f"Supported: {sorted(_types)}"
        )
    rows = _types[key]
    return tuple(tuple(r) for r in rows)


def cartan_product(*matrices: Mat) -> Mat:
    """
    Block-diagonal product of Cartan matrices (for product groups like A1×A1).

    Example
    -------
    >>> cartan_product(lie_type("A1"), lie_type("A1"))
    ((2, 0), (0, 2))
    """
    total = sum(len(m) for m in matrices)
    result = []
    offset = 0
    for m in matrices:
        k = len(m)
        for i in range(k):
            row = [0] * total
            for j in range(k):
                row[offset + j] = m[i][j]
            result.append(tuple(row))
        offset += k
    return tuple(result)


def compute_kgb(
    cartan: Mat,
    twist: Optional[List[int]] = None,
    base_grading: Optional[List[int]] = None,
) -> KGB:
    """
    Compute the KGB set from a Cartan matrix, inner class, and base grading.

    Parameters
    ----------
    cartan       : Cartan matrix (use lie_type() or cartan_product()).
    twist        : diagram automorphism as a permutation list, e.g. [1, 0] for
                   the swap of roots 0 and 1 in A2.  Defaults to identity.
    base_grading : binary list; 1 = simple root s is ImaginaryNoncompact at
                   the seed element.  Defaults to all-1 for δ-fixed roots,
                   0 for non-fixed (the atlas convention for the split/adjoint
                   TitsCoset).

    Returns
    -------
    KGB object (from kgb.py) with all cross/Cayley/status/Bruhat data.

    Examples
    --------
    # SL(2,R), simply-connected split A1
    >>> kgb = compute_kgb(lie_type("A1"))
    >>> kgb.size()
    3

    # SU(2,1), quasisplit (inner class "e", trivial twist)
    >>> kgb = compute_kgb(lie_type("A2"))
    >>> kgb.size()
    6

    # PSL(2,R), adjoint split A1 — inner class "s" means swap, but A1 has only
    # one root so twist=[0] is still trivial; use base_grading=[0] for compact seed
    >>> kgb = compute_kgb(lie_type("A1"), base_grading=[0])
    >>> kgb.size()
    2
    """
    n = len(cartan)
    if twist is None:
        twist = list(range(n))
    if base_grading is None:
        # Default: all δ-fixed simple roots are noncompact (atlas convention).
        base_grading = [1 if twist[s] == s else 0 for s in range(n)]

    W = WeylGroup(cartan)
    tc = TitsCoset(W, twist, base_grading)

    # Seed element: zero torus part, identity Weyl element.
    seed: TitsElt = (tuple(0 for _ in range(n)), _mat_id(n))

    return _compute_kgb_bfs(tc, seed, base_grading)


# ---------------------------------------------------------------------------
# GF(2) solver and SU(p,q) parameter computation
# ---------------------------------------------------------------------------

def _gf2_solve(rows: List[List[int]], rhs: List[int], n: int) -> Tuple[int, ...]:
    """
    Solve rows * x = rhs over GF(2).  Free variables are set to 0.
    Returns x as a tuple of 0/1 ints.
    """
    r = len(rhs)
    aug = [list(rows[i]) + [rhs[i] % 2] for i in range(r)]
    pivot_cols: List[Tuple[int, int]] = []
    row = 0
    for col in range(n):
        pivot = next((i for i in range(row, r) if aug[i][col] % 2 == 1), None)
        if pivot is None:
            continue
        aug[row], aug[pivot] = aug[pivot], aug[row]
        pivot_cols.append((col, row))
        for i in range(r):
            if i != row and aug[i][col] % 2 == 1:
                aug[i] = [(aug[i][j] + aug[row][j]) % 2 for j in range(n + 1)]
        row += 1
    x = [0] * n
    for col, pr in pivot_cols:
        x[col] = aug[pr][n]
    return tuple(x)


def _su_params(p: int, q: int):
    """
    Compute Atlas-compatible TitsCoset parameters for SU(p, q):
      sR_int, sCR_int, grading_offset, x0_torus_part

    Returns (sR_int, sCR_int, grading_offset, x0)
    where sR_int[s] and sCR_int[s] are lists of ints (SL_roots/SL_coroots columns),
    grading_offset is a list of 0/1, and x0 is a tuple of 0/1.
    """
    n = p + q   # size of SL(n)
    r = n - 1   # semisimple rank

    # SL_roots(n): column s = e_s - e_{s+1} except last col adds e_0
    # SL_coroots(n): column s = e_s - e_{s+1}
    sR_int = []
    sCR_int = []
    for s in range(r):
        col_r = [(1 if i == s else 0) - (1 if i == s + 1 else 0) + (1 if s == r - 1 else 0)
                 for i in range(r)]
        col_cr = [(1 if i == s else 0) - (1 if i == s + 1 else 0)
                  for i in range(r)]
        sR_int.append(col_r)
        sCR_int.append(col_cr)

    # Fundamental coweights for SL(n): ω_s^∨[i] = (n-s-1)/n if i<=s else -(s+1)/n
    # some_coch = sum of ω_s^∨ for s in repr_compact
    # For trivial inner class, stable_log = fractional part mod 1
    # => some_coch_num[i] = (sum) mod n, den = n

    if n % 2 == 1:
        repr_compact = list(range(r))
    else:
        if q % 2 == 0:
            repr_compact = list(range(r))
        else:
            repr_compact = list(range(max(0, n - 3)))

    coch_num = [0] * r
    for s in repr_compact:
        for i in range(r):
            coch_num[i] += (n - s - 1) if i <= s else -(s + 1)

    some_coch_num = [x % n for x in coch_num]

    # grading_offset[s] = 1 iff dot(some_coch, sR_int[s]) / n is even integer
    grading_offset = []
    for s in range(r):
        dot = sum(some_coch_num[i] * sR_int[s][i] for i in range(r))
        val = dot // n
        grading_offset.append(1 if val % 2 == 0 else 0)

    # rf_cpt: compact roots at x0 for SU(p,q) real form
    # SU(p,q) has p-q-1 compact roots (when p > q+1), starting from root 0
    num_compact = max(0, p - q - 1)
    rf_cpt = [1 if s < num_compact else 0 for s in range(r)]

    # diff = (1 - grading_offset[s]) XOR rf_cpt[s]
    diff = [(1 - grading_offset[s]) ^ rf_cpt[s] for s in range(r)]

    # x0 = grading_shift_repr(diff): solve sR_mod2 * t = diff over GF(2)
    sR_mod2 = [[x % 2 for x in sR_int[s]] for s in range(r)]
    x0 = _gf2_solve(sR_mod2, diff, r)

    return sR_int, sCR_int, grading_offset, x0


# ---------------------------------------------------------------------------
# Convenience constructors for unitary groups su(p, q)
# ---------------------------------------------------------------------------

def su(p: int, q: int) -> KGB:
    """
    Compute the KGB for SU(p, q) for any p >= q >= 0.

    SU(p, q) is a real form of SL(p+q, C) = type A_{p+q-1} with the
    equal-rank inner class (trivial twist δ = identity).

    The base grading for SU(p, q) has ``min(2*q, p+q-1)`` ones followed by
    zeros.  Special cases:

    * q = 0: compact form SU(p), base grading all zeros.
    * p = q or p = q + 1: quasisplit form, base grading all ones.

    Parameters
    ----------
    p, q : non-negative integers with p + q >= 1 and p >= q

    Returns
    -------
    KGB for SU(p, q)

    Examples
    --------
    >>> su(2, 1).size
    6
    >>> su(1, 1).size    # SL(2, R) = SU(1, 1)
    3
    >>> su(2, 0).size    # SU(2) compact
    1
    >>> su(3, 1).size
    10
    >>> su(4, 2).size
    120
    """
    if p < 0 or q < 0:
        raise ValueError("p and q must be non-negative")
    if p < q:
        raise ValueError("require p >= q (swap arguments if needed)")
    if p + q == 0:
        raise ValueError("p + q must be at least 1")

    r = p + q - 1  # semisimple rank of A_{p+q-1}

    if r == 0:
        return compute_kgb(())

    cartan = lie_type(f"A{r}")
    sR_int, sCR_int, grading_offset, x0 = _su_params(p, q)

    W = WeylGroup(cartan)
    tc = TitsCoset(W, list(range(r)), grading_offset,
                   simple_roots_int=sR_int, simple_coroots_int=sCR_int)

    seed: TitsElt = (x0, _mat_id(r))
    return _compute_kgb_bfs(tc, seed, grading_offset)


# ---------------------------------------------------------------------------
# Pretty-printer
# ---------------------------------------------------------------------------

def print_kgb(kgb: KGB, base_grading: Optional[List[int]] = None) -> None:
    """
    Print a KGB in the same column format as atlas print_KGB.

    Columns
    -------
    x : length  [s0_status,...]  cross_s0 ... cayley_s0 ...  (fiber)#N  word^e

    ``(fiber)``  Z/2Z torus part of the TitsElt (same as Atlas fiber coordinate).
    ``#N``       tau-packet index (= twisted-involution class).  Atlas groups
                 these into coarser *Cartan classes*, so the ``#N`` values here
                 may differ from Atlas's ``#N`` or bare ``N`` labels.
    ``word^e``   reduced Weyl word of the BFS Tits element (1-indexed generators).
                 Atlas prints a different canonical form for the same involution
                 class, so these words typically do not match Atlas verbatim.

    The kgbsize, base grading, length, root status, cross actions, and Cayley
    transforms all match the atlas binary exactly (up to element renumbering
    within tau-packets, which varies between implementations).

    Parameters
    ----------
    kgb : KGB
        Any KGB object.  If produced by ``compute_kgb`` / ``su``, fiber and
        involution-word data are filled automatically from attached metadata.
    base_grading : list of int, optional
        Override the base grading shown in the header.  Defaults to the
        grading attached by ``compute_kgb`` (if present).
    """
    n = kgb.rank

    bg         = base_grading if base_grading is not None else getattr(kgb, '_base_grading', None)
    torus_parts = getattr(kgb, '_torus_parts', None)
    inv_words   = getattr(kgb, '_inv_words',   None)

    status_char = {
        RootStatus.ImaginaryCompact:    "c",
        RootStatus.ImaginaryNoncompact: "n",
        RootStatus.Real:                "r",
        RootStatus.Complex:             "C",
    }

    print(f"kgbsize: {kgb.size}")
    if bg is not None:
        print(f"Base grading: [{''.join(str(b) for b in bg)}].")

    idx_w = len(str(kgb.size - 1))

    for x in range(kgb.size):
        length  = kgb.length(x)
        inv_idx = kgb._involution_index(x)

        statuses = ",".join(status_char[kgb.status(s, x)] for s in range(n))
        crosses  = "  ".join(str(kgb.cross(s, x)) for s in range(n))
        cayleys  = "  ".join(
            "*" if kgb.cayley(s, x) == UNDEF_KGB else str(kgb.cayley(s, x))
            for s in range(n)
        )

        # Fiber coordinate
        if torus_parts is not None:
            t = torus_parts[x]
            fiber = "(" + ",".join(str(b) for b in t) + ")"
        else:
            fiber = ""

        # Twisted involution word in Atlas canonical format
        word_str = inv_words[inv_idx] if inv_words is not None else ""

        # Cartan class display: "#N" if this tau-packet is canonical for its
        # Cartan class, else " N" (space + number), matching Atlas var_print_KGB.
        cartan_class_x  = getattr(kgb, '_cartan_class_x',  None)
        is_canonical_inv = getattr(kgb, '_is_canonical_inv', None)
        if cartan_class_x is not None and is_canonical_inv is not None:
            cc = cartan_class_x[x]
            marker = '#' if is_canonical_inv[inv_idx] else ' '
            cc_str = f"{marker}{cc}"
        else:
            cc_str = f"#{inv_idx}"

        tail = f"{fiber}{cc_str} {word_str}".strip() if word_str else f"{fiber}{cc_str}"
        print(f"{x:{idx_w}d}:  {length}  [{statuses}]  {crosses}    {cayleys}  {tail}")


# ---------------------------------------------------------------------------
# Command-line demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    groups = [
        ("SU(2) compact",   su(2, 0)),
        ("SU(1,1)=SL(2,R)", su(1, 1)),
        ("SU(2,1)",          su(2, 1)),
        ("SU(2,2)",          su(2, 2)),
        ("SU(3,2)",          su(3, 2)),
    ]

    for name, kgb in groups:
        print(f"\n--- {name} ---")
        print_kgb(kgb)
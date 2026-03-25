"""
kgb.py — Python translation of sources/gkmod/kgb.cpp

Implements the KGB set: orbits of K on G/B for a real reductive group,
which parametrize the 'x-part' of standard representation parameters.

Class hierarchy mirrors the C++ original:
  KGBBase    — stores and exposes the graph (cross/Cayley/inverseCayley tables)
  GlobalKGB  — KGB for all real forms of an inner class simultaneously
  KGB        — KGB for a single real form (the main workhorse)

For standalone use and testing, KGB.from_tables() lets you build a KGB
from pre-computed tables without any Atlas infrastructure.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

# sentinel: equivalent to C++ ~0u / UndefKGB
UNDEF_KGB: int = 0xFFFF_FFFF


# ---------------------------------------------------------------------------
# Root status
# ---------------------------------------------------------------------------

class RootStatus(Enum):
    """
    Status of a simple root s at a KGB element x.

    Mirrors gradings::Status::Value in the C++ source.
    """
    Complex          = auto()   # root is complex (cross action changes involution)
    ImaginaryCompact = auto()   # imaginary compact (no Cayley, not a descent)
    ImaginaryNoncompact = auto()  # imaginary noncompact (Cayley defined, not a descent)
    Real             = auto()   # real root (inverse Cayley defined, always a descent)


# ---------------------------------------------------------------------------
# Per-element storage
# ---------------------------------------------------------------------------

@dataclass
class KGBFields:
    """
    Per (KGB element x, simple reflection s) data.

    Mirrors kgb::KGB_base::KGBfields in kgb.h.
    """
    cross_image: int = UNDEF_KGB
    cayley_image: int = UNDEF_KGB
    # inverseCayley can have 1 (type II) or 2 (type I) preimages
    inverse_cayley_image: Tuple[int, int] = field(
        default_factory=lambda: (UNDEF_KGB, UNDEF_KGB)
    )


@dataclass
class EltInfo:
    """
    Per KGB element data (not generator-specific).

    Mirrors kgb::KGB_base::EltInfo in kgb.h.
    """
    # status[s] and desc[s] are indexed by simple generator s
    status: List[RootStatus] = field(default_factory=list)
    desc: List[bool] = field(default_factory=list)   # True = s is a descent at x


# ---------------------------------------------------------------------------
# KGBBase
# ---------------------------------------------------------------------------

class KGBBase:
    """
    Base class providing read-only access to a constructed KGB set.

    Derived classes fill self.data, self.info, self.inv_nrs, self.inv_loc,
    and self.first_of_tau during construction.

    Mirrors kgb::KGB_base in kgb.h / kgb.cpp.
    """

    def __init__(self, rank: int) -> None:
        """
        Parameters
        ----------
        rank : semisimple rank = number of simple reflections.
        """
        self.rank: int = rank

        # data[s][x] : KGBFields for generator s, element x
        self.data: List[List[KGBFields]] = [[] for _ in range(rank)]

        # info[x] : EltInfo for element x
        self.info: List[EltInfo] = []

        # Involution bookkeeping
        # inv_nrs[local_idx] = global InvolutionNbr
        self.inv_nrs: List[int] = []
        # inv_loc[global_inv] = local_idx  (-1 if absent for this real form)
        self.inv_loc: List[int] = []
        # inv_lengths[local_idx] = involution length (# Cayley steps from fund. fiber)
        # In C++: ic.involution_table().length(inv_nr(x))
        self.inv_lengths: List[int] = []

        # first_of_tau[i] = index of first KGB element whose local involution
        # index is i;  first_of_tau has length numInvolutions + 1.
        self.first_of_tau: List[int] = []

    # ------------------------------------------------------------------
    # Size helpers
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of KGB elements."""
        return len(self.info)

    @property
    def num_involutions(self) -> int:
        """Number of distinct twisted involutions that appear."""
        return len(self.inv_nrs)

    # ------------------------------------------------------------------
    # Graph accessors (mirror public methods of KGB_base)
    # ------------------------------------------------------------------

    def cross(self, s: int, x: int) -> int:
        """Cross action of simple reflection s on KGB element x."""
        return self.data[s][x].cross_image

    def cross_word(self, word: List[int], x: int) -> int:
        """
        Cross action by a Weyl word (list of generator indices).
        Applied right-to-left, matching C++ convention.
        """
        for s in reversed(word):
            x = self.cross(s, x)
        return x

    def cross_word_left(self, word: List[int], x: int) -> int:
        """Cross action applied left-to-right."""
        for s in word:
            x = self.cross(s, x)
        return x

    def cayley(self, s: int, x: int) -> int:
        """
        Cayley transform by s.  Defined only when s is ImaginaryNoncompact at x.
        Returns UNDEF_KGB otherwise.
        """
        return self.data[s][x].cayley_image

    def inverse_cayley(self, s: int, x: int) -> Tuple[int, int]:
        """
        Inverse Cayley transform by s.  Defined only when s is Real at x.
        Returns a pair; the second component is UNDEF_KGB for type-II real roots.
        """
        return self.data[s][x].inverse_cayley_image

    def any_cayley(self, s: int, x: int) -> int:
        """
        Whichever Cayley is available: forward Cayley for imaginary noncompact,
        first inverse Cayley for real.  Returns UNDEF_KGB for compact/complex.
        """
        if self.is_descent(s, x):
            return self.inverse_cayley(s, x)[0]
        return self.cayley(s, x)

    # ------------------------------------------------------------------
    # Status / descent queries
    # ------------------------------------------------------------------

    def status(self, s: int, x: int) -> RootStatus:
        """Root status of generator s at KGB element x."""
        return self.info[x].status[s]

    def is_descent(self, s: int, x: int) -> bool:
        """True iff s is a descent at x (Real or Complex-descent)."""
        return self.info[x].desc[s]

    def is_ascent(self, s: int, x: int) -> bool:
        """
        True iff s is a strict ascent at x.
        ImaginaryCompact roots are neither ascents nor descents.
        """
        return (
            not self.is_descent(s, x)
            and self.info[x].status[s] != RootStatus.ImaginaryCompact
        )

    def is_complex(self, s: int, x: int) -> bool:
        return self.info[x].status[s] == RootStatus.Complex

    def is_imaginary_compact(self, s: int, x: int) -> bool:
        return self.info[x].status[s] == RootStatus.ImaginaryCompact

    def is_imaginary_noncompact(self, s: int, x: int) -> bool:
        return self.info[x].status[s] == RootStatus.ImaginaryNoncompact

    def is_real(self, s: int, x: int) -> bool:
        return self.info[x].status[s] == RootStatus.Real

    def descent_generators(self, x: int) -> List[int]:
        """List of simple generators that are descents at x."""
        return [s for s in range(self.rank) if self.is_descent(s, x)]

    def first_descent(self, x: int) -> Optional[int]:
        """First descent generator at x, or None if x is minimal."""
        for s in range(self.rank):
            if self.is_descent(s, x):
                return s
        return None

    # ------------------------------------------------------------------
    # Involution / Cartan bookkeeping
    # ------------------------------------------------------------------

    def inv_nr(self, x: int) -> int:
        """Global InvolutionNbr (index into inner-class involution table) for x."""
        return self.inv_nrs[self._involution_index(x)]

    def length(self, x: int) -> int:
        """
        KGB length of element x.

        In C++ this is ic.involution_table().length(inv_nr(x)) — the number of
        Cayley steps from the fundamental fiber, i.e. half the Weyl-group length
        of the underlying twisted involution.

        Uses self.inv_lengths if populated (set by from_tables); otherwise falls
        back to the local involution index (correct for rank-1 cases where length
        and local index always agree).
        """
        i = self._involution_index(x)
        if self.inv_lengths:
            return self.inv_lengths[i]
        return i

    def tau_packet(self, local_inv_idx: int) -> Tuple[int, int]:
        """
        Half-open range [first, last) of KGB elements sharing local involution
        index local_inv_idx.
        """
        return (self.first_of_tau[local_inv_idx],
                self.first_of_tau[local_inv_idx + 1])

    def tau_packet_of(self, x: int) -> Tuple[int, int]:
        """Tau-packet containing element x."""
        i = self._involution_index(x)
        return self.tau_packet(i)

    def packet_elements(self, x: int) -> List[int]:
        """List of all KGB elements in the same tau-packet as x."""
        lo, hi = self.tau_packet_of(x)
        return list(range(lo, hi))

    # ------------------------------------------------------------------
    # Bruhat order
    # ------------------------------------------------------------------

    def make_hasse(self) -> List[List[int]]:
        """
        Build the Hasse diagram of the Bruhat (closure) order on the KGB set.

        Returns hasse where hasse[x] is a sorted list of elements covered by x
        (i.e., elements directly below x in Bruhat order).

        Algorithm: Richardson–Springer, as in the C++ makeHasse() local function.
        """
        n = self.size
        hasse: List[List[int]] = [[] for _ in range(n)]

        for x in range(n):
            covered: set = set()

            s = self.first_descent(x)
            if s is None:
                continue   # x is Bruhat-minimal

            st = self.status(s, x)
            if st == RootStatus.Complex:
                sx = self.cross(s, x)
            else:
                # s is Real at x
                ic_pair = self.inverse_cayley(s, x)
                sx = ic_pair[0]
                if ic_pair[1] != UNDEF_KGB:          # type I: two preimages
                    covered.add(ic_pair[1])

            covered.add(sx)

            # Propagate through Hasse[sx]
            for z in hasse[sx]:
                z_st = self.status(s, z)
                if z_st == RootStatus.ImaginaryNoncompact:
                    cy = self.cayley(s, z)
                    if cy != UNDEF_KGB:
                        covered.add(cy)
                elif z_st == RootStatus.Complex and not self.is_descent(s, z):
                    covered.add(self.cross(s, z))

            hasse[x] = sorted(covered)

        return hasse

    # ------------------------------------------------------------------
    # Bruhat order (lazy, shared by KGB and GlobalKGB)
    # ------------------------------------------------------------------

    def bruhat_order(self) -> List[List[int]]:
        """
        Return the Hasse diagram of Bruhat order, computing it on first call.
        Stored on the instance; safe to call repeatedly.
        """
        if not hasattr(self, '_bruhat') or self._bruhat is None:
            self._bruhat: Optional[List[List[int]]] = self.make_hasse()
        return self._bruhat  # type: ignore[return-value]

    def bruhat_leq(self, x: int, y: int) -> bool:
        """
        Return True iff x <= y in Bruhat order (reflexive transitive closure
        of the Hasse diagram).
        """
        if x == y:
            return True
        hasse = self.bruhat_order()
        visited: set = set()
        stack = [y]
        while stack:
            curr = stack.pop()
            if curr == x:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            stack.extend(hasse[curr])
        return False

    # ------------------------------------------------------------------
    # Protected helpers (used by derived constructors)
    # ------------------------------------------------------------------

    def _involution_index(self, x: int) -> int:
        """
        Local involution index i such that first_of_tau[i] <= x < first_of_tau[i+1].

        Mirrors the private involution_index() in C++ KGB_base, using upper_bound.
        """
        # bisect_right gives upper_bound position; subtract 1
        return bisect.bisect_right(self.first_of_tau, x) - 1

    def _add_element(self) -> None:
        """Append a new (uninitialised) slot to info and data arrays."""
        self.info.append(EltInfo(
            status=[RootStatus.Complex] * self.rank,
            desc=[False] * self.rank,
        ))
        for s in range(self.rank):
            self.data[s].append(KGBFields())


# ---------------------------------------------------------------------------
# KGB  (single real form)
# ---------------------------------------------------------------------------

class KGB(KGBBase):
    """
    KGB set for a single real form.

    In production use this would be constructed from a RealReductiveGroup
    via the Tits group machinery.  For testing and standalone use, the class
    method from_tables() lets you supply pre-computed tables directly.

    Mirrors kgb::KGB in kgb.h / kgb.cpp.
    """

    def __init__(self, rank: int) -> None:
        super().__init__(rank)

    # ------------------------------------------------------------------
    # Factory: build from explicit tables
    # ------------------------------------------------------------------

    @classmethod
    def from_tables(
        cls,
        *,
        rank: int,
        cross_table: List[List[int]],           # cross_table[s][x]
        cayley_table: List[List[int]],          # cayley_table[s][x]
        status_table: List[List[RootStatus]],   # status_table[s][x]
        desc_table: List[List[bool]],           # desc_table[s][x]
        inv_nrs: List[int],                     # local involution ordering
        first_of_tau: List[int],                # tau-packet boundaries
        inv_lengths: Optional[List[int]] = None, # optional: length per local inv index
    ) -> "KGB":
        """
        Construct a KGB from pre-computed tables.

        Parameters
        ----------
        rank          : semisimple rank
        cross_table   : cross_table[s][x] = cross(s, x)
        cayley_table  : cayley_table[s][x] = cayley(s, x), UNDEF_KGB if absent
        status_table  : status_table[s][x] = RootStatus of generator s at x
        desc_table    : desc_table[s][x]   = True iff s is a descent at x
        inv_nrs       : global involution numbers in local generation order
        first_of_tau  : boundaries of tau-packets; len = num_involutions + 1
        inv_lengths   : involution lengths indexed by local involution index;
                        defaults to [0, 1, 2, ...] (correct for rank-1 cases)
        """
        size = len(cross_table[0]) if rank > 0 else len(first_of_tau) - 1
        kgb = cls(rank)

        # Allocate elements
        for _ in range(size):
            kgb._add_element()

        # Fill cross / cayley / status / desc from provided tables
        for s in range(rank):
            for x in range(size):
                kgb.data[s][x].cross_image  = cross_table[s][x]
                kgb.data[s][x].cayley_image = cayley_table[s][x]
                kgb.info[x].status[s]       = status_table[s][x]
                kgb.info[x].desc[s]         = desc_table[s][x]

        # Involution bookkeeping
        kgb.inv_nrs      = list(inv_nrs)
        kgb.first_of_tau = list(first_of_tau)
        kgb.inv_lengths  = list(inv_lengths) if inv_lengths is not None else []
        max_inv = max(inv_nrs) if inv_nrs else -1
        kgb.inv_loc = [-1] * (max_inv + 1)
        for local_i, global_n in enumerate(inv_nrs):
            kgb.inv_loc[global_n] = local_i

        # Derive inverse Cayley links from forward Cayley links
        # (mirrors the final loop in KGB::KGB in kgb.cpp)
        for x in range(size):
            for s in range(rank):
                c = kgb.data[s][x].cayley_image
                if c == UNDEF_KGB:
                    continue
                pair = kgb.data[s][c].inverse_cayley_image
                if pair[0] == UNDEF_KGB:
                    kgb.data[s][c].inverse_cayley_image = (x, pair[1])
                elif pair[1] == UNDEF_KGB:
                    kgb.data[s][c].inverse_cayley_image = (pair[0], x)

        return kgb



# ---------------------------------------------------------------------------
# Convenience builders for well-known small cases
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GlobalKGB  (all real forms of an inner class)
# ---------------------------------------------------------------------------

class GlobalKGB(KGBBase):
    """
    KGB incorporating all real forms of a given inner class simultaneously.

    In the C++ code this is constructed from an InnerClass using the
    GlobalTitsGroup machinery (BFS over twisted involutions, iterating
    over all square classes at the fundamental fiber).  Here we expose
    the same table-driven factory used by KGB for standalone / test use.

    Extra data held here beyond KGBBase:
      real_form_of[x]  — which real-form index each element belongs to
      torus_label[x]   — rational coweight fingerprint for element x
                         (mirrors KGB_elt_entry::fingerprint in kgb.h)

    Mirrors kgb::global_KGB in kgb.h / kgb.cpp.
    """

    def __init__(self, rank: int) -> None:
        super().__init__(rank)
        self.real_form_of: List[int] = []       # real form index per element
        self.torus_labels: List[tuple] = []     # rational fingerprint per element

    @classmethod
    def from_tables(
        cls,
        *,
        rank: int,
        cross_table: List[List[int]],
        cayley_table: List[List[int]],
        status_table: List[List[RootStatus]],
        desc_table: List[List[bool]],
        inv_nrs: List[int],
        first_of_tau: List[int],
        real_form_of: Optional[List[int]] = None,
        torus_labels: Optional[List[tuple]] = None,
        inv_lengths: Optional[List[int]] = None,
    ) -> "GlobalKGB":
        """
        Build a GlobalKGB from pre-computed tables.

        Parameters are the same as KGB.from_tables(), plus:
          real_form_of  : optional list mapping element index → real form index
          torus_labels  : optional list of rational fingerprint tuples per element
          inv_lengths   : involution lengths indexed by local involution index
        """
        size = len(cross_table[0]) if rank > 0 else len(first_of_tau) - 1
        gkgb = cls(rank)

        for _ in range(size):
            gkgb._add_element()

        for s in range(rank):
            for x in range(size):
                gkgb.data[s][x].cross_image  = cross_table[s][x]
                gkgb.data[s][x].cayley_image = cayley_table[s][x]
                gkgb.info[x].status[s]       = status_table[s][x]
                gkgb.info[x].desc[s]         = desc_table[s][x]

        gkgb.inv_nrs      = list(inv_nrs)
        gkgb.first_of_tau = list(first_of_tau)
        gkgb.inv_lengths  = list(inv_lengths) if inv_lengths is not None else []
        max_inv = max(inv_nrs) if inv_nrs else -1
        gkgb.inv_loc = [-1] * (max_inv + 1)
        for local_i, global_n in enumerate(inv_nrs):
            gkgb.inv_loc[global_n] = local_i

        # Derive inverse Cayley links from forward Cayley links
        for x in range(size):
            for s in range(rank):
                c = gkgb.data[s][x].cayley_image
                if c == UNDEF_KGB:
                    continue
                pair = gkgb.data[s][c].inverse_cayley_image
                if pair[0] == UNDEF_KGB:
                    gkgb.data[s][c].inverse_cayley_image = (x, pair[1])
                elif pair[1] == UNDEF_KGB:
                    gkgb.data[s][c].inverse_cayley_image = (pair[0], x)

        gkgb.real_form_of = list(real_form_of) if real_form_of else [0] * size
        gkgb.torus_labels = list(torus_labels) if torus_labels else [()] * size

        return gkgb

    def elements_for_real_form(self, rf: int) -> List[int]:
        """Return all element indices belonging to real form rf."""
        return [x for x, r in enumerate(self.real_form_of) if r == rf]

    def restrict_to_real_form(self, rf: int) -> KGB:
        """
        Extract the sub-KGB for a single real form rf as a KGB object.

        This is the inverse of GlobalKGB construction: given the global
        structure, produce the per-real-form KGB.  Mirrors the relationship
        between global_KGB and KGB in the C++ code.
        """
        elts = self.elements_for_real_form(rf)
        if not elts:
            raise ValueError(f"No elements for real form {rf}")

        # Build a mapping old_index → new_index
        remap = {old: new for new, old in enumerate(elts)}

        def remap_kgb(x: int) -> int:
            return remap[x] if x != UNDEF_KGB else UNDEF_KGB

        size = len(elts)

        def remap_or_self(x: int, xi: int, s: int) -> int:
            """
            Remap global element x to sub-KGB index, or to xi (the source element's
            own new index) if x falls outside this real form.  The latter happens
            for cross actions that move between real forms in the global KGB; within
            a single real form those cross actions are trivial (self-loops), which
            is correct since the real-form restriction breaks inter-form links.
            """
            if x == UNDEF_KGB:
                return UNDEF_KGB
            return remap.get(x, remap[elts[xi]])  # fall back to self-loop

        cross_t  = [[remap_or_self(self.cross(s, elts[i]), i, s)  for i in range(size)] for s in range(self.rank)]
        cayley_t = [[remap_kgb(self.cayley(s, elts[i]))           for i in range(size)] for s in range(self.rank)]
        status_t = [[self.status(s, elts[i])                       for i in range(size)] for s in range(self.rank)]
        desc_t   = [[self.is_descent(s, elts[i])                   for i in range(size)] for s in range(self.rank)]

        # Determine which involution indices appear for this real form
        seen_local_invs = sorted({self._involution_index(elts[i]) for i in range(size)})

        new_inv_nrs      = [self.inv_nrs[i] for i in seen_local_invs]
        new_inv_lengths  = ([self.inv_lengths[i] for i in seen_local_invs]
                            if self.inv_lengths else None)
        new_first_of_tau = [0]
        for li in seen_local_invs:
            lo, hi = self.tau_packet(li)
            count = sum(1 for x in range(lo, hi) if self.real_form_of[x] == rf)
            new_first_of_tau.append(new_first_of_tau[-1] + count)

        return KGB.from_tables(
            rank=self.rank,
            cross_table=cross_t,
            cayley_table=cayley_t,
            status_table=status_t,
            desc_table=desc_t,
            inv_nrs=new_inv_nrs,
            first_of_tau=new_first_of_tau,
            inv_lengths=new_inv_lengths,
        )


# ---------------------------------------------------------------------------
# Convenience builders for well-known small cases
# ---------------------------------------------------------------------------

def make_compact_a1() -> KGB:
    """
    KGB for the compact real form of A1 (i.e., SU(2)).

    One KGB element: the simple root is ImaginaryCompact.
    No Cayley transform, no Bruhat descent.

         x=0 : ImaginaryCompact, cross=0
    """
    return KGB.from_tables(
        rank=1,
        cross_table=[[0]],
        cayley_table=[[UNDEF_KGB]],
        status_table=[[RootStatus.ImaginaryCompact]],
        desc_table=[[False]],
        inv_nrs=[0],
        first_of_tau=[0, 1],
    )


def make_split_a1_adjoint() -> KGB:
    """
    KGB for the split (adjoint) real form of A1 (i.e., PSL(2,R) or SO(2,1)).

    Two KGB elements:
        x=0 : fundamental Cartan, simple root ImaginaryNoncompact
              cross=0,  cayley → x=1
        x=1 : split Cartan, simple root Real
              cross=1,  inverseCayley = (0, UNDEF_KGB)   [type II]
    """
    return KGB.from_tables(
        rank=1,
        cross_table=[[0, 1]],
        cayley_table=[[1, UNDEF_KGB]],
        status_table=[[RootStatus.ImaginaryNoncompact, RootStatus.Real]],
        desc_table=[[False, True]],
        inv_nrs=[0, 1],
        first_of_tau=[0, 1, 2],
    )


def make_split_a1_sc() -> KGB:
    """
    KGB for the split simply-connected form of A1 (i.e., SL(2,R)).

    Three KGB elements:
        x=0 : fundamental Cartan, root ImaginaryNoncompact, cross=1, cayley → x=2
        x=1 : fundamental Cartan, root ImaginaryNoncompact, cross=0, cayley → x=2
        x=2 : split Cartan, root Real, cross=2, inverseCayley=(0,1)  [type I]

    The two fundamental-Cartan elements are related by the cross action (they
    live in the same tau-packet and are swapped by s).
    """
    return KGB.from_tables(
        rank=1,
        cross_table=[[1, 0, 2]],
        cayley_table=[[2, 2, UNDEF_KGB]],
        status_table=[[
            RootStatus.ImaginaryNoncompact,
            RootStatus.ImaginaryNoncompact,
            RootStatus.Real,
        ]],
        desc_table=[[False, False, True]],
        inv_nrs=[0, 1],
        first_of_tau=[0, 2, 3],
    )


def make_a1_times_a1() -> KGB:
    """
    KGB for the split adjoint form of A1 × A1  (two orthogonal rank-1 factors).

    Four KGB elements in a diamond-shaped Bruhat poset:

        x=3  (fully split: both roots Real)
       /   \\
      x=1  x=2   (each split in one direction)
       \\   /
        x=0  (fundamental Cartan: both roots ImaginaryNoncompact)

    Tables (s0 = generator 0, s1 = generator 1):

    x   s0-status         s0-cross  s0-cayley   s1-status         s1-cross  s1-cayley
    0   ImagNoncompact    0         1           ImagNoncompact    0         2
    1   Real              1         –           ImagNoncompact    1         3
    2   ImagNoncompact    2         3           Real              2         –
    3   Real              3         –           Real              3         –

    Cross acts trivially here (each tau-packet has exactly one element).
    Inverse Cayley links are derived automatically from the forward ones.
    """
    INC  = RootStatus.ImaginaryNoncompact
    Real = RootStatus.Real
    U    = UNDEF_KGB

    return KGB.from_tables(
        rank=2,
        #                   x=0  x=1  x=2  x=3
        cross_table  =[[    0,   1,   2,   3],   # s0
                        [   0,   1,   2,   3]],  # s1
        cayley_table =[[    1,   U,   3,   U],   # s0: 0→1, 2→3
                        [   2,   3,   U,   U]],  # s1: 0→2, 1→3
        status_table =[[    INC, Real,INC, Real], # s0
                        [   INC, INC, Real,Real]],# s1
        desc_table   =[[    False,True, False,True],  # s0
                        [   False,False,True, True]], # s1
        inv_nrs      =[0, 1, 2, 3],      # identity, s0-inv, s1-inv, s0s1-inv
        first_of_tau =[0, 1, 2, 3, 4],  # one element per tau-packet
        # Involution lengths: e→0, s0→1, s1→1, s0s1→2
        # (two involutions share length 1, so local index != length)
        inv_lengths  =[0, 1, 1, 2],
    )


def make_global_a1() -> GlobalKGB:
    """
    GlobalKGB for the inner class of type A1 covering BOTH real forms:
      real form 0 = compact SU(2)      → element x=0 only
      real form 1 = split PSL(2,R)     → elements x=1, x=2

    Total 3 elements:
      x=0: fundamental fiber, real_form=0, imaginary compact (SU(2) orbit)
      x=1: fundamental fiber, real_form=1, imaginary noncompact
      x=2: split Cartan,      real_form=1, real

    Cross action at the fundamental fiber (two elements x=0 and x=1):
      cross(s=0, x=0) = x=1   (swaps the two fundamental-fiber elements)
      cross(s=0, x=1) = x=0
      cross(s=0, x=2) = x=2   (only element in split-Cartan packet)

    Cayley: x=1 → x=2  (imaginary noncompact at fundamental fiber)
    """
    IC   = RootStatus.ImaginaryCompact
    INC  = RootStatus.ImaginaryNoncompact
    Real = RootStatus.Real
    U    = UNDEF_KGB

    return GlobalKGB.from_tables(
        rank=1,
        #                    x=0  x=1  x=2
        cross_table  =[[     1,   0,   2]],
        cayley_table =[[     U,   2,   U]],
        status_table =[[     IC,  INC, Real]],
        desc_table   =[[     False, False, True]],
        inv_nrs      =[0, 1],
        first_of_tau =[0, 2, 3],
        real_form_of =[0, 1, 1],
        torus_labels =[(0,), (1,), (1,)],
    )


def make_su21() -> KGB:
    """
    KGB for su(2,1) — the quasisplit real form of type A2, rank 2.

    Six KGB elements.  This is the first example with Complex-status roots,
    which appear when the two simple roots are connected in the Dynkin diagram.

    Verified against: atlas> set G=SU(2,1); set G=real_form(G.inner_class,1); print_KGB(G)

    Atlas output (columns: x length [s0,s1] cross_s0 cross_s1 cayley_s0 cayley_s1):
        0:  0  [n,n]   1  2    4  3
        1:  0  [n,c]   0  1    4  *
        2:  0  [c,n]   2  0    *  3
        3:  1  [C,r]   5  3    *  *
        4:  1  [r,C]   4  5    *  *
        5:  2  [C,C]   3  4    *  *

    Tau-packets (grouped by twisted involution):
        inv 0 (e):     x = 0, 1, 2   (fundamental fiber, length 0)
        inv 1 (2^e):   x = 3          (length 1)
        inv 2 (1^e):   x = 4          (length 1)
        inv 3 (1x2^e): x = 5          (length 2)

    Root statuses:
        n = ImaginaryNoncompact   c = ImaginaryCompact
        r = Real                  C = Complex

    Complex descent rule: cross(s, x) lands in a lower tau-packet ⟹ descent.
        x=3 s0=C: cross→5 (length 2 > 1) → ascent
        x=4 s1=C: cross→5 (length 2 > 1) → ascent
        x=5 s0=C: cross→3 (length 1 < 2) → descent
        x=5 s1=C: cross→4 (length 1 < 2) → descent

    Inverse Cayley links (derived from forward Cayley, both type I):
        inverseCayley(s0, x=4) = (0, 1)
        inverseCayley(s1, x=3) = (0, 2)
    """
    IC   = RootStatus.ImaginaryCompact
    INC  = RootStatus.ImaginaryNoncompact
    Cplx = RootStatus.Complex
    Real = RootStatus.Real
    U    = UNDEF_KGB

    return KGB.from_tables(
        rank=2,
        #                      x=0  x=1  x=2  x=3  x=4  x=5
        cross_table  = [[       1,   0,   2,   5,   4,   3],   # s0
                         [      2,   1,   0,   3,   5,   4]],  # s1
        cayley_table = [[       4,   4,   U,   U,   U,   U],   # s0
                         [      3,   U,   3,   U,   U,   U]],  # s1
        status_table = [[       INC, INC, IC,  Cplx,Real,Cplx],  # s0
                         [      INC, IC,  INC, Real,Cplx,Cplx]], # s1
        desc_table   = [[       False,False,False,False,True, True],  # s0
                         [      False,False,False,True, False,True]], # s1
        inv_nrs      = [0, 1, 2, 3],
        first_of_tau = [0, 3, 4, 5, 6],
        inv_lengths  = [0, 1, 1, 2],
    )
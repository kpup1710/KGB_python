"""
test_kgb.py — Unit tests for kgb.py

Tests are grouped into:
  1. TestKGBCompactA1   — compact SU(2): 1 element, imaginary compact root
  2. TestKGBSplitA1Adj  — split PSL(2,R): 2 elements, type-II Cayley
  3. TestKGBSplitA1SC   — split SL(2,R):  3 elements, type-I Cayley
  4. TestKGBStructural  — algebraic invariants that must hold for any KGB
  5. TestBruhatOrder    — Bruhat / Hasse diagram correctness
  6. TestTauPackets     — tau-packet boundaries and membership
  7. TestEdgeCases      — boundary conditions (rank-0, single element, etc.)

Run with:
    python -m pytest test_kgb.py -v
or:
    python test_kgb.py
"""

import unittest

from kgb import (
    UNDEF_KGB,
    KGB,
    KGBBase,
    GlobalKGB,
    RootStatus,
    make_compact_a1,
    make_split_a1_adjoint,
    make_split_a1_sc,
    make_a1_times_a1,
    make_global_a1,
    make_su21,
)
from kgb_compute import su


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def transitive_below(kgb: KGB, y: int) -> set:
    """All x with x < y in Bruhat order (strict)."""
    hasse = kgb.bruhat_order()
    visited: set = set()
    stack = list(hasse[y])
    while stack:
        x = stack.pop()
        if x in visited:
            continue
        visited.add(x)
        stack.extend(hasse[x])
    return visited


# ---------------------------------------------------------------------------
# 1. Compact A1 — SU(2)
# ---------------------------------------------------------------------------

class TestKGBCompactA1(unittest.TestCase):
    """KGB for the compact real form of A1: a single ImaginaryCompact element."""

    def setUp(self):
        self.kgb = make_compact_a1()

    def test_size(self):
        self.assertEqual(self.kgb.size, 1)

    def test_rank(self):
        self.assertEqual(self.kgb.rank, 1)

    def test_num_involutions(self):
        self.assertEqual(self.kgb.num_involutions, 1)

    def test_cross_is_identity(self):
        # ImaginaryCompact root: cross action stays at same element
        self.assertEqual(self.kgb.cross(0, 0), 0)

    def test_cayley_undefined(self):
        # No Cayley transform for compact imaginary root
        self.assertEqual(self.kgb.cayley(0, 0), UNDEF_KGB)

    def test_inverse_cayley_undefined(self):
        self.assertEqual(self.kgb.inverse_cayley(0, 0), (UNDEF_KGB, UNDEF_KGB))

    def test_status_imaginary_compact(self):
        self.assertEqual(self.kgb.status(0, 0), RootStatus.ImaginaryCompact)

    def test_not_a_descent(self):
        self.assertFalse(self.kgb.is_descent(0, 0))

    def test_not_an_ascent(self):
        # ImaginaryCompact is neither ascent nor descent
        self.assertFalse(self.kgb.is_ascent(0, 0))

    def test_tau_packet(self):
        lo, hi = self.kgb.tau_packet(0)
        self.assertEqual(lo, 0)
        self.assertEqual(hi, 1)

    def test_tau_packet_of_x(self):
        self.assertEqual(self.kgb.tau_packet_of(0), (0, 1))

    def test_length(self):
        self.assertEqual(self.kgb.length(0), 0)

    def test_bruhat_order_minimal(self):
        hasse = self.kgb.bruhat_order()
        self.assertEqual(len(hasse), 1)
        self.assertEqual(hasse[0], [])   # no elements below

    def test_bruhat_leq_reflexive(self):
        self.assertTrue(self.kgb.bruhat_leq(0, 0))

    def test_descent_generators_empty(self):
        self.assertEqual(self.kgb.descent_generators(0), [])


# ---------------------------------------------------------------------------
# 2. Split A1 adjoint — PSL(2,R)
# ---------------------------------------------------------------------------

class TestKGBSplitA1Adj(unittest.TestCase):
    """
    KGB for the split adjoint form of A1: 2 elements.
        x=0: fundamental Cartan, ImaginaryNoncompact
        x=1: split Cartan, Real  (type-II inverse Cayley)
    """

    def setUp(self):
        self.kgb = make_split_a1_adjoint()

    def test_size(self):
        self.assertEqual(self.kgb.size, 2)

    def test_num_involutions(self):
        self.assertEqual(self.kgb.num_involutions, 2)

    # --- element x=0 ---

    def test_x0_status(self):
        self.assertEqual(self.kgb.status(0, 0), RootStatus.ImaginaryNoncompact)

    def test_x0_cross_is_fixed(self):
        # Only one element in tau-packet at fundamental Cartan: cross fixes x=0
        self.assertEqual(self.kgb.cross(0, 0), 0)

    def test_x0_cayley_to_x1(self):
        self.assertEqual(self.kgb.cayley(0, 0), 1)

    def test_x0_not_a_descent(self):
        self.assertFalse(self.kgb.is_descent(0, 0))

    def test_x0_is_ascent(self):
        self.assertTrue(self.kgb.is_ascent(0, 0))

    def test_x0_length(self):
        self.assertEqual(self.kgb.length(0), 0)

    # --- element x=1 ---

    def test_x1_status(self):
        self.assertEqual(self.kgb.status(0, 1), RootStatus.Real)

    def test_x1_cross_fixed(self):
        # Only one element in split Cartan tau-packet
        self.assertEqual(self.kgb.cross(0, 1), 1)

    def test_x1_no_forward_cayley(self):
        self.assertEqual(self.kgb.cayley(0, 1), UNDEF_KGB)

    def test_x1_is_descent(self):
        self.assertTrue(self.kgb.is_descent(0, 1))

    def test_x1_length(self):
        self.assertEqual(self.kgb.length(1), 1)

    # --- inverse Cayley (type II: one preimage) ---

    def test_x1_inverse_cayley_type_ii(self):
        first, second = self.kgb.inverse_cayley(0, 1)
        self.assertEqual(first, 0)
        self.assertEqual(second, UNDEF_KGB)   # type II: only one preimage

    def test_any_cayley_from_imaginary(self):
        # any_cayley on imaginary noncompact = forward Cayley
        self.assertEqual(self.kgb.any_cayley(0, 0), 1)

    def test_any_cayley_from_real(self):
        # any_cayley on real = first inverse Cayley
        self.assertEqual(self.kgb.any_cayley(0, 1), 0)

    # --- tau packets ---

    def test_tau_packets(self):
        # fundamental Cartan: just x=0
        self.assertEqual(self.kgb.tau_packet(0), (0, 1))
        # split Cartan: just x=1
        self.assertEqual(self.kgb.tau_packet(1), (1, 2))

    # --- Bruhat order ---

    def test_bruhat_hasse(self):
        hasse = self.kgb.bruhat_order()
        self.assertEqual(hasse[0], [])   # x=0 is minimal
        self.assertEqual(hasse[1], [0])  # x=1 covers x=0

    def test_bruhat_leq(self):
        self.assertTrue(self.kgb.bruhat_leq(0, 1))
        self.assertFalse(self.kgb.bruhat_leq(1, 0))

    def test_bruhat_leq_reflexive(self):
        self.assertTrue(self.kgb.bruhat_leq(0, 0))
        self.assertTrue(self.kgb.bruhat_leq(1, 1))


# ---------------------------------------------------------------------------
# 3. Split A1 simply-connected — SL(2,R)
# ---------------------------------------------------------------------------

class TestKGBSplitA1SC(unittest.TestCase):
    """
    KGB for the split simply-connected form of A1: 3 elements.
        x=0: fundamental Cartan, ImaginaryNoncompact, cross→x=1, cayley→x=2
        x=1: fundamental Cartan, ImaginaryNoncompact, cross→x=0, cayley→x=2
        x=2: split Cartan, Real, inverseCayley=(0,1)  [type I: two preimages]
    """

    def setUp(self):
        self.kgb = make_split_a1_sc()

    def test_size(self):
        self.assertEqual(self.kgb.size, 3)

    def test_num_involutions(self):
        self.assertEqual(self.kgb.num_involutions, 2)

    # --- x=0 ---

    def test_x0_status(self):
        self.assertEqual(self.kgb.status(0, 0), RootStatus.ImaginaryNoncompact)

    def test_x0_cross(self):
        self.assertEqual(self.kgb.cross(0, 0), 1)

    def test_x0_cayley(self):
        self.assertEqual(self.kgb.cayley(0, 0), 2)

    def test_x0_length(self):
        self.assertEqual(self.kgb.length(0), 0)

    # --- x=1 ---

    def test_x1_status(self):
        self.assertEqual(self.kgb.status(0, 1), RootStatus.ImaginaryNoncompact)

    def test_x1_cross(self):
        self.assertEqual(self.kgb.cross(0, 1), 0)

    def test_x1_cayley(self):
        self.assertEqual(self.kgb.cayley(0, 1), 2)

    def test_x1_length(self):
        self.assertEqual(self.kgb.length(1), 0)

    # --- x=2 ---

    def test_x2_status(self):
        self.assertEqual(self.kgb.status(0, 2), RootStatus.Real)

    def test_x2_cross_fixed(self):
        # Only one element in split Cartan tau-packet
        self.assertEqual(self.kgb.cross(0, 2), 2)

    def test_x2_no_forward_cayley(self):
        self.assertEqual(self.kgb.cayley(0, 2), UNDEF_KGB)

    def test_x2_is_descent(self):
        self.assertTrue(self.kgb.is_descent(0, 2))

    def test_x2_length(self):
        self.assertEqual(self.kgb.length(2), 1)

    # --- inverse Cayley type I: two preimages ---

    def test_x2_inverse_cayley_type_i(self):
        first, second = self.kgb.inverse_cayley(0, 2)
        # Both preimages must be x=0 and x=1 (order may vary)
        self.assertIn(first,  {0, 1})
        self.assertIn(second, {0, 1})
        self.assertNotEqual(first, second)

    # --- tau packets ---

    def test_tau_packet_fundamental(self):
        # Both x=0 and x=1 are in the fundamental fiber
        lo, hi = self.kgb.tau_packet(0)
        self.assertEqual(lo, 0)
        self.assertEqual(hi, 2)
        self.assertIn(0, range(lo, hi))
        self.assertIn(1, range(lo, hi))

    def test_tau_packet_split(self):
        lo, hi = self.kgb.tau_packet(1)
        self.assertEqual(lo, 2)
        self.assertEqual(hi, 3)

    def test_packet_elements_x0(self):
        self.assertEqual(set(self.kgb.packet_elements(0)), {0, 1})

    def test_packet_elements_x2(self):
        self.assertEqual(self.kgb.packet_elements(2), [2])

    # --- Bruhat order ---

    def test_bruhat_hasse(self):
        hasse = self.kgb.bruhat_order()
        self.assertEqual(hasse[0], [])
        self.assertEqual(hasse[1], [])
        self.assertIn(0, hasse[2])
        self.assertIn(1, hasse[2])

    def test_bruhat_x2_above_x0(self):
        self.assertTrue(self.kgb.bruhat_leq(0, 2))

    def test_bruhat_x2_above_x1(self):
        self.assertTrue(self.kgb.bruhat_leq(1, 2))

    def test_bruhat_x0_not_above_x1(self):
        # x=0 and x=1 are incomparable (same tau-packet)
        self.assertFalse(self.kgb.bruhat_leq(0, 1))
        self.assertFalse(self.kgb.bruhat_leq(1, 0))


# ---------------------------------------------------------------------------
# 4. Structural invariants (apply to every KGB)
# ---------------------------------------------------------------------------

class TestKGBStructural(unittest.TestCase):
    """
    Algebraic invariants that every valid KGB must satisfy.
    Tested against all three sample KGBs.
    """

    def _all_kgbs(self):
        return [
            make_compact_a1(),
            make_split_a1_adjoint(),
            make_split_a1_sc(),
        ]

    # --- Cross action is an involution ---

    def test_cross_involution(self):
        """cross(s, cross(s, x)) == x for all s, x."""
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    self.assertEqual(
                        kgb.cross(s, kgb.cross(s, x)), x,
                        msg=f"cross not involutive at s={s}, x={x}"
                    )

    # --- Cayley / inverse-Cayley consistency ---

    def test_cayley_inverse_cayley_consistency(self):
        """If cayley(s, x) = y then x ∈ inverse_cayley(s, y)."""
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    y = kgb.cayley(s, x)
                    if y == UNDEF_KGB:
                        continue
                    pair = kgb.inverse_cayley(s, y)
                    self.assertIn(
                        x, pair,
                        msg=f"cayley({s},{x})={y} but {x} not in inverse_cayley({s},{y})={pair}"
                    )

    def test_inverse_cayley_defined_only_for_real(self):
        """inverse_cayley is non-trivial only when the root is Real."""
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    pair = kgb.inverse_cayley(s, x)
                    has_preimage = pair[0] != UNDEF_KGB
                    if has_preimage:
                        self.assertEqual(
                            kgb.status(s, x), RootStatus.Real,
                            msg=f"inverse_cayley defined at s={s}, x={x} but root is not Real"
                        )

    def test_cayley_defined_only_for_imaginary_noncompact(self):
        """Forward Cayley is non-trivial only when the root is ImaginaryNoncompact."""
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    c = kgb.cayley(s, x)
                    if c != UNDEF_KGB:
                        self.assertEqual(
                            kgb.status(s, x), RootStatus.ImaginaryNoncompact,
                            msg=f"cayley defined at s={s}, x={x} but root is not ImaginaryNoncompact"
                        )

    # --- Real roots are always descents ---

    def test_real_implies_descent(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    if kgb.status(s, x) == RootStatus.Real:
                        self.assertTrue(
                            kgb.is_descent(s, x),
                            msg=f"Real root s={s} not a descent at x={x}"
                        )

    # --- Imaginary roots are never descents ---

    def test_imaginary_never_descent(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    st = kgb.status(s, x)
                    if st in (RootStatus.ImaginaryCompact,
                               RootStatus.ImaginaryNoncompact):
                        self.assertFalse(
                            kgb.is_descent(s, x),
                            msg=f"Imaginary root s={s} is a descent at x={x}"
                        )

    # --- ImaginaryCompact is neither ascent nor descent ---

    def test_imaginary_compact_neither(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    if kgb.status(s, x) == RootStatus.ImaginaryCompact:
                        self.assertFalse(kgb.is_descent(s, x))
                        self.assertFalse(kgb.is_ascent(s, x))

    # --- Cross images are valid KGB elements ---

    def test_cross_images_valid(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    c = kgb.cross(s, x)
                    self.assertGreaterEqual(c, 0)
                    self.assertLess(c, kgb.size)

    # --- Cayley images are valid or UNDEF ---

    def test_cayley_images_valid(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    c = kgb.cayley(s, x)
                    if c != UNDEF_KGB:
                        self.assertLess(c, kgb.size)

    # --- Cayley increases length ---

    def test_cayley_increases_length(self):
        """length(cayley(s,x)) > length(x) when Cayley is defined."""
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    y = kgb.cayley(s, x)
                    if y != UNDEF_KGB:
                        self.assertGreater(
                            kgb.length(y), kgb.length(x),
                            msg=f"cayley({s},{x})={y}: length not increasing"
                        )

    # --- Cross preserves tau-packet ---

    def test_cross_preserves_involution_for_imaginary(self):
        """
        For imaginary roots the twisted involution is unchanged by cross action,
        so the cross image stays in the same tau-packet.
        """
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    st = kgb.status(s, x)
                    if st in (RootStatus.ImaginaryCompact,
                               RootStatus.ImaginaryNoncompact):
                        cx = kgb.cross(s, x)
                        self.assertEqual(
                            kgb._involution_index(cx),
                            kgb._involution_index(x),
                            msg=f"cross({s},{x})={cx} left tau-packet for imaginary root"
                        )

    # --- first_of_tau is sorted and covers all elements ---

    def test_first_of_tau_sorted(self):
        for kgb in self._all_kgbs():
            fot = kgb.first_of_tau
            self.assertEqual(fot, sorted(fot))
            self.assertEqual(fot[0], 0)
            self.assertEqual(fot[-1], kgb.size)

    # --- _involution_index round-trips correctly ---

    def test_involution_index_round_trip(self):
        for kgb in self._all_kgbs():
            for x in range(kgb.size):
                i = kgb._involution_index(x)
                lo, hi = kgb.tau_packet(i)
                self.assertGreaterEqual(x, lo)
                self.assertLess(x, hi)

    # --- every tau-packet is non-empty ---

    def test_tau_packets_nonempty(self):
        for kgb in self._all_kgbs():
            for i in range(kgb.num_involutions):
                lo, hi = kgb.tau_packet(i)
                self.assertLess(lo, hi, msg=f"tau-packet {i} is empty")


# ---------------------------------------------------------------------------
# 5. Bruhat order properties
# ---------------------------------------------------------------------------

class TestBruhatOrder(unittest.TestCase):
    """Properties the Bruhat order must satisfy on any KGB."""

    def _check_bruhat_properties(self, kgb: KGB):
        hasse = kgb.bruhat_order()
        n = kgb.size

        # Hasse diagram has correct size
        self.assertEqual(len(hasse), n)

        for x in range(n):
            # Sorted
            self.assertEqual(hasse[x], sorted(hasse[x]))

            # No self-loops
            self.assertNotIn(x, hasse[x])

            for y in hasse[x]:
                # y is a valid element
                self.assertLess(y, n)

                # Covered element has strictly smaller length
                self.assertLess(
                    kgb.length(y), kgb.length(x),
                    msg=f"hasse[{x}] contains {y} but length not decreasing"
                )

    def test_compact_a1_bruhat(self):
        self._check_bruhat_properties(make_compact_a1())

    def test_split_a1_adj_bruhat(self):
        self._check_bruhat_properties(make_split_a1_adjoint())

    def test_split_a1_sc_bruhat(self):
        self._check_bruhat_properties(make_split_a1_sc())

    def test_bruhat_leq_reflexive_all(self):
        for kgb in [make_compact_a1(), make_split_a1_adjoint(), make_split_a1_sc()]:
            for x in range(kgb.size):
                self.assertTrue(kgb.bruhat_leq(x, x))

    def test_bruhat_antisymmetric(self):
        """If x <= y and y <= x then x == y."""
        for kgb in [make_split_a1_adjoint(), make_split_a1_sc()]:
            for x in range(kgb.size):
                for y in range(kgb.size):
                    if kgb.bruhat_leq(x, y) and kgb.bruhat_leq(y, x):
                        self.assertEqual(x, y)

    def test_bruhat_transitive(self):
        """If x <= y and y <= z then x <= z."""
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            for y in range(kgb.size):
                for z in range(kgb.size):
                    if kgb.bruhat_leq(x, y) and kgb.bruhat_leq(y, z):
                        self.assertTrue(kgb.bruhat_leq(x, z))

    def test_bruhat_minimal_elements(self):
        """Elements in the fundamental fiber (length 0) are Bruhat-minimal."""
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            if kgb.length(x) == 0:
                self.assertEqual(kgb.bruhat_order()[x], [])

    def test_cayley_image_bruhat_above(self):
        """If cayley(s,x)=y then x < y in Bruhat order."""
        for kgb in [make_split_a1_adjoint(), make_split_a1_sc()]:
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    y = kgb.cayley(s, x)
                    if y != UNDEF_KGB:
                        self.assertTrue(kgb.bruhat_leq(x, y))
                        self.assertFalse(kgb.bruhat_leq(y, x))


# ---------------------------------------------------------------------------
# 6. Tau-packet tests
# ---------------------------------------------------------------------------

class TestTauPackets(unittest.TestCase):
    """Tau-packet structure and membership."""

    def test_every_element_in_exactly_one_packet(self):
        """Each KGB element belongs to exactly one tau-packet."""
        for kgb in [make_compact_a1(), make_split_a1_adjoint(), make_split_a1_sc()]:
            covered = []
            for i in range(kgb.num_involutions):
                lo, hi = kgb.tau_packet(i)
                covered.extend(range(lo, hi))
            self.assertEqual(sorted(covered), list(range(kgb.size)))

    def test_packet_elements_match_tau_packet(self):
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            lo, hi = kgb.tau_packet_of(x)
            self.assertEqual(kgb.packet_elements(x), list(range(lo, hi)))

    def test_cross_within_packet_for_imaginary(self):
        """cross(s,x) stays in x's tau-packet for imaginary root s."""
        kgb = make_split_a1_sc()
        for s in range(kgb.rank):
            for x in range(kgb.size):
                if kgb.status(s, x) in (RootStatus.ImaginaryCompact,
                                         RootStatus.ImaginaryNoncompact):
                    cx = kgb.cross(s, x)
                    self.assertEqual(kgb.tau_packet_of(cx), kgb.tau_packet_of(x))

    def test_cayley_crosses_packets(self):
        """Cayley transform moves to a different (higher) tau-packet."""
        kgb = make_split_a1_sc()
        for s in range(kgb.rank):
            for x in range(kgb.size):
                y = kgb.cayley(s, x)
                if y != UNDEF_KGB:
                    self.assertNotEqual(kgb.tau_packet_of(x), kgb.tau_packet_of(y))
                    self.assertGreater(kgb.length(y), kgb.length(x))


# ---------------------------------------------------------------------------
# 7. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):
    """Boundary conditions."""

    def test_from_tables_empty_kgb(self):
        """Rank 0 KGB with one trivial element."""
        kgb = KGB.from_tables(
            rank=0,
            cross_table=[],
            cayley_table=[],
            status_table=[],
            desc_table=[],
            inv_nrs=[0],
            first_of_tau=[0, 1],
        )
        self.assertEqual(kgb.size, 1)
        self.assertEqual(kgb.rank, 0)
        self.assertEqual(kgb.length(0), 0)
        hasse = kgb.bruhat_order()
        self.assertEqual(hasse[0], [])

    def test_cross_word_empty(self):
        """cross_word with empty list is identity."""
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            self.assertEqual(kgb.cross_word([], x), x)

    def test_cross_word_double_reflection(self):
        """cross_word([s, s], x) == x (since cross is an involution)."""
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            self.assertEqual(kgb.cross_word([0, 0], x), x)

    def test_bruhat_leq_single_element(self):
        kgb = make_compact_a1()
        self.assertTrue(kgb.bruhat_leq(0, 0))

    def test_descent_generators_real(self):
        kgb = make_split_a1_adjoint()
        # x=1 is Real: should have s=0 as a descent
        self.assertEqual(kgb.descent_generators(1), [0])

    def test_descent_generators_imaginary_noncompact(self):
        kgb = make_split_a1_adjoint()
        # x=0 is ImaginaryNoncompact: no descents
        self.assertEqual(kgb.descent_generators(0), [])

    def test_any_cayley_imaginary_compact_returns_undef(self):
        kgb = make_compact_a1()
        # ImaginaryCompact has no Cayley, so any_cayley returns UNDEF
        result = kgb.any_cayley(0, 0)
        self.assertEqual(result, UNDEF_KGB)

    def test_inv_nr_matches_inv_nrs(self):
        kgb = make_split_a1_sc()
        for x in range(kgb.size):
            i = kgb._involution_index(x)
            self.assertEqual(kgb.inv_nr(x), kgb.inv_nrs[i])

    def test_first_of_tau_length(self):
        """first_of_tau has exactly num_involutions + 1 entries."""
        for kgb in [make_compact_a1(), make_split_a1_adjoint(), make_split_a1_sc()]:
            self.assertEqual(
                len(kgb.first_of_tau),
                kgb.num_involutions + 1
            )

    def test_bruhat_order_cached(self):
        """bruhat_order() returns the same object on repeated calls."""
        kgb = make_split_a1_sc()
        h1 = kgb.bruhat_order()
        h2 = kgb.bruhat_order()
        self.assertIs(h1, h2)


# ---------------------------------------------------------------------------
# 8. Rank-2 KGB — A1 × A1 (diamond Bruhat poset)
# ---------------------------------------------------------------------------

class TestKGBRank2A1xA1(unittest.TestCase):
    """
    KGB for the split adjoint form of A1 × A1.

    Bruhat poset (diamond):
        x=3
       /   \\
      x=1  x=2
       \\   /
        x=0
    """

    def setUp(self):
        self.kgb = make_a1_times_a1()

    def test_size(self):
        self.assertEqual(self.kgb.size, 4)

    def test_rank(self):
        self.assertEqual(self.kgb.rank, 2)

    def test_num_involutions(self):
        self.assertEqual(self.kgb.num_involutions, 4)

    # --- statuses ---

    def test_statuses_x0(self):
        self.assertEqual(self.kgb.status(0, 0), RootStatus.ImaginaryNoncompact)
        self.assertEqual(self.kgb.status(1, 0), RootStatus.ImaginaryNoncompact)

    def test_statuses_x1(self):
        self.assertEqual(self.kgb.status(0, 1), RootStatus.Real)
        self.assertEqual(self.kgb.status(1, 1), RootStatus.ImaginaryNoncompact)

    def test_statuses_x2(self):
        self.assertEqual(self.kgb.status(0, 2), RootStatus.ImaginaryNoncompact)
        self.assertEqual(self.kgb.status(1, 2), RootStatus.Real)

    def test_statuses_x3(self):
        self.assertEqual(self.kgb.status(0, 3), RootStatus.Real)
        self.assertEqual(self.kgb.status(1, 3), RootStatus.Real)

    # --- cross (trivial: each tau-packet has one element) ---

    def test_cross_all_fixed(self):
        for s in range(2):
            for x in range(4):
                self.assertEqual(self.kgb.cross(s, x), x)

    # --- Cayley ---

    def test_cayley_s0(self):
        self.assertEqual(self.kgb.cayley(0, 0), 1)   # x0 → x1 via s0
        self.assertEqual(self.kgb.cayley(0, 1), UNDEF_KGB)
        self.assertEqual(self.kgb.cayley(0, 2), 3)   # x2 → x3 via s0
        self.assertEqual(self.kgb.cayley(0, 3), UNDEF_KGB)

    def test_cayley_s1(self):
        self.assertEqual(self.kgb.cayley(1, 0), 2)   # x0 → x2 via s1
        self.assertEqual(self.kgb.cayley(1, 1), 3)   # x1 → x3 via s1
        self.assertEqual(self.kgb.cayley(1, 2), UNDEF_KGB)
        self.assertEqual(self.kgb.cayley(1, 3), UNDEF_KGB)

    # --- inverse Cayley (all type II: one preimage) ---

    def test_inverse_cayley_x1_from_x0(self):
        first, second = self.kgb.inverse_cayley(0, 1)
        self.assertEqual(first, 0)
        self.assertEqual(second, UNDEF_KGB)

    def test_inverse_cayley_x2_from_x0(self):
        first, second = self.kgb.inverse_cayley(1, 2)
        self.assertEqual(first, 0)
        self.assertEqual(second, UNDEF_KGB)

    def test_inverse_cayley_x3_from_x2_via_s0(self):
        first, second = self.kgb.inverse_cayley(0, 3)
        self.assertEqual(first, 2)
        self.assertEqual(second, UNDEF_KGB)

    def test_inverse_cayley_x3_from_x1_via_s1(self):
        first, second = self.kgb.inverse_cayley(1, 3)
        self.assertEqual(first, 1)
        self.assertEqual(second, UNDEF_KGB)

    # --- descent generators ---

    def test_descent_generators_x0(self):
        self.assertEqual(self.kgb.descent_generators(0), [])

    def test_descent_generators_x1(self):
        self.assertEqual(self.kgb.descent_generators(1), [0])

    def test_descent_generators_x2(self):
        self.assertEqual(self.kgb.descent_generators(2), [1])

    def test_descent_generators_x3(self):
        self.assertEqual(self.kgb.descent_generators(3), [0, 1])

    # --- lengths ---

    def test_lengths(self):
        self.assertEqual(self.kgb.length(0), 0)
        self.assertEqual(self.kgb.length(1), 1)
        self.assertEqual(self.kgb.length(2), 1)
        self.assertEqual(self.kgb.length(3), 2)

    # --- Bruhat order (diamond) ---

    def test_bruhat_hasse_diamond(self):
        hasse = self.kgb.bruhat_order()
        self.assertEqual(hasse[0], [])
        self.assertEqual(hasse[1], [0])
        self.assertEqual(hasse[2], [0])
        self.assertIn(1, hasse[3])
        self.assertIn(2, hasse[3])
        self.assertEqual(len(hasse[3]), 2)

    def test_bruhat_x0_minimum(self):
        kgb = self.kgb
        for y in range(1, 4):
            self.assertTrue(kgb.bruhat_leq(0, y))

    def test_bruhat_x3_maximum(self):
        kgb = self.kgb
        for x in range(3):
            self.assertTrue(kgb.bruhat_leq(x, 3))

    def test_bruhat_x1_x2_incomparable(self):
        """x=1 and x=2 are incomparable (different Cayley directions)."""
        kgb = self.kgb
        self.assertFalse(kgb.bruhat_leq(1, 2))
        self.assertFalse(kgb.bruhat_leq(2, 1))

    def test_bruhat_antisymmetric(self):
        kgb = self.kgb
        for x in range(4):
            for y in range(4):
                if kgb.bruhat_leq(x, y) and kgb.bruhat_leq(y, x):
                    self.assertEqual(x, y)

    def test_bruhat_transitive(self):
        kgb = self.kgb
        for x in range(4):
            for y in range(4):
                for z in range(4):
                    if kgb.bruhat_leq(x, y) and kgb.bruhat_leq(y, z):
                        self.assertTrue(kgb.bruhat_leq(x, z))

    # --- tau-packets (one element each) ---

    def test_tau_packets_singleton(self):
        kgb = self.kgb
        for i in range(kgb.num_involutions):
            lo, hi = kgb.tau_packet(i)
            self.assertEqual(hi - lo, 1)

    # --- structural invariants on rank-2 ---

    def test_cross_involution_rank2(self):
        kgb = self.kgb
        for s in range(2):
            for x in range(4):
                self.assertEqual(kgb.cross(s, kgb.cross(s, x)), x)

    def test_cayley_inverse_consistency_rank2(self):
        kgb = self.kgb
        for s in range(2):
            for x in range(4):
                y = kgb.cayley(s, x)
                if y != UNDEF_KGB:
                    self.assertIn(x, kgb.inverse_cayley(s, y))

    def test_any_cayley_roundtrip(self):
        """any_cayley(s, any_cayley(s, x)) ≈ x when both directions defined."""
        kgb = self.kgb
        for s in range(2):
            for x in range(4):
                y = kgb.cayley(s, x)
                if y != UNDEF_KGB:
                    # any_cayley on real element = inverse Cayley → back to x
                    self.assertEqual(kgb.any_cayley(s, y), x)


# ---------------------------------------------------------------------------
# 9. GlobalKGB tests
# ---------------------------------------------------------------------------

class TestGlobalKGB(unittest.TestCase):
    """
    Tests for GlobalKGB: covers both real forms of A1 together.

    Global structure:
        x=0  real_form=0 (compact SU(2)),  ImaginaryCompact
        x=1  real_form=1 (split PSL(2,R)), ImaginaryNoncompact
        x=2  real_form=1 (split PSL(2,R)), Real

    x=0 and x=1 share the same tau-packet (fundamental fiber); cross swaps them.
    x=2 is in the split-Cartan tau-packet.
    """

    def setUp(self):
        self.gkgb = make_global_a1()

    # --- basic shape ---

    def test_type(self):
        self.assertIsInstance(self.gkgb, GlobalKGB)

    def test_size(self):
        self.assertEqual(self.gkgb.size, 3)

    def test_rank(self):
        self.assertEqual(self.gkgb.rank, 1)

    def test_num_involutions(self):
        self.assertEqual(self.gkgb.num_involutions, 2)

    # --- real form membership ---

    def test_real_form_assignment(self):
        self.assertEqual(self.gkgb.real_form_of[0], 0)
        self.assertEqual(self.gkgb.real_form_of[1], 1)
        self.assertEqual(self.gkgb.real_form_of[2], 1)

    def test_elements_for_compact_form(self):
        self.assertEqual(self.gkgb.elements_for_real_form(0), [0])

    def test_elements_for_split_form(self):
        self.assertEqual(self.gkgb.elements_for_real_form(1), [1, 2])

    # --- cross action (swaps x=0 and x=1 within fundamental fiber) ---

    def test_cross_swaps_fundamental_fiber(self):
        self.assertEqual(self.gkgb.cross(0, 0), 1)
        self.assertEqual(self.gkgb.cross(0, 1), 0)

    def test_cross_involution_global(self):
        for x in range(self.gkgb.size):
            self.assertEqual(self.gkgb.cross(0, self.gkgb.cross(0, x)), x)

    # --- Cayley / statuses ---

    def test_x0_imaginary_compact(self):
        self.assertEqual(self.gkgb.status(0, 0), RootStatus.ImaginaryCompact)
        self.assertEqual(self.gkgb.cayley(0, 0), UNDEF_KGB)

    def test_x1_imaginary_noncompact(self):
        self.assertEqual(self.gkgb.status(0, 1), RootStatus.ImaginaryNoncompact)
        self.assertEqual(self.gkgb.cayley(0, 1), 2)

    def test_x2_real(self):
        self.assertEqual(self.gkgb.status(0, 2), RootStatus.Real)
        self.assertEqual(self.gkgb.cayley(0, 2), UNDEF_KGB)
        first, second = self.gkgb.inverse_cayley(0, 2)
        self.assertEqual(first, 1)
        self.assertEqual(second, UNDEF_KGB)

    # --- tau-packets ---

    def test_tau_packet_fundamental(self):
        """x=0 and x=1 share the fundamental fiber tau-packet."""
        lo, hi = self.gkgb.tau_packet(0)
        self.assertEqual(lo, 0)
        self.assertEqual(hi, 2)
        self.assertIn(0, range(lo, hi))
        self.assertIn(1, range(lo, hi))

    def test_tau_packet_split(self):
        lo, hi = self.gkgb.tau_packet(1)
        self.assertEqual(lo, 2)
        self.assertEqual(hi, 3)

    # --- restrict_to_real_form ---

    def test_restrict_compact_form_size(self):
        sub = self.gkgb.restrict_to_real_form(0)
        self.assertEqual(sub.size, 1)

    def test_restrict_compact_form_status(self):
        sub = self.gkgb.restrict_to_real_form(0)
        self.assertEqual(sub.status(0, 0), RootStatus.ImaginaryCompact)

    def test_restrict_split_form_size(self):
        sub = self.gkgb.restrict_to_real_form(1)
        self.assertEqual(sub.size, 2)

    def test_restrict_split_form_cayley(self):
        sub = self.gkgb.restrict_to_real_form(1)
        # x=0 in sub = x=1 in global: INC with cayley to x=1 in sub (= x=2 in global)
        self.assertEqual(sub.cayley(0, 0), 1)

    def test_restrict_split_form_bruhat(self):
        sub = self.gkgb.restrict_to_real_form(1)
        hasse = sub.bruhat_order()
        self.assertEqual(hasse[0], [])
        self.assertEqual(hasse[1], [0])

    def test_restrict_returns_kgb_type(self):
        sub = self.gkgb.restrict_to_real_form(0)
        self.assertIsInstance(sub, KGB)

    def test_restrict_invalid_real_form(self):
        with self.assertRaises(ValueError):
            self.gkgb.restrict_to_real_form(99)

    # --- Bruhat order on global KGB ---

    def test_global_bruhat_x2_above_x1(self):
        self.assertTrue(self.gkgb.bruhat_leq(1, 2))

    def test_global_bruhat_x0_minimal(self):
        """x=0 (ImaginaryCompact) has no descents, so it is Bruhat-minimal."""
        self.assertEqual(self.gkgb.bruhat_order()[0], [])

    def test_global_bruhat_x1_minimal(self):
        """x=1 (ImaginaryNoncompact, fundamental fiber) has no descents."""
        self.assertEqual(self.gkgb.bruhat_order()[1], [])

    def test_global_bruhat_hasse(self):
        hasse = self.gkgb.bruhat_order()
        self.assertEqual(hasse[0], [])   # compact form, no descent
        self.assertEqual(hasse[1], [])   # split-form fundamental fiber, no descent
        self.assertEqual(hasse[2], [1])  # split Cartan covers x=1


# ---------------------------------------------------------------------------
# 10. Structural invariants extended to all builders
# ---------------------------------------------------------------------------

class TestAllBuildersStructural(unittest.TestCase):
    """Run all core structural checks against every builder, including rank-2."""

    def _all_kgbs(self):
        return [
            make_compact_a1(),
            make_split_a1_adjoint(),
            make_split_a1_sc(),
            make_a1_times_a1(),
            make_global_a1(),
            make_su21(),
        ]

    def test_cross_involution_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    self.assertEqual(kgb.cross(s, kgb.cross(s, x)), x)

    def test_cayley_inverse_consistency_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    y = kgb.cayley(s, x)
                    if y != UNDEF_KGB:
                        self.assertIn(x, kgb.inverse_cayley(s, y))

    def test_real_descent_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    if kgb.status(s, x) == RootStatus.Real:
                        self.assertTrue(kgb.is_descent(s, x))

    def test_imaginary_not_descent_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    if kgb.status(s, x) in (RootStatus.ImaginaryCompact,
                                             RootStatus.ImaginaryNoncompact):
                        self.assertFalse(kgb.is_descent(s, x))

    def test_bruhat_properties_all(self):
        for kgb in self._all_kgbs():
            hasse = kgb.bruhat_order()
            self.assertEqual(len(hasse), kgb.size)
            for x in range(kgb.size):
                self.assertNotIn(x, hasse[x])
                self.assertEqual(hasse[x], sorted(hasse[x]))
                for y in hasse[x]:
                    self.assertLess(kgb.length(y), kgb.length(x))

    def test_first_of_tau_covers_all_elements(self):
        for kgb in self._all_kgbs():
            fot = kgb.first_of_tau
            self.assertEqual(fot[0], 0)
            self.assertEqual(fot[-1], kgb.size)
            self.assertEqual(len(fot), kgb.num_involutions + 1)

    def test_cayley_increases_length_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    y = kgb.cayley(s, x)
                    if y != UNDEF_KGB:
                        self.assertGreater(kgb.length(y), kgb.length(x))

    def test_cross_images_in_range_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    c = kgb.cross(s, x)
                    self.assertGreaterEqual(c, 0)
                    self.assertLess(c, kgb.size)

    def test_cross_word_identity_all(self):
        for kgb in self._all_kgbs():
            for x in range(kgb.size):
                self.assertEqual(kgb.cross_word([], x), x)

    def test_cross_word_double_generator_all(self):
        for kgb in self._all_kgbs():
            for s in range(kgb.rank):
                for x in range(kgb.size):
                    self.assertEqual(kgb.cross_word([s, s], x), x)

    def _all_kgbs(self):
        return [
            make_compact_a1(),
            make_split_a1_adjoint(),
            make_split_a1_sc(),
            make_a1_times_a1(),
            make_global_a1(),
            make_su21(),
        ]


# ---------------------------------------------------------------------------
# 11. su(2,1) — first example with Complex-status roots
# ---------------------------------------------------------------------------

class TestKGBSU21(unittest.TestCase):
    """
    KGB for su(2,1): quasisplit real form of A2, rank 2, 6 elements.

    Twisted involution fibers:
        inv 0 (e):     x=0,1,2  length 0  (fundamental fiber)
        inv 1 (2^e):   x=3      length 1
        inv 2 (1^e):   x=4      length 1
        inv 3 (1x2^e): x=5      length 2

    Bruhat poset:
            5
           / \\
          3   4
         /|   |\\
        2 0   0 1
    """

    def setUp(self):
        self.kgb = make_su21()

    # --- basic shape ---

    def test_size(self):
        self.assertEqual(self.kgb.size, 6)

    def test_rank(self):
        self.assertEqual(self.kgb.rank, 2)

    def test_num_involutions(self):
        self.assertEqual(self.kgb.num_involutions, 4)

    # --- root statuses ---

    def test_statuses_x0(self):
        self.assertEqual(self.kgb.status(0, 0), RootStatus.ImaginaryNoncompact)
        self.assertEqual(self.kgb.status(1, 0), RootStatus.ImaginaryNoncompact)

    def test_statuses_x1(self):
        self.assertEqual(self.kgb.status(0, 1), RootStatus.ImaginaryNoncompact)
        self.assertEqual(self.kgb.status(1, 1), RootStatus.ImaginaryCompact)

    def test_statuses_x2(self):
        self.assertEqual(self.kgb.status(0, 2), RootStatus.ImaginaryCompact)
        self.assertEqual(self.kgb.status(1, 2), RootStatus.ImaginaryNoncompact)

    def test_statuses_x3(self):
        self.assertEqual(self.kgb.status(0, 3), RootStatus.Complex)
        self.assertEqual(self.kgb.status(1, 3), RootStatus.Real)

    def test_statuses_x4(self):
        self.assertEqual(self.kgb.status(0, 4), RootStatus.Real)
        self.assertEqual(self.kgb.status(1, 4), RootStatus.Complex)

    def test_statuses_x5(self):
        self.assertEqual(self.kgb.status(0, 5), RootStatus.Complex)
        self.assertEqual(self.kgb.status(1, 5), RootStatus.Complex)

    # --- cross actions ---

    def test_cross_fundamental_fiber(self):
        # s0 swaps x=0 and x=1; s1 swaps x=0 and x=2
        self.assertEqual(self.kgb.cross(0, 0), 1)
        self.assertEqual(self.kgb.cross(0, 1), 0)
        self.assertEqual(self.kgb.cross(1, 0), 2)
        self.assertEqual(self.kgb.cross(1, 2), 0)

    def test_cross_imaginary_compact_fixed(self):
        # ImaginaryCompact: cross fixes the element
        self.assertEqual(self.kgb.cross(1, 1), 1)   # s1 compact at x=1
        self.assertEqual(self.kgb.cross(0, 2), 2)   # s0 compact at x=2

    def test_cross_real_fixed(self):
        # Real root: cross fixes the element
        self.assertEqual(self.kgb.cross(1, 3), 3)   # s1 real at x=3
        self.assertEqual(self.kgb.cross(0, 4), 4)   # s0 real at x=4

    def test_cross_complex_changes_tau_packet(self):
        # Complex cross moves to a different tau-packet
        self.assertEqual(self.kgb.cross(0, 3), 5)   # s0 complex at x=3: → x=5
        self.assertEqual(self.kgb.cross(1, 4), 5)   # s1 complex at x=4: → x=5
        self.assertEqual(self.kgb.cross(0, 5), 3)   # s0 complex at x=5: → x=3
        self.assertEqual(self.kgb.cross(1, 5), 4)   # s1 complex at x=5: → x=4

    def test_cross_involution(self):
        for s in range(2):
            for x in range(6):
                self.assertEqual(self.kgb.cross(s, self.kgb.cross(s, x)), x)

    # --- Cayley transforms ---

    def test_cayley_s0(self):
        # s0 is ImagNoncompact at x=0 and x=1
        self.assertEqual(self.kgb.cayley(0, 0), 4)
        self.assertEqual(self.kgb.cayley(0, 1), 4)
        self.assertEqual(self.kgb.cayley(0, 2), UNDEF_KGB)   # compact
        self.assertEqual(self.kgb.cayley(0, 3), UNDEF_KGB)   # complex
        self.assertEqual(self.kgb.cayley(0, 4), UNDEF_KGB)   # real
        self.assertEqual(self.kgb.cayley(0, 5), UNDEF_KGB)   # complex

    def test_cayley_s1(self):
        # s1 is ImagNoncompact at x=0 and x=2
        self.assertEqual(self.kgb.cayley(1, 0), 3)
        self.assertEqual(self.kgb.cayley(1, 1), UNDEF_KGB)   # compact
        self.assertEqual(self.kgb.cayley(1, 2), 3)
        self.assertEqual(self.kgb.cayley(1, 3), UNDEF_KGB)   # real
        self.assertEqual(self.kgb.cayley(1, 4), UNDEF_KGB)   # complex
        self.assertEqual(self.kgb.cayley(1, 5), UNDEF_KGB)   # complex

    # --- inverse Cayley (both type I: two preimages) ---

    def test_inverse_cayley_x4_s0_type_i(self):
        # cayley(s0, 0)=4 and cayley(s0, 1)=4 → two preimages
        first, second = self.kgb.inverse_cayley(0, 4)
        self.assertIn(first,  {0, 1})
        self.assertIn(second, {0, 1})
        self.assertNotEqual(first, second)

    def test_inverse_cayley_x3_s1_type_i(self):
        # cayley(s1, 0)=3 and cayley(s1, 2)=3 → two preimages
        first, second = self.kgb.inverse_cayley(1, 3)
        self.assertIn(first,  {0, 2})
        self.assertIn(second, {0, 2})
        self.assertNotEqual(first, second)

    def test_cayley_inverse_consistency(self):
        for s in range(2):
            for x in range(6):
                y = self.kgb.cayley(s, x)
                if y != UNDEF_KGB:
                    self.assertIn(x, self.kgb.inverse_cayley(s, y))

    # --- descent / ascent ---

    def test_descents(self):
        self.assertEqual(self.kgb.descent_generators(0), [])
        self.assertEqual(self.kgb.descent_generators(1), [])
        self.assertEqual(self.kgb.descent_generators(2), [])
        self.assertEqual(self.kgb.descent_generators(3), [1])      # s1 Real
        self.assertEqual(self.kgb.descent_generators(4), [0])      # s0 Real
        self.assertEqual(self.kgb.descent_generators(5), [0, 1])   # both Complex-descent

    def test_complex_ascent_not_descent(self):
        # s0 is Complex at x=3 but cross→x=5 is higher → ascent, not descent
        self.assertFalse(self.kgb.is_descent(0, 3))
        self.assertTrue(self.kgb.is_ascent(0, 3))
        # s1 is Complex at x=4 but cross→x=5 is higher → ascent, not descent
        self.assertFalse(self.kgb.is_descent(1, 4))
        self.assertTrue(self.kgb.is_ascent(1, 4))

    def test_complex_descent_at_x5(self):
        # Both Complex roots at x=5 cross to lower elements → descents
        self.assertTrue(self.kgb.is_descent(0, 5))
        self.assertTrue(self.kgb.is_descent(1, 5))

    # --- lengths ---

    def test_lengths(self):
        self.assertEqual(self.kgb.length(0), 0)
        self.assertEqual(self.kgb.length(1), 0)
        self.assertEqual(self.kgb.length(2), 0)
        self.assertEqual(self.kgb.length(3), 1)
        self.assertEqual(self.kgb.length(4), 1)
        self.assertEqual(self.kgb.length(5), 2)

    # --- tau-packets ---

    def test_tau_packet_fundamental(self):
        lo, hi = self.kgb.tau_packet(0)
        self.assertEqual(lo, 0)
        self.assertEqual(hi, 3)
        self.assertEqual(set(range(lo, hi)), {0, 1, 2})

    def test_tau_packets_singletons(self):
        for i in range(1, 4):
            lo, hi = self.kgb.tau_packet(i)
            self.assertEqual(hi - lo, 1)

    def test_complex_cross_changes_tau_packet(self):
        # Complex cross must land in a different tau-packet
        for s, x in [(0, 3), (1, 4), (0, 5), (1, 5)]:
            cx = self.kgb.cross(s, x)
            self.assertNotEqual(
                self.kgb.tau_packet_of(x), self.kgb.tau_packet_of(cx),
                msg=f"Complex cross({s},{x})={cx} stayed in same tau-packet"
            )

    # --- Bruhat order ---

    def test_bruhat_hasse(self):
        hasse = self.kgb.bruhat_order()
        # fundamental fiber: all minimal
        self.assertEqual(hasse[0], [])
        self.assertEqual(hasse[1], [])
        self.assertEqual(hasse[2], [])
        # x=3 covers x=0 and x=2 (via type-I inverse Cayley of s1)
        self.assertIn(0, hasse[3])
        self.assertIn(2, hasse[3])
        self.assertEqual(len(hasse[3]), 2)
        # x=4 covers x=0 and x=1 (via type-I inverse Cayley of s0)
        self.assertIn(0, hasse[4])
        self.assertIn(1, hasse[4])
        self.assertEqual(len(hasse[4]), 2)
        # x=5 covers x=3 and x=4 (Complex descent)
        self.assertIn(3, hasse[5])
        self.assertIn(4, hasse[5])
        self.assertEqual(len(hasse[5]), 2)

    def test_bruhat_x5_maximum(self):
        for x in range(5):
            self.assertTrue(self.kgb.bruhat_leq(x, 5))

    def test_bruhat_fundamental_fiber_incomparable(self):
        # x=0, x=1, x=2 are pairwise incomparable
        pairs = [(0,1),(0,2),(1,2)]
        for x, y in pairs:
            self.assertFalse(self.kgb.bruhat_leq(x, y),
                             msg=f"Expected {x} and {y} incomparable")
            self.assertFalse(self.kgb.bruhat_leq(y, x),
                             msg=f"Expected {y} and {x} incomparable")

    def test_bruhat_x3_x4_incomparable(self):
        self.assertFalse(self.kgb.bruhat_leq(3, 4))
        self.assertFalse(self.kgb.bruhat_leq(4, 3))

    def test_bruhat_antisymmetric(self):
        for x in range(6):
            for y in range(6):
                if self.kgb.bruhat_leq(x, y) and self.kgb.bruhat_leq(y, x):
                    self.assertEqual(x, y)

    def test_bruhat_transitive(self):
        for x in range(6):
            for y in range(6):
                for z in range(6):
                    if self.kgb.bruhat_leq(x, y) and self.kgb.bruhat_leq(y, z):
                        self.assertTrue(self.kgb.bruhat_leq(x, z))


# ---------------------------------------------------------------------------
# 12. su(p,q) — compute_kgb-based tests for all real forms of SU(p+q)
# ---------------------------------------------------------------------------

class TestSUPQ(unittest.TestCase):
    """
    Tests for kgb_compute.su(p, q).

    Expected KGB sizes (verified against Atlas binary):
        SU(1,0) compact       →  1
        SU(2,0) compact       →  1
        SU(1,1) = SL(2,R)    →  3
        SU(2,1) quasisplit    →  6
        SU(3,1)               → 10
        SU(2,2) quasisplit    → 21
        SU(4,1)               → 15
        SU(3,2) quasisplit    → 55
        SU(4,2)               → 120
    """

    # --- sizes ---

    def test_su10_compact(self):
        self.assertEqual(su(1, 0).size, 1)

    def test_su20_compact(self):
        self.assertEqual(su(2, 0).size, 1)

    def test_su30_compact(self):
        self.assertEqual(su(3, 0).size, 1)

    def test_su11_sl2r(self):
        self.assertEqual(su(1, 1).size, 3)

    def test_su21_quasisplit(self):
        self.assertEqual(su(2, 1).size, 6)

    def test_su31(self):
        self.assertEqual(su(3, 1).size, 10)

    def test_su22_quasisplit(self):
        self.assertEqual(su(2, 2).size, 21)

    def test_su41(self):
        self.assertEqual(su(4, 1).size, 15)

    def test_su32_quasisplit(self):
        self.assertEqual(su(3, 2).size, 55)

    def test_su42(self):
        self.assertEqual(su(4, 2).size, 120)

    # --- rank ---

    def test_rank_su21(self):
        self.assertEqual(su(2, 1).rank, 2)

    def test_rank_su31(self):
        self.assertEqual(su(3, 1).rank, 3)

    def test_rank_su42(self):
        self.assertEqual(su(4, 2).rank, 5)

    # --- invalid arguments ---

    def test_negative_p(self):
        with self.assertRaises(ValueError):
            su(-1, 0)

    def test_negative_q(self):
        with self.assertRaises(ValueError):
            su(2, -1)

    def test_p_less_than_q(self):
        with self.assertRaises(ValueError):
            su(1, 2)

    def test_zero_total(self):
        with self.assertRaises(ValueError):
            su(0, 0)

    # --- structural invariants ---

    def _check_invariants(self, kgb: KGB):
        """Core KGB axioms must hold for any computed group."""
        for s in range(kgb.rank):
            for x in range(kgb.size):
                # cross is an involution
                self.assertEqual(kgb.cross(s, kgb.cross(s, x)), x)
                # Cayley increases length
                y = kgb.cayley(s, x)
                if y != UNDEF_KGB:
                    self.assertGreater(kgb.length(y), kgb.length(x))
                    self.assertIn(x, kgb.inverse_cayley(s, y))
                # Real ↔ descent
                if kgb.status(s, x) == RootStatus.Real:
                    self.assertTrue(kgb.is_descent(s, x))
                # Imaginary → not a descent
                if kgb.status(s, x) in (RootStatus.ImaginaryCompact,
                                         RootStatus.ImaginaryNoncompact):
                    self.assertFalse(kgb.is_descent(s, x))

    def test_invariants_su21(self):
        self._check_invariants(su(2, 1))

    def test_invariants_su31(self):
        self._check_invariants(su(3, 1))

    def test_invariants_su22(self):
        self._check_invariants(su(2, 2))

    def test_invariants_su41(self):
        self._check_invariants(su(4, 1))

    def test_invariants_su42(self):
        self._check_invariants(su(4, 2))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
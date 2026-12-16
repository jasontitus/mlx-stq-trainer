"""O(1) 3-Level Hierarchical Bitset Best-Fit-Decreasing (BFD) Sequence Packer.

Clean-room Python implementation of a 64 x 64 x 64 (`262,144` max token capacity)
three-level hierarchical free-capacity bitset (`l2 -> l1 -> l0` 64-bit integer tree).
Finds the smallest open bin with remaining capacity `>= need` in strict O(1) time
(at most three lowest-set-bit `ctz` operations, zero loops over open bins).
"""

from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")

MAX_BITSET_CAPACITY = 64 * 64 * 64  # 262,144 tokens (indices 0..262,143 for rem 1..262,144)
_MASK64 = (1 << 64) - 1


def _ctz64(word: int) -> int:
    """Index (0..63) of the lowest set bit in a non-zero 64-bit integer."""
    return (word & -word).bit_length() - 1


class HierarchicalBitset262K:
    """3-level 64-ary bitset tracking active non-zero remaining bin capacities `1..262,144`."""

    __slots__ = ("l2", "l1", "l0")

    def __init__(self) -> None:
        self.l2: int = 0
        self.l1: list[int] = [0] * 64
        self.l0: list[int] = [0] * 4096

    def insert_capacity(self, rem: int) -> None:
        if not (1 <= rem <= MAX_BITSET_CAPACITY):
            raise ValueError(f"rem={rem} outside 1..{MAX_BITSET_CAPACITY}")
        idx = rem - 1
        g1 = idx >> 6
        i2 = idx >> 12
        self.l0[g1] |= 1 << (idx & 63)
        self.l1[i2] |= 1 << (g1 & 63)
        self.l2 |= 1 << i2

    def remove_capacity(self, rem: int) -> None:
        if not (1 <= rem <= MAX_BITSET_CAPACITY):
            raise ValueError(f"rem={rem} outside 1..{MAX_BITSET_CAPACITY}")
        idx = rem - 1
        g1 = idx >> 6
        i2 = idx >> 12
        w0 = self.l0[g1] & ~(1 << (idx & 63))
        self.l0[g1] = w0
        if w0 == 0:
            w1 = self.l1[i2] & ~(1 << (g1 & 63))
            self.l1[i2] = w1
            if w1 == 0:
                self.l2 &= ~(1 << i2)

    def find_best_fit(self, need: int) -> int:
        """Return smallest present capacity `>= need`, or `0` if no open bin fits."""
        if need <= 0 or need > MAX_BITSET_CAPACITY:
            return 0
        idx = need - 1
        g1 = idx >> 6
        i2 = idx >> 12
        i1 = g1 & 63
        i0 = idx & 63

        w0 = self.l0[g1] & ((_MASK64 << i0) & _MASK64)
        if w0:
            return ((g1 << 6) | _ctz64(w0)) + 1

        if i1 < 63:
            w1 = self.l1[i2] & ((_MASK64 << (i1 + 1)) & _MASK64)
            if w1:
                g1_hit = (i2 << 6) | _ctz64(w1)
                return ((g1_hit << 6) | _ctz64(self.l0[g1_hit])) + 1

        if i2 < 63:
            w2 = self.l2 & ((_MASK64 << (i2 + 1)) & _MASK64)
            if w2:
                b2 = _ctz64(w2)
                g1_hit = (b2 << 6) | _ctz64(self.l1[b2])
                return ((g1_hit << 6) | _ctz64(self.l0[g1_hit])) + 1

        return 0


def pack_bfd_bitset(
    items: list[T],
    size_fn: Callable[[T], int],
    max_tokens: int,
) -> list[list[T]]:
    """Pack `items` into bins of capacity `max_tokens` via O(1) 3-level bitset BFD.

    Items exceeding `max_tokens` run alone in single-item bins. Ties, intra-bin order,
    and bin order are resolved deterministically by original item index.
    """
    if not items:
        return []
    if max_tokens <= 0:
        return [list(items)]

    sized = [(idx, max(1, int(size_fn(item))), item) for idx, item in enumerate(items)]
    if max_tokens > MAX_BITSET_CAPACITY:
        return _pack_bfd_large(sized, max_tokens)

    oversized_bins: list[list[tuple[int, T]]] = []
    fit_candidates: list[tuple[int, int, T]] = []
    for idx, sz, item in sized:
        if sz > max_tokens:
            oversized_bins.append([(idx, item)])
        else:
            fit_candidates.append((idx, sz, item))

    fit_candidates.sort(key=lambda x: (-x[1], x[0]))

    bitset = HierarchicalBitset262K()
    stacks: dict[int, list[int]] = {}
    bins: list[list[tuple[int, T]]] = []

    for idx, sz, item in fit_candidates:
        rem_hit = bitset.find_best_fit(sz)
        if rem_hit:
            stack = stacks[rem_hit]
            bin_id = stack.pop()
            if not stack:
                bitset.remove_capacity(rem_hit)
            bins[bin_id].append((idx, item))
            new_rem = rem_hit - sz
        else:
            bin_id = len(bins)
            bins.append([(idx, item)])
            new_rem = max_tokens - sz

        if new_rem > 0:
            dst = stacks.get(new_rem)
            if not dst:
                stacks[new_rem] = [bin_id]
                bitset.insert_capacity(new_rem)
            else:
                dst.append(bin_id)

    all_bins = bins + oversized_bins
    for b in all_bins:
        b.sort(key=lambda pair: pair[0])
    all_bins.sort(key=lambda b: b[0][0])
    return [[item for _, item in b] for b in all_bins]


def _pack_bfd_large(
    sized: list[tuple[int, int, T]],
    max_tokens: int,
) -> list[list[T]]:
    import bisect

    oversized: list[list[tuple[int, T]]] = []
    fit: list[tuple[int, int, T]] = []
    for idx, sz, item in sized:
        if sz > max_tokens:
            oversized.append([(idx, item)])
        else:
            fit.append((idx, sz, item))
    fit.sort(key=lambda x: (-x[1], x[0]))

    active_rems: list[int] = []
    stacks: dict[int, list[int]] = {}
    bins: list[list[tuple[int, T]]] = []
    for idx, sz, item in fit:
        pos = bisect.bisect_left(active_rems, sz)
        if pos < len(active_rems):
            rem_hit = active_rems[pos]
            stack = stacks[rem_hit]
            bin_id = stack.pop()
            if not stack:
                active_rems.pop(pos)
            bins[bin_id].append((idx, item))
            new_rem = rem_hit - sz
        else:
            bin_id = len(bins)
            bins.append([(idx, item)])
            new_rem = max_tokens - sz
        if new_rem > 0:
            dst = stacks.get(new_rem)
            if not dst:
                stacks[new_rem] = [bin_id]
                bisect.insort(active_rems, new_rem)
            else:
                dst.append(bin_id)

    all_bins = bins + oversized
    for b in all_bins:
        b.sort(key=lambda pair: pair[0])
    all_bins.sort(key=lambda b: b[0][0])
    return [[item for _, item in b] for b in all_bins]

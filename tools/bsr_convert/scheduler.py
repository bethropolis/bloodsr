"""Static liveness analysis, VRAM buffer-alias graph coloring, and barrier_wait_mask emitter."""

from __future__ import annotations

from typing import Dict, List
try:
    from .bsr_spec import NONE_ID, OpDesc, SlotDesc
except ImportError:
    from bsr_spec import NONE_ID, OpDesc, SlotDesc


def assign_aliases_and_barriers(slots: List[SlotDesc], ops: List[OpDesc]) -> int:
    """Mutates slots (first_op, last_op, alias_group) and ops (barrier_wait_mask).

    Returns total number of physical activation buffers required.
    """
    slot_map: Dict[int, SlotDesc] = {s.slot_id: s for s in slots}
    first_use: Dict[int, int] = {}
    last_use: Dict[int, int] = {}

    def touch(sid: int, op_idx: int) -> None:
        if sid == NONE_ID:
            return
        if sid not in first_use:
            first_use[sid] = op_idx
        last_use[sid] = op_idx

    for idx, op in enumerate(ops):
        touch(op.in_slot0, idx)
        touch(op.in_slot1, idx)
        touch(op.in_slot2, idx)
        touch(op.scratch_slot, idx)
        touch(op.out_slot, idx)

    for s in slots:
        s.first_op = first_use.get(s.slot_id, 0)
        s.last_op = last_use.get(s.slot_id, len(ops))

    # Interval-graph coloring: two slots interfere iff their inclusive live ranges overlap.
    # An op reading source A and writing destination B needs distinct buffers at that op, so
    # endpoints touching at the same op still conflict; a color is free only when its previous
    # last_op < the next slot's first_op. External raw-input/output slots participate in the
    # same liveness analysis: they alias safely with non-overlapping internal slots (the runtime
    # allocates each physical buffer for the largest slot in its alias group).
    color_last: List[int] = []
    for s in sorted(slots, key=lambda s: (s.first_op, -s.last_op, s.slot_id)):
        color = -1
        for c, last_op in enumerate(color_last):
            if last_op < s.first_op:
                color = c
                color_last[c] = s.last_op
                break
        if color < 0:
            color = len(color_last)
            color_last.append(s.last_op)
        s.alias_group = color

    # Emit barrier_wait_mask: wait on any alias_group written by a prior op that this op reads or overwrites
    dirty_mask = 0
    for op in ops:
        needed_mask = 0
        for sid in (op.in_slot0, op.in_slot1, op.in_slot2, op.scratch_slot, op.out_slot):
            if sid != NONE_ID:
                needed_mask |= 1 << slot_map[sid].alias_group

        wait = dirty_mask & needed_mask
        op.barrier_wait_mask = wait
        # After waiting on `wait`, those hazards are cleared; mark out_slot + scratch_slot dirty
        dirty_mask = (dirty_mask & ~wait) | (1 << slot_map[op.out_slot].alias_group)
        if op.scratch_slot != NONE_ID:
            dirty_mask |= 1 << slot_map[op.scratch_slot].alias_group

    return len(color_last)

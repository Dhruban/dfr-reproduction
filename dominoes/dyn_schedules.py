"""D9 evaluation schedules (shared by eval_dynamics.py, plot_dynamics.py, dyn_p0.py; no torch import).

All schedules are subsets of the dense snapshot set (train.DENSE_SNAPSHOTS, 71 points), so a run evaluated
densely (the pilot) and a run evaluated on a reduced schedule can be compared on exactly the same epochs.
"""
# 20 evaluation points: dense in the first epochs, sparser later (notes/EXTENSION_D_training_dynamics.md §5)
PRIMARY = [0, 0.125, 0.25, 0.5, 0.75, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 450, 500]
# E20, 29 points, used for P1-P3 (notes §12.6 / §13): on the pilot it reproduces the dense t50 / t90 /
# t90,stable within 22 epochs at about 45% of the evaluation cost
E20 = [0, 1, 5, 10] + list(range(20, 501, 20))
# where the diagnostics (spurious_decoded, decoded_by_C) are kept with --extras_epochs light
LIGHT_EXTRAS = [0, 100, 260, 500]
# P0 (decoder noise and feature diagnostics on the pilot snapshots), notes §13.1
P0 = [0, 1, 10, 30, 60, 100, 200, 300, 400, 500]
SCHEDULES = {"primary": PRIMARY, "e20": E20, "p0": P0}


def epoch_list(spec):
    """'primary' | 'e20' | 'p0' | '0,1,5,...' -> list of float epochs ('all' is handled by the caller)."""
    return [float(t) for t in (SCHEDULES[spec] if spec in SCHEDULES else str(spec).split(","))]


def shard_of(items, shard):
    """Interleaved shard 'k/n' of a sorted list (item i goes to shard i % n), so that the expensive late
    snapshots are spread evenly over the shards. None or '' -> all items."""
    if not shard:
        return list(items)
    k, n = (int(v) for v in shard.split("/"))
    assert 0 <= k < n, f"bad shard {shard}"
    return [x for i, x in enumerate(items) if i % n == k]

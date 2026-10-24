import numpy as np

KINDS = ["ears", "descending", "central", "eyes", "optic lobe"]


def pick_view(conn, rng):
    """Neurons to draw: every ear neuron, every descending neuron, a slice of the
    central brain and, if the fly has eyes, some photoreceptors and optic lobe."""
    sc, ct = conn.super_class, conn.cell_type
    groups = [
        np.flatnonzero(np.char.startswith(ct.astype(str), "JO")),
        np.flatnonzero(sc == "descending"),
        rng.choice(np.flatnonzero(sc == "central"), 2400, replace=False),
    ]
    if conn.has_eyes:
        photo = np.flatnonzero(np.isin(ct, ["R1-6", "R7", "R8"]))
        groups.append(rng.choice(photo, 1200, replace=False))
        groups.append(rng.choice(np.flatnonzero(sc == "optic"), 1800, replace=False))
    idx = np.concatenate(groups)
    kind = np.concatenate([np.full(len(g), k) for k, g in enumerate(groups)]).astype(int)
    bg = rng.choice(conn.n, 16000, replace=False)
    lo, span = conn.pos[:, :2].min(0), np.ptp(conn.pos[:, :2], 0).max()
    norm = lambda p: np.round((p[:, :2] - lo) / span * 1000).astype(int)
    return {"idx": idx, "kind": kind, "xy": norm(conn.pos[idx]), "bg": norm(conn.pos[bg])}

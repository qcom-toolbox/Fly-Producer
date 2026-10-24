"""Load the FlyWire v783 connectome (Shiu et al. 2024 export + FlyWire annotations).

With eyes=True this is the whole brain (138,639 neurons): photoreceptors, optic
lobes and all. With eyes=False the ~86k vision neurons are dropped and the fly
listens with its eyes closed (~52k neurons).
"""
import csv
import os

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
VISUAL = {"optic", "visual_projection", "visual_centrifugal"}

# Johnston's organ (the fly's ear) subgroups, low -> high frequency.
# JO-B is tuned to low-frequency sound, JO-A/D to higher, JO-C/E to slow
# deflection; we spread the spectrum over them in that order.
EAR_GROUPS = [
    ("sub", ("JO-B",)),
    ("low", ("JO-D", "JO-mz")),
    ("mid", ("JO-A",)),
    ("high", ("JO-C", "JO-F")),
]
PULSE_GROUP = ("JO-E",)  # loudness + the beat felt through the antenna


class Connectome:
    def __init__(self, eyes=True):
        self.has_eyes = eyes
        ids = [l.split(",")[0] for l in open(os.path.join(DATA, "Completeness_783.csv")).read().split("\n")[1:] if l]
        ann = {}
        with open(os.path.join(DATA, "neuron_annotations.tsv")) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                ann[r["root_id"]] = r
        keep = np.array([i in ann and (eyes or ann[i]["super_class"] not in VISUAL) for i in ids])
        self.rows = [ann[i] for i, k in zip(ids, keep) if k]
        self.n = len(self.rows)

        t = pq.read_table(os.path.join(DATA, "Connectivity_783.parquet"),
                          columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
        pre, post, w = (c.to_numpy() for c in t.columns)
        m = keep[pre] & keep[post]
        remap = -np.ones(len(ids), np.int64)
        remap[keep] = np.arange(self.n)
        # W[i, j] = signed synapse count from neuron j onto neuron i
        self.W = sparse.csr_matrix((w[m].astype(np.float32), (remap[post[m]], remap[pre[m]])), shape=(self.n, self.n))

        self.super_class = np.array([r["super_class"] for r in self.rows])
        self.cell_type = np.array([r["cell_type"] for r in self.rows])
        self.pos = np.array([[float(r["pos_x"] or 0), float(r["pos_y"] or 0), float(r["pos_z"] or 0)] for r in self.rows])

    def ear(self, n_bands):
        """Return a list of n_bands index arrays (JO neurons per frequency band) and the pulse neurons."""
        per_group = n_bands // len(EAR_GROUPS)
        bands = []
        for _, prefixes in EAR_GROUPS:
            idx = [i for i, ct in enumerate(self.cell_type) if ct.startswith(prefixes)]
            idx.sort(key=lambda i: (self.cell_type[i], self.rows[i]["root_id"]))
            bands += [np.array(c) for c in np.array_split(idx, per_group)]
        pulse = np.array([i for i, ct in enumerate(self.cell_type) if ct.startswith(PULSE_GROUP)])
        return bands, pulse

    def eyes(self):
        """Photoreceptors and where each one looks: (index, u, v, channel).

        Each eye covers its own half of the view; inside an eye we use the
        photoreceptor's position, which keeps the retina's layout. Channel 0 is
        R1-6 (brightness), 1 is R8 (green-ish), 2 is R7 (UV, fed from blue).
        """
        out = []
        for ct, ch in (("R1-6", 0), ("R8", 1), ("R7", 2)):
            for side, u0 in (("left", 0.0), ("right", 0.5)):
                idx = np.array([i for i, r in enumerate(self.rows) if r["cell_type"] == ct and r["side"] == side])
                if not len(idx):
                    continue
                p = self.pos[idx, :2]
                n = (p - p.min(0)) / (np.ptp(p, 0) + 1e-9)
                u = u0 + 0.5 * n[:, 0]
                out.append(np.column_stack([idx, u, n[:, 1], np.full(len(idx), ch)]))
        if not out:
            return None
        e = np.vstack(out)
        return {"idx": e[:, 0].astype(int), "u": e[:, 1], "v": e[:, 2], "ch": e[:, 3].astype(int)}

"""Load Harris et al. (2023) benchmark instances into the wf.py graph format."""
import json, numpy as np
from ast import literal_eval
import os
# Folder that contains the "small" and "large" instance folders of Harris et al. (2023).
ROOT = os.environ.get("HARRIS_INSTANCES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "instances"))

class HGraph:
    def __init__(self, path):
        d = json.load(open(path))
        nodes = [tuple(n) for n in d["Nodes"]]
        self.idx = {n: i for i, n in enumerate(nodes)}
        self.nodes = nodes
        self.N = len(nodes)
        self.arcs, base = [], []
        for k, v in d["Arcs"].items():
            u, w = literal_eval(k)
            dx, dy = w[0] - u[0], w[1] - u[1]
            self.arcs.append((self.idx[u], self.idx[w], dx, dy)); base.append(float(v))
        self.base = np.array(base)
        self.ign = [self.idx[tuple(n)] for n in d["Ignitions"]]
        self.Delta = float(d["Delay"]); self.H = float(d["ArrivalTimeTarget"])
        rt = sorted((float(t), int(a)) for t, a in d["ResAtTime"].items())
        self.T = [t for t, _ in rt]; self.A = [a for _, a in rt]
        self.coord = nodes

    def scenario_times(self, angle, delta):
        u = np.array([np.cos(angle), np.sin(angle)])
        dd = np.array([[a[2], a[3]] for a in self.arcs], float)
        return self.base * (1.0 - delta * (dd @ u))

def small(size, i, rep):
    return HGraph(f"{ROOT}/small/{size}/S{i}_{rep}.json")

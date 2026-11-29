"""Read JetClass ROOT files into padded numpy arrays."""
import numpy as np

LABELS = ["label_QCD", "label_Hbb", "label_Hcc", "label_Hgg", "label_H4q",
          "label_Hqql", "label_Zqq", "label_Wqq", "label_Tbqq", "label_Tbl"]
JET_VARS = ["jet_pt", "jet_eta", "jet_phi", "jet_energy", "jet_nparticles",
            "jet_sdmass", "jet_tau1", "jet_tau2", "jet_tau3", "jet_tau4"]


def _pad(jagged, maxlen):
    import awkward as ak
    return ak.to_numpy(ak.fill_none(ak.pad_none(jagged, maxlen, clip=True), 0)).astype(np.float64)


def read_jetclass(path, max_jets=None, maxlen=128, extra=True, first_jet=0):
    """Return dict with p4 (N, 4, P), mask (N, P), jet vars, labels and extra branches of jets first_jet, ...,
    first_jet + max_jets - 1."""
    import uproot
    from .inputs import EXTRA_BRANCHES

    branches = ["part_px", "part_py", "part_pz", "part_energy"] + JET_VARS + LABELS
    if extra:
        branches += EXTRA_BRANCHES
    t = uproot.open(path)["tree"].arrays(branches, entry_start=first_jet,
                                          entry_stop=None if max_jets is None else first_jet + max_jets)
    p4 = np.stack([_pad(t[b], maxlen) for b in ["part_px", "part_py", "part_pz", "part_energy"]], axis=1)
    out = dict(
        p4=p4,
        mask=(p4[:, 3] > 0).astype(np.float32),
        jet={k[4:]: np.asarray(t[k], dtype=np.float64) for k in JET_VARS},
        label=np.argmax(np.stack([np.asarray(t[k]) for k in LABELS], axis=1), axis=1),
    )
    if extra:
        out["extra"] = {b: _pad(t[b], maxlen) for b in EXTRA_BRANCHES}
    return out

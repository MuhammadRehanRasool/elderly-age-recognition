"""Evaluation (Algorithm 4): MAE, group Accuracy / Precision / Recall / F1, elderly threshold selection."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_recall_fscore_support

from . import config as C
from .models import dex_outputs


def outputs_from_probs(probs):
    """(N,101) numpy probs -> expected age (N,), group probs (N,4)."""
    age, gp = dex_outputs(torch.as_tensor(probs, dtype=torch.float32))
    return age.numpy(), gp.numpy()


def predict_groups(group_p, tau=None):
    """argmax over groups; if tau is given, Elderly whenever P(E) >= tau, else argmax of the other groups."""
    pred = group_p.argmax(1)
    if tau is not None:
        rest = group_p[:, :C.ELDERLY_IDX].argmax(1)
        pred = np.where(group_p[:, C.ELDERLY_IDX] >= tau, C.ELDERLY_IDX, rest)
    return pred


def choose_tau(group_p_val, y_val, min_recall=None):
    """Threshold on P(Elderly) chosen on the VALIDATION set: maximise elderly F1
    (or, with min_recall, the highest-precision tau that still reaches that recall)."""
    is_old = (y_val == C.ELDERLY_IDX).astype(int)
    prec, rec, thr = precision_recall_curve(is_old, group_p_val[:, C.ELDERLY_IDX])
    prec, rec = prec[:-1], rec[:-1]                    # last point has no threshold
    if min_recall is not None:
        ok = np.flatnonzero(rec >= min_recall)
        i = ok[np.argmax(prec[ok])]
    else:
        i = np.argmax(2 * prec * rec / np.clip(prec + rec, 1e-9, None))
    return float(thr[i])


def summarize(ages_true, groups_true, probs, tau=None):
    """One results row: overall/elderly MAE, accuracy, macro P/R/F1 and elderly P/R/F1."""
    age, gp = outputs_from_probs(probs)
    pred = predict_groups(gp, tau)
    p, r, f, _ = precision_recall_fscore_support(groups_true, pred, labels=range(len(C.GROUP_NAMES)), zero_division=0)
    e = C.ELDERLY_IDX
    old = groups_true == e
    return {
        "MAE": np.abs(age - ages_true).mean(),
        "MAE 60+": np.abs(age - ages_true)[old].mean(),
        "Accuracy": (pred == groups_true).mean(),
        "Macro P": p.mean(), "Macro R": r.mean(), "Macro F1": f.mean(),
        "Elderly P": p[e], "Elderly R": r[e], "Elderly F1": f[e],
    }


def per_group_table(ages_true, groups_true, probs, tau=None):
    age, gp = outputs_from_probs(probs)
    pred = predict_groups(gp, tau)
    p, r, f, n = precision_recall_fscore_support(groups_true, pred, labels=range(len(C.GROUP_NAMES)), zero_division=0)
    mae = [np.abs(age - ages_true)[groups_true == g].mean() for g in range(len(C.GROUP_NAMES))]
    bias = [(age - ages_true)[groups_true == g].mean() for g in range(len(C.GROUP_NAMES))]
    return pd.DataFrame({"Precision": p, "Recall": r, "F1": f, "MAE": mae, "Mean error (bias)": bias, "Support": n},
                        index=C.GROUP_NAMES)


def group_confusion(groups_true, group_p, tau=None, normalize="true"):
    return confusion_matrix(groups_true, predict_groups(group_p, tau), labels=range(len(C.GROUP_NAMES)),
                            normalize=normalize)

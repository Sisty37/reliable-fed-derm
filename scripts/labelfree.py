"""
Label-free conformal thresholds for a site with no labelled data (protocol v0.13, Section 5d; used by
labelfree_loco.py (E12) and external_analysis.py (E10)).

  pooled_threshold   split-conformal quantile of the pooled source calibration scores
  eb_prior_mean      EB-ShrinkFCP prior mean q-bar of the source clients (Section 5b, step 2): the threshold
                     EB-ShrinkFCP gives a client with no calibration data
  mlls_prior         target class prior from unlabelled target probabilities by maximum-likelihood label-shift
                     estimation (EM of Saerens, Latinne and Decaestecker, 2002)
  lsw_threshold      weighted split conformal under label shift (Podkopaev and Ramdas, 2021): source scores
                     weighted by pi_target(y)/pi_source(y); the test point's weight is bounded by the largest
                     class weight (conservative)
"""
import math

import numpy as np

import e5_conformal as E


def pooled_threshold(s, alpha):
    return E.level_quantile(s, math.ceil((len(s) + 1) * (1 - alpha)) / len(s))


def eb_prior_mean(score_sets, lesion_counts, alpha):
    qs, vs = [], []
    for s, n in zip(score_sets, lesion_counts):
        q, v = E.eb_inputs(s, alpha, len(s), int(n))
        qs.append(q)
        vs.append(v)
    w = 1.0 / np.maximum(np.array(vs), 1e-6)
    return float(np.sum(w * np.array(qs)) / np.sum(w))


def mlls_prior(p_target, pi_source, iters=1000, tol=1e-8):
    """EM for the target prior; p_target are probabilities from a model calibrated on the source prior."""
    pi_s = np.clip(np.asarray(pi_source, float), 1e-12, None)
    pi = pi_s.copy()
    for _ in range(iters):
        r = p_target * (pi / pi_s)
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    return pi


def lsw_threshold(cal_s, cal_y, pi_target, pi_source, alpha):
    w_class = np.asarray(pi_target, float) / np.clip(np.asarray(pi_source, float), 1e-12, None)
    w = w_class[cal_y]
    order = np.argsort(cal_s)
    s, w = cal_s[order], w[order]
    total = w.sum() + w_class[np.unique(cal_y)].max()
    cum = np.cumsum(w) / total
    k = np.searchsorted(cum, 1 - alpha)
    return 1.0 if k >= len(s) else float(s[k])


def class_freq(y, k=E.N_CLASSES):
    return np.bincount(y, minlength=k) / len(y)

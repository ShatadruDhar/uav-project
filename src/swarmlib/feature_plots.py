"""Exploratory + dataset figures for the report (Phase 3)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .telemetry import FEATURES


def dataset_report(df: pd.DataFrame, out_dir="plots"):
    os.makedirs(out_dir, exist_ok=True)
    # class balance
    counts = df["label"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts.plot.bar(ax=axes[0], color="tab:blue")
    axes[0].set_title("Window labels (attack classes)")
    axes[0].set_ylabel("windows")
    # feature separation: pfr vs drop_rate
    for lab, sub in df.groupby("label"):
        axes[1].scatter(sub["pfr"], sub["drop_rate"], s=8, alpha=0.5, label=lab)
    axes[1].set_xlabel("packet forwarding ratio"); axes[1].set_ylabel("drop rate")
    axes[1].legend(); axes[1].set_title("Feature separability")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dataset_overview.png"), dpi=150)
    # per-class mean feature table
    return df.groupby("label")[FEATURES].mean().round(3)

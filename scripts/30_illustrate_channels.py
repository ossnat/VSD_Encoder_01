#!/usr/bin/env python3
"""Illustrate the most influential CNN channels of a run: what pattern each one detects.

Reads the run's ``channel_weights.csv`` (script 28) and the CNN layer from ``params.yaml``, then for each of the top
channels (by |weight|) draws:

* preferred pattern  a grey image optimised (gradient ascent) to drive the channel's centre unit as hard as possible,
                     shown over that unit's receptive field: the light/dark pattern the channel is built to find
* edge tuning        the centre unit's response to a black/white edge through its centre at 16 directions (polar
                     plot; the angle is the side the white half faces, so orientation and polarity show together)
* line tuning        its response to a thin (3 px) white and black line on grey (128) through its centre, like the
                     strokes of the letters and contours
* uniform            its response to a uniform black, grey (128) and white image: brightness channels respond here

Writes ``channel_illustration.png`` into the run folder.

Example::

  scripts/py scripts/30_illustrate_channels.py \
    --run-dir experiments/schira_and_reg_revised/vgg16_imagenet_block1_prepool__anchor-100718a/leave_all_letters_out_201118d
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.DL_features.backbone import build_feature_extractor
from src.DL_features.preprocess import IMAGENET_MEAN, IMAGENET_STD
from src.paths import project_root

# last conv of each tapped block in vgg16.features; the preferred pattern is optimised on its output before the ReLU
# (after the ReLU a unit that starts silent gives no gradient)
LAST_CONV = {"block1_prepool": 2, "block1": 2, "block2_prepool": 7, "block2": 7, "block3": 14, "block4": 21, "block5": 28}
RECEPTIVE_FIELD_PX = {"block1_prepool": 5, "block1": 6, "block2_prepool": 14, "block2": 16, "block3": 44, "block4": 100, "block5": 212}


def _to_input(grey: torch.Tensor) -> torch.Tensor:
    """(B, 1, 224, 224) grey in [0, 1] -> ImageNet-normalised RGB, as the stimuli are fed to the CNN."""
    return (grey.repeat(1, 3, 1, 1) - IMAGENET_MEAN.to(grey)) / IMAGENET_STD.to(grey)


def _centre(act: torch.Tensor) -> torch.Tensor:
    h, w = act.shape[-2:]
    return act[..., h // 2, w // 2]


def preferred_pattern(conv, channel: int, steps: int = 250, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    logit = (0.3 * torch.randn(1, 1, 224, 224)).requires_grad_(True)       # grey 0.5 plus a little noise
    opt = torch.optim.Adam([logit], lr=0.08)
    for _ in range(steps):
        opt.zero_grad()
        img = torch.sigmoid(logit)
        loss = -_centre(conv(_to_input(img)))[0, channel] + 1e-4 * (logit ** 2).sum()
        loss.backward()
        opt.step()
    return torch.sigmoid(logit)[0, 0].detach().numpy()


def edge_probes(n_dir: int = 16) -> tuple[np.ndarray, torch.Tensor]:
    ang = np.arange(n_dir) * 2 * np.pi / n_dir
    yy, xx = np.mgrid[0:224, 0:224] - 111.5
    imgs = [(np.cos(a) * xx - np.sin(a) * yy > 0).astype(np.float32) for a in ang]   # white half faces angle a
    return ang, torch.from_numpy(np.stack(imgs))[:, None]


def line_probes(n_dir: int = 16, width: float = 3.0) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    ang = np.arange(n_dir) * 2 * np.pi / n_dir
    yy, xx = np.mgrid[0:224, 0:224] - 111.5
    on = [np.abs(np.cos(a) * xx - np.sin(a) * yy) <= width / 2 for a in ang + np.pi / 2]   # line along angle a
    bg = 128 / 255
    white = np.stack([np.where(m, 1.0, bg) for m in on]).astype(np.float32)
    black = np.stack([np.where(m, 0.0, bg) for m in on]).astype(np.float32)
    return ang, torch.from_numpy(white)[:, None], torch.from_numpy(black)[:, None]


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--n-top", type=int, default=10)
    ap.add_argument("--model-config", type=Path, default=repo / "configs/models/vgg16.yaml")
    args = ap.parse_args()
    run = args.run_dir if args.run_dir.is_absolute() else repo / args.run_dir
    layer = str(yaml.safe_load((run / "params.yaml").read_text())["feature_layer"])
    w = pd.read_csv(run / "channel_weights.csv").sort_values("abs_rank").head(args.n_top)
    net = build_feature_extractor(yaml.safe_load(args.model_config.read_text()), feature_layer=layer)
    for p in net.parameters():
        p.requires_grad_(False)

    conv = net.features[: LAST_CONV[layer] + 1]
    ang, probes = edge_probes()
    _, white_lines, black_lines = line_probes()
    uniform = torch.tensor([0.0, 128 / 255, 1.0]).view(3, 1, 1, 1).expand(3, 1, 224, 224)
    with torch.no_grad():
        edge = _centre(net(_to_input(probes))).numpy()              # (directions, C)
        flat = _centre(net(_to_input(uniform))).numpy()             # (3, C)
        wline = _centre(net(_to_input(white_lines))).numpy()
        bline = _centre(net(_to_input(black_lines))).numpy()

    rf = RECEPTIVE_FIELD_PX.get(layer, 40)
    half = max(4, int(round(rf * 0.75)))                            # show the receptive field plus a margin
    n = len(w)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(5.6 * ncol * 1.5, 2.1 * nrow + 1.0))
    gs = fig.add_gridspec(nrow, 5 * ncol, width_ratios=[1, 1, 1, 0.7, 0.35] * ncol, wspace=0.35, hspace=0.45,
                          left=0.04, right=0.98, top=1 - 0.9 / fig.get_figheight(), bottom=0.25 / fig.get_figheight())
    for k, row in enumerate(w.itertuples()):
        c = int(row.channel)
        r, j = divmod(k, ncol)
        pat = preferred_pattern(conv, c)
        top = max(float(edge[:, c].max()), float(wline[:, c].max()), float(bline[:, c].max()),
                  float(flat[:, c].max()), 1e-6)
        ax = fig.add_subplot(gs[r, 5 * j])
        ax.imshow(pat[112 - half:112 + half, 112 - half:112 + half], cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.add_patch(plt.Rectangle((half - rf / 2, half - rf / 2), rf, rf, fill=False, ec="#dd8452",
                                   lw=0.8))
        ax.set_xticks([]); ax.set_yticks([])
        sign = "#c44e52" if row.weight_mean > 0 else "#4c72b0"
        ax.set_title(f"ch {c}  ·  w {row.weight_mean:+.2g}", fontsize=8.5, color=sign, loc="left")
        ax.set_xlabel("preferred pattern", fontsize=7)
        ax = fig.add_subplot(gs[r, 5 * j + 1], projection="polar")
        resp = edge[:, c]
        ax.plot(np.r_[ang, ang[0]], np.r_[resp, resp[0]], color=sign, lw=1.2)
        ax.fill(np.r_[ang, ang[0]], np.r_[resp, resp[0]], color=sign, alpha=0.2)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270])); ax.set_xticklabels(["→", "↑", "←", "↓"], fontsize=7)
        ax.set_yticks([]); ax.set_ylim(0, top)
        ax.set_xlabel("edge (side the white faces)", fontsize=7, labelpad=2)
        ax = fig.add_subplot(gs[r, 5 * j + 2], projection="polar")
        for resp, col, ls, lab in ((wline[:, c], "0.6", "-", "white line"), (bline[:, c], "k", "--", "black line")):
            ax.plot(np.r_[ang, ang[0]], np.r_[resp, resp[0]], color=col, ls=ls, lw=1.2, label=lab)
        ax.set_xticks(np.deg2rad([0, 45, 90, 135])); ax.set_xticklabels(["—", "/", "|", "\\"], fontsize=7)
        ax.set_yticks([]); ax.set_ylim(0, top)
        ax.set_xlabel("line on grey (white ─, black ┄)", fontsize=7, labelpad=2)
        ax = fig.add_subplot(gs[r, 5 * j + 3])
        ax.bar([0, 1, 2], flat[:, c], color=["k", "0.5", "0.85"], edgecolor="k", lw=0.5)
        ax.set_xticks([0, 1, 2], ["black", "grey", "white"], fontsize=6.5)
        ax.set_ylim(0, top)
        ax.tick_params(axis="y", labelsize=6)
        ax.set_xlabel("uniform", fontsize=7)
    fig.suptitle(f"{run.parent.name} / {run.name}: top {n} channels by |weight| (red: raises predicted VSD, blue: "
                 f"lowers it)\npreferred pattern: optimised image, orange box = receptive field ({rf} px of the 224 px "
                 "input) · edge, line and uniform: response of the centre unit, one scale per channel", fontsize=9)
    out = run / "channel_illustration.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

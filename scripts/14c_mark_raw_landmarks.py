#!/usr/bin/env python3
"""Mark vessel branch points by hand on the raw blank vessel images (for the landmark error in script 14b).

Each session is marked in its **own, unwarped** image, so the marks do not depend on any registration. The points of
the reference session get numbers 1, 2, 3, …; in every other session you click the same numbered points.

Step 1, reference session (``--reference``, default: the config's ``target_session``):
    left click        add the next point (aim for vessel branchings or crossings, spread over the whole disk)
    backspace         remove the last point
    enter             save and go on

Step 2, each other session (left: the reference with the current point circled in red; right: this session):
    left click (right panel)   place the circled point
    n                          skip this point (cannot find it in this session)
    backspace                  go back one point
    after the last point the session is saved and the next one opens; close the window to stop.

Adding points later (``--add``): the reference opens with its old points shown and locked (backspace removes only
new ones); new clicks get the next numbers. Then each session already marked asks only for the new points and keeps
its old marks.

The matplotlib zoom tool works (clicks are ignored while it is active). Marks are saved to ``landmarks_file`` after
every session; running again opens only the sessions not marked yet (``--sessions`` to redo some).

Example::

    scripts/py scripts/14c_mark_raw_landmarks.py
    scripts/py scripts/14c_mark_raw_landmarks.py --sessions 290518a
    scripts/py scripts/14c_mark_raw_landmarks.py --add          # more points, in every session already marked
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.paths import project_root, resolve_data_path
from src.session_register.raw_blank import disk_mask, flatten_vessels, index_raw_blanks, session_image
from src.session_register.raw_eval import load_landmarks


def _save(path: Path, marks: dict, reference: str, prep: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"reference_session": reference,
               "convention": "(row, col) in each session's own raw camera pixels; pixel centres are integers",
               "image": {"source": "raw blank trials, mean of frames", **prep},
               "sessions": {s: {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in pts.items()}
                            for s, pts in marks.items()}}
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _show(ax, image, mask, title):
    lo, hi = np.percentile(image[mask], [1, 99])
    ax.imshow(np.where(mask, image, np.nan), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


def _zooming(fig) -> bool:
    tb = getattr(fig.canvas, "toolbar", None)
    return bool(tb is not None and getattr(tb, "mode", ""))


def mark_reference(image, mask, session, existing, *, keep_existing: bool = False):
    pts = list(existing.values())
    n_fixed = len(pts) if keep_existing else 0     # with --add, the old points cannot be removed (numbering)
    fig, ax = plt.subplots(figsize=(8, 8))
    artists = []

    def redraw():
        for a in artists:
            a.remove()
        artists.clear()
        for i, (r, c) in enumerate(pts, 1):
            artists.append(ax.plot(c, r, "+", color="#ff3b30", ms=12, mew=1.5)[0])
            artists.append(ax.text(c + 1.2, r - 1.2, str(i), color="#ffd60a", fontsize=10, weight="bold"))
        ax.set_title(f"{session}: reference — click branch points ({len(pts)}), enter = done", fontsize=9)
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.inaxes is ax and ev.button == 1 and not _zooming(fig):
            pts.append((float(ev.ydata), float(ev.xdata)))
            redraw()

    def on_key(ev):
        if ev.key == "backspace" and len(pts) > n_fixed:
            pts.pop()
            redraw()
        elif ev.key == "enter":
            plt.close(fig)

    _show(ax, image, mask, session)
    redraw()
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return {str(i): p for i, p in enumerate(pts, 1)}


def mark_session(ref_img, ref_pts, image, mask, session, reference, *, existing=None, only_ids=None):
    """Returns the marks, or None if the window was closed before the last point. ``only_ids``: ask only these
    points; ``existing`` marks are kept (and shown)."""
    ids = [i for i in ref_pts if only_ids is None or i in set(only_ids)]
    marks: dict[str, tuple[float, float]] = dict(existing or {})
    state = {"k": 0, "done": False}
    fig, (ax_ref, ax) = plt.subplots(1, 2, figsize=(14, 7.3))
    _show(ax_ref, ref_img, mask, f"{reference} (reference)")
    _show(ax, image, mask, session)
    for i, (r, c) in ref_pts.items():
        ax_ref.plot(c, r, "+", color="#ff3b30", ms=9, mew=1.2)
        ax_ref.text(c + 1.2, r - 1.2, i, color="#ffd60a", fontsize=9, weight="bold")
    ring = ax_ref.plot([], [], "o", mfc="none", mec="#ff3b30", ms=22, mew=2)[0]
    artists = []

    def redraw():
        for a in artists:
            a.remove()
        artists.clear()
        for i, (r, c) in marks.items():
            artists.append(ax.plot(c, r, "+", color="#30d158", ms=9, mew=1.2)[0])
            artists.append(ax.text(c + 1.2, r - 1.2, i, color="#ffd60a", fontsize=9, weight="bold"))
        if state["k"] < len(ids):
            r, c = ref_pts[ids[state["k"]]]
            ring.set_data([c], [r])
            fig.suptitle(f"{session}: click point {ids[state['k']]} (circled on the left) · n = skip · "
                         f"backspace = back", fontsize=10)
        fig.canvas.draw_idle()

    def advance():
        state["k"] += 1
        if state["k"] >= len(ids):
            state["done"] = True
            plt.close(fig)
        else:
            redraw()

    def on_click(ev):
        if ev.inaxes is ax and ev.button == 1 and not _zooming(fig) and state["k"] < len(ids):
            marks[ids[state["k"]]] = (float(ev.ydata), float(ev.xdata))
            advance()

    def on_key(ev):
        if ev.key == "n" and state["k"] < len(ids):
            marks.pop(ids[state["k"]], None)
            advance()
        elif ev.key == "backspace" and state["k"] > 0:
            state["k"] -= 1
            marks.pop(ids[state["k"]], None)
            redraw()

    redraw()
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return marks if state["done"] else None


def main() -> None:
    repo = project_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=repo / "experiments/session_register/configs/raw_blank.yaml")
    ap.add_argument("--reference", default=None, help="session whose points define the numbering (default: target)")
    ap.add_argument("--sessions", nargs="+", default=None, help="sessions to (re)mark; default: all not marked yet")
    ap.add_argument("--add", action="store_true",
                    help="add points: the reference keeps its points and gets new ones; every session already marked "
                         "(or those in --sessions) is asked only for the new points")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    path = resolve_data_path(cfg["landmarks_file"], repo)
    blanks = index_raw_blanks(resolve_data_path(cfg["raw_dir"], repo), frames=tuple(cfg["frames"]),
                              year=str(cfg["year"]))
    prep = dict(flat_sigma_px=float(cfg["flat_sigma_px"]), smooth_sigma_px=float(cfg["smooth_sigma_px"]))
    img = {s: flatten_vessels(session_image(v), **prep) for s, v in blanks.items()}
    mask = disk_mask(next(iter(img.values())).shape, radius_px=float(cfg["mask_radius_px"]) + 3)

    marks = load_landmarks(path)
    if path.is_file():
        reference = str(yaml.safe_load(path.read_text()).get("reference_session"))
    else:
        reference = str(args.reference or cfg["target_session"])
    if reference not in img:
        raise SystemExit(f"no raw blank file for the reference session {reference}")
    if args.add:
        if reference not in marks:
            raise SystemExit("--add needs an existing reference; run without it first")
        old_ids = set(marks[reference])
        new_ref = mark_reference(img[reference], mask, reference, marks[reference], keep_existing=True)
        new_ids = [str(i) for i in range(len(old_ids) + 1, len(new_ref) + 1)]
        marks[reference] = {**marks[reference], **{i: new_ref[i] for i in new_ids}}   # old ids and positions kept
        _save(path, marks, reference, prep)
        print(f"{reference}: {len(new_ids)} new points ({', '.join(new_ids) or 'none'}) -> {path}")
        todo = [s for s in (args.sessions or [s for s in marks if s != reference]) if s != reference]
        for s in todo:
            # ask the reference points numbered after this session's last mark: the new ones, or the rest of them
            # after a stop (rerun --add and press enter without clicking to continue)
            last = max((int(i) for i in marks.get(s, {})), default=0)
            ask = [i for i in marks[reference] if int(i) > last]
            if not ask:
                continue
            m = mark_session(img[reference], marks[reference], img[s], mask, s, reference,
                             existing=marks.get(s, {}), only_ids=ask)
            if m is None:
                print("stopped; marks so far are saved. To continue: rerun with --add and press enter at once")
                break
            marks[s] = m
            _save(path, marks, reference, prep)
            print(f"{s}: now {len(m)} of {len(marks[reference])} points -> {path}")
        return
    todo = args.sessions or [s for s in img if s not in marks]
    if reference in todo or reference not in marks:
        marks[reference] = mark_reference(img[reference], mask, reference, marks.get(reference, {}))
        _save(path, marks, reference, prep)
        print(f"{reference}: {len(marks[reference])} points -> {path}")
    for s in todo:
        if s == reference:
            continue
        m = mark_session(img[reference], marks[reference], img[s], mask, s, reference)
        if m is None:
            print("stopped; marks so far are saved")
            break
        marks[s] = m
        _save(path, marks, reference, prep)
        print(f"{s}: {len(m)} of {len(marks[reference])} points -> {path}")


if __name__ == "__main__":
    main()

"""Parse stimulus description CSV files from Data/EncoderData."""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

STIMULUS_COL = "stimulus (need to check r/d)"
POSITION_COL = "Stimulus Position"


@dataclass(frozen=True)
class StimulusSpec:
    monkey: str
    csv_date: str
    session_letter: str
    h5_session: str
    condition: str
    condition_num: int
    stimulus_text: str
    color: str
    shape_type: str
    size_deg: float | None
    pos_x_deg: float
    pos_y_deg: float
    is_blank: bool
    cortex_file: str | None
    # Optional fields used by contrast-curve / letter catalogs.
    rgb: tuple[int, int, int] | None = None
    letter: str | None = None
    source_path: str | None = None
    background_gray: int | None = None
    # How the catalog size was read (e.g. 'radius 0.4 -> diameter 0.8'); size_deg is always a DIAMETER.
    size_note: str | None = None


def monkey_catalog_path(encoder_data_root: Path, monkey: str) -> Path:
    """Find {Monkey}_VSDI_*.csv under EncoderData."""
    monkey_cap = monkey[:1].upper() + monkey[1:].lower()
    matches = sorted(encoder_data_root.glob(f"{monkey_cap}_VSDI_*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No catalog CSV for monkey={monkey!r} under {encoder_data_root}"
        )
    return matches[0]


def csv_date_to_h5_prefix(csv_date: str) -> str:
    day, month, year = (p.strip() for p in csv_date.split("/"))
    y = int(year)
    if y < 100:
        y += 2000
    return f"{int(day):02d}{int(month):02d}{str(y)[-2:]}"


def h5_session_id(csv_date: str, session_letter: str) -> str:
    return f"{csv_date_to_h5_prefix(csv_date)}{session_letter.lower()}"


def condition_label(condition_num: int) -> str:
    return f"condAN{condition_num}"


def _parse_position(text: str) -> tuple[float, float]:
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
    if len(nums) < 2:
        raise ValueError(f"Could not parse position from {text!r}")
    return nums[0], nums[1]


def _session_letter_from_cortex(cortex_file: str | None) -> str | None:
    if not cortex_file or not isinstance(cortex_file, str):
        return None
    base = cortex_file.strip().split("/")[-1]
    stem = base.rsplit(".", 1)[0]
    letter = stem[-1]
    return letter if letter.isalpha() else None


def _parse_session_letters(session_field: str) -> list[str]:
    """
    Parse Session column values such as ``a``, ``b``, or ``a,b,c``.

    Multi-letter blocks mean the same condition list applies to every listed
    recording session (e.g. 10/7/2018 → a,b; 24/7/2018 → a,b,c).
    """
    letters = [
        part.strip().lower()
        for part in str(session_field).split(",")
        if part.strip()
    ]
    out: list[str] = []
    for letter in letters:
        if len(letter) != 1 or not letter.isalpha():
            raise ValueError(f"Invalid session letter in Session={session_field!r}")
        if letter not in out:
            out.append(letter)
    return out


def size_as_diameter(text: str, value: float | None) -> tuple[float | None, str | None]:
    """Catalog sizes are sometimes a radius, sometimes a diameter. Return (diameter_deg, note).

    * '... radius'                 -> diameter = 2 * value
    * '... diameter'               -> diameter = value
    * 'diameter/radius?', 'd/r?'   -> unclear in the catalog; read as a diameter like the majority of the
                                      shapes catalog (points and circles labelled 'diameter'); note kept.
    """
    if value is None:
        return None, None
    lower = text.lower()
    unclear = ("d/r" in lower) or ("diameter/radius" in lower) or ("radius/diameter" in lower)
    if unclear:
        return value, f"catalog size unclear ('{value:g} d/r?'); read as diameter (majority convention)"
    if "radius" in lower:
        return 2.0 * value, f"catalog radius {value:g} -> diameter {2.0 * value:g}"
    if "diameter" in lower:
        return value, f"catalog diameter {value:g}"
    return value, None


def _parse_stimulus_text(text: str, *, bar_length_deg: float) -> tuple[str, str, float | None, bool]:
    raw = text.strip()
    lower = raw.lower()
    if "blank" in lower:
        return "none", "blank", None, True

    color = "black"
    if "white" in lower:
        color = "white"
    elif "black" in lower:
        color = "black"

    size_deg: float | None = None
    size_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:deg(?:ree)?s?)?\s*(?:diameter|radius|d/r)?",
        lower,
    )
    if size_match:
        size_deg = float(size_match.group(1))
    elif re.search(r"(\d+(?:\.\d+)?)\s*d(?:iameter)?/r", lower):
        pass

    if "point" in lower:
        return color, "point", size_deg, False
    if "triangle" in lower and "contour" in lower:
        return color, "triangle_contour", size_deg, False
    if "circle" in lower and "contour" in lower:
        return color, "circle_contour", size_deg, False
    if "filled circle" in lower or ("circle" in lower and "contour" not in lower):
        return color, "filled_circle", size_deg, False
    # All catalog bars are 1° long; ignore any length token in the CSV text
    # (legacy fallback was 0.3° and produced black_bar_*_0.3 stimulus_ids).
    if "bar vertical" in lower or "vertical bar" in lower:
        return color, "bar_vertical", float(bar_length_deg), False
    if "bar horizontal" in lower or "horizontal bar" in lower:
        return color, "bar_horizontal", float(bar_length_deg), False

    raise ValueError(f"Unrecognized stimulus description: {text!r}")


def parse_stimulus_rows(
    df: pd.DataFrame,
    *,
    monkey: str,
    bar_length_deg: float = 1.0,
) -> list[StimulusSpec]:
    """Expand grouped CSV rows into one StimulusSpec per condition."""
    rows: list[StimulusSpec] = []
    current_monkey = monkey
    current_date: str | None = None
    current_session_field: str | None = None
    current_position: tuple[float, float] | None = None
    current_cortex: str | None = None

    for _, row in df.iterrows():
        if pd.notna(row.get("Monkey")) and str(row["Monkey"]).strip():
            current_monkey = str(row["Monkey"]).strip().lower()

        if pd.notna(row.get("Date")) and str(row["Date"]).strip():
            current_date = str(row["Date"]).strip()
            current_session_field = (
                str(row["Session"]).strip() if pd.notna(row.get("Session")) else None
            )
            current_position = None
            current_cortex = None

        if pd.notna(row.get("cortex file")) and str(row["cortex file"]).strip():
            current_cortex = str(row["cortex file"]).strip()

        if pd.notna(row.get(POSITION_COL)) and str(row[POSITION_COL]).strip():
            current_position = _parse_position(str(row[POSITION_COL]))

        stim_text = row.get(STIMULUS_COL)
        if pd.isna(stim_text) or not str(stim_text).strip():
            continue

        if current_date is None or current_session_field is None:
            raise ValueError(f"Stimulus row missing session header: {stim_text!r}")
        if current_position is None:
            raise ValueError(
                f"Missing position for stimulus {stim_text!r} in session {current_date}"
            )

        raw_stim = str(stim_text).strip()
        cond_match = re.match(r"(?i)cond\s*(\d+)\s*:\s*(.*)$", raw_stim)
        if cond_match:
            cond_num = int(cond_match.group(1))
            desc = cond_match.group(2).strip()
        else:
            blank_match = re.match(r"(?i)cond\s*(\d+)\s+blank\s*$", raw_stim)
            if blank_match:
                cond_num = int(blank_match.group(1))
                desc = "blank"
            else:
                raise ValueError(f"Could not parse condition label from {stim_text!r}")

        # Prefer the Session column (supports "a,b" / "a,b,c"). Cortex-file
        # suffixes are only a fallback when Session is missing/empty — they must
        # not split one multi-session block across different conditions.
        try:
            session_letters = _parse_session_letters(current_session_field)
        except ValueError:
            session_letters = []
        if not session_letters:
            fallback = _session_letter_from_cortex(current_cortex)
            if fallback is None:
                raise ValueError(
                    f"Could not resolve session letter(s) for stimulus {stim_text!r} "
                    f"(Session={current_session_field!r}, cortex={current_cortex!r})"
                )
            session_letters = [fallback]

        color, shape_type, size_deg, is_blank = _parse_stimulus_text(
            desc, bar_length_deg=bar_length_deg
        )
        size_note = None
        if shape_type in ("point", "filled_circle", "circle_contour", "triangle_contour"):
            size_deg, size_note = size_as_diameter(desc, size_deg)
        elif shape_type in ("bar_vertical", "bar_horizontal"):
            size_note = f"bar length {size_deg:g} deg"
        # Known catalog error: the black triangle contour (cond3, at (0.6, -0.75)) is one stimulus, 0.4 RADIUS
        # (diameter 0.8) as labelled on 10/7/2018. 27/6/2018 (same .tim file) and 24/7/2018 label it '0.4 diameter',
        # which is wrong; draw it with diameter 0.8 everywhere.
        if shape_type == "triangle_contour" and size_deg is not None and abs(size_deg - 0.4) < 1e-9:
            size_deg = 0.8
            size_note = "catalog says '0.4 diameter' (error): same triangle as 10/7/2018 '0.4 radius' -> diameter 0.8"
        # Circle sizes corrected on 24/12/2026 (user decision). The black circle contour of cond4 is one stimulus, 0.3
        # RADIUS (diameter 0.6) as labelled on 10/7/2018; 27/6/2018 (same .tim / .sav files) and 24/7/2018 label it
        # '0.3 diameter'. The 29/5/2018 circles (filled and contour, 'd/r?') are read as radius 0.3 too: their V1
        # responses fit a 0.6 disc better than a 0.3 one (tools/stimulus_audit/size_from_response.py). The 29/5
        # points stay at diameter 0.1.
        if size_deg is not None and abs(size_deg - 0.3) < 1e-9 and (
            (shape_type == "circle_contour" and current_date in ("27/6/2018", "24/7/2018"))
            or (shape_type in ("circle_contour", "filled_circle") and current_date == "29/5/2018")
        ):
            size_deg = 0.6
            size_note = f"catalog says '{desc}': read as radius 0.3 -> diameter 0.6 (corrected 24/12/2026)"
        # Known catalog typo: 24/7/2018 lists 'Cond 6 Blank' AND 'cond6: black bar horizontal'. The recordings
        # have condAN7 (horizontal bar) and no condAN6 (blank trials are in a separate file), as in every other
        # shapes session, so the horizontal bar is condition 7.
        if current_date == "24/7/2018" and cond_num == 6 and shape_type == "bar_horizontal":
            cond_num = 7
            size_note = (size_note or "") + "; catalog says cond6 (typo): recordings have condAN7"

        for session_letter in session_letters:
            rows.append(
                StimulusSpec(
                    monkey=current_monkey,
                    csv_date=current_date,
                    session_letter=session_letter,
                    h5_session=h5_session_id(current_date, session_letter),
                    condition=condition_label(cond_num),
                    condition_num=cond_num,
                    stimulus_text=str(stim_text).strip(),
                    color=color,
                    shape_type=shape_type,
                    size_deg=size_deg,
                    pos_x_deg=current_position[0],
                    pos_y_deg=current_position[1],
                    is_blank=is_blank,
                    cortex_file=current_cortex,
                    size_note=size_note,
                )
            )

    return rows


def load_stimulus_catalog(
    catalog_path: Path,
    *,
    monkey: str,
    bar_length_deg: float = 1.0,
) -> pd.DataFrame:
    df = pd.read_csv(catalog_path)
    specs = parse_stimulus_rows(df, monkey=monkey, bar_length_deg=bar_length_deg)
    return pd.DataFrame([spec.__dict__ for spec in specs])


def stimulus_spec_from_mapping(row: dict) -> StimulusSpec:
    """Build a :class:`StimulusSpec` from a catalog / manifest row dict."""
    data = dict(row)
    for key in (
        "rgb",
        "letter",
        "source_path",
        "background_gray",
        "cortex_file",
        "size_deg",
    ):
        val = data.get(key, None)
        if val is None:
            data[key] = None
        elif isinstance(val, float) and np.isnan(val):
            data[key] = None
        elif isinstance(val, str) and val.strip().lower() in {"", "nan", "none"}:
            data[key] = None
    rgb = data.get("rgb")
    if isinstance(rgb, (list, tuple, np.ndarray)):
        data["rgb"] = tuple(int(x) for x in rgb)
    if data.get("background_gray") is not None:
        data["background_gray"] = int(data["background_gray"])
    allowed = {f.name for f in fields(StimulusSpec)}
    return StimulusSpec(**{k: data[k] for k in allowed if k in data})


def load_full_encoder_catalog(
    encoder_data_root: Path,
    *,
    monkey: str,
    bar_length_deg: float = 1.0,
    letters_root: Path | None = None,
) -> pd.DataFrame:
    """Shapes CSV plus contrast-curve / letter catalog (exclusions applied)."""
    from src.stimuli.contrast_letters_catalog import (
        contrast_letters_catalog_path,
        load_contrast_letters_catalog,
    )

    catalog_path = monkey_catalog_path(encoder_data_root, monkey)
    parsed = load_stimulus_catalog(
        catalog_path, monkey=monkey, bar_length_deg=bar_length_deg
    )
    contrast_path = contrast_letters_catalog_path(encoder_data_root)
    if contrast_path is None:
        return parsed
    letters = letters_root if letters_root is not None else encoder_data_root / "letters_stimuli"
    extra = load_contrast_letters_catalog(
        contrast_path, monkey=monkey, letters_root=letters
    )
    return pd.concat([parsed, extra], ignore_index=True)

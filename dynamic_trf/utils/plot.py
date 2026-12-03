"""
plot_segments.py - plot a sequence of signal segments on one time axis.

Inputs
    times     : array, shape (2, n_samples)   row 0 = start times, row 1 = end times
    signals   : array, shape (n_samples, len_signal)   one signal per row
    tags      : optional list of n_tags strings, drawn along the top of the plot
    tag_times : optional array of n_tags start times (seconds), one per tag.
                Tags are independent of the signals - any number, any times.
                (If tag_times is omitted, tags must have one entry per signal and
                are placed at each signal's start time.)

Segment i is signals[i], spread evenly from times[0, i] to times[1, i]:
    t = np.linspace(times[0, i], times[1, i], len_signal)

    from plot_segments import plot_segments

    times = np.array([[0, 4, 9],      # start times
                      [4, 9, 15]])    # end times
    signals = np.random.randn(3, 200)

    fig, ax = plot_segments(times, signals,
                            tags=["s", "ux", "n", "dh", "iy"],
                            tag_times=[0.0, 1.1, 2.0, 5.2, 6.0],
                            linestyle=["-", "--", ":"])
    fig.savefig("signals.png", dpi=200)

Rules
- Segments are drawn in column order, colours cycling through an 8-colour palette.
- The first segment whose end time is past `max_time` (default 30 s) stops the
  plotting: it and everything after it are skipped (or, with clip_overflow=True,
  that one segment is drawn up to max_time, then plotting stops).
- The figure width scales with the last end time actually drawn.
- Tags outside the plotted time range are not drawn. Each tag's marker takes the
  colour of the segment its time falls in (grey if it falls in a gap).
- Tags that would overlap are moved up into extra rows (up to max_tag_rows); a tag
  near the right edge is drawn to the left of its marker so it stays inside the plot.
  If they still can't fit, a warning suggests a larger inches_per_second.
- Signals of different lengths can be NaN-padded at the end; trailing NaNs are
  dropped so the real samples still span start -> end.
"""

import warnings
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory, offset_copy

# Modern, colour-blind-checked categorical palette (fixed order), plus chart chrome.
THEMES = {
    "light": {
        "colors": ["#257de0", "#f47230", "#00b894", "#f2a600",
                   "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "surface": "#ffffff",
        "ink": "#191919",
        "ink_2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
    },
    "dark": {
        "colors": ["#338ced", "#e76624", "#00a888", "#d28e05",
                   "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "surface": "#191919",
        "ink": "#efefef",
        "ink_2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
    },
}


def _check_list(name, values, n):
    if values is not None and len(values) != n:
        raise ValueError(f"{name} has {len(values)} entries but there are {n} segments")


def _build_segments(times, signals, labels, linestyle):
    """Check the input shapes and turn each column/row pair into a segment dict."""
    times = np.asarray(times, dtype=float)
    signals = np.asarray(signals, dtype=float)
    if signals.ndim == 1:                          # a single signal -> one row
        signals = signals[np.newaxis, :]

    if times.ndim != 2 or times.shape[0] != 2:
        hint = " (looks transposed - try times.T)" if times.ndim == 2 and times.shape[1] == 2 else ""
        raise ValueError(f"times must have shape (2, n_samples), got {times.shape}{hint}")
    n = times.shape[1]
    if signals.ndim != 2 or signals.shape[0] != n:
        raise ValueError(f"signals must have shape ({n}, len_signal) to match times, got {signals.shape}")
    _check_list("labels", labels, n)

    styles = [linestyle] if isinstance(linestyle, str) else list(linestyle)

    segs = []
    for i in range(n):
        start, end = times[0, i], times[1, i]
        if end < start:
            raise ValueError(f"Segment {i}: end ({end}) is before start ({start})")

        v = signals[i]
        valid = np.flatnonzero(~np.isnan(v))
        if valid.size:                             # drop trailing NaN padding
            v = v[: valid[-1] + 1]
        if v.size == 1:                            # a single value -> hold it across the segment
            v = np.repeat(v, 2)

        segs.append({
            "t": np.linspace(start, end, v.size),
            "values": v,
            "start": float(start),
            "end": float(end),
            "style": styles[i % len(styles)],
            "label": None if labels is None else labels[i],
        })
    return segs


def _clip(d, max_time):
    """Keep the part of a segment up to max_time, adding an interpolated point at the cut."""
    t, v = d["t"], d["values"]
    keep = t <= max_time
    if not keep.any():
        return None
    t_cut = np.append(t[keep], max_time)
    v_cut = np.append(v[keep], np.interp(max_time, t, v))
    return {**d, "t": t_cut, "values": v_cut, "end": float(max_time)}


def _draw_tags(ax, segs, theme, fontsize, max_rows):
    """Draw each segment's tag above the axes at its start time. Returns the height used (points)."""
    fig = ax.figure
    base = 9                   # points above the axes top for the first row
    row_h = fontsize * 1.8     # points between rows
    gap = 6                    # points between the marker and the text / between neighbours
    trans = blended_transform_factory(ax.transData, ax.transAxes)   # x in seconds, y in axes fraction

    texts = []
    for d in segs:
        a = ax.annotate(str(d["tag"]), xy=(d["start"], 1), xycoords=trans,
                        xytext=(gap, base), textcoords="offset points",
                        ha="left", va="center", fontsize=fontsize, color=theme["ink"],
                        annotation_clip=False)
        a.set_in_layout(False)                     # measure first, place later
        texts.append(a)

    # Lay the figure out once so pixel positions and text widths are real.
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72                              # pixels per point
    ax_right = ax.get_window_extent(renderer).x1

    # Geometry of each tag in pixels: marker at x, text to its right (or left near the edge).
    g, dot_r, pad = gap * px, 3.5 * px, 3 * px
    items = []
    for d, a in zip(segs, texts):
        x = ax.transData.transform((d["start"], 0))[0]
        tw = a.get_window_extent(renderer).width
        on_left = x + g + tw > ax_right            # would run off the right edge -> flip
        span = (x - g - tw, x + dot_r) if on_left else (x - dot_r, x + g + tw)
        items.append((d, a, x, on_left, span))

    # Place right-to-left (a tag's text runs to the right of its marker, so stems of tags
    # placed later, further left, don't cross text already placed); edge-flipped tags go last.
    items.sort(key=lambda it: (it[3], -it[2]))

    occupied = [[] for _ in range(max_rows)]       # per row: pixel spans taken by text or stems

    def overlap(row, lo, hi):
        return sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in occupied[row])

    rows_used, crowded = 0, 0
    for d, a, x, on_left, (left, right) in items:
        stem = (x - px, x + px)
        # Lowest row where the text fits AND its stem doesn't cut through a tag below;
        # if no row is free, the row with the least overlap.
        costs = [overlap(r, left - pad, right + pad)
                 + sum(overlap(q, stem[0] - pad, stem[1] + pad) for q in range(r))
                 for r in range(max_rows)]
        row = next((r for r, c in enumerate(costs) if c == 0), None)
        if row is None:
            row = int(np.argmin(costs))
            crowded += 1

        occupied[row].append((left, right))
        for q in range(row):
            occupied[q].append(stem)
        rows_used = max(rows_used, row + 1)

        y = base + row * row_h
        a.xyann = (-gap if on_left else gap, y)
        a.set_ha("right" if on_left else "left")
        a.set_in_layout(True)

        # thin stem from the axes top to the marker, then the marker in the segment's colour
        stem = ax.annotate("", xy=(d["start"], 1), xycoords=trans, xytext=(0, y),
                           textcoords="offset points", annotation_clip=False,
                           arrowprops=dict(arrowstyle="-", color=theme["axis"], lw=0.8,
                                           shrinkA=0, shrinkB=0))
        stem.set_in_layout(False)
        ax.add_artist(Line2D(
            [d["start"]], [1], transform=offset_copy(trans, fig=fig, y=y, units="points"),
            marker="o", markersize=5.5, color=d["color"], markeredgecolor=theme["surface"],
            markeredgewidth=1, clip_on=False, zorder=6,
        ))

    if crowded:
        warnings.warn(
            f"{crowded} of {len(items)} tags overlap - they are too dense for this width. "
            "Increase inches_per_second (and max_width) or max_tag_rows, or use a smaller "
            "tag_fontsize.", stacklevel=3)

    return base + (rows_used - 1) * row_h + fontsize * 0.6


def plot_segments(
    times,                    # shape (2, n_samples): row 0 = start, row 1 = end
    signals,                  # shape (n_samples, len_signal): one signal per row
    labels=None,              # optional list of n_samples names for the legend
    tags=None,                # optional list of tags (strings), drawn along the top of the plot
    tag_times=None,           # start time (s) of each tag; omit to use each signal's start time
    linestyle="-",            # one style for all ("-", "--", ":", "-."), or a list (one per segment, cycled)
    max_time=30.0,
    linewidth=2.0,
    clip_overflow=False,      # True: draw the overflowing segment up to max_time, then stop
    show_boundaries=False,    # faint vertical line where each segment starts
    legend=True,              # False: never draw the legend, even if labels are given
    tag_fontsize=8.5,
    max_tag_rows=4,           # how many rows overlapping tags may stack into
    theme="light",            # "light" or "dark"
    colors=None,              # optional custom colour list (cycled)
    inches_per_second=7,   # width scaling
    min_width=4.0,
    max_width=14.0,
    height=7,
    title=None,
    xlabel="Time (s)",
    ylabel=None,
    ax=None,
):
    """Plot signal segments on a shared time axis. Returns (fig, ax)."""
    t_ = THEMES[theme]
    palette = cycle(colors or t_["colors"])

    # 1) Decide what gets drawn (stop at the first segment ending past max_time).
    segs = _build_segments(times, signals, labels, linestyle)
    if tags is not None and tag_times is not None and len(tags) != len(tag_times):
        raise ValueError(f"tags has {len(tags)} entries but tag_times has {len(tag_times)}")
    if tags is not None and tag_times is None and len(tags) != len(segs):
        raise ValueError(f"tags has {len(tags)} entries but there are {len(segs)} signals "
                         "- pass tag_times to place tags at their own times")
    to_draw, skipped = [], 0
    for k, d in enumerate(segs):
        if d["end"] > max_time:
            clipped = _clip(d, max_time) if clip_overflow else None
            if clipped is not None:
                to_draw.append(clipped)
                skipped = len(segs) - k - 1
            else:
                skipped = len(segs) - k
            break
        to_draw.append(d)

    if not to_draw:
        raise ValueError(f"Nothing to plot: the first segment already ends past {max_time} s")

    last_end = max(d["end"] for d in to_draw)
    first_start = min(0.0, min(d["start"] for d in to_draw))

    # 2) Figure width follows the last end time.
    width = min(max_width, max(min_width, 1.6 + inches_per_second * (last_end - first_start)))
    if ax is None:
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    else:
        fig = ax.figure

    fig.patch.set_facecolor(t_["surface"])
    ax.set_facecolor(t_["surface"])

    # 3) Draw each segment: x = its time vector, y = its values.
    for d in to_draw:
        d["color"] = next(palette)
        ax.plot(
            d["t"], d["values"],
            color=d["color"], linestyle=d["style"], linewidth=linewidth, label=d["label"],
            solid_capstyle="round", solid_joinstyle="round", dash_capstyle="round", zorder=3,
        )
        if show_boundaries:
            ax.axvline(d["start"], color=t_["axis"], linewidth=0.8, linestyle=(0, (2, 3)), zorder=1)

    # 4) Modern, quiet chrome.
    pad = 0.01 * (last_end - first_start or 1)
    ax.set_xlim(first_start - pad, last_end + pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=max(4, int(width * 1.2)), steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    ax.grid(axis="y", color=t_["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t_["axis"])
    ax.tick_params(axis="x", colors=t_["ink_2"], length=3, labelsize=9)
    ax.tick_params(axis="y", colors=t_["ink_2"], length=0, labelsize=9)

    if xlabel:
        ax.set_xlabel(xlabel, color=t_["ink_2"], fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=t_["ink_2"], fontsize=9)

    if legend and any(d["label"] for d in to_draw):
        n = sum(1 for d in to_draw if d["label"])
        per_row = max(1, int(fig.get_figwidth() / 1.35))     # how many legend entries fit per row
        leg = fig.legend(loc="outside lower left", ncols=min(n, per_row), frameon=False,
                         fontsize=8.5, handlelength=2.2, columnspacing=1.4)
        for txt in leg.get_texts():
            txt.set_color(t_["ink_2"])

    # 5) Tags along the top (done after everything else so the layout is final when measuring).
    top = 10                                       # points between the axes top and the title row
    tagged = []
    if tags is not None and tag_times is None:     # one tag per signal, at the signal's start
        tagged = [{"tag": tg, "start": d["start"], "color": d["color"]}
                  for tg, d in zip(tags, to_draw)]
    elif tags is not None:                         # tags with their own start times
        lo, hi = first_start, last_end
        for tg, tt in zip(tags, np.asarray(tag_times, dtype=float).ravel()):
            if not lo <= tt <= hi:                 # outside the plotted range -> not drawn
                continue
            # marker colour = the segment this time falls in (later segment wins at a boundary)
            seg = next((d for d in reversed(to_draw) if d["start"] <= tt <= d["end"]), None)
            tagged.append({"tag": tg, "start": float(tt),
                           "color": seg["color"] if seg else t_["ink_2"]})
    tagged = [d for d in tagged if d["tag"] not in (None, "")]
    if tagged:
        top = _draw_tags(ax, tagged, t_, tag_fontsize, max_tag_rows) + 10

    if title:
        ax.set_title(title, loc="left", color=t_["ink"], fontsize=12, fontweight="bold", pad=top)
    if skipped:
        ax.annotate(
            f"{skipped} more segment{'s' if skipped != 1 else ''} not shown (past {max_time:g} s)",
            xy=(1, 1), xycoords="axes fraction", xytext=(0, top), textcoords="offset points",
            ha="right", va="bottom", fontsize=8, color=t_["ink_2"],
        )

    return fig, ax


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    len_signal = 200

    # times: (2, n_samples) - row 0 start, row 1 end. Last two segments end past 30 s.
    starts = np.array([0, 4, 8.5, 12, 17, 20.5, 25, 28, 34])
    ends   = np.array([4, 8.5, 12, 17, 20.5, 25, 28, 34, 40])
    times = np.vstack([starts, ends])
    n_samples = times.shape[1]

    # signals: (n_samples, len_signal) - one row per segment
    x = np.linspace(0, 1, len_signal)
    shapes = [
        np.sin(2 * np.pi * 2 * x),
        -1 + 2 * x,
        1.5 * np.exp(-4 * x) * np.cos(2 * np.pi * 4 * x),
        np.cumsum(rng.standard_normal(len_signal)) / np.sqrt(len_signal),
    ]
    signals = np.stack([shapes[i % 4] + 0.06 * rng.standard_normal(len_signal) for i in range(n_samples)])
    # Tags with their own times - not tied to the segment boundaries.
    tags = ["cue", "go", "stim A", "probe", "stim B", "probe", "stim C", "rest", "late"]
    tag_times = [1.0, 6.2, 9.0, 14.5, 18.0, 22.3, 25.5, 27.0, 33.0]   # "late" is past 30 s -> not drawn

    print("times:", times.shape, " signals:", signals.shape, " tags:", len(tags))

    fig, _ = plot_segments(
        times, signals, tags=tags, tag_times=tag_times,
        linestyle=["-", "--", ":", "-."],
        title="Signal segments", ylabel="Amplitude", show_boundaries=True,
    )
    fig.savefig("demo_light.png", dpi=150)

    # Phoneme tags (TIMIT-style) over a short utterance: many tags, each with its own start time.
    # (TIMIT .PHN files give start/end in samples at 16 kHz - divide by 16000 for seconds.)
    phones = ["s", "ux", "n", "dh", "iy", "q", "aa", "f", "ix", "s", "epi", "w", "er", "kcl", "k",
              "l", "ey", "m", "dcl", "d", "q", "aa", "l", "hh", "er", "tcl", "t", "aa", "m"]
    durs = [.10, .08, .06, .04, .06, .03, .10, .08, .05, .09, .02, .05, .08, .06, .04,
            .05, .10, .07, .04, .02, .03, .10, .07, .05, .07, .05, .04, .12, .10]
    phone_starts = 0.15 + np.concatenate([[0], np.cumsum(durs)[:-1]])
    utt_end = phone_starts[-1] + durs[-1] + 0.1

    t3 = np.array([[0.0, 0.85, 1.75],                  # three signal segments over the utterance
                   [0.85, 1.75, utt_end]])
    xx = np.linspace(0, 1, 400)
    s3 = np.stack([np.sin(2 * np.pi * 9 * xx + k) * (0.4 + 0.6 * np.sin(np.pi * xx))
                   + 0.08 * rng.standard_normal(xx.size) for k in range(3)])

    fig, _ = plot_segments(t3, s3, tags=phones, tag_times=phone_starts,
                           inches_per_second=5, title="Soon the office work claimed all her time",
                           show_boundaries=True)
    fig.savefig("demo_phones.png", dpi=150)
    print("saved demo_light.png, demo_phones.png")
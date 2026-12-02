#!/usr/bin/env python
"""Camera-ready figures for the report -> figures/ (PNG 300 dpi + PDF).

  fig1_sibilants   /ʂa/ and /ʂu/ (item 01, repetition 1; chosen before analysis):
                   waveform + IPA tier + wideband spectrogram (0-12 kHz) for reference and
                   clone side by side, fricative boxed, middle 40 ms hatched, CoG line;
                   right column: spectra of the middle 40 ms with CoG marked.
  fig3_tone3       t3_01_r1 (牛奶; chosen before analysis): waveform + IPA tier + spectrogram
                   (0-5 kHz) + F0 track for reference and clone; frames without F0 under the
                   standard tracker are shaded.
  fig2_cog_tokens  CoG of every token by category, reference vs clone, lines join the
                   same sentence id across conditions.
  fig4_creak       share of each final Tone 3 rhyme without F0 (standard tracker),
                   reference vs clone, one line per token.

Colour + line style + marker shape all encode condition, so the figures survive
greyscale printing. MFA phone labels carry dictionary tones; tone letters are removed
in the IPA tier because they are not measured values.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import parselmouth  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from parselmouth.praat import call  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
A24 = ROOT / "audio" / "24k"
TG = ROOT / "analysis" / "textgrids"
RES = ROOT / "analysis" / "results"

STYLE = {  # condition -> colour, line style, marker, label
    "reference": dict(color="#1757ac", ls="-", marker="o", label="Reference (author)"),
    "clone": dict(color="#f47230", ls="--", marker="^", label="Clone, prompt 1"),
    "clone_prompt2": dict(color="#555555", ls=":", marker="s", label="Clone, prompt 2"),
}
SHORT = {"reference": "Reference", "clone": "Clone,\nprompt 1", "clone_prompt2": "Clone,\nprompt 2"}
TONES = "˥˦˧˨˩"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333",
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def tier(cond, i, name):
    tg = call("Read from file", str(TG / cond / f"{i}.TextGrid"))
    t = next(k for k in range(1, call(tg, "Get number of tiers") + 1) if call(tg, "Get tier name", k) == name)
    out = []
    for j in range(1, call(tg, "Get number of intervals", t) + 1):
        lab = call(tg, "Get label of interval", t, j).strip()
        if lab:
            out.append((call(tg, "Get start time of interval", t, j), call(tg, "Get end time of interval", t, j), lab))
    return out


MFA_TO_IPA = {"aj": "ai", "aw": "au", "ej": "ei", "ow": "ou"}


def strip_tone(s):
    s = "".join(ch for ch in s if ch not in TONES)
    return MFA_TO_IPA.get(s, s)


def draw_wave_tier_spec(ax_w, ax_t, ax_s, snd, t0, t1, phones, fmax, dyn=50):
    part = snd.extract_part(t0, t1)
    x = part.values[0]
    tt = np.linspace(0, t1 - t0, len(x))
    ax_w.plot(tt, x / np.abs(x).max(), color="#222222", lw=0.4)
    ax_w.set_ylim(-1.05, 1.05)
    ax_w.set_yticks([])
    ax_w.set_xticks([])
    ax_w.spines["bottom"].set_visible(False)
    sp = part.to_spectrogram(window_length=0.005, maximum_frequency=fmax, time_step=0.002, frequency_step=20)
    db = 10 * np.log10(sp.values + 1e-20)
    db = np.clip(db, db.max() - dyn, db.max())
    ax_s.pcolormesh(sp.xs() - part.xmin, sp.ys() / 1000, db, cmap="Greys", shading="auto", rasterized=True)
    ax_s.set_ylim(0, fmax / 1000)
    ax_s.set_xlim(0, t1 - t0)
    ax_w.set_xlim(0, t1 - t0)
    ax_t.set_xlim(0, t1 - t0)
    ax_t.set_ylim(0, 1)
    ax_t.axis("off")
    for a, b, lab in phones:
        if b <= t0 or a >= t1:
            continue
        for edge in (a, b):
            if t0 < edge < t1:
                for ax in (ax_w, ax_s):
                    ax.axvline(edge - t0, color="#777777", lw=0.5, ls=":")
                ax_t.axvline(edge - t0, color="#777777", lw=0.5, ls=":")
        if (min(b, t1) - max(a, t0)) / (b - a) < 0.6:   # label only phones mostly inside the window
            continue
        mid = (max(a, t0) + min(b, t1)) / 2 - t0
        ax_t.text(mid, 0.5, strip_tone(lab), ha="center", va="center", fontsize=8)
    ax_s.set_xlabel("Time (s)")


def mid_spectrum(snd, a, b):
    hp = call(snd, "Filter (pass Hann band)", 100, 0, 100)
    m = (a + b) / 2
    seg = call(hp, "Extract part", m - 0.02, m + 0.02, "Hamming", 1, "no")
    spec = call(seg, "To Spectrum", "yes")
    f = spec.xs()
    p = 10 * np.log10(spec.values[0] ** 2 + spec.values[1] ** 2 + 1e-30)
    k = 24  # ~600 Hz Hann smoothing at 25 Hz bins
    w = np.hanning(k) / np.hanning(k).sum()
    ps = np.convolve(p, w, mode="same")
    keep = (f >= 300) & (f <= 11700)        # drop convolution edges
    f, ps = f[keep], ps[keep]
    return f, ps - ps.max()


SPAN = 0.47  # s; common time span for the paired panels of Figure 1


def fig1():
    """Portrait, full text width: per word, reference | clone spectrograms, then a wide spectrum panel."""
    cog = pd.read_csv(RES / "cog.csv").set_index(["condition", "id"])
    rows = [("cog_sha_01_r1", "shāmò 'desert', /ʂ/ before /a/"),
            ("cog_shu_01_r1", "shūběn 'book', /ʂ/ before /u/")]
    fig = plt.figure(figsize=(6.2, 8.4))
    # per word: wave, tier, spectrogram, gap, spectrum; plus a gap between words
    gs = GridSpec(11, 2, figure=fig, height_ratios=[0.55, 0.25, 2.1, 1.05, 1.5, 1.0, 0.55, 0.25, 2.1, 1.05, 1.5],
                  hspace=0.1, wspace=0.1)
    for r, (i, title) in enumerate(rows):
        base = 6 * r
        spec_ax = fig.add_subplot(gs[base + 4, :])
        for c, cond in enumerate(["reference", "clone"]):
            st = STYLE[cond]
            rec = cog.loc[(cond, i)]
            words = tier(cond, i, "words")
            t0 = words[1][0]                  # start of 把
            t1 = words[2][1] + 0.03           # end of the target syllable
            ax_w = fig.add_subplot(gs[base, c])
            ax_t = fig.add_subplot(gs[base + 1, c])
            ax_s = fig.add_subplot(gs[base + 2, c])
            snd = parselmouth.Sound(str(A24 / cond / f"{i}.wav"))
            draw_wave_tier_spec(ax_w, ax_t, ax_s, snd, t0, t1, tier(cond, i, "phones"), 12000)
            for ax in (ax_w, ax_t, ax_s):
                ax.set_xlim(0, SPAN)          # same seconds per cm in both columns
            a, b = rec.start - t0, rec.end - t0
            ax_s.add_patch(Rectangle((a, 0.15), b - a, 11.7, fill=False, ec=st["color"], lw=1.8, ls=st["ls"]))
            m = (a + b) / 2
            ax_s.add_patch(Rectangle((m - 0.02, 0.15), 0.04, 11.7, fill=False, hatch="////", ec=st["color"], lw=0))
            ax_s.plot([a, b], [rec.cog_hz / 1000] * 2, color=st["color"], lw=2.2, ls=st["ls"])
            ax_s.text(b + 0.008, rec.cog_hz / 1000, f"CoG\n{rec.cog_hz:,.0f} Hz", fontsize=8.5, va="center",
                      bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
            if c == 0:
                ax_s.set_ylabel("Frequency (kHz)")
            else:
                ax_s.set_yticklabels([])
            ax_s.text(0.02, 0.97, st["label"].split(" (")[0], transform=ax_s.transAxes, ha="left", va="top", fontsize=8.5,
                      color=st["color"], fontweight="bold", zorder=10, bbox=dict(fc="white", ec="none", alpha=0.95, pad=1.5))
            if c == 0:
                ax_w.set_title(title, fontsize=10, fontweight="bold", loc="left", x=0.0)
            f, p = mid_spectrum(snd, rec.start, rec.end)
            spec_ax.plot(f / 1000, p, color=st["color"], ls=st["ls"], lw=1.4, label=st["label"])
            spec_ax.axvline(rec.cog_hz / 1000, color=st["color"], ls=st["ls"], lw=1.1)
        spec_ax.set_xlim(0, 12)
        spec_ax.set_ylim(-40, 3)
        spec_ax.set_xlabel("Frequency (kHz)")
        spec_ax.set_ylabel("Level (dB re. peak)")
        spec_ax.set_title("Spectrum of the middle 40 ms (vertical lines = CoG)", fontsize=8.5, loc="left")
        spec_ax.grid(axis="y", color="#dddddd", lw=0.5)
        spec_ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    save(fig, "fig1_sibilants")


def f0_values(snd, ts, floor, vt):
    p = call(snd, "To Pitch (ac)", 0.005, floor, 15, "no", 0.03, vt, 0.01, 0.35, 0.14, 300)
    return np.array([p.get_value_at_time(t) for t in ts])


def fig2(i="t3_01_r1"):
    tv = pd.read_csv(RES / "t3_voice.csv").set_index(["condition", "id"])
    conds = [c for c in STYLE if (c, i) in tv.index]
    fig = plt.figure(figsize=(2.3 * len(conds), 5.6))
    gs = GridSpec(4, len(conds), figure=fig, height_ratios=[0.8, 0.35, 2.0, 1.8], hspace=0.12, wspace=0.1)
    span = max(tv.loc[(cd, i)].rime_end + 0.06 - (tier(cd, i, "words")[-2][0] - 0.03) for cd in conds)
    for c, cond in enumerate(conds):
        st = STYLE[cond]
        rec = tv.loc[(cond, i)]
        words = tier(cond, i, "words")
        t0 = words[-2][0] - 0.03          # start of 牛
        t1 = rec.rime_end + 0.06
        snd = parselmouth.Sound(str(A24 / cond / f"{i}.wav"))
        ax_w = fig.add_subplot(gs[0, c])
        ax_t = fig.add_subplot(gs[1, c])
        ax_s = fig.add_subplot(gs[2, c])
        ax_f = fig.add_subplot(gs[3, c])
        draw_wave_tier_spec(ax_w, ax_t, ax_s, snd, t0, t1, tier(cond, i, "phones"), 5000)
        ax_s.set_xlabel("")
        ax_s.set_xticklabels([])
        ts = np.arange(t0 + 0.03, t1, 0.005)   # from the onset of 牛 (excludes the tail of 買)
        std = f0_values(snd, ts, 50, 0.45)
        rel = f0_values(snd, ts, 40, 0.25)
        x = ts - t0
        only_rel = np.isnan(std) & ~np.isnan(rel)
        ax_f.plot(x, std, st["marker"], ms=3.2, color=st["color"], label="standard (50–300 Hz)")
        ax_f.plot(x[only_rel], rel[only_rel], st["marker"], ms=3.2, mfc="none", mec=st["color"], mew=0.7,
                  label="relaxed only (40 Hz, 0.25)")
        a, b = rec.rime_start - t0, rec.rime_end - t0
        inside = (ts >= rec.rime_start) & (ts <= rec.rime_end)
        for k in np.where(inside & np.isnan(std))[0]:
            for ax in (ax_s, ax_f):
                ax.axvspan(x[k] - 0.0025, x[k] + 0.0025, color="#bbbbbb", alpha=0.35, lw=0)
        for ax in (ax_s, ax_f):
            ax.axvline(a, color=st["color"], lw=1.4, ls=st["ls"])
            ax.axvline(b, color=st["color"], lw=1.4, ls=st["ls"])
        ax_s.text(0.02, 0.97, f"{rec.untrackable_pct:.0f}% without F0", transform=ax_s.transAxes,
                  ha="left", va="top", fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
        for ax in (ax_w, ax_t, ax_s, ax_f):
            ax.set_xlim(0, span)
        ax_f.set_ylim(35, 170)
        ax_f.set_xlabel("Time (s)")
        ax_f.grid(axis="y", color="#dddddd", lw=0.5)
        if c == 0:
            ax_s.set_ylabel("Frequency (kHz)")
            ax_f.set_ylabel("F0 (Hz)")
        else:
            ax_s.set_yticklabels([])
            ax_f.set_yticklabels([])
        ax_w.set_title(st["label"])
        if c == 0:
            ax_f.legend(loc="upper left", fontsize=6, frameon=True, facecolor="white", edgecolor="none",
                        framealpha=0.95, handletextpad=0.2)
    save(fig, "fig3_tone3")


def fig3():
    cog = pd.read_csv(RES / "cog.csv")
    conds = [c for c in STYLE if c in set(cog.condition)]
    off = np.linspace(-0.22, 0.22, len(conds)) if len(conds) > 2 else np.array([-0.15, 0.15])
    order = [("sh_a", "/ʂ/ + /a/"), ("s_a", "/s/ + /a/"), ("sh_u", "/ʂ/ + /u/"), ("s_u", "/s/ + /u/")]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for k, (cat, lab) in enumerate(order):
        sub = cog[cog.target == cat]
        for cid in sorted(sub.id.unique()):
            ys = [sub[(sub.id == cid) & (sub.condition == cnd)].cog_hz.iloc[0] for cnd in conds]
            ax.plot(k + off, ys, color="#bbbbbb", lw=0.6, zorder=1)
        for dx, cond in zip(off, conds):
            st = STYLE[cond]
            v = sub[sub.condition == cond].cog_hz
            ax.plot([k + dx] * len(v), v, st["marker"], color=st["color"], ms=4.5, mec="white", mew=0.6,
                    zorder=3, label=st["label"] if k == 0 else None)
            ax.plot([k + dx - 0.07, k + dx + 0.07], [v.mean()] * 2, color=st["color"], lw=2, zorder=2)
    ax.set_xticks(range(4), [lab for _, lab in order])
    ax.set_ylabel("Spectral centre of gravity (Hz)")
    ax.set_ylim(2500, 9000)
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, "fig2_cog_tokens")


def fig4():
    """F0-gap index per token; marker fill = visual creak label (filled clear, half possible, open no)."""
    tv = pd.read_csv(RES / "t3_voice.csv")
    lab = pd.read_csv(RES / "t3_creak_labels.csv").set_index(["condition", "id"]).creak
    conds = [c for c in STYLE if c in set(tv.condition)]
    fig, ax = plt.subplots(figsize=(1.5 + 1.25 * len(conds), 3.2))
    piv = tv.pivot(index="id", columns="condition", values="untrackable_pct")[conds]
    for _, r in piv.iterrows():
        ax.plot(range(len(conds)), r.values, color="#bbbbbb", lw=0.7, zorder=1)
    for x, cond in enumerate(conds):
        st = STYLE[cond]
        v = piv[cond].values
        jit = np.zeros(len(v))
        order = np.argsort(v)                    # spread near-tied values (within 4 points) horizontally
        groups, cur = [], [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            if v[b] - v[a] <= 4:
                cur.append(b)
            else:
                groups.append(cur)
                cur = [b]
        groups.append(cur)
        for g in groups:
            jit[g] = (np.arange(len(g)) - (len(g) - 1) / 2) * 0.09
        for xi, yi, tid in zip(x + jit, v, piv.index):
            c = lab.get((cond, tid), "")
            fill = {"clear": "full", "possible": "left"}.get(c, "none")
            ax.plot(xi, yi, st["marker"], color=st["color"], ms=6.5, mew=0.9, fillstyle=fill,
                    markerfacecoloralt="white", zorder=3, ls="none")
        med = piv[cond].median()
        ax.plot([x - 0.12, x + 0.12], [med] * 2, color=st["color"], lw=2, ls=st["ls"], zorder=2)
        ax.text(x + 0.16, med, f"{med:.0f}%", va="center", fontsize=7)
    ax.set_xticks(range(len(conds)), [SHORT[c] for c in conds])
    ax.set_xlim(-0.4, len(conds) - 0.4)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Final rhyme without F0 (%)")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", color="k", ls="none", ms=6, fillstyle=f, markerfacecoloralt="white")
          for f in ("full", "left", "none")]
    ax.legend(hs, ["creak: clear", "possible", "none"], frameon=False, fontsize=6.5,
              loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    save(fig, "fig4_creak")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"[report_figures] {OUT / name}.png/.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()

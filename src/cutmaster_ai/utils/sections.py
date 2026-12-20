"""Song sections on the bar grid (D1): bar-synchronous self-similarity segmentation.

Our code (MIT), after McFee and Ellis, "Analyzing song structure with spectral clustering", ISMIR
2014. No model weights and nothing downloaded: the work is signal processing on librosa features
(ISC), scipy and scikit-learn (BSD-3-Clause), over the bar starts the beat engine found.

1. Features per bar: a constant-Q spectrum in dB (median over the bar; harmony and timbre) and 20
   MFCCs (mean over the bar).
2. A recurrence matrix of the bars (which bars sound alike, ``width=3`` so a bar is not "like" its
   neighbour just for being next to it), a median filter along the time-lag axis to keep the
   diagonal stripes of a repeated passage, and a path graph of how smoothly one bar leads to the
   next; the two are balanced by ``mu`` as in the paper.
3. The normalised Laplacian's eigenvectors, median-filtered over 5 bars (9 smears a four bar bridge:
   measured), k-means with a fixed seed on the first ``k`` of them. ``k`` is the largest one (2 to 8)
   whose eigengap is at least half the biggest.
4. A section is a run of bars with one cluster; a run under two bars joins the neighbour it sounds
   more like. Letters (A, B, ...) follow first appearance, not cluster number.

Names such as verse or chorus are a guess from how often a part returns and how loud it is
(``role_source: "heuristic"``); the method knows repeats, not lyrics.

Experimental: the method is exact on a clean synthetic pop form and has not been scored on real
music yet (the SALAMI check of the plan is still to run).

All-In-One (MIT code and weights) is a Replicate-only choice that does not install on current
software: ``section_model="allin1"`` is refused until that backend exists (``ALLIN1_REPLICATE``).
"""

from __future__ import annotations

import importlib

from ..errors import InvalidAddress
from . import beats as _beats
from .beats import BeatsUnavailable
from .lazy_numpy import np

__all__ = [
    "ALLIN1_LICENCE",
    "ALLIN1_REPLICATE",
    "METHODS",
    "MIN_BARS",
    "guess_roles",
    "segment",
    "x_realtime",
]

#: ``section_model`` choices: ours (the default) and All-In-One (Replicate, not available yet).
METHODS = ("ssm", "allin1")
ALLIN1_REPLICATE = (
    "sakemin/all-in-one-music-structure-analyzer:"
    "001b4137be6ac67bdc28cb5cffacf128b874f530258d033de23121e785cb7290"
)
ALLIN1_LICENCE = "MIT"
#: The recurrence matrix looks ``WIDTH`` bars either side of a bar and its filters need room: librosa
#: raises under ``2 * WIDTH + 3`` bars (8 bars crashed it), so that is the least that can be analysed.
WIDTH = 3
MIN_BARS = 2 * WIDTH + 3
#: A bar quieter than this (RMS, dBFS) is silence; silent bars at either end are one silent section
#: that is left out of the clustering (they would form a cluster of their own and skew the rest).
SILENCE_DB = -60.0
SILENT_LETTER = "S"
#: Bars shorter than this are joined (every 2nd, 3rd... start) before the recurrence matrix: a tracker
#: that hears 2-beat bars at 100 BPM gives 1.2 s bars and 35 sections in a three minute song.
MIN_BAR_S = 2.0
#: Bars of this length or more are left alone (a tracker's 2 s bars come out as 1.9999 s).
JOIN_BELOW_S = 0.9 * MIN_BAR_S
#: A section is at least this long (and at least ``MIN_SECTION_BARS`` bars): shorter parts join the
#: neighbour they sound more like.
MIN_SECTION_S = 6.0
#: Silence at either end of this length or more is its own section, found from the audio's level
#: (a beat tracker places no bars in silence).
MIN_SILENT_S = 4.0
#: A jump of the level by this much (dB, mean of 1.5 s after against 1.5 s before) is a boundary
#: whatever the harmony does: a hard cut, a breakdown, a drop.
JUMP_DB = 20.0
JUMP_WINDOW_S = 1.5
#: A jump this close to a boundary moves it to the jump; further away it adds one.
JUMP_SNAP_S = 6.0
#: A jump this close to the start or end of the music is part of the intro or tail, not a boundary.
JUMP_EDGE_S = 6.0
LEVEL_HOP_S = 0.1
#: The repeat score (``_repeat_score``) from which verse and chorus are guessed at all.
REPEAT_STRONG = 0.45
#: Audio whose bars differ from the song's mean bar by less than this (dB, RMS over the constant-Q
#: bins) is steady: a tone, a drone, stationary noise. There is nothing to segment.
STEADY_DB = 2.0
#: A part shorter than this many bars joins its more similar neighbour.
MIN_SECTION_BARS = 2
HOP = 512
BINS_PER_OCTAVE = 36
N_BINS = 252
N_MFCC = 20
#: Median filter over the eigenvectors, in bars (9, librosa's example, smears a four bar bridge).
EIGEN_FILTER_BARS = 5
K_MIN, K_MAX = 2, 8
#: ``k`` is the largest one whose eigengap is at least this share of the biggest gap: the biggest gap
#: alone merged a verse into its chorus on the test song (gaps 0.168 for k=3, 0.128 for k=4), and a
#: part split in two is cheaper than two parts run together (a split shares its letter's colour).
GAP_SHARE = 0.5
NO_REPEAT_NOTE = (
    "no repeated structure was found: no part returns, so there is no chorus to name (a "
    "through-composed piece, a recording with little repetition, or bars that are off the beat)"
)
STEADY_NOTE = (
    "the sound hardly changes from one 2 s piece to the next: one section, no structure to find "
    "(the beat tracker found no bars either)"
)
WEAK_REPEAT_NOTE = (
    "the parts that share a letter are not alike enough to call a repeat: no verse or chorus is "
    "guessed (intro and outro still are, from position and level)"
)
_ROLE_NOTE = (
    "role_guess is a heuristic from how often a part returns and how loud it is (role_source "
    "'heuristic'): listen before relying on a name"
)


_WARM = False
MODEL_ID = "ssm-sections"


def x_realtime() -> float:
    """How many times faster than the audio this runs on this CPU: the register's figure (an Apple M4
    Pro, 12 cores) scaled by this machine's cores, as ``utils.beat_this.x_realtime`` does."""
    from . import model_register

    spec = model_register.get_model(MODEL_ID)
    speed = spec.speed.get("cpu") if spec else None
    return max(10.0, (speed.value if speed else 80.0) * _beats.machine_scale(0.25))


def cold_start_s() -> float:
    """Seconds a first run adds while numba compiles the constant-Q code: 0 once this process has run
    one or numba's cache is on disk (the same test as the librosa beat engine's)."""
    return 0.0 if _WARM else _beats.cold_start_s()


def require() -> None:
    """Raise ``BeatsUnavailable`` before any audio is decoded when librosa, scipy or scikit-learn is missing."""
    _libs()


def _scipy():
    import scipy.ndimage
    import scipy.sparse.csgraph
    from scipy import linalg
    from sklearn.cluster import KMeans

    return scipy.ndimage, scipy.sparse.csgraph, linalg, KMeans


def _libs():
    """librosa, after checking that scipy and scikit-learn import (``BeatsUnavailable`` when one does not)."""
    try:
        _scipy()
        return importlib.import_module("librosa")
    except ImportError as exc:
        raise BeatsUnavailable(
            f"sections need librosa, scipy and scikit-learn (pip install 'cutmaster-ai[beats]'): {exc}"
        ) from exc


def _bars(bar_starts_s, beats_s, beats_per_bar: int, duration_s: float):
    """``(bar start times, source)``: the given bar starts, else every Nth beat, else none."""
    starts = [float(t) for t in bar_starts_s if 0 <= t < duration_s]
    source = "bar_starts"
    if len(starts) < MIN_BARS and beats_s:
        beats = [float(t) for t in beats_s if 0 <= t < duration_s]
        every = beats[:: max(1, int(beats_per_bar))]
        if len(every) > len(starts):
            starts, source = every, "beats_every_nth"
    return starts, source


def _regroup(starts):
    """``(starts, m)``: every ``m``-th start so that bars are at least ``MIN_BAR_S`` long (m = 1: unchanged)."""
    if len(starts) < 2:
        return starts, 1
    median = float(np.median(np.diff(starts)))
    m = 1 if median >= JOIN_BELOW_S else int(np.ceil(MIN_BAR_S / median))
    return starts[::m], m


def _one_section(y, sr: int, t0: float, t1: float) -> dict:
    """The one section a steady sound is (no bars to count: the tracker found none)."""
    return {
        "letter": "A",
        "bars": max(1, round((t1 - t0) / MIN_BAR_S)),
        "start_s": round(t0, 3),
        "end_s": round(t1, 3),
        "loudness_db": round(_rms_db(y, t0, t1, sr), 1),
        "confidence": 1.0,
    }


def _silent_section(y, sr: int, t0: float, t1: float, bar_s: float) -> dict:
    return {
        "letter": SILENT_LETTER,
        "bars": max(1, round((t1 - t0) / bar_s)) if bar_s else 1,
        "start_s": round(t0, 3),
        "end_s": round(t1, 3),
        "loudness_db": round(_rms_db(y, t0, t1, sr), 1),
        "confidence": 1.0,
    }


def _repeat_score(sections: list[dict], cqt_bars, edges) -> float | None:
    """How alike the parts that share a letter are, bar by bar: ``None`` when no letter repeats.

    Each bar's constant-Q (in dB, with the song's mean removed) is a unit vector; two sections of one
    letter are compared bar against bar from their starts, and the score is the mean cosine over
    all such pairs. A repeat that keeps its progression scores 0.5 and more (a synthetic song with
    exact repeats 0.99, the real pop and EDM tracks measured 0.56 to 0.62 where it is clear, 0.22 to
    0.30 where the parts only share a sound); a drifting improvisation also reaches 0.4, so
    ``REPEAT_STRONG`` sits above that.
    """
    z = cqt_bars - cqt_bars.mean(axis=1, keepdims=True)
    z = z / np.maximum(np.linalg.norm(z, axis=0, keepdims=True), 1e-9)
    last = z.shape[1] - 1
    spans = []
    for sec in sections:
        if sec["letter"] == SILENT_LETTER:
            continue
        a = int(np.searchsorted(edges, sec["start_s"] - 1e-6))
        b = int(np.searchsorted(edges, sec["end_s"] - 1e-6))
        spans.append((sec["letter"], a, max(b, a + 1)))
    scores = []
    for i, (la, a1, b1) in enumerate(spans):
        for lb, a2, b2 in spans[i + 1 :]:
            if la != lb:
                continue
            n = min(b1 - a1, b2 - a2)
            scores.append(
                float(
                    np.mean([z[:, min(a1 + j, last)] @ z[:, min(a2 + j, last)] for j in range(n)])
                )
            )
    return float(np.mean(scores)) if scores else None


def _edges(starts, duration_s: float):
    """Bar edges: each start, then where the last bar ends (one median bar later, or the audio's end)."""
    arr = np.asarray(starts, dtype=float)
    last = min(float(arr[-1] + np.median(np.diff(arr))), duration_s)
    if last - arr[-1] < 0.5 * float(np.median(np.diff(arr))):  # a stub of a bar is not a bar
        return arr
    return np.append(arr, last)


def _runs(labels):
    """``[(first bar, last bar + 1, label)]`` runs of equal cluster labels."""
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append([start, i, int(labels[start])])
            start = i
    return runs


def _merge_short(runs, mfcc_bars, min_bars: int = MIN_SECTION_BARS):
    """Join every run of under ``min_bars`` bars to the neighbour it sounds more like."""
    while len(runs) > 1:
        short = next((i for i, r in enumerate(runs) if r[1] - r[0] < min_bars), None)
        if short is None:
            break
        lo, hi, _ = runs[short]
        mean = mfcc_bars[:, lo:hi].mean(axis=1)
        options = []
        for j in (short - 1, short + 1):
            if 0 <= j < len(runs):
                a, b, _ = runs[j]
                options.append((float(np.linalg.norm(mean - mfcc_bars[:, a:b].mean(axis=1))), j))
        _, j = min(options)
        runs[j][0], runs[j][1] = min(runs[j][0], lo), max(runs[j][1], hi)
        del runs[short]
        merged = [runs[0]]
        for r in runs[1:]:  # neighbours that now share a label are one section
            if r[2] == merged[-1][2]:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        runs = merged
    return runs


def _rms_db(y, a: float, b: float, sr: int) -> float:
    seg = y[int(a * sr) : max(int(b * sr), int(a * sr) + 1)]
    return float(20 * np.log10(float(np.sqrt(np.mean(seg**2))) + 1e-9)) if len(seg) else -120.0


def guess_roles(
    sections: list[dict],
    *,
    at_start: bool = True,
    at_end: bool = True,
    repeats_strong: bool = True,
) -> None:
    """Fill ``role_guess`` in place from the sections' letters, repeats and loudness; what it cannot say is ``None``.

    ``at_start`` and ``at_end`` say whether the sections begin and end where the song does: an
    ``intro`` is only guessed at the start and an ``outro`` only at the end, so a window cut from the
    middle of a song gets neither. ``repeats_strong`` is whether the parts that share a letter really
    repeat (``segment`` measures it): without it no verse, chorus or bridge is named. Silent sections
    keep ``silence``. Call it again after sections are cut or joined: a guess made for the whole song
    goes stale.
    """
    music = [s for s in sections if s["letter"] != SILENT_LETTER]
    for s in sections:
        s["role_guess"] = "silence" if s["letter"] == SILENT_LETTER else None
    if not music:
        return
    median = float(np.median([s["loudness_db"] for s in music]))
    first, last = music[0], music[-1]
    if at_start and first["bars"] <= 8 and first["loudness_db"] < median:
        first["role_guess"] = "intro"
    if at_end and last is not first and last["bars"] <= 8 and last["loudness_db"] < median:
        last["role_guess"] = "outro"
    pool = [s for s in music if s["role_guess"] is None]
    letters: dict[str, list[dict]] = {}
    for s in pool:
        letters.setdefault(s["letter"], []).append(s)
    repeated = {k: v for k, v in letters.items() if len(v) >= 2} if repeats_strong else {}
    chorus = None
    if repeated:
        chorus = max(
            repeated,
            key=lambda k: (len(repeated[k]), sum(s["loudness_db"] for s in repeated[k])),
        )
        for s in repeated[chorus]:
            s["role_guess"] = "chorus"
    for k, rows in repeated.items():
        if k != chorus:
            for s in rows:
                s["role_guess"] = "verse"
    for i, s in enumerate(music):
        between = 0 < i < len(music) - 1 and (
            music[i - 1]["role_guess"] == "chorus" == music[i + 1]["role_guess"]
        )
        if s["role_guess"] is None and between and len(letters.get(s["letter"], ())) == 1:
            s["role_guess"] = "bridge"


def _empty(why: str, source: str, bars: int) -> dict:
    return {
        "sections": [],
        "k": 0,
        "method": "ssm",
        "bars_from": source,
        "bars": bars,
        "role_source": "heuristic",
        "notes": [why],
    }


def _cqt_db(librosa, y, sr: int):
    cqt = np.abs(
        librosa.cqt(y=y, sr=sr, hop_length=HOP, bins_per_octave=BINS_PER_OCTAVE, n_bins=N_BINS)
    )
    return librosa.amplitude_to_db(cqt, ref=np.max)


def _spread(cqt_bars) -> float:
    """How far the bars are from the mean bar: RMS over bins and bars of the constant-Q (dB)."""
    return float(np.sqrt(np.mean((cqt_bars - cqt_bars.mean(axis=1, keepdims=True)) ** 2)))


def _steady_without_bars(y, sr: int, lo: float, hi: float) -> bool:
    """True when ``y`` from ``lo`` to ``hi`` is steady (cut into 2 s pieces): a tone or noise that a beat
    tracker finds no bars in is still one section, not an empty answer."""
    if hi - lo < 2 * MIN_SECTION_S:
        return False
    librosa = _libs()
    cqt = _cqt_db(librosa, y, sr)
    edges = np.arange(lo, hi, MIN_BAR_S)
    idx = np.maximum.accumulate(np.clip(np.round(edges * sr / HOP).astype(int), 0, cqt.shape[1]))
    if len(np.unique(idx)) < MIN_BARS + 1:
        return False
    return _spread(librosa.util.sync(cqt, idx, aggregate=np.median, pad=False)) < STEADY_DB


def _analyse_bars(librosa, y, sr: int, edges):
    """``(mfcc per bar, embedding, labels, k)`` for ``n`` bars; the heavy part, apart so a failure is one catch."""
    n = len(edges) - 1
    ndimage, csgraph, linalg, kmeans_cls = _scipy()
    cqt = _cqt_db(librosa, y, sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP)
    idx = np.clip(np.round(edges * sr / HOP).astype(int), 0, cqt.shape[1])
    idx = np.maximum.accumulate(idx)
    if len(np.unique(idx)) < len(idx):
        return None
    cqt_bars = librosa.util.sync(cqt, idx, aggregate=np.median, pad=False)
    mfcc_bars = librosa.util.sync(mfcc, idx, aggregate=np.mean, pad=False)

    rec = librosa.segment.recurrence_matrix(cqt_bars, width=WIDTH, mode="affinity", sym=True)
    rec = librosa.segment.timelag_filter(ndimage.median_filter)(rec, size=(1, 7))
    path_distance = np.sum(np.diff(mfcc_bars, axis=1) ** 2, axis=0)
    sigma = float(np.median(path_distance)) or 1.0
    path_sim = np.exp(-path_distance / sigma)
    path = np.diag(path_sim, k=1) + np.diag(path_sim, k=-1)
    deg_path, deg_rec = path.sum(axis=1), rec.sum(axis=1)
    denom = float(np.sum((deg_path + deg_rec) ** 2)) or 1.0
    mu = float(deg_path.dot(deg_path + deg_rec)) / denom
    affinity = mu * rec + (1 - mu) * path
    laplacian = csgraph.laplacian(affinity, normed=True)
    evals, evecs = linalg.eigh(laplacian)
    evecs = ndimage.median_filter(evecs, size=(EIGEN_FILTER_BARS, 1))

    kmax = min(K_MAX, n // 3)  # at least three bars to a cluster: nine bars cannot make eight parts
    gaps = np.array([evals[j] - evals[j - 1] for j in range(K_MIN, kmax + 1)])
    k = K_MIN + int(np.flatnonzero(gaps >= GAP_SHARE * gaps.max())[-1])
    norm = np.cumsum(evecs**2, axis=1) ** 0.5
    emb = evecs[:, :k] / np.maximum(norm[:, k - 1 : k], 1e-12)
    labels = kmeans_cls(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
    return mfcc_bars, emb, labels, k, cqt_bars, cqt


def _snapper(librosa, cqt, sr: int, fine, edges, live_hi: float, m: int):
    """``snap(a)``: the time of grouped bar ``a``, moved to the tracker bar edge nearby where the sound
    changes most (grouping short bars leaves the phase open: every ``m``-th start is one of ``m``).

    With ``m == 1`` it is just ``edges[a]``. Otherwise the candidates are the ``m - 1`` tracker bars
    either side, and the change is the distance between the mean constant-Q of the ``m`` bars before
    an edge and the ``m`` after it.
    """
    if m == 1:
        return lambda a: float(edges[a])
    fine_edges = _edges(fine, live_hi)
    idx = np.maximum.accumulate(
        np.clip(np.round(fine_edges * sr / HOP).astype(int), 0, cqt.shape[1])
    )
    feats = librosa.util.sync(cqt, idx, aggregate=np.median, pad=False)
    count = feats.shape[1]

    def change(j: int) -> float:
        left, right = feats[:, max(0, j - m) : j], feats[:, j : j + m]
        if not left.shape[1] or not right.shape[1]:
            return -1.0
        return float(np.linalg.norm(left.mean(axis=1) - right.mean(axis=1)))

    def snap(a: int) -> float:
        j0 = a * m
        cands = range(max(1, j0 - (m - 1)), min(count - 1, j0 + (m - 1)) + 1)
        best = max(cands, key=change, default=min(j0, len(fine_edges) - 1))
        return float(fine_edges[best])

    return snap


def _levels(y, sr: int):
    """``(db, smooth_db)``: the level of every ``LEVEL_HOP_S`` of audio in dBFS (RMS), and the same
    over half a second (a click is not sound)."""
    hop = max(1, int(round(LEVEL_HOP_S * sr)))
    n = len(y) // hop
    power = (y[: n * hop].reshape(n, hop).astype("float64") ** 2).mean(axis=1) if n else np.zeros(0)
    db = 10 * np.log10(power + 1e-12)
    smooth = np.convolve(power, np.ones(5) / 5, mode="same")
    return db, 10 * np.log10(smooth + 1e-12)


def _silent_edges(db, smooth_db, duration: float):
    """``(live start, live end)`` in seconds, or ``None`` for audio that is silent throughout.

    Leading and trailing silence of ``MIN_SILENT_S`` or more moves the start or end in; less stays
    part of the music. Taken from the level of the audio, not from the bars: a beat tracker places
    none in silence.
    """
    live = np.flatnonzero((smooth_db >= SILENCE_DB) & (db >= SILENCE_DB))
    if not len(live):
        return None
    lo = float(live[0] * LEVEL_HOP_S)
    hi = float(min((live[-1] + 1) * LEVEL_HOP_S, duration))
    return (lo if lo >= MIN_SILENT_S else 0.0), (hi if duration - hi >= MIN_SILENT_S else duration)


def _jumps(db, lo: float, hi: float):
    """Times in ``(lo, hi)`` where the level jumps by ``JUMP_DB`` or more (mean of the next 1.5 s against
    the previous 1.5 s), strongest first kept with 6 s between them; sorted by time."""
    w = int(round(JUMP_WINDOW_S / LEVEL_HOP_S))
    n = len(db)
    if n < 2 * w + 1:
        return []
    c = np.concatenate([[0.0], np.cumsum(np.maximum(db, -80.0))])
    idx = np.arange(w, n - w + 1)
    diff = (c[idx + w] - c[idx]) / w - (c[idx] - c[idx - w]) / w
    order = np.argsort(-np.abs(diff))
    chosen: list[float] = []
    for j in order:
        if abs(diff[j]) < JUMP_DB:
            break
        t = float(idx[j] * LEVEL_HOP_S)
        if lo + JUMP_EDGE_S < t < hi - JUMP_EDGE_S and all(
            abs(t - u) >= MIN_SECTION_S for u in chosen
        ):
            chosen.append(t)
    return sorted(chosen)


def _tidy(sections: list[dict]) -> None:
    """Silent sections get the silent letter; ``repeat`` is counted for the letters that are left."""
    for sec in sections:
        if sec["loudness_db"] < SILENCE_DB:
            sec["letter"] = SILENT_LETTER
    counts: dict[str, int] = {}
    for sec in sections:
        counts[sec["letter"]] = counts.get(sec["letter"], 0) + 1
    for sec in sections:
        sec["repeat"] = counts[sec["letter"]]


def _apply_jumps(sections: list[dict], jumps, y, sr: int, bar_s: float) -> None:
    """Make the level jumps boundaries, in place: a boundary within ``JUMP_SNAP_S`` moves to the jump,
    otherwise the section it falls in is split there and the part after it gets a letter of its own."""
    used = {s["letter"] for s in sections}
    for t in jumps:
        inside = next((s for s in sections if s["start_s"] < t < s["end_s"]), None)
        if inside is None:
            continue
        i = sections.index(inside)
        near = [
            (abs(b - t), j)
            for j, b in ((j, sections[j]["start_s"]) for j in range(1, len(sections)))
            if abs(b - t) <= JUMP_SNAP_S
        ]
        touched = []
        if near:
            _, j = min(near)
            sections[j - 1]["end_s"] = sections[j]["start_s"] = round(t, 3)
            touched = [sections[j - 1], sections[j]]
        else:
            fresh = next(chr(c) for c in range(ord("A"), ord("Z")) if chr(c) not in used)
            used.add(fresh)
            right = {**inside, "letter": fresh, "start_s": round(t, 3)}
            inside["end_s"] = round(t, 3)
            sections.insert(i + 1, right)
            touched = [inside, right]
        for sec in touched:
            sec["bars"] = max(1, round((sec["end_s"] - sec["start_s"]) / bar_s))
            sec["loudness_db"] = round(_rms_db(y, sec["start_s"], sec["end_s"], sr), 1)


def segment(y, sr: int, bar_starts_s, beats_s=(), *, beats_per_bar: int = 4) -> dict:
    """Sections of mono samples ``y`` on the bars that start at ``bar_starts_s`` (seconds of ``y``).

    Returns ``{sections, k, method, bars_from, bars, bar_s, tracker_bar_s, regroup, role_source,
    repeat_strong, notes}``; each section has ``letter``, ``bars``, ``start_s``, ``end_s``,
    ``repeat``, ``loudness_db``, ``confidence`` (how close the section's bars are to the others of
    its letter: a similarity from 0 to 1, not a probability and not a measure of how right a
    boundary is) and ``role_guess``.

    Bars shorter than ``MIN_BAR_S`` are joined first (``regroup`` is how many tracker bars make one),
    and a section is at least ``MIN_SECTION_S`` long. The first section starts at 0 and the last ends
    with the audio, so no part is left out; leading or trailing silence from the audio's level is a
    silent section (letter ``S``) and is not clustered; a jump of the level of ``JUMP_DB`` is a
    boundary; steady audio (a tone, noise) is one section. Fewer than ``MIN_BARS`` bars (after joining
    short ones and falling back to every ``beats_per_bar``-th beat), or audio with nothing to
    compare, returns no sections and says so; it raises nothing for such music. Deterministic.
    """
    if sr <= 0:
        raise InvalidAddress("sr must be positive")
    y = np.asarray(y, dtype="float32")
    duration = len(y) / sr
    starts, source = _bars(bar_starts_s, beats_s, beats_per_bar, duration)
    db, smooth = _levels(y, sr)
    edges_live = _silent_edges(db, smooth, duration)
    if edges_live is None:
        return _empty("the audio is silent", source, 0)
    live_lo, live_hi = edges_live
    starts = [t for t in starts if live_lo - 1e-6 <= t < live_hi]
    tracker_bar = float(np.median(np.diff(starts))) if len(starts) > 1 else 0.0
    fine = starts
    starts, m = _regroup(starts)
    n_music = len(starts)
    if n_music < MIN_BARS and _steady_without_bars(y, sr, live_lo, live_hi):
        sections = [_one_section(y, sr, live_lo, live_hi)]
        if live_lo:
            sections.insert(0, _silent_section(y, sr, 0.0, live_lo, MIN_BAR_S))
        if live_hi < duration:
            sections.append(_silent_section(y, sr, live_hi, duration, MIN_BAR_S))
        _tidy(sections)
        guess_roles(sections, repeats_strong=False)
        out = _empty(STEADY_NOTE, source, n_music)
        return {**out, "sections": sections, "k": 1}
    if n_music < MIN_BARS:
        return _empty(
            f"only {n_music} bar(s) to work with; sections need at least {MIN_BARS}"
            + (
                f" (after joining the tracker's {tracker_bar:.1f} s bars {m} at a time)"
                if m > 1
                else ""
            ),
            source,
            n_music,
        )
    librosa = _libs()
    edges = _edges(starts, live_hi)
    n = len(edges) - 1
    bar_s = float(np.median(np.diff(edges))) if n > 1 else tracker_bar
    try:
        got = _analyse_bars(librosa, y, sr, edges)
    except (librosa.util.exceptions.ParameterError, np.linalg.LinAlgError, ValueError):
        got = None  # constant features have nothing to compare (librosa: "empty graph")
    if got is None:
        return _empty("the audio has no structure to compare", source, n_music)
    mfcc_bars, emb, labels, k, cqt_bars, cqt = got
    notes = [_ROLE_NOTE]
    if m > 1:
        notes.append(
            f"the tracker's bars are {tracker_bar:.1f} s long (under {JOIN_BELOW_S:g} s), so every {m} "
            f"were joined into bars of {bar_s:.1f} s; section starts sit on those, and 'bars' counts them"
        )

    steady = _spread(cqt_bars)
    if steady < STEADY_DB:
        labels = np.zeros(n, dtype=int)
        runs = [[0, n, 0]]
        notes.append(
            f"the sound hardly changes from bar to bar (spread {steady:.1f} dB): one section, no structure to find"
        )
    else:
        min_bars = max(MIN_SECTION_BARS, int(np.ceil(MIN_SECTION_S / bar_s)))
        runs = _merge_short(_runs(labels), mfcc_bars, min_bars)
    letter_of: dict[int, str] = {}
    for _, _, lab in runs:
        letter_of.setdefault(lab, chr(ord("A") + len(letter_of) % 25))
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    snap = _snapper(librosa, cqt, sr, fine, edges, live_hi, m)
    sections = []
    if live_lo:
        sections.append(_silent_section(y, sr, 0.0, live_lo, bar_s))
    for a, b, lab in runs:
        members = np.flatnonzero(labels == lab)
        centroid = unit[members].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        sim = np.clip(unit[a:b] @ centroid, 0.0, 1.0)
        t0 = live_lo if a == 0 else snap(a)
        t1 = live_hi if b == n else snap(b)
        sections.append(
            {
                "letter": letter_of[lab],
                "bars": b - a,
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "loudness_db": round(_rms_db(y, t0, t1, sr), 1),
                "confidence": round(float(np.mean(sim)), 3),
            }
        )
    if live_hi < duration:
        sections.append(_silent_section(y, sr, live_hi, duration, bar_s))
    _apply_jumps(sections, _jumps(db, live_lo, live_hi), y, sr, bar_s)
    _tidy(sections)
    score = _repeat_score(sections, cqt_bars, edges)
    strong = score is not None and score >= REPEAT_STRONG
    guess_roles(sections, repeats_strong=strong)
    if score is None:
        notes.append(NO_REPEAT_NOTE)
    elif not strong:
        notes.append(WEAK_REPEAT_NOTE)
    global _WARM
    _WARM = True
    return {
        "sections": sections,
        "k": k,
        "method": "ssm",
        "bars_from": source,
        "bars": n_music,
        "bar_s": round(bar_s, 3),
        "tracker_bar_s": round(tracker_bar, 3),
        "regroup": m,
        "role_source": "heuristic",
        "repeat_score": None if score is None else round(score, 3),
        "repeat_strong": strong,
        "notes": notes,
    }

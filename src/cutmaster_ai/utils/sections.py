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


def _merge_short(runs, mfcc_bars):
    """Join every run of under ``MIN_SECTION_BARS`` bars to the neighbour it sounds more like."""
    while len(runs) > 1:
        short = next((i for i, r in enumerate(runs) if r[1] - r[0] < MIN_SECTION_BARS), None)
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


def guess_roles(sections: list[dict], *, at_start: bool = True, at_end: bool = True) -> None:
    """Fill ``role_guess`` in place from the sections' letters, repeats and loudness; what it cannot say is ``None``.

    ``at_start`` and ``at_end`` say whether the sections begin and end where the song does: an
    ``intro`` is only guessed at the start and an ``outro`` only at the end, so a window cut from the
    middle of a song gets neither. Silent sections keep ``silence``. Call it again after sections are
    cut or joined: a guess made for the whole song goes stale.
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
    repeated = {k: v for k, v in letters.items() if len(v) >= 2}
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


def _analyse_bars(librosa, y, sr: int, edges):
    """``(mfcc per bar, embedding, labels, k)`` for ``n`` bars; the heavy part, apart so a failure is one catch."""
    n = len(edges) - 1
    ndimage, csgraph, linalg, kmeans_cls = _scipy()
    cqt = np.abs(
        librosa.cqt(y=y, sr=sr, hop_length=HOP, bins_per_octave=BINS_PER_OCTAVE, n_bins=N_BINS)
    )
    cqt = librosa.amplitude_to_db(cqt, ref=np.max)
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

    kmax = min(K_MAX, n - 1)
    gaps = np.array([evals[j] - evals[j - 1] for j in range(K_MIN, kmax + 1)])
    k = K_MIN + int(np.flatnonzero(gaps >= GAP_SHARE * gaps.max())[-1])
    norm = np.cumsum(evecs**2, axis=1) ** 0.5
    emb = evecs[:, :k] / np.maximum(norm[:, k - 1 : k], 1e-12)
    labels = kmeans_cls(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
    return mfcc_bars, emb, labels, k


def _bar_db(y, edges, sr: int):
    """RMS level in dBFS of each bar (``edges`` has one more entry than there are bars)."""
    out = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        seg = y[int(a * sr) : max(int(b * sr), int(a * sr) + 1)]
        out.append(
            float(20 * np.log10(float(np.sqrt(np.mean(seg**2))) + 1e-9)) if len(seg) else -120
        )
    return out


def segment(y, sr: int, bar_starts_s, beats_s=(), *, beats_per_bar: int = 4) -> dict:
    """Sections of mono samples ``y`` on the bars that start at ``bar_starts_s`` (seconds of ``y``).

    Returns ``{sections, k, method, bars_from, bars, role_source, notes}``; each section has
    ``letter``, ``bars``, ``start_s``, ``end_s``, ``repeat``, ``loudness_db``, ``confidence`` (a
    similarity score from 0 to 1, not a probability) and ``role_guess``. The first section starts at
    0 and the last ends with the audio, so no part is left out; bars quieter than ``SILENCE_DB`` at
    either end form a silent section (letter ``S``) that is not clustered. Fewer than ``MIN_BARS``
    bars (after falling back to every ``beats_per_bar``-th beat), or audio with nothing to compare,
    returns no sections and says so; it raises nothing for such music. Deterministic.
    """
    if sr <= 0:
        raise InvalidAddress("sr must be positive")
    y = np.asarray(y, dtype="float32")
    duration = len(y) / sr
    starts, source = _bars(bar_starts_s, beats_s, beats_per_bar, duration)
    if len(starts) < MIN_BARS:
        return _empty(
            f"only {len(starts)} bar(s) to work with; sections need at least {MIN_BARS}",
            source,
            len(starts),
        )
    librosa = _libs()
    edges = _edges(starts, duration)
    n_bars = len(edges) - 1
    levels = _bar_db(y, edges, sr)
    live = [i for i, db in enumerate(levels) if db >= SILENCE_DB]
    if not live:
        return _empty("the audio is silent", source, n_bars)
    # a silent run of two bars or more at either end is set aside; a shorter one stays with the music
    lo_bar = live[0] if live[0] >= MIN_SECTION_BARS else 0
    hi_bar = live[-1] + 1 if n_bars - live[-1] - 1 >= MIN_SECTION_BARS else n_bars
    n = hi_bar - lo_bar
    if n < MIN_BARS:
        return _empty(
            f"only {n} bar(s) are not silent; sections need at least {MIN_BARS}", source, n
        )
    try:
        got = _analyse_bars(librosa, y, sr, edges[lo_bar : hi_bar + 1])
    except (librosa.util.exceptions.ParameterError, np.linalg.LinAlgError, ValueError):
        got = None  # constant features have nothing to compare (librosa: "empty graph")
    if got is None:
        return _empty("the audio has no structure to compare", source, n_bars)
    mfcc_bars, emb, labels, k = got

    runs = _merge_short(_runs(labels), mfcc_bars)
    letter_of: dict[int, str] = {}
    for _, _, lab in runs:
        letter_of.setdefault(lab, chr(ord("A") + len(letter_of) % 25))
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    sections = []

    def silent(first: int, last: int, t0: float, t1: float) -> dict:
        return {
            "letter": SILENT_LETTER,
            "bars": last - first,
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "loudness_db": round(_rms_db(y, t0, t1, sr), 1),
            "confidence": 1.0,
        }

    if lo_bar:
        sections.append(silent(0, lo_bar, 0.0, float(edges[lo_bar])))
    for a, b, lab in runs:
        members = np.flatnonzero(labels == lab)
        centroid = unit[members].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        sim = np.clip(unit[a:b] @ centroid, 0.0, 1.0)
        t0 = 0.0 if (a == 0 and not lo_bar) else float(edges[lo_bar + a])
        t1 = duration if (b == n and hi_bar == n_bars) else float(edges[lo_bar + b])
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
    if hi_bar < n_bars:
        sections.append(silent(hi_bar, n_bars, float(edges[hi_bar]), duration))
    counts: dict[str, int] = {}
    for s in sections:
        counts[s["letter"]] = counts.get(s["letter"], 0) + 1
    for s in sections:
        s["repeat"] = counts[s["letter"]]
    guess_roles(sections)
    notes = [_ROLE_NOTE]
    if all(c == 1 for letter, c in counts.items() if letter != SILENT_LETTER):
        notes.append(NO_REPEAT_NOTE)
    global _WARM
    _WARM = True
    return {
        "sections": sections,
        "k": k,
        "method": "ssm",
        "bars_from": source,
        "bars": n_bars,
        "role_source": "heuristic",
        "notes": notes,
    }

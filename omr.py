"""Geometry-based tablature reader for digitally exported Guitar Pro 8 PDFs.

The reader works only from the PDF's visible vector shapes and positioned text.
It is not a general scanned-page OCR engine. Coordinates are PDF points (72 dpi).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import median
from typing import Iterable

import pymupdf as fitz


@dataclass
class Token:
    text: str
    x: float
    y: float
    w: float
    h: float
    font: str
    size: float
    boxes: list[tuple[str, float, float]] = field(default_factory=list)


@dataclass
class NoteEvent:
    x: float
    row: int                 # 0 = top string line as printed in the PDF
    fret: int | None         # None for X / dead note
    muted: bool = False
    tied: bool = False
    # Performance techniques extracted from the printed symbols.  Some effects in a
    # chord are printed once per beat, so these flags describe the visible beat even
    # when GP stores them per string.  The writer applies conservative equivalents.
    palm_muted: bool = False
    let_ring: bool = False
    vibrato: bool = False
    staccato: bool = False
    accented: bool = False
    harmonic: str | None = None       # Artificial/Pinch/Tapped/Semi/Natural
    harmonic_fret: float | None = None  # printed <fret+offset> value, per string
    bend: dict | None = None          # {'semitones': float, 'direction': 'up'/'down'}
    hammer: bool = False              # legato with neighbouring event (hammer-on / pull-off)
    slide: str | None = None          # 'legato' / 'shift', on the source event
    slap: str | None = None           # right-hand 'slap' / 'pop' on the beat
    confidence: float = 1.0          # 0..1 string-assignment confidence
    grace: bool = False              # small-font grace-note candidate


@dataclass
class Measure:
    number: int = 0
    x0: float = 0.0
    x1: float = 0.0
    events: list[list[NoteEvent]] = field(default_factory=list)
    beats: list[dict] = field(default_factory=list)
    time_signature: tuple[int, int] | None = None
    technique_counts: dict = field(default_factory=dict)


@dataclass
class Staff:
    page: int
    y_lines: list[float]
    x0: float
    x1: float
    label: str = ""
    is_tab: bool = False
    is_system_top: bool = False
    boundaries: list[float] = field(default_factory=list)
    measures: list[Measure] = field(default_factory=list)
    beats: list[dict] = field(default_factory=list)
    time_sig: tuple[int, int] | None = None
    metadata_tokens: list[str] = field(default_factory=list)

    @property
    def spacing(self) -> float:
        return (self.y_lines[-1] - self.y_lines[0]) / (len(self.y_lines) - 1)


@dataclass
class PageInfo:
    index: int
    width: float
    height: float
    staves: list[Staff] = field(default_factory=list)
    texts: list[Token] = field(default_factory=list)
    drawings: list[dict] = field(default_factory=list)


_FRET_RE = re.compile(r"^(?P<open>[\(]?)(?P<body>\d{1,2}|[Xx])(?P<close>[\)]?)$")
# Natural harmonics print in the TAB itself as <fret> at normal fret size
# (e.g. <5> at 7pt on a string line), unlike the smaller <fret+offset>
# annotation (5pt) printed beside AH/PH/SH/TH notes.
_NATURAL_RE = re.compile(r"^<(?P<body>\d{1,2}(?:\.\d+)?)>$")


def _text_tokens(page) -> list[Token]:
    result = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            # vertical instrument labels are rotated; keep them anyway for label lookup
            for span in line["spans"]:
                boxes = [(c["c"], (c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2)
                         for c in span.get("chars", []) if c["c"].strip()]
                text = "".join(c["c"] for c in span.get("chars", [])).strip()
                if not text:
                    continue
                x0, y0, x1, y1 = span["bbox"]
                result.append(Token(text, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0,
                                    span["font"], float(span["size"]), boxes))
    return result


def _horizontal_levels(page) -> list[tuple[float, float, float, float]]:
    """All thin horizontal stroke segments, clustered into y levels."""
    segs = []
    for drawing in page.get_drawings():
        if drawing["type"] not in ("s", "fs"):
            continue
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            if abs(a.y - b.y) < 0.12 and abs(a.x - b.x) > 0.5:
                segs.append(((a.y + b.y) / 2, min(a.x, b.x), max(a.x, b.x)))
    segs.sort()
    groups: list[list[tuple[float, float, float]]] = []
    for y, x0, x1 in segs:
        if not groups or abs(y - groups[-1][-1][0]) > 0.25:
            groups.append([])
        groups[-1].append((y, x0, x1))
    levels = []
    for g in groups:
        y = sum(t[0] for t in g) / len(g)
        x0 = min(t[1] for t in g)
        x1 = max(t[2] for t in g)
        coverage = sum(t[2] - t[1] for t in g)
        if coverage > 25:
            levels.append((y, x0, x1, coverage))
    return levels


def _vertical_bar_xs(drawings: list[dict]) -> list[tuple[float, float, float]]:
    """(center x, top y, bottom y) for thin filled vertical rectangles."""
    result = []
    for drawing in drawings:
        if drawing["type"] != "f":
            continue
        r = drawing["rect"]
        if r.width <= 3.0 and r.height >= 8:
            result.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
    return result


def _build_staff(page_index: int, run: list[tuple[float, float, float, float]]) -> Staff:
    ys = [t[0] for t in run]
    x0 = min(t[1] for t in run)
    x1 = max(t[2] for t in run)
    return Staff(page_index, ys, x0, x1)


def _detect_staves(page, page_index: int, drawings: list[dict], bars: list[tuple[float, float, float]]) -> list[Staff]:
    levels = _horizontal_levels(page)
    if not levels:
        return []
    runs = []
    cur = [levels[0]]
    for prev, nxt in zip(levels, levels[1:]):
        # x1 tolerance 12: a harmonic <fret> annotation can mask the end of
        # one TAB line, shortening it by ~9.5pt vs its neighbours.
        same = (2.2 <= nxt[0] - prev[0] <= 12 and abs(nxt[1] - prev[1]) < 3 and abs(nxt[2] - prev[2]) < 12)
        if same:
            cur.append(nxt)
        else:
            if len(cur) >= 4:
                runs.append(cur)
            cur = [nxt]
    if len(cur) >= 4:
        runs.append(cur)
    staves = []
    for run in runs:
        staff = _build_staff(page_index, run)
        # Real systems start at the left music margin (~28.3 pt). Groups of beams inside the
        # lower region of a five-line staff can imitate short evenly-spaced line groups;
        # they start further right and are rejected here.
        if staff.x0 > 40:
            continue
        height = staff.y_lines[-1] - staff.y_lines[0]
        # A real staff is crossed by horizontal barlines at its left/right edges.
        interior = []
        for bx, by0, by1 in bars:
            overlap = min(by1, staff.y_lines[-1]) - max(by0, staff.y_lines[0])
            if overlap >= height * 0.75 and staff.x0 - 2 <= bx <= staff.x1 + 2:
                interior.append(bx)
        interior.sort()
        merged = []
        for bx in interior:
            if not merged or bx - merged[-1] > 4.0:
                merged.append(bx)
        if len(merged) < 2:
            continue  # beams or stray lines, not a music staff
        # Combine the two or three lines of double/repeat barlines into one boundary.
        # Keep the left-hand line so a closing barline does not create an empty measure.
        xs = sorted(set(round(v, 3) for v in merged + [staff.x0, staff.x1]))
        clusters: list[list[float]] = []
        for bx in xs:
            if clusters and bx - clusters[-1][-1] <= 6.0:
                clusters[-1].append(bx)
            else:
                clusters.append([bx])
        staff.boundaries = [c[0] for c in clusters]
        staves.append(staff)
    return staves


def _is_system_top(staff: Staff, tokens: list[Token]) -> bool:
    """Measure numbers are printed in 6 pt Times above the first staff of each system."""
    y0 = staff.y_lines[0]
    for t in tokens:
        if not (5.2 <= t.size <= 6.7):
            continue
        if not re.fullmatch(r"\d{1,3}", t.text):
            continue
        if staff.x0 - 12 <= t.x <= staff.x1 + 2 and y0 - 23 <= t.y <= y0 - 1:
            return True
    return False


def _tab_tokens(staff: Staff, tokens: list[Token]) -> list[Token]:
    y0, y1 = staff.y_lines[0], staff.y_lines[-1]
    out = []
    for t in tokens:
        # Export templates use different families for fret digits (Arial in most of these
        # scores, Bahnschrift in newer custom-style exports). Size + position + token
        # grammar distinguish fret numbers from the smaller measure numbers and from
        # technique lettering. Music-font glyphs are never decimal fret tokens.
        if "Bravura" in t.font or not (4.8 <= t.size <= 8.0):
            continue
        if not (staff.x0 + 4 <= t.x <= staff.x1 - 2 and y0 - 2.5 <= t.y <= y1 + 2.5):
            continue
        if _FRET_RE.match(t.text) or (_NATURAL_RE.match(t.text) and t.size >= 5.6):
            out.append(t)
    return out


def _is_tab(staff: Staff, tokens: list[Token]) -> bool:
    # Standard notation is five lines. Guitar TAB has six, bass TAB has four in this corpus.
    return len(staff.y_lines) != 5


def _assign_events(staff: Staff, tokens: list[Token]) -> None:
    staff.measures = [Measure(x0=a, x1=b) for a, b in zip(staff.boundaries, staff.boundaries[1:])]
    bounds = staff.boundaries
    raw = _tab_tokens(staff, tokens)
    # Sort by x then by vertical row. Group aligned digits/X into chords.
    items = []
    for t in raw:
        m = _FRET_RE.match(t.text)
        nat = None if m else _NATURAL_RE.match(t.text)
        if not m and not nat:
            continue
        row = min(range(len(staff.y_lines)), key=lambda i: abs(staff.y_lines[i] - t.y))
        if abs(staff.y_lines[row] - t.y) > 2.3:
            continue
        body = (m or nat).group("body")
        muted = body in ("X", "x")
        # Natural <8.2>: printed touch point, stored fret is its integer part.
        fret = None if muted else int(float(body))
        tied = bool(m and (m.group("open") or m.group("close")))
        items.append((t, row, fret, muted, tied, float(body) if nat else None))
    items.sort(key=lambda z: (z[0].x, z[1]))
    # Group by x using a small tolerance; actual printed aligned numbers differ by <0.6 pt.
    groups: list[list[tuple]] = []
    for item in items:
        if not groups or abs(item[0].x - groups[-1][0][0].x) > 2.2:
            groups.append([item])
        else:
            groups[-1].append(item)
    for g in groups:
        cx = sum(z[0].x for z in g) / len(g)
        # Find measure whose interval contains the event x.
        idx = None
        for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
            if a - 0.5 <= cx < b:
                idx = i
                break
        if idx is None:
            idx = len(bounds) - 2 if cx >= bounds[-1] else 0
        if idx < 0 or idx >= len(staff.measures):
            continue
        evs = []
        occupied = set()
        for t, row, fret, muted, tied, natural in g:
            if row in occupied:
                # Two tokens directly over each other on one string: keep the larger (normally a
                # sustained parenthesis is printed above a new note). Both are visible; prefer real fret.
                continue
            occupied.add(row)
            # Confidence: exact line hit + normal fret font size -> ~1; offset or
            # unusual size lowers it. Grace notes print noticeably smaller.
            dist = abs(staff.y_lines[row] - t.y)
            conf = max(0.0, 1.0 - dist / max(1.0, staff.spacing) )
            if not (5.6 <= t.size <= 7.6):
                conf *= 0.85
            ev = NoteEvent(cx, row, fret, muted, tied,
                           confidence=round(conf, 3), grace=t.size < 5.6)
            if natural is not None:
                ev.harmonic = "Natural"
                ev.harmonic_fret = natural
            evs.append(ev)
        evs.sort(key=lambda e: e.row)
        staff.measures[idx].events.append(evs)


def _measure_labels(staff: Staff, tokens: list[Token]) -> list[Token]:
    y0 = staff.y_lines[0]
    labels = []
    for t in tokens:
        if not (5.2 <= t.size <= 6.7 and re.fullmatch(r"\d{1,3}", t.text)):
            continue
        if staff.x0 - 12 <= t.x <= staff.x1 + 2 and y0 - 23 <= t.y <= y0 - 1:
            labels.append(t)
    labels.sort(key=lambda t: t.x)
    return labels


def _refine_system_boundaries(staves: list[Staff], tokens: list[Token]) -> None:
    """Trim repeat-sign decorations and attach printed measure labels to every staff."""
    top = next((s for s in staves if s.is_system_top), None)
    if top is None:
        return
    labels = _measure_labels(top, tokens)
    for staff in staves:
        bounds = staff.boundaries[:]
        if len(bounds) >= 3 and labels:
            # A repeat-open sign adds a thick line to the left of the real barline.
            # Its measure number sits at the *second* boundary rather than at the margin.
            if bounds[1] - bounds[0] <= 30 and abs(bounds[1] - labels[0].x) <= 3.2:
                bounds = bounds[1:]
        staff.boundaries = bounds
        staff.metadata_tokens = [t.text for t in labels]


def read_pdf(path: str, start_page: int | None = None, end_page: int | None = None) -> list[PageInfo]:
    doc = fitz.open(path)
    pages = []
    first = 0 if start_page is None else max(0, start_page - 1)
    last = len(doc) if end_page is None else min(len(doc), end_page)
    for pi in range(first, last):
        page = doc[pi]
        tokens = _text_tokens(page)
        drawings = page.get_drawings()
        bars = _vertical_bar_xs(drawings)
        staves = _detect_staves(page, pi + 1, drawings, bars)
        for s in staves:
            s.is_system_top = _is_system_top(s, tokens)
            s.is_tab = _is_tab(s, tokens)
        # Rebuild systems on this page to propagate geometry to lower TAB staves.
        group: list[Staff] = []
        for s in staves:
            if s.is_system_top and group:
                _refine_system_boundaries(group, tokens)
                group = []
            group.append(s)
        if group:
            _refine_system_boundaries(group, tokens)
        for s in staves:
            if s.is_tab:
                _assign_events(s, tokens)
        pages.append(PageInfo(pi + 1, page.rect.width, page.rect.height, staves, tokens, drawings))
    doc.close()
    expand_multirests(pages)
    apply_time_signatures(pages)
    extract_techniques(pages)
    extract_rhythm(pages)
    return pages


def number_systems(pages: list[PageInfo]) -> list[dict]:
    """Group staves into systems; returns a list with page and staves."""
    systems = []
    current = None
    for pg in pages:
        for st in pg.staves:
            if st.is_system_top or current is None:
                current = {"page": pg.index, "staves": []}
                systems.append(current)
            # Ignore score staves for tab conversion but keep them for geometry context.
            current["staves"].append(st)
    return systems


def expand_multirests(pages: list[PageInfo]) -> None:
    """Rebuild a measure list with the real number of bars.

    Guitar Pro prints empty runs as a multi-rest: one visible segment, a large count above it
    (e.g. 27), and then the next printed measure number jumps by 27.  A GP file still needs
    those 27 (empty) measures.  The same routine inserts empty leading measures when a PDF
    starts its numbering at, for example, 4.
    """
    systems: list[list[Staff]] = []
    group: list[Staff] = []
    for pg in pages:
        for s in pg.staves:
            if s.is_system_top and group:
                systems.append(group)
                group = []
            group.append(s)
    if group:
        systems.append(group)
    if not systems:
        return
    sequences = [[int(t) for t in sy[0].metadata_tokens] for sy in systems]
    if not sequences[0]:
        # No printed measure numbers: number physical segments sequentially
        # instead of leaving every measure numbered 0 (which collapsed the
        # writer's measure dict to a single bar).
        base = 1
        for group in systems:
            span = max((len(st.measures) for st in group), default=0)
            for staff in group:
                for i, meas in enumerate(staff.measures):
                    meas.number = base + i
            base += span
        return
    leading_empty = max(0, sequences[0][0] - 1)
    measure_base = 1
    for si, group in enumerate(systems):
        top = group[0]
        m = len(top.boundaries) - 1
        nums = sequences[si]
        unlabeled_lead = 0
        if len(nums) == m:
            pass
        elif len(nums) == m - 1:
            unlabeled_lead = 1   # an unnumbered pickup / anacrusis
        else:
            # Unknown numbering layout: keep all visible segments as one measure each.
            unlabeled_lead = m - len(nums) if m > len(nums) else 0
            nums = nums[:m - unlabeled_lead]
        counts = []
        if unlabeled_lead:
            counts.extend([1] * unlabeled_lead)
        for j, num in enumerate(nums):
            if j + 1 < len(nums):
                count = nums[j + 1] - num
            elif si + 1 < len(systems) and sequences[si + 1]:
                count = sequences[si + 1][0] - num
            else:
                count = 1
            counts.append(max(1, count))
        # If numbering gave fewer counts than physical segments, fall back to 1:1 for extras.
        while len(counts) < m:
            counts.append(1)
        counts = counts[:m]
        system_span = sum(counts) + (leading_empty if si == 0 else 0)
        for staff in group:
            raw = staff.measures if staff.measures else [
                Measure(x0=a, x1=b) for a, b in zip(staff.boundaries, staff.boundaries[1:])
            ]
            new: list[Measure] = []
            number = measure_base
            if si == 0 and leading_empty:
                for _ in range(leading_empty):
                    new.append(Measure(number=number, x0=staff.x0, x1=staff.x0, events=[]))
                    number += 1
            for raw_measure, count in zip(raw, counts):
                for k in range(count):
                    new.append(Measure(number=number, x0=raw_measure.x0, x1=raw_measure.x1,
                                       events=raw_measure.events if k == 0 else [], beats=[]))
                    number += 1
            staff.measures = new
        measure_base += system_span


def _time_signature_events(staff: Staff, tokens: list[Token]) -> list[tuple[float, int, int]]:
    """Read Bravura time-signature digits printed inside a staff."""
    chars = []
    for t in tokens:
        if "Bravura" not in t.font or not (14.5 <= t.size <= 19.5):
            continue
        for ch, cx, cy in t.boxes:
            if 0xE080 <= ord(ch) <= 0xE089 and staff.x0 + 4 <= cx <= staff.x1 and staff.y_lines[0] <= cy <= staff.y_lines[-1]:
                chars.append((cx, cy, ord(ch) - 0xE080))
    # Group glyphs into rows (same baseline height), then split rows into contiguous numbers.
    rows: list[list[tuple[float, float, int]]] = []
    for cx, cy, val in sorted(chars, key=lambda z: (z[1], z[0])):
        if not rows or abs(cy - rows[-1][0][1]) > 2.0:
            rows.append([])
        rows[-1].append((cx, cy, val))
    numbers = []  # [xleft, xright, y, integer]
    for row in rows:
        row.sort(key=lambda z: z[0])
        chunks = [[row[0]]]
        for ch in row[1:]:
            if ch[0] - chunks[-1][-1][0] > 8.5:
                chunks.append([])
            chunks[-1].append(ch)
        for chunk in chunks:
            digits = "".join(str(z[2]) for z in chunk)
            numbers.append([chunk[0][0], chunk[-1][0], sum(z[1] for z in chunk) / len(chunk), int(digits)])
    numbers.sort(key=lambda z: (z[2], z[0]))
    complete: list[tuple[float, int, int]] = []
    used: set[int] = set()
    for i, upper in enumerate(numbers):
        if i in used:
            continue
        for j, lower in enumerate(numbers):
            if j <= i or j in used:
                continue
            dy = lower[2] - upper[2]
            if not (4 <= dy <= 16):
                continue
            # numerator and denominator are horizontally centred on the same fraction
            if upper[1] < lower[0] - 4 or lower[1] < upper[0] - 4:
                continue
            num, den = upper[3], lower[3]
            if 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32, 64):
                cx = (min(upper[0], lower[0]) + max(upper[1], lower[1])) / 2
                complete.append((cx, num, den))
                used.update((i, j))
            break
    complete.sort(key=lambda e: e[0])
    return complete


def apply_time_signatures(pages: list[PageInfo]) -> None:
    current = (4, 4)
    for pg in pages:
        systems: list[list[Staff]] = []
        group: list[Staff] = []
        for s in pg.staves:
            if s.is_system_top and group:
                systems.append(group)
                group = []
            group.append(s)
        if group:
            systems.append(group)
        for group in systems:
            top = group[0]
            events = _time_signature_events(top, pg.texts)
            # Assign every printed change to the first physical measure that contains its x.
            changes: dict[tuple[float, float], tuple[int, int]] = {}
            for x, num, den in events:
                for m in top.measures:
                    if m.x0 - 0.5 <= x < m.x1:
                        changes[(round(m.x0, 2), round(m.x1, 2))] = (num, den)
                        break
            for staff in group:
                for m in staff.measures:
                    sig = changes.get((round(m.x0, 2), round(m.x1, 2)))
                    if sig is not None:
                        current = sig
                    m.time_signature = current


# --------------------------- performance techniques ---------------------------

def _all_events(staff: Staff):
    """(measure, measure_index, event_index, chord) in reading order."""
    for mi, m in enumerate(staff.measures):
        for ei, chord in enumerate(m.events):
            yield m, mi, ei, chord


def _vertical_distance(staff: Staff, y: float) -> float:
    if staff.y_lines[0] <= y <= staff.y_lines[-1]:
        return 0.0
    return min(abs(y - staff.y_lines[0]), abs(y - staff.y_lines[-1]))


def _technique_staff(pg: PageInfo, token: Token, max_above: float = 32, max_below: float = 16):
    """Assign a printed ornament to the TAB staff whose note column it accompanies."""
    best = None
    for s in pg.staves:
        if not s.is_tab or not (s.x0 - 5 <= token.x <= s.x1 + 5):
            continue
        if token.y < s.y_lines[0]:
            gap = s.y_lines[0] - token.y
            if gap > max_above:
                continue
        elif token.y > s.y_lines[-1]:
            gap = token.y - s.y_lines[-1]
            if gap > max_below:
                continue
        else:
            gap = 0.0
        evx = [abs(c[0].x - token.x) for _, _, _, c in _all_events(s)]
        event_gap = min(evx) if evx else 999.0
        if event_gap > 58:
            continue
        cost = gap + 0.16 * event_gap
        if best is None or cost < best[0]:
            best = (cost, s)
    return best[1] if best else None


def _near_events(staff: Staff, fn):
    return [(m, ei, chord) for m, mi, ei, chord in _all_events(staff) if fn(chord[0].x, m)]


def _dashed_brackets(pg: PageInfo) -> list[tuple[float, float, float]]:
    """Horizontal dashed guide lines (y, x_start, x_end), merged when a PDF splits one line."""
    import re
    segs = []
    for d in pg.drawings:
        dash = str(d.get("dashes") or "")
        inside = dash.split("]")[0]
        if not dash or not re.search(r"[1-9]", inside):
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            if abs(a.y - b.y) < 0.12 and abs(a.x - b.x) > 7:
                segs.append(((a.y + b.y) / 2, min(a.x, b.x), max(a.x, b.x)))
    segs.sort(key=lambda z: (round(z[0], 1), z[1]))
    merged: list[list[float]] = []
    for y, x0, x1 in segs:
        if merged and abs(y - merged[-1][0]) < 0.35 and x0 <= merged[-1][2] + 1.0:
            merged[-1][1] = min(merged[-1][1], x0)
            merged[-1][2] = max(merged[-1][2], x1)
        else:
            merged.append([y, x0, x1])
    return [tuple(t) for t in merged]


_BEND_WORDS = {
    "½": 1.0, "1/2": 1.0, "half": 1.0, "full": 2.0, "whole": 2.0,
    "1½": 3.0, "1 ½": 3.0, "2½": 5.0, "2 ½": 5.0,
    "¼": 0.5, "1/4": 0.5, "¾": 1.5, "3/4": 1.5,
}
_HARMONIC_LABEL = {"AH": "Artificial", "PH": "Pinch", "SH": "Semi", "TH": "Tapped"}
_ANGLE_RE = re.compile(r"^<\s*\d+(?:\.\d+)?\s*>$")


def _assign_brackets(pg: PageInfo, pages_cache=None) -> None:
    brackets = _dashed_brackets(pg)
    for tok in pg.texts:
        label = tok.text.strip()
        if label not in ("P.M.", "P.M", "let ring"):
            continue
        staff = _technique_staff(pg, tok, max_above=32, max_below=12)
        if staff is None:
            continue
        # P.M./let ring is centred on the first affected note; its dashed line then runs
        # to the last affected note (and may be absent for a single note).
        end = tok.x
        candidates = []
        for by, bx0, bx1 in brackets:
            if abs(by - tok.y) <= 4.5 and -1.0 <= bx0 - tok.x <= 60 and bx1 <= staff.x1 + 6:
                candidates.append((abs(by - tok.y), bx0, bx1))
        if candidates:
            _, bx0, bx1 = min(candidates, key=lambda z: (z[0], abs(z[1] - tok.x)))
            end = bx1
        for m, ei, chord in _near_events(staff, lambda x, m: tok.x - 3.4 <= x <= end + 0.9):
            for ev in chord:
                if label.startswith("P.M"):
                    ev.palm_muted = True
                else:
                    ev.let_ring = True


def _assign_vibrato(pg: PageInfo) -> None:
    for staff in pg.staves:
        if not staff.is_tab:
            continue
        y0 = staff.y_lines[0]
        chars = []
        for tok in pg.texts:
            if "Bravura" not in tok.font:
                continue
            for ch, x, y in tok.boxes:
                if ord(ch) == 0xEAB2 and staff.x0 <= x <= staff.x1 and y0 - 27.5 <= y <= y0 - 1:
                    chars.append((x, y))
        if not chars:
            continue
        chars.sort()
        runs: list[list[tuple[float, float]]] = []
        for x, y in chars:
            if not runs or x - runs[-1][-1][0] > 6.4 or abs(y - runs[-1][-1][1]) > 1.8:
                runs.append([])
            runs[-1].append((x, y))
        for run in runs:
            xa, xb = run[0][0], run[-1][0]
            for m, ei, chord in _near_events(staff, lambda x, mm: xa - 3.5 <= x <= xb + 1.0):
                sounding = [ev for ev in chord if not ev.muted]
                if sounding:
                    min(sounding, key=lambda ev: ev.row).vibrato = True


def _event_nearest_x(staff: Staff, x: float, tolerance: float):
    best = None
    for m, _mi, ei, chord in _all_events(staff):
        d = abs(chord[0].x - x)
        if d <= tolerance and (best is None or d < best[0]):
            best = (d, chord)
    return best[1] if best else None


def _assign_harmonics(pg: PageInfo) -> None:
    labelled = []
    for tok in pg.texts:
        text = tok.text.strip()
        if text not in _HARMONIC_LABEL:
            continue
        staff = _technique_staff(pg, tok, max_above=36, max_below=16)
        if staff is None:
            continue
        chord = _event_nearest_x(staff, tok.x, 4.5)
        if chord is None:
            continue
        htype = _HARMONIC_LABEL[text]
        labelled.append((staff, chord, htype))
    # Angle annotations are printed per harmonic string, on that string's
    # line; collect their rows first so a label on a chord marks only the
    # harmonic string(s), not every note of the chord.
    angle_rows: dict[int, set[int]] = {}
    angle_chords: dict[int, tuple] = {}
    for tok in pg.texts:
        if not _ANGLE_RE.match(tok.text.strip()) or tok.size >= 5.6:
            # >=5.6pt <n> is an in-TAB natural-harmonic fret token, already
            # bound to its own string in _assign_events; do not rebind it
            # to the whole chord here.
            continue
        staff = _technique_staff(pg, tok, max_above=22, max_below=18)
        if staff is None:
            continue
        # A distinct label (e.g. AH) identifies the harmonic's type at the source note;
        # the smaller <pitch> annotation is printed just after that note. Bind to it first.
        chord = None
        htype = "Natural"
        labelled_here = [(abs(tok.x - c[0].x), c, ht) for st, c, ht in labelled
                         if -1 <= tok.x - c[0].x <= 24]
        if labelled_here:
            _, chord, htype = min(labelled_here, key=lambda z: z[0])
        else:
            best = None
            for m, _mi, ei, c in _all_events(staff):
                d = abs(tok.x - c[0].x)
                if d <= 15 and (best is None or d < best[0]):
                    best = (d, c)
            chord = best[1] if best else None
        if chord is None:
            continue
        angle_chords[id(chord)] = (chord, htype)
        # The annotation sits on the string line it belongs to and prints
        # fret+harmonic_offset (e.g. TH fret 12 offset 7 -> <19>); record
        # it per string so GP5 TappedHarmonic.fret is the printed value.
        row = min(range(len(staff.y_lines)), key=lambda i: abs(staff.y_lines[i] - tok.y))
        if abs(staff.y_lines[row] - tok.y) <= 2.3:
            angle_rows.setdefault(id(chord), set()).add(row)
            value = float(tok.text.strip().strip("<>"))
            for ev in chord:
                if ev.row == row and not ev.muted:
                    ev.harmonic_fret = value
    targets = [(chord, htype) for _st, chord, htype in labelled]
    labelled_ids = {id(c) for _st, c, _ht in labelled}
    targets += [(chord, htype) for cid, (chord, htype) in angle_chords.items()
                if cid not in labelled_ids]
    for chord, htype in targets:
        rows = angle_rows.get(id(chord)) or set()
        # Restrict to annotated strings when they match chord members;
        # otherwise (no annotation, or staff geometry off) mark the chord.
        marked = [ev for ev in chord if not ev.muted and ev.row in rows]
        for ev in marked or [ev for ev in chord if not ev.muted]:
            ev.harmonic = htype


def _assign_legato_and_slap(pg: PageInfo) -> None:
    for tok in pg.texts:
        text = tok.text.strip()
        if text not in ("H", "P", "S", "sl.") or "Bravura" in tok.font:
            continue
        if not (tok.size <= 7.4):
            continue
        staff = _technique_staff(pg, tok, max_above=24, max_below=12)
        if staff is None:
            continue
        events = list(_all_events(staff))
        # Right-hand slap/pop labels are centred exactly on their own note.
        coincident = _event_nearest_x(staff, tok.x, 1.3)
        if text in ("S", "P") and coincident is not None:
            side = "slap" if text == "S" else "pop"
            for ev in coincident:
                ev.slap = side
            continue
        if text not in ("H", "P", "sl."):
            continue
        prev = None
        nxt = None
        for m, _mi, ei, chord in events:
            ex = chord[0].x
            if ex < tok.x - 0.5 and (prev is None or ex > prev[2][0].x):
                prev = (m, ei, chord)
            if ex > tok.x + 0.5 and (nxt is None or ex < nxt[2][0].x):
                nxt = (m, ei, chord)
        if prev is None or nxt is None:
            continue
        # The label sits between the two connected notes. Refuse unrelated text farther away.
        if tok.x - prev[2][0].x > 26 or nxt[2][0].x - tok.x > 26:
            continue
        if prev[0] is not nxt[0]:
            continue
        shared = {ev.row for ev in prev[2]} & {ev.row for ev in nxt[2]}
        if text in ("H", "P"):
            for chord in (prev[2], nxt[2]):
                for ev in chord:
                    if not shared or ev.row in shared:
                        ev.hammer = True
        else:
            for ev in prev[2]:
                if not shared or ev.row in shared:
                    ev.slide = "legato"


def _assign_staccato_accent(pg: PageInfo) -> None:
    for staff in pg.staves:
        if not staff.is_tab:
            continue
        y0 = staff.y_lines[0]
        for tok in pg.texts:
            if "Bravura" not in tok.font:
                continue
            for ch, x, y in tok.boxes:
                code = ord(ch)
                if code not in (0xE4A2, 0xE4A0) or not (staff.x0 <= x <= staff.x1 and y0 - 24 <= y <= y0 + 3):
                    continue
                chord = _event_nearest_x(staff, x, 4.0)
                if chord:
                    for ev in chord:
                        if code == 0xE4A2:
                            ev.staccato = True
                        else:
                            ev.accented = True


def _assign_bends(pg: PageInfo) -> None:
    for tok in pg.texts:
        raw = tok.text.strip()
        if raw not in _BEND_WORDS or "Bravura" in tok.font:
            continue
        if not (5.2 <= tok.size <= 9.0):
            continue
        # Bend amount is printed above the TAB staff, near the end of the bend curve.
        staff = _technique_staff(pg, tok, max_above=34, max_below=2)
        if staff is None or tok.y > staff.y_lines[0] + 2:
            continue
        prev = None
        for m, _mi, ei, chord in _all_events(staff):
            ex = chord[0].x
            if ex < tok.x + 3 and (prev is None or ex > prev[0].x):
                prev = chord
        if prev is None or tok.x - prev[0].x > 72:
            continue
        direction = "up"
        # Arrowhead glyphs sit just below the amount. blackDown denotes a release/dip.
        nearest = None
        for g in pg.texts:
            if "Bravura" not in g.font:
                continue
            for ch, gx, gy in g.boxes:
                if ord(ch) in (0xEB78, 0xEB7C) and abs(gx - tok.x) <= 3.5 and 0 <= gy - tok.y <= 18:
                    d = abs(gx - tok.x) + abs(gy - tok.y)
                    if nearest is None or d < nearest[0]:
                        nearest = (d, ord(ch))
        if nearest is not None and nearest[1] == 0xEB7C:
            direction = "down"
        # The amount annotation identifies the beat, not always the exact chord member.
        # Use the lowest printed string of the chord as a deterministic default; the user
        # can reassign it to another string in Guitar Pro if necessary.
        candidates = [ev for ev in prev if not ev.muted and not ev.tied]
        if candidates:
            target = max(candidates, key=lambda ev: ev.row)
            target.bend = {"semitones": _BEND_WORDS[raw], "direction": direction}


def _propagate_harmonic_ties(pages: list[PageInfo]) -> None:
    """GP prints the harmonic label only on the first note of a tied chain;
    tied continuations print as (fret) with no label, but the effect is
    stored on every note of the chain.  Propagate the labelled type along
    each per-string tie chain (same row+fret, each continuation tied),
    across systems/pages, in either direction (the label may sit on a
    continuation when the origin's label bound to another staff)."""
    # Track sequences: systems split at is_system_top, TAB ordinal = track
    # (same grouping writer.build_song uses).
    systems: list[list[Staff]] = []
    group: list[Staff] = []
    for pg in pages:
        for s in pg.staves:
            if s.is_system_top and group:
                systems.append(group)
                group = []
            group.append(s)
    if group:
        systems.append(group)
    track_count = max((sum(1 for s in g if s.is_tab) for g in systems), default=0)
    for ti in range(track_count):
        chains: dict[int, list] = {}  # row -> [fret, [events]]
        done: list[list] = []
        for g in systems:
            tabs = [s for s in g if s.is_tab]
            if ti >= len(tabs):
                continue
            for _m, _mi, _ei, chord in _all_events(tabs[ti]):
                for ev in chord:
                    if ev.muted or ev.fret is None:
                        continue
                    cur = chains.get(ev.row)
                    if ev.tied and cur is not None and cur[0] == ev.fret:
                        cur[1].append(ev)
                    else:
                        if cur is not None:
                            done.append(cur[1])
                        chains[ev.row] = [ev.fret, [ev]]
        done.extend(c[1] for c in chains.values())
        for chain in done:
            types = [ev.harmonic for ev in chain if ev.harmonic]
            if not types or len(chain) < 2:
                continue
            htype = max(set(types), key=types.count)
            hfret = next((ev.harmonic_fret for ev in chain if ev.harmonic_fret), None)
            for ev in chain:
                if not ev.harmonic:
                    ev.harmonic = htype
                if ev.harmonic_fret is None:
                    ev.harmonic_fret = hfret


def extract_techniques(pages: list[PageInfo]) -> None:
    for pg in pages:
        _assign_unlabelled_slides(pg)
        _assign_brackets(pg)
        _assign_vibrato(pg)
        _assign_harmonics(pg)
        _assign_legato_and_slap(pg)
        _assign_staccato_accent(pg)
        _assign_bends(pg)
    _propagate_harmonic_ties(pages)
    _assign_pm_continuation(pages)

# --------------------------- rhythm restoration ---------------------------
# Guitar Pro TAB exports print a rhythm staff under the TAB lines: stems hang
# below the bottom string, beams join subdivided notes, flags mark single
# subdivided notes, dots augment, Bravura glyphs print rests, and tuplet
# numbers sit over beam groups.  We read that geometry, then fit each measure
# exactly to its time signature.  Measures whose evidence cannot be fitted
# keep beats=[] and the writer falls back to the old uniform placeholder, so
# a bad measure never contaminates good ones.

_REST_GLYPHS = {0xE4E3: 1, 0xE4E4: 2, 0xE4E5: 4, 0xE4E6: 8, 0xE4E7: 16, 0xE4E8: 32, 0xE4E9: 64}
_FLAG_GLYPHS = {0xE240: 1, 0xE241: 1, 0xE242: 2, 0xE243: 2, 0xE244: 3, 0xE245: 3, 0xE246: 4, 0xE247: 4}
_DOT_GLYPHS = {0xE1E7: 1}  # Bravura augmentationDot
_TICKS = {v: 3840 // v for v in (1, 2, 4, 8, 16, 32, 64, 128)}


def _duration_ticks(value: int, dots: int = 0, tuplet: tuple[int, int] | None = None) -> float:
    t = _TICKS[value]
    if dots:
        t = t * (2 - 0.5 ** dots)
    if tuplet:
        enters, times = tuplet
        t = t * times / enters
    return t


def _rhythm_geometry(pg: PageInfo, staff: Staff):
    """Stems, beams, dots below the TAB staff (fallback: above it)."""
    yb = staff.y_lines[-1]
    yt = staff.y_lines[0]

    def collect(below: bool):
        stems, beams, beams_rect, dots = [], [], [], []
        for d in pg.drawings:
            r = d["rect"]
            if r.x1 < staff.x0 - 2 or r.x0 > staff.x1 + 2:
                continue
            for it in d["items"]:
                if it[0] == "l":
                    a, b = it[1], it[2]
                    if abs(a.x - b.x) < 0.6 and abs(a.y - b.y) >= 8:  # vertical stem
                        top, bot = min(a.y, b.y), max(a.y, b.y)
                        if below and yt - 4 <= top <= yb + 8 and bot > yb + 7:
                            stems.append(((a.x + b.x) / 2, top, bot))
                        elif not below and yt - 8 <= bot <= yt + 3 and top < yt - 7:
                            stems.append(((a.x + b.x) / 2, top, bot))
                    elif abs(a.y - b.y) < 0.6 and abs(a.x - b.x) >= 6:  # beam edge line
                        y = (a.y + b.y) / 2
                        if below and yb + 6 <= y <= yb + 42:
                            beams.append((y, min(a.x, b.x), max(a.x, b.x)))
                        elif not below and yt - 42 <= y <= yt - 6:
                            beams.append((y, min(a.x, b.x), max(a.x, b.x)))
            # filled rectangles: stems are thin+tall, beams wide+short, dots tiny
            if d["type"] in ("f", "fs"):
                if r.width <= 2.6 and r.height >= 8:
                    if below and yt - 4 <= r.y0 <= yb + 8 and r.y1 > yb + 7:
                        stems.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
                    elif not below and yt - 8 <= r.y1 <= yt + 3 and r.y0 < yt - 7:
                        stems.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
                elif r.width >= 3.0 and 1.2 <= r.height <= 5.5 and all(it[0] in ("l", "re") for it in d["items"]) and (r.width >= 6 or (r.width <= 4.6 and r.height <= 3.4 and r.width >= 1.1 * r.height)):
                    # beamlet (short secondary beam, ~3.7pt wide) included;
                    # curve-path shapes (noteheads/dots/flags/slurs) excluded
                    cy = (r.y0 + r.y1) / 2
                    if below and yb + 6 <= cy <= yb + 42:
                        beams_rect.append((cy, r.x0, r.x1))
                    elif not below and yt - 42 <= cy <= yt - 6:
                        beams_rect.append((cy, r.x0, r.x1))
                elif 2.5 <= r.width <= 9 and 5 <= r.height <= 16 and d["type"] in ("f", "fs"):
                    cy = (r.y0 + r.y1) / 2
                    if (below and yb + 4 <= cy <= yb + 42) or (not below and yt - 42 <= cy <= yt - 4):
                        dots.append(("flag", (r.x0 + r.x1) / 2, cy))
                elif 0.8 <= r.width <= 3.6 and 0.8 <= r.height <= 3.6:
                    cy = (r.y0 + r.y1) / 2
                    if (below and yb + 2 <= cy <= yb + 42) or (not below and yt - 42 <= cy <= yt - 2):
                        dots.append(((r.x0 + r.x1) / 2, cy))
        # dedupe stems/beams (a shape may be reported as line + rect)
        stems = sorted({(round(x, 1), round(a, 1), round(b, 1)) for x, a, b in stems})
        # Beam rectangles give one centre row per beam; their outline edges
        # (in beams) would otherwise be miscounted as extra beam levels.
        chosen = beams_rect if beams_rect else beams
        beams = sorted({(round(y, 1), round(a, 1), round(b, 1)) for y, a, b in chosen})
        return stems, beams, dots

    stems, beams, dots = collect(True)
    if len(stems) < 2:
        s2, b2, d2 = collect(False)
        if len(s2) > len(stems):
            stems, beams, dots = s2, b2, d2
    return stems, beams, dots


def _beam_levels(stems, beams):
    """For each stem x, number of distinct beam rows covering it."""
    out = {}
    for sx, stop, sbot in stems:
        rows = []
        for by, bx0, bx1 in beams:
            if bx0 - 0.4 <= sx <= bx1 + 0.4 and stop - 4 <= by <= sbot + 4:
                if not any(abs(by - r) < 1.5 for r in rows):
                    rows.append(by)
        out[round(sx, 1)] = len(rows)
    return out


def _glyphs_in(pg: PageInfo, staff: Staff, codes: dict):
    yb, yt = staff.y_lines[-1], staff.y_lines[0]
    out = []
    for tok in pg.texts:
        for ch, x, y in tok.boxes:
            if ord(ch) in codes and staff.x0 - 2 <= x <= staff.x1 + 2 and yt - 45 <= y <= yb + 45:
                out.append((x, y, codes[ord(ch)]))
    return out


def _tuplet_marks(pg: PageInfo, staff: Staff):
    """Tuplet numbers: Bravura tuplet digits or small plain 3/5/6/7 near beams."""
    yb, yt = staff.y_lines[-1], staff.y_lines[0]
    out = []
    for tok in pg.texts:
        for ch, x, y in tok.boxes:
            if 0xE880 <= ord(ch) <= 0xE889 and staff.x0 <= x <= staff.x1 and yt - 45 <= y <= yb + 45:
                out.append((x, y, ord(ch) - 0xE880))
        text = tok.text.strip()
        if text in ("3", "5", "6", "7") and tok.size <= 10 and "Bravura" not in tok.font:
            # Plain digits far above the TAB are fingering/measure numbers, not
            # tuplets (tuplet numbers sit by the beams, below or just above).
            if staff.x0 <= tok.x <= staff.x1 and (yb + 4 <= tok.y <= yb + 45 or yt - 24 <= tok.y <= yt - 4):
                out.append((tok.x, tok.y, int(text)))
    return out


def _fit_measure(items, total_ticks, measure_width):
    """items: list of dicts with glyph_value (or None), dots, tuplet, gap.
    Returns (beats, confidence, source) or (None, 0, 'fallback')."""
    if not items:
        return None, 0.0, "empty"
    # 1) direct glyph reading
    if all(it["value"] for it in items):
        s = sum(_duration_ticks(it["value"], it["dots"], it["tuplet"]) for it in items)
        if abs(s - total_ticks) < 1.0:
            return items, 0.95, "glyph"
    # 2) DP quantization: exact total, glyph evidence weighted heavily,
    #    x-spacing as a weak prior.  Only this measure is affected.
    import math
    cand_values = [1, 2, 4, 8, 16, 32, 64]
    # state: ticks -> (cost, choices)
    # Steps: each item, with an optional inserted rest before it (rests are
    # often printed only as a gap in the TAB rhythm staff; without this the
    # DP distorts neighbouring notes into dotted values to fill the measure).
    steps = []
    for idx, it in enumerate(items):
        if idx > 0:
            steps.append(("rest", idx))
        steps.append(("item", idx))
    steps.append(("rest", len(items)))
    states = {0.0: (0.0, [])}
    width = max(measure_width, 1.0)
    for kind, idx in steps:
        nxt = {}
        if kind == "rest":
            # skipping the rest is free
            for used, (cost, choices) in states.items():
                key = round(used, 2)
                if key not in nxt or cost < nxt[key][0]:
                    nxt[key] = (cost, choices)
            gaps = sorted(it["gap"] for it in items)
            med_gap = gaps[len(gaps) // 2] if gaps else 1.0
            prev_gap = items[idx - 1]["gap"] if 0 < idx <= len(items) else med_gap
            import math as _m
            rest_cost = 3.0 - min(2.0, max(0.0, _m.log2(max(prev_gap, 1.0) / max(med_gap, 1.0))))
            for used, (cost, choices) in states.items():
                for v in cand_values:
                    for dots in (0, 1):
                        if dots and v == 64:
                            continue
                        t = _duration_ticks(v, dots)
                        nu = used + t
                        if nu > total_ticks + 0.5:
                            continue
                        c = cost + rest_cost
                        key = round(nu, 2)
                        if key not in nxt or c < nxt[key][0]:
                            nxt[key] = (c, choices + [("rest", idx, v, dots)])
            states = nxt
            continue
        it = items[idx]
        gap_frac = max(it["gap"], 1.0) / width
        for used, (cost, choices) in states.items():
            for v in cand_values:
                for dots in (0, 1):
                    if dots and v == 64:
                        continue
                    t = _duration_ticks(v, dots, it["tuplet"])
                    nu = used + t
                    if nu > total_ticks + 0.5:
                        continue
                    c = cost
                    if it["value"]:
                        # no beam/flag (quarter) is weak evidence: a missing
                        # beam or an unprinted rest looks the same
                        w = 8.0 if it.get("lvl", 1) >= 1 or it["kind"] == "rest" else 3.0
                        c += w * abs(math.log2(v / it["value"]))
                        if dots != it["dots"]:
                            c += 5.0
                    else:
                        c += 1.0
                    # spacing prior: printed gap roughly grows with duration
                    expect = t / total_ticks
                    c += 1.8 * abs(math.log(max(gap_frac, 0.01) / max(expect, 0.01)))
                    key = round(nu, 2)
                    if key not in nxt or c < nxt[key][0]:
                        nxt[key] = (c, choices + [("item", idx, v, dots)])
        states = nxt
        if not states:
            return None, 0.0, "fallback"
    best = None
    for used, (cost, choices) in states.items():
        if abs(used - total_ticks) < 1.0 and (best is None or cost < best[0]):
            best = (cost, choices)
    if best is None:
        return None, 0.0, "fallback"
    out = []
    for kind, idx, v, dots in best[1]:
        if kind == "item":
            it = items[idx]
            it["value"], it["dots"] = v, dots
            out.append(it)
        else:
            x = items[idx]["x"] - 1 if idx < len(items) else items[-1]["x"] + items[-1]["gap"] / 2
            out.append({"kind": "rest", "event": None, "x": x, "value": v,
                        "dots": dots, "tuplet": None, "glyph": False, "gap": 1.0})
    conf = 0.75 if all(it["glyph"] for it in items) else 0.55
    return out, conf, "quantized"


def _standard_staff_geometry(pg: PageInfo, staff: Staff):
    """Old-style exports print rhythm only in the standard staff above the TAB.
    Collect its stems/beams; x positions align with TAB events (+~2pt)."""
    above = [s for s in pg.staves if not s.is_tab and s.y_lines[-1] < staff.y_lines[0]]
    if not above:
        return [], [], []
    std = max(above, key=lambda s: s.y_lines[-1])
    if staff.y_lines[0] - std.y_lines[-1] > 60:
        return [], [], []
    y0, y1 = std.y_lines[0] - 18, std.y_lines[-1] + 18
    stems, beams, dots = [], [], []
    for d in pg.drawings:
        r = d["rect"]
        if r.x1 < staff.x0 - 2 or r.x0 > staff.x1 + 2:
            continue
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
                if abs(a.x - b.x) < 0.6 and abs(a.y - b.y) >= 10:
                    top, bot = min(a.y, b.y), max(a.y, b.y)
                    # long stems on small staves exceed staff height+16;
                    # admit them only if they extend beyond the staff
                    # (barlines span exactly the staff and stay excluded)
                    _sh = std.y_lines[-1] - std.y_lines[0]
                    if (y0 <= top and bot <= y1
                            and (bot - top < _sh + 16
                                 or (bot - top < _sh + 32
                                     and (top < std.y_lines[0] - 2
                                          or bot > std.y_lines[-1] + 2)))):
                        stems.append(((a.x + b.x) / 2, top, bot))
        if d["type"] in ("f", "fs"):
            # beams may be slanted polygons (taller bounding box)
            if r.width >= 3.0 and 1.2 <= r.height <= (10 if r.width >= 6 else 5.5) and y0 <= r.y0 and r.y1 <= y1 and all(it[0] in ("l", "re") for it in d["items"]) and (r.width >= 6 or (r.width <= 4.6 and r.height <= 3.4 and r.width >= 1.1 * r.height)):
                beams.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
            elif 2.5 <= r.width <= 9 and 5 <= r.height <= 16 and y0 <= r.y0 and r.y1 <= y1:
                # 16th flag drawn as one curve path: two lobes give many
                # more outline segments than an 8th flag (~31 vs ~12)
                _lvl = 2 if (4.5 <= r.width <= 5.0 and 13.0 <= r.height <= 14.5
                             and len(d["items"]) >= 25) else 1
                dots.append((f"flag{_lvl}", (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
            elif 0.8 <= r.width <= 3.6 and 0.8 <= r.height <= 3.6 and y0 <= r.y0 and r.y1 <= y1:
                dots.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    stems = sorted({(round(x, 1), round(a, 1), round(b, 1)) for x, a, b in stems})
    beams = sorted({(round(y, 1), round(a, 1), round(b, 1)) for y, a, b in beams})
    return stems, beams, dots


def extract_rhythm(pages: list[PageInfo]) -> None:
    for pg in pages:
        for staff in pg.staves:
            if not staff.is_tab:
                continue
            stems, beams, raw_dots = _rhythm_geometry(pg, staff)
            std_stems, std_beams, std_dots = _standard_staff_geometry(pg, staff)
            flags_all = _glyphs_in(pg, staff, _FLAG_GLYPHS)
            rests_all = _glyphs_in(pg, staff, _REST_GLYPHS)
            dot_glyphs_all = [(x, y) for x, y, _v in _glyphs_in(pg, staff, _DOT_GLYPHS)]
            tuplets = _tuplet_marks(pg, staff)
            for m in staff.measures:
                sig = m.time_signature or (4, 4)
                total = sig[0] * (3840 // sig[1])
                # Per-measure source choice: old-style exports carry rhythm
                # only in the standard staff above; new-style in TAB stems.
                def matched(ss):
                    return sum(1 for c in m.events
                               if ss and min(abs(s[0] - c[0].x) for s in ss) <= 3.6)
                # Glyphs (dots/flags/rests) belong to one staff: standard-staff
                # glyphs above the TAB must not augment TAB-rhythm items and
                # vice versa.  Zone follows the chosen stem source.
                _yb, _yt = staff.y_lines[-1], staff.y_lines[0]
                if matched(std_stems) > matched(stems):
                    flags = [f for f in flags_all if f[1] < _yt - 2]
                    rests = [f for f in rests_all if f[1] < _yt - 2]
                    dot_glyphs = [d for d in dot_glyphs_all if d[1] < _yt - 2]
                else:
                    _below = [s for s in stems if s[2] > _yb + 7]
                    if len(_below) >= max(1, len(stems) // 2):
                        flags = [f for f in flags_all if f[1] > _yb + 2]
                        rests = [f for f in rests_all if f[1] > _yb + 2]
                        dot_glyphs = [d for d in dot_glyphs_all if d[1] > _yb + 2]
                    else:
                        flags, rests, dot_glyphs = flags_all, rests_all, dot_glyphs_all
                if matched(std_stems) > matched(stems):
                    m_stems, m_beams = std_stems, std_beams
                    dots = [d for d in std_dots if len(d) == 2] + dot_glyphs
                    geo_flags = [(d[1], d[2], 2 if d[0] == "flag2" else 1) for d in std_dots if len(d) == 3]
                else:
                    m_stems, m_beams = stems, beams
                    dots = [(d[0], d[1]) for d in raw_dots if len(d) == 2] + dot_glyphs
                    geo_flags = [(d[1], d[2], 1) for d in raw_dots if len(d) == 3]
                levels = _beam_levels(m_stems, m_beams)
                # Ghost stems: a stem with no fret numbers is a tied chord
                # re-printed without digits.  Rebuild it from the previous
                # chord so its duration (and pitches) occupy their beat.
                if m_stems is stems and m.events:
                    _extra = [s for s in m_stems if m.x0 - 0.5 <= s[0] < m.x1
                              and min(abs(s[0] - c[0].x) for c in m.events) > 3.6]
                    for _s in sorted(_extra):
                        _prev = [c for c in m.events if c[0].x < _s[0] - 3.6]
                        if not _prev:
                            continue
                        from copy import deepcopy as _dc
                        _chord = _dc(_prev[-1])
                        for _ev in _chord:
                            _ev.x = _s[0]; _ev.tied = True
                        m.events.append(_chord)
                    m.events.sort(key=lambda c: c[0].x)
                items = []
                _hollow_x = []
                if m_stems is std_stems:
                    for _d in pg.drawings:
                        _r = _d["rect"]
                        if (_d["type"] in ("f", "fs") and 3.5 <= _r.width <= 7 and 3 <= _r.height <= 6
                                and len(_d["items"]) >= 8 and _r.y1 < staff.y_lines[0] - 5
                                and m.x0 - 5 <= _r.x0 < m.x1):
                            _hollow_x.append((_r.x0 + _r.x1) / 2)
                for ei, chord in enumerate(m.events):
                    x = chord[0].x
                    stem = min(m_stems, key=lambda s: abs(s[0] - x), default=None)
                    value, glyph, lvl = None, False, 0
                    if stem is not None and abs(stem[0] - x) <= 3.6:
                        lvl = levels.get(round(stem[0], 1), 0)
                        flag_lvl = max([f[2] for f in flags + geo_flags if abs(f[0] - x) <= 7], default=0)
                        lvl = max(lvl, flag_lvl)
                        value = min(64, 4 << lvl)
                        glyph = True
                    if lvl == 0 and any(abs(hx - x) <= 4.5 for hx in _hollow_x):
                        value, glyph = 2, True
                    items.append({"kind": "note", "event": ei, "x": x, "value": value,
                                  "dots": 0, "tuplet": None, "glyph": glyph, "lvl": lvl})
                if m_stems is stems:
                    _yb2 = staff.y_lines[-1]
                    _tick_x = []
                    for _d in pg.drawings:
                        _r = _d["rect"]
                        if (_r.width <= 1.2 and 4 <= _r.height <= 8
                                and _yb2 + 4 <= _r.y0 <= _yb2 + 14 and m.x0 - 5 <= _r.x0 < m.x1):
                            _tick_x.append((_r.x0 + _r.x1) / 2)
                    for _it in items:
                        if _it["kind"] == "note" and _it["value"] is None and any(abs(tx - _it["x"]) <= 3.6 for tx in _tick_x):
                            _it["value"], _it["glyph"] = 2, True
                for rx, ry, rval in rests:
                    if m.x0 - 0.5 <= rx < m.x1:
                        items.append({"kind": "rest", "event": None, "x": rx, "value": rval,
                                      "dots": 0, "tuplet": None, "glyph": True})
                items.sort(key=lambda it: it["x"])
                # Dot ownership: each printed dot belongs to the nearest
                # preceding item only (not every item within 15pt).
                for dx, dy in dots:
                    if not (m.x0 - 0.5 <= dx < m.x1 + 15):
                        continue
                    cand = [it for it in items if 2.5 <= dx - it["x"] <= 15]
                    if cand:
                        owner = max(cand, key=lambda it: it["x"])
                        owner["dots"] = min(owner["dots"] + 1, 2)
                # tuplet number applies to the beamed group around it:
                # nearest items sharing the same base value within the measure
                for tx, ty, n in tuplets:
                    if not (m.x0 - 0.5 <= tx < m.x1) or n < 3:
                        continue
                    notes = [it for it in items if it["kind"] == "note"]
                    if len(notes) >= n:
                        # contiguous group whose centre is nearest the number
                        best = min(range(len(notes) - n + 1),
                                   key=lambda i: abs(sum(it["x"] for it in notes[i:i + n]) / n - tx))
                        group = notes[best:best + n]
                        if abs(group[0]["x"] - tx) <= 70:
                            times = {3: 2, 5: 4, 6: 4, 7: 4}.get(n, 2)
                            for it in group:
                                it["tuplet"] = (n, times)
                for i, it in enumerate(items):
                    nxt_x = items[i + 1]["x"] if i + 1 < len(items) else m.x1
                    it["gap"] = max(nxt_x - it["x"], 1.0)
                fitted, conf, source = _fit_measure(items, total, m.x1 - m.x0)
                if fitted is not None:
                    m.beats = [{"kind": it["kind"], "event": it["event"], "value": it["value"],
                                "dots": it["dots"], "tuplet": it["tuplet"]} for it in fitted]
                    m.technique_counts["rhythm_confidence"] = conf
                    m.technique_counts["rhythm_source"] = source
                else:
                    m.beats = []
                    m.technique_counts["rhythm_source"] = "fallback"


def _assign_short_slide_glyphs(pg: PageInfo, staff: Staff, events) -> None:
    """Short diagonal glyph (dx~dy~4pt) printed just after a fret number
    (slide-out) or just before it (slide-in), centred on the string line.
    A muted-note X is a crossing pair centred on the event itself: excluded."""
    segs = []
    for d in pg.drawings:
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            dx, dy = abs(b.x - a.x), b.y - a.y
            if a.x > b.x:
                dy = -dy
            if not (3.4 <= dx <= 6 and 3.4 <= abs(dy) <= 6 and abs(dx - abs(dy)) <= 0.6):  # X halves are 2.8x3.9, slide glyph is square
                continue
            x0, x1 = min(a.x, b.x), max(a.x, b.x)
            ymid = (a.y + b.y) / 2
            row = min(range(len(staff.y_lines)), key=lambda i: abs(staff.y_lines[i] - ymid))
            if abs(staff.y_lines[row] - ymid) > 1.2:
                continue
            if not (staff.x0 - 5 <= x0 and x1 <= staff.x1 + 5):
                continue
            segs.append((x0, x1, row, dy))
    for x0, x1, row, dy in segs:
        cx = (x0 + x1) / 2
        if any(o is not None and abs((o[0] + o[1]) / 2 - cx) <= 1.5 and o[2] == row
               and (o[3] > 0) != (dy > 0) for o in segs):
            continue  # crossing pair = muted X
        same = [(m, c) for m, c in events if any(ev.row == row for ev in c)]
        if any(abs(c[0].x - cx) <= 3.0 for _m, c in same):
            continue  # centred on an event = X / grace slash, not slide
        left = [(x0 - c[0].x, c) for _m, c in same if 2 <= x0 - c[0].x <= 10]
        right = [(c[0].x - x1, c) for _m, c in same if 2 <= c[0].x - x1 <= 10]
        cand = []
        if left:
            cand.append(min(left, key=lambda z: z[0]))
        if right:
            cand.append(min(right, key=lambda z: z[0]))
        if not cand:
            continue
        _gap, chord = min(cand, key=lambda z: z[0])
        for ev in chord:
            if ev.row == row and ev.slide is None:
                ev.slide = "legato"


def _assign_unlabelled_slides(pg: PageInfo) -> None:
    """Diagonal line inside the staff joining two same-string events = slide,
    even without a printed 'sl.' label."""
    for staff in pg.staves:
        if not staff.is_tab:
            continue
        events = [(m, chord) for m, _mi, _ei, chord in _all_events(staff)]
        _assign_short_slide_glyphs(pg, staff, events)
        for d in pg.drawings:
            for it in d["items"]:
                if it[0] != "l":
                    continue
                a, b = it[1], it[2]
                dx, dy = abs(b.x - a.x), abs(b.y - a.y)
                if not (6 <= dx <= 60 and 1.5 <= dy <= staff.spacing * 1.6):
                    continue
                x0, x1 = min(a.x, b.x), max(a.x, b.x)
                ymid = (a.y + b.y) / 2
                row = min(range(len(staff.y_lines)), key=lambda i: abs(staff.y_lines[i] - ymid))
                if abs(staff.y_lines[row] - ymid) > staff.spacing * 0.8:
                    continue
                src = [c for _m, c in events if abs(c[0].x - x0) <= 7]
                dst = [c for _m, c in events if abs(c[0].x - x1) <= 7]
                if not src or not dst or src[0] is dst[0]:
                    continue
                for ev in src[0]:
                    if ev.row == row and not ev.muted and ev.slide is None:
                        ev.slide = "legato"


def _assign_pm_continuation(pages: list[PageInfo]) -> None:
    """A dashed bracket starting at a system edge with no P.M./let-ring label,
    following a system whose last events were palm-muted, is a continuation."""
    prev_tab = None
    for pg in pages:
        brackets = _dashed_brackets(pg)
        labels_x = [t.x for t in pg.texts if t.text.strip() in ("P.M.", "P.M", "let ring")]
        for staff in pg.staves:
            if not staff.is_tab:
                continue
            prev_muted = False
            if prev_tab is not None:
                tail = [c for _m, _mi, _ei, c in _all_events(prev_tab)][-3:]
                prev_muted = any(ev.palm_muted for c in tail for ev in c)
            if prev_muted:
                for by, bx0, bx1 in brackets:
                    if not (staff.y_lines[0] - 34 <= by <= staff.y_lines[0] - 2):
                        continue
                    if bx0 > staff.x0 + 26:
                        continue
                    if any(abs(lx - bx0) <= 30 for lx in labels_x):
                        continue  # labelled bracket already handled
                    for m, ei, chord in _near_events(staff, lambda x, mm: bx0 - 3 <= x <= bx1 + 1):
                        for ev in chord:
                            ev.palm_muted = True
            prev_tab = staff

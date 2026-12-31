"""Write extracted TAB events to a real Guitar Pro 5 file with pyGuitarPro."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import sys

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "vendor"))
import guitarpro as gp
import omr

TUNINGS = {
    "standard": [40, 45, 50, 55, 59, 64],
    "drop d": [38, 45, 50, 55, 59, 64],
    "drop c": [36, 43, 48, 53, 57, 62],
    "drop b": [35, 42, 47, 52, 56, 61],
    "half down": [39, 44, 49, 54, 58, 63],
}
BASS_STANDARD = [28, 33, 38, 43]
DURATION_TIMES = {v: 3840 // v for v in (1, 2, 4, 8, 16, 32, 64, 128)}


def _ascii(text: str) -> str:
    return text.encode("cp1252", "replace").decode("cp1252")


def detect_header(pages: list[omr.PageInfo]) -> dict:
    """Read title-ish text, starting tempo, and the usual tuning keywords from page 1."""
    pg = pages[0]
    first_top = min((s.y_lines[0] for s in pg.staves), default=pg.height)
    top_tokens = [t for t in pg.texts if t.y < first_top - 7 and "Bravura" not in t.font]
    joined = " ".join(t.text for t in top_tokens)
    lower = joined.lower()
    tempo = None
    for m in re.finditer(r"=\s*(\d{2,3})", joined):
        val = int(m.group(1))
        if 30 <= val <= 350:
            tempo = val
            break
    if tempo is None:
        tempo = 120
    if "tune down 1/2 step" in lower:
        tuning_name = "half down"
    elif "drop c" in lower or "drop tuning c" in lower:
        tuning_name = "drop c"
    elif "drop b" in lower:
        tuning_name = "drop b"
    elif "dropped d" in lower or "drop d" in lower:
        tuning_name = "drop d"
    else:
        tuning_name = "standard"
    # Title: largest ordinary text on the banner. Avoid music-font glyphs and very short text.
    candidates = [t for t in top_tokens if t.size >= 12 and len(t.text.strip()) > 1]
    title = None
    if candidates:
        largest = max(t.size for t in candidates)
        line = [t for t in candidates if abs(t.size - largest) < 0.6]
        if line:
            line.sort(key=lambda t: t.x)
            title = " ".join(t.text.strip() for t in line)
    if not title:
        title = ""
    capo = 0
    m = re.search(r"capo\s*(?:on\s*)?(\d{1,2})", lower)
    if m and 0 < int(m.group(1)) <= 12:
        capo = int(m.group(1))
    return {"tempo": tempo, "tuning_name": tuning_name, "title": title, "capo": capo}


def tuning_for_track(header: dict, nstrings: int, ordinal: int, page1_text: str = "") -> list[int]:
    """Tuning low-to-high. Common named tunings are recognised; exotic ones fall back to standard."""
    if nstrings == 4:
        return BASS_STANDARD
    name = header["tuning_name"]
    # A handful of these GP8 exports print explicit tuning tables rather than a name.
    # "Standard tuning" can coexist with a custom first track (e.g. the rhythm guitar in a
    # two-guitar score), so keep the fallback explicit here.
    arr = TUNINGS.get(name, TUNINGS["standard"])[:]
    if nstrings < len(arr):
        arr = arr[-nstrings:]
    elif nstrings > len(arr):
        arr = [40 + 5 * i for i in range(nstrings - 6)] + arr
    return arr


def _decompose_rest(total_time: int) -> list[int]:
    """Represent a positive rest time as plain (undotted) durations."""
    values = []
    for value in (1, 2, 4, 8, 16, 32, 64, 128):
        t = DURATION_TIMES[value]
        while total_time >= t:
            values.append(value)
            total_time -= t
    if total_time != 0:
        raise ValueError(f"rest time remainder cannot be represented: {total_time}")
    return values


def _bend(spec: dict | None):
    if not spec:
        return None
    amount = max(1, int(round(float(spec.get("semitones", 1)))))
    if spec.get("direction") == "down":
        return gp.BendEffect(type=gp.BendType.dip, value=0, points=[
            gp.BendPoint(0, 0), gp.BendPoint(6, -amount), gp.BendPoint(12, 0)])
    # Guitar Pro 5 stores bend height in semitone units on a 0..12 time axis.
    return gp.BendEffect(type=gp.BendType.bend, value=0, points=[
        gp.BendPoint(0, 0), gp.BendPoint(6, max(1, round(amount / 2))), gp.BendPoint(12, amount)])


def _harmonic(kind: str | None, fret: int | None = None, harmonic_fret: float | None = None):
    if not kind:
        return None
    if kind == "Artificial":
        return gp.ArtificialHarmonic()
    if kind == "Pinch":
        return gp.PinchHarmonic()
    if kind == "Tapped":
        # GP5 stores the tapped fret: the printed <fret+offset> value when
        # read (offset is not always 12), else assume the octave.
        tapped = round(harmonic_fret) if harmonic_fret else (fret or 0) + 12
        return gp.TappedHarmonic(fret=max(0, min(36, tapped)))
    if kind == "Semi":
        return gp.SemiHarmonic()
    return gp.NaturalHarmonic()


def _beat_duration(spec: dict) -> gp.Duration:
    tuplet = gp.Tuplet(enters=spec["tuplet"][0], times=spec["tuplet"][1]) if spec.get("tuplet") else gp.Tuplet()
    return gp.Duration(value=spec["value"], isDotted=bool(spec.get("dots")), tuplet=tuplet)


def _fill_measure(measure: gp.Measure, events: list[list[omr.NoteEvent]], signature: tuple[int, int],
                  beats_spec: list[dict] | None = None) -> None:
    voice = measure.voices[0]
    numerator, denominator = signature
    total_time = numerator * (3840 // denominator)
    # Restored rhythm: use it only when it covers every event exactly once
    # and sums to the time signature; otherwise uniform placeholder below.
    if beats_spec:
        covered = [b["event"] for b in beats_spec if b["kind"] == "note"]
        ticks = sum(_beat_duration(b).time for b in beats_spec)
        if sorted(covered) == list(range(len(events))) and abs(ticks - total_time) < 1:
            for spec in beats_spec:
                if spec["kind"] == "rest":
                    voice.beats.append(gp.Beat(voice, duration=_beat_duration(spec),
                                               status=gp.BeatStatus.rest))
                else:
                    _append_chord(voice, events[spec["event"]], _beat_duration(spec))
            return
    count = len(events)
    chosen = None
    if count:
        for value in (1, 2, 4, 8, 16, 32, 64, 128):
            if count * DURATION_TIMES[value] <= total_time:
                chosen = value
                break
    if count and chosen is None:
        raise ValueError(f"too many events ({count}) for one measure")
    for chord in events:
        _append_chord(voice, chord, gp.Duration(value=chosen))
    remaining = total_time - (count * DURATION_TIMES[chosen] if count else 0)
    for value in _decompose_rest(remaining):
        rest = gp.Beat(voice, duration=gp.Duration(value=value), status=gp.BeatStatus.rest)
        voice.beats.append(rest)


def _append_chord(voice, chord, duration) -> None:
    if True:
        beat = gp.Beat(voice, duration=duration, status=gp.BeatStatus.normal)
        voice.beats.append(beat)
        slaps = {e.slap for e in chord if e.slap}
        if slaps:
            beat.effect.slapEffect = gp.SlapEffect.slapping if "slap" in slaps else gp.SlapEffect.popping
        for ev in chord:
            if ev.muted:
                note = gp.Note(beat, value=0, string=ev.row + 1, type=gp.NoteType.dead, velocity=95)
            elif ev.tied:
                note = gp.Note(beat, value=ev.fret or 0, string=ev.row + 1, type=gp.NoteType.tie, velocity=95)
            else:
                note = gp.Note(beat, value=ev.fret or 0, string=ev.row + 1, type=gp.NoteType.normal, velocity=95)
            if ev.muted and ev.slide:
                # GP prints slide-out/in on dead notes too; keep it (validate2
                # truth counts muted+slide), other effects stay suppressed.
                note.effect.slides = [gp.SlideType.shiftSlideTo if ev.slide == "shift" else gp.SlideType.legatoSlideTo]
            if not ev.muted:
                eff = note.effect
                # Performance effects are only attached to sounding notes.
                eff.palmMute = bool(ev.palm_muted)
                eff.letRing = bool(ev.let_ring)
                eff.vibrato = bool(ev.vibrato)
                eff.staccato = bool(ev.staccato)
                eff.accentuatedNote = bool(ev.accented)
                eff.hammer = bool(ev.hammer)
                if ev.slide:
                    eff.slides = [gp.SlideType.shiftSlideTo if ev.slide == "shift" else gp.SlideType.legatoSlideTo]
                if ev.bend:
                    eff.bend = _bend(ev.bend)
                if ev.harmonic:
                    eff.harmonic = _harmonic(ev.harmonic, ev.fret, ev.harmonic_fret)
            beat.notes.append(note)


def build_song(pages: list[omr.PageInfo], source_name: str) -> tuple[gp.Song, list[dict]]:
    systems: list[list[omr.Staff]] = []
    group: list[omr.Staff] = []
    for pg in pages:
        for s in pg.staves:
            if s.is_system_top and group:
                systems.append(group)
                group = []
            group.append(s)
    if group:
        systems.append(group)
    if not systems:
        raise ValueError("没有识别到乐谱系统")
    tab_counts = [sum(1 for s in g if s.is_tab) for g in systems]
    if not tab_counts or max(tab_counts) == 0:
        raise ValueError("没有识别到六线谱表")
    track_count = max(tab_counts)
    # Some systems may omit a hidden track; normalise by ordinal of TAB staves.
    tracks_staves: list[list[omr.Staff]] = []
    for ti in range(track_count):
        sts = []
        for g in systems:
            tabs = [s for s in g if s.is_tab]
            if ti < len(tabs):
                sts.append(tabs[ti])
        tracks_staves.append(sts)
    # All tracks share one master measure structure. Each track is spread over one staff per
    # system, so join those staves by the globally assigned measure number.
    master_by_number = {}
    for st in tracks_staves[0]:
        for m in st.measures:
            master_by_number[m.number] = m
    measure_numbers = sorted(master_by_number)
    measure_count = len(measure_numbers)
    master = [master_by_number[n] for n in measure_numbers]
    header = detect_header(pages)
    song = gp.Song(versionTuple=(5, 1, 0), title=_ascii(header["title"] or source_name),
                   tempo=header["tempo"], measureHeaders=[], tracks=[])
    signatures = [m.time_signature or (4, 4) for m in master]
    for i, sig in enumerate(signatures, start=1):
        h = gp.MeasureHeader(number=i)
        h.timeSignature = gp.TimeSignature(numerator=sig[0], denominator=gp.Duration(value=sig[1]))
        song.addMeasureHeader(h)
    reports = []
    for ti, sts in enumerate(tracks_staves):
        nstrings = len(sts[0].y_lines)
        tuning = tuning_for_track(header, nstrings, ti)
        # pyGuitarPro numbers string 1 = highest sounding string (printed top row).
        strings = [gp.GuitarString(i + 1, v) for i, v in enumerate(reversed(tuning))]
        track = gp.Track(song, number=ti + 1, name=f"Guitar {ti + 1}" if nstrings != 4 else f"Bass {ti + 1}", strings=strings)
        track.offset = header.get('capo', 0)  # GP5 capo position
        track.settings.tablature = True
        track.settings.notation = False
        track.settings.showRhythm = True
        song.tracks.append(track)
        # Gather expanded measures by number from the staves of this track.
        by_number: dict[int, omr.Measure] = {}
        for st in sts:
            for m in st.measures:
                by_number.setdefault(m.number, m)
        if len(by_number) != measure_count:
            raise ValueError("轨道的小节数量不一致")
        for mi, measure in enumerate(track.measures):
            sm = by_number[measure_numbers[mi]]
            _fill_measure(measure, sm.events, signatures[mi], sm.beats)
        reports.append({"ordinal": ti + 1, "strings": nstrings, "tuning_low_to_high": tuning,
                        "measures": measure_count})
    return song, reports


def _rhythm_summary(pages) -> dict:
    total = restored = glyph = quantized = 0
    for pg in pages:
        for st in pg.staves:
            if not st.is_tab:
                continue
            for m in st.measures:
                if not m.events:
                    continue
                total += 1
                src = m.technique_counts.get("rhythm_source")
                if src in ("glyph", "quantized"):
                    restored += 1
                    if src == "glyph":
                        glyph += 1
                    else:
                        quantized += 1
    return {"measures_with_notes": total, "measures_restored": restored,
            "glyph": glyph, "quantized": quantized,
            "fallback_uniform": total - restored}


def convert_pdf(pdf_path: str | Path, output_path: str | Path) -> dict:
    pdf_path = str(pdf_path)
    pages = omr.read_pdf(pdf_path)
    source_name = Path(pdf_path).stem
    song, reports = build_song(pages, source_name)
    # Build per-track stats from actual track objects (easier for the report).
    def effect_counts(track: gp.Track) -> dict:
        c = {"palmMute": 0, "letRing": 0, "vibrato": 0, "staccato": 0, "accent": 0,
             "hammer": 0, "slide": 0, "bend": 0, "harmonic": 0, "slap": 0, "bendReleaseOrDip": 0}
        for measure in track.measures:
            for b in measure.voices[0].beats:
                if b.effect.slapEffect != gp.SlapEffect.none:
                    c["slap"] += 1
                for n in b.notes:
                    e = n.effect
                    if e.palmMute: c["palmMute"] += 1
                    if e.letRing: c["letRing"] += 1
                    if e.vibrato: c["vibrato"] += 1
                    if e.staccato: c["staccato"] += 1
                    if e.accentuatedNote: c["accent"] += 1
                    if e.hammer: c["hammer"] += 1
                    if e.slides: c["slide"] += 1
                    if e.bend:
                        c["bendReleaseOrDip" if e.bend.type != gp.BendType.bend else "bend"] += 1
                    if e.harmonic: c["harmonic"] += 1
        return c

    tracks_info = []
    for ti, (track, info) in enumerate(zip(song.tracks, reports)):
        measures = track.measures
        beats = [b for m in measures for b in m.voices[0].beats]
        notes = [n for b in beats for n in b.notes]
        tracks_info.append({
            "ordinal": ti + 1, "name": track.name, "strings": len(track.strings),
            "tuning": info["tuning_low_to_high"], "measures": len(measures),
            "beats": len(beats), "notes": len(notes),
            "pitch_notes": sum(n.type == gp.NoteType.normal for n in notes),
            "dead_notes": sum(n.type == gp.NoteType.dead for n in notes),
            "tied_notes": sum(n.type == gp.NoteType.tie for n in notes),
            "rest_beats": sum(b.status == gp.BeatStatus.rest for b in beats),
            "techniques": effect_counts(track),
        })
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gp.write(song, str(out))
    # Mandatory read-back check: a file we hand over must parse again with identical
    # per-track note/type counts and measure structure.
    def content_sig(track):
        sig = []
        for mi, measure in enumerate(track.measures):
            for b in measure.voices[0].beats:
                # GP5 rewrites tie/dead note values on write (tie takes the tied-from fret);
                # normalise those so the content check compares what the format preserves.
                notes = tuple(sorted((n.string, n.value if n.type == gp.NoteType.normal else None, str(n.type)) for n in b.notes))
                sig.append((mi, b.duration.value, b.duration.isDotted,
                            b.duration.tuplet.enters if b.duration.tuplet else 1,
                            str(b.status), notes))
        return sig
    before_sigs = [content_sig(t) for t in song.tracks]
    readback = gp.parse(str(out))
    for ti, tr in enumerate(readback.tracks):
        if content_sig(tr) != before_sigs[ti]:
            raise IOError(f"GP5 回读内容校验失败：轨道 {ti+1} 音符/时值与写入前不一致")
    if len(readback.tracks) != len(tracks_info) or len(readback.measureHeaders) != len(song.measureHeaders):
        raise IOError("GP5 回读校验失败：轨道或小节数量变化")
    for tr, info in zip(readback.tracks, tracks_info):
        beats = [b for m in tr.measures for b in m.voices[0].beats]
        notes = [n for b in beats for n in b.notes]
        got = {
            "measures": len(tr.measures), "beats": len(beats), "notes": len(notes),
            "pitch_notes": sum(n.type == gp.NoteType.normal for n in notes),
            "dead_notes": sum(n.type == gp.NoteType.dead for n in notes),
            "tied_notes": sum(n.type == gp.NoteType.tie for n in notes),
            "rest_beats": sum(b.status == gp.BeatStatus.rest for b in beats),
        }
        for key, val in got.items():
            if info[key] != val:
                raise IOError(f"GP5 回读校验失败：{tr.name} {key} {info[key]} != {val}")
        readback_effects = effect_counts(tr)
        if readback_effects != info["techniques"]:
            changed = {k: (info["techniques"].get(k), readback_effects.get(k)) for k in readback_effects if info["techniques"].get(k) != readback_effects[k]}
            raise IOError(f"GP5 回读校验失败：{tr.name} 技巧标记在写出后发生变化 {changed}")
    low_conf = []
    for pg in pages:
        for st in pg.staves:
            if not st.is_tab: continue
            for meas in st.measures:
                for chord in meas.events:
                    for ev in chord:
                        if ev.confidence < 0.7:
                            low_conf.append({"page": pg.index + 1, "measure": meas.number,
                                             "row": ev.row, "fret": ev.fret,
                                             "confidence": ev.confidence, "grace": ev.grace})
    return {"output": str(out), "title": song.title, "tempo": song.tempo,
            "capo_detected": detect_header(pages).get("capo", 0),
            "low_confidence_notes": low_conf[:200],
            "low_confidence_count": len(low_conf),
            "time_signatures": sorted(set((m.timeSignature.numerator, m.timeSignature.denominator.value) for m in song.measureHeaders)),
            "tracks": tracks_info, "size": out.stat().st_size,
            "rhythm": _rhythm_summary(pages),
            "roundtrip": "passed",
            "warnings": [
                "节奏已按谱表下方符干/符梁/符尾/附点/休止符/连音还原（见 report.rhythm 统计）；未能拟合拍号的小节回退等时值占位，请重点核对这些小节。",
                "P.M. 闷音、let ring、揉弦、击勾弦、滑音、泛音、推弦、拍弦/勾弦已按印刷标记识别；只写入可见、可确认的技巧，跨行延续与和弦内具体音位的细分需在 GP 中核对。",
                "调弦依据表头常见名称推断；复杂混合调弦可能回退为标准调弦，请在 GP 中核对。",
                "旧版 PDF 的矢量拍号未识别时默认 4/4；Bravura 数字拍号及其变化会自动识别。"
            ]}

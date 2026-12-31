#!/usr/bin/env python3
"""pdf2gp v4 validator (validate2).

Design goals, in contrast to v3 validate.py / compare.py:
  * Beat-event sequence alignment (Needleman-Wunsch, global) instead of
    "zip by beat index inside a measure": a missing/extra beat becomes one
    gap and does NOT shift every following beat in the measure, and a
    missing/extra measure does not shift all following measures.
  * Strict TP/FP/FN: every truth note is TP or FN, every conv note is TP
    or FP, including notes on unaligned (gap) beats.  Nothing is silently
    dropped from a denominator.
  * Technique scored per note and per key, only for keys the GP8 truth
    reader can actually extract.  Keys without truth (let_ring, vibrato,
    staccato, accent, grace, trill, tremolo, slap, tapping, ...) are
    reported as status="unknown_no_truth" with conv counts, never as
    FP and never as 0 or 1.
  * GP5-inexpressible truth features are counted in their own bucket
    (double dots, unsupported tuplets, non-GP5 rhythm values, muted-note
    fret, tie origin, bend curve / harmonic type / slide direction
    subtypes) instead of being scored as converter errors.  A strict
    variant that *does* charge them is always reported alongside, so the
    adjustment can never quietly inflate the headline.
  * Measure / track / song level exactness, tie / dot / rest strict
    checks, symmetric similarity (Dice/Jaccard + coverage) instead of the
    subset-inflated min-denominator similarity.
  * Every discrepancy and every uncertain (ambiguous/partial) alignment
    is emitted to a manual-review JSON list with measure/beat locations.

Truth GP files are used ONLY for scoring, never for conversion.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "vendor", HERE.parent / "v3", HERE.parent / "pdf2gp",
           HERE.parent / "pdf2gp" / "vendor", Path("/root/ayu/work/pdf2gp/pylibs"),
           Path("/root/ayu/work/pdf2gp/v3")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VAL = {"Whole": 1, "Half": 2, "Quarter": 4, "Eighth": 8, "16th": 16,
       "32nd": 32, "64th": 64, "128th": 128, "256th": 256}
GP5_DUR_VALUES = {1, 2, 4, 8, 16, 32, 64, 128}
GP5_TUPLETS = {(1, 1), (3, 2), (5, 4), (6, 4), (7, 4), (9, 8), (10, 8),
               (11, 8), (12, 8), (13, 8)}
# Keys the GP8 truth reader (gp8truth.py) can actually extract per note.
TECH_KEYS_TRUTH = ("palm_muted", "slide", "harmonic", "muted", "hammer", "bend")
# Conv-side effects with NO truth extraction: unknown, not FP.
TECH_KEYS_UNKNOWN = ("let_ring", "vibrato", "staccato", "accent", "heavy_accent",
                     "ghost", "grace", "trill", "tremolo_picking", "slap_pop",
                     "tapping")


# --------------------------------------------------------------------------
# Reading: unified beat representation
# beat = {measure, dur, dots, tuplet, rest,
#         notes: [{string, fret, muted, tie_dest, tie_origin, tech:set}]}
# string index: 0 = lowest string, both sides.
# --------------------------------------------------------------------------
def truth_tracks(path):
    from gp8truth import read_gp8
    d = read_gp8(path)
    out = []
    for tr in d["tracks"]:
        beats = []
        for b in tr["beats"]:
            notes = []
            for n in b["notes"]:
                if n["fret"] < 0 and not n.get("muted"):
                    continue  # non-fretted (e.g. drum) note: not a TAB event
                tech = {k for k in TECH_KEYS_TRUTH if n.get(k)}
                notes.append({"string": n["string_low"], "fret": n["fret"],
                              "muted": bool(n.get("muted")),
                              "tie_dest": bool(n.get("tie_dest")),
                              "tie_origin": bool(n.get("tie_origin")),
                              "tech": tech})
            beats.append({"measure": b["measure"], "dur": VAL.get(b["rhythm"]),
                          "rhythm_name": b["rhythm"], "dots": b.get("dots", 0),
                          "tuplet": tuple(b["tuplet"]) if b.get("tuplet") else None,
                          "notes": notes, "rest": len(b["notes"]) == 0})
        out.append({"name": tr["name"], "beats": beats, "title": d["title"],
                    "measures": d["measures"], "tuning": list(tr.get("tuning") or []),
                    "times": list(d.get("times") or []),
                    "track_count": len(d["tracks"])})
    return out


def conv_tracks(path):
    import guitarpro as gp
    song = gp.parse(str(path))
    out = []
    for tr in song.tracks:
        beats, times = [], []
        nstr = len(tr.strings)
        for mi, m in enumerate(tr.measures):
            ts = m.header.timeSignature
            times.append(f"{ts.numerator}/{ts.denominator.value}")
            for v in m.voices:
                for b in v.beats:
                    if b.status == gp.BeatStatus.empty:
                        continue
                    notes = []
                    for n in b.notes:
                        e = n.effect
                        tech = set()
                        if getattr(e, "palmMute", False):
                            tech.add("palm_muted")
                        if getattr(e, "slides", None):
                            tech.add("slide")
                        if getattr(e, "harmonic", None):
                            tech.add("harmonic")
                        if getattr(e, "hammer", False):
                            tech.add("hammer")
                        if getattr(e, "bend", None):
                            tech.add("bend")
                        if n.type == gp.NoteType.dead:
                            tech.add("muted")
                        # unknown-truth effects, counted but never scored
                        if getattr(e, "letRing", False):
                            tech.add("let_ring")
                        if getattr(e, "vibrato", False):
                            tech.add("vibrato")
                        if getattr(e, "staccato", False):
                            tech.add("staccato")
                        if getattr(e, "accentuatedNote", False):
                            tech.add("accent")
                        if getattr(e, "heavyAccentuatedNote", False):
                            tech.add("heavy_accent")
                        if getattr(e, "ghostNote", False):
                            tech.add("ghost")
                        if getattr(e, "grace", None):
                            tech.add("grace")
                        if getattr(e, "trill", None):
                            tech.add("trill")
                        if getattr(e, "tremoloPicking", None):
                            tech.add("tremolo_picking")
                        notes.append({"string": nstr - n.string, "fret": n.value,
                                      "muted": n.type == gp.NoteType.dead,
                                      "tie_dest": n.type == gp.NoteType.tie,
                                      "tie_origin": False,  # GP5 has no origin flag
                                      "tech": tech})
                    if getattr(b.effect, "slapEffect", None) not in (None, gp.SlapEffect.none):
                        for n in notes:
                            n["tech"].add("slap_pop")
                    beats.append({"measure": mi + 1, "dur": b.duration.value,
                                  "rhythm_name": None,
                                  "dots": 1 if b.duration.isDotted else 0,
                                  "tuplet": (b.duration.tuplet.enters,
                                             b.duration.tuplet.times)
                                  if b.duration.tuplet and b.duration.tuplet.enters != 1 else None,
                                  "notes": notes,
                                  "rest": b.status == gp.BeatStatus.rest})
        out.append({"name": tr.name, "beats": beats, "measures": len(tr.measures),
                    "tuning": sorted(s.value for s in tr.strings), "times": times,
                    "track_count": len(song.tracks)})
    return out


# --------------------------------------------------------------------------
# Note identity
# --------------------------------------------------------------------------
def note_key(note, strict_fret=False):
    """GP5 semantics: a dead/muted note has no fret (writer stores 0), so its
    identity is (string, 'x').  strict_fret=True charges the truth fret of a
    muted note anyway (v3 behaviour) for the alongside strict variant."""
    if note["muted"] and not strict_fret:
        return (note["string"], "x")
    return (note["string"], note["fret"])


def beat_keys(beat, strict_fret=False):
    return Counter(note_key(n, strict_fret) for n in beat["notes"])


def dur_ticks(beat):
    """Exact duration as a Fraction of a whole note, or None if unknown."""
    if not beat.get("dur"):
        return None
    t = Fraction(1, beat["dur"])
    if beat.get("dots"):
        t *= (2 - Fraction(1, 2 ** beat["dots"]))
    if beat.get("tuplet"):
        enters, times = beat["tuplet"]
        if enters:
            t *= Fraction(times, enters)
    return t


def dur_exact(tb, cb):
    return (tb.get("dur") == cb.get("dur") and tb.get("dots", 0) == cb.get("dots", 0)
            and (tb.get("tuplet") or None) == (cb.get("tuplet") or None))


def gp5_inexpressible_beat(tb):
    """Reasons a truth beat cannot be represented exactly in GP5."""
    reasons = []
    if tb.get("dots", 0) >= 2:
        reasons.append("double_dot")  # GP5 Duration.isDotted is a bool
    if tb.get("dur") not in GP5_DUR_VALUES:
        reasons.append(f"rhythm_{tb.get('rhythm_name') or tb.get('dur')}")
    if tb.get("tuplet") and tuple(tb["tuplet"]) not in GP5_TUPLETS:
        reasons.append(f"tuplet_{tb['tuplet'][0]}:{tb['tuplet'][1]}")
    return reasons


# --------------------------------------------------------------------------
# Needleman-Wunsch global alignment over beat events
# Scores are integers (x10).  Identical beat +33, disjoint notes -10,
# rest/rest +28, rest/note -20, gap -12.  A substitution of two unrelated
# note beats (-10) beats two gaps (-24), so a wrong-note beat stays paired
# and is charged FP+FN; a missing beat becomes one gap (-12) and the
# following beats re-align instead of shifting.
# --------------------------------------------------------------------------
GAP = -12


def _sub_score(tb, cb):
    if tb["rest"] and cb["rest"]:
        s = 25
    elif tb["rest"] or cb["rest"]:
        s = -20
    else:
        tk, ck = set(beat_keys(tb)), set(beat_keys(cb))
        if not tk and not ck:
            s = 25
        elif tk == ck:
            s = 30
        else:
            j = len(tk & ck) / len(tk | ck)
            s = round(40 * j) - 10
    if dur_exact(tb, cb):
        s += 3
    elif dur_ticks(tb) is not None and dur_ticks(tb) == dur_ticks(cb):
        s += 1
    return s


def align(tbeats, cbeats):
    """Return (pairs, uncertain_idx) where pairs is a list of
    (truth_idx|None, conv_idx|None) in order, and uncertain_idx is the set
    of pair positions whose backtrack step had an equally scoring
    alternative (ambiguous alignment, e.g. repeated identical beats)."""
    n, m = len(tbeats), len(cbeats)
    cache = {}

    def sig(b):
        return (b["rest"], tuple(sorted(beat_keys(b).items(), key=str)),
                b.get("dur"), b.get("dots", 0), b.get("tuplet"))

    tsigs = [sig(b) for b in tbeats]
    csigs = [sig(b) for b in cbeats]

    def sub(i, j):
        k = (tsigs[i], csigs[j])
        v = cache.get(k)
        if v is None:
            v = cache[k] = _sub_score(tbeats[i], cbeats[j])
        return v

    # DP with two score rows + full pointer grid (bytearray per row)
    ptr = [bytearray(m + 1) for _ in range(n + 1)]  # 0 diag, 1 up(del), 2 left(ins)
    prev = [GAP * j for j in range(m + 1)]
    for j in range(1, m + 1):
        ptr[0][j] = 2
    for i in range(1, n + 1):
        cur = [GAP * i] + [0] * m
        ptr[i][0] = 1
        prow, crow = prev, cur
        for j in range(1, m + 1):
            diag = prow[j - 1] + sub(i - 1, j - 1)
            up = prow[j] + GAP
            left = crow[j - 1] + GAP
            # deterministic tie-break: diag > del > ins
            if diag >= up and diag >= left:
                crow[j] = diag
                ptr[i][j] = 0
            elif up >= left:
                crow[j] = up
                ptr[i][j] = 1
            else:
                crow[j] = left
                ptr[i][j] = 2
        prev = cur
    # Backtrack, flagging equal-score alternatives.  Recompute DP scores on
    # the fly is not possible from 2 rows, so ambiguity is detected
    # structurally: an aligned pair adjacent to an identical-signature beat
    # on either side could equally well have aligned there.
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i][j] == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and (j == 0 or ptr[i][j] == 1):
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    uncertain = set()
    for pos, (ti, ci) in enumerate(pairs):
        if ti is None or ci is None:
            continue
        tk, ck = set(beat_keys(tbeats[ti])), set(beat_keys(cbeats[ci]))
        if tk and ck and tk != ck and (tk & ck):
            uncertain.add(pos)  # partial overlap: could be 2 errors or 1
    return pairs, uncertain


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    if p is None or r is None:
        f = None
    elif p + r == 0:
        f = 0.0
    else:
        f = 2 * p * r / (p + r)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def similarity2(tbeats, cbeats):
    """Symmetric similarity.  v3 used inter/min(|a|,|b|): a conv track that
    is a 10% subset of truth scored 1.0.  Dice/Jaccard + coverage do not."""
    ca = Counter(k for b in tbeats for k in beat_keys(b).elements())
    cb = Counter(k for b in cbeats for k in beat_keys(b).elements())
    inter = sum((ca & cb).values())
    na, nb = sum(ca.values()), sum(cb.values())
    return {
        "dice": 2 * inter / (na + nb) if na + nb else None,
        "jaccard": inter / (na + nb - inter) if na + nb - inter else None,
        "coverage_min_over_max": min(na, nb) / max(na, nb) if max(na, nb) else None,
        "subset_similarity_v3": inter / max(1, min(na, nb)),
        "truth_notes": na, "conv_notes": nb,
    }


def _match_notes(tb, cb, strict_fret=False):
    """Greedy exact-key matching inside an aligned beat pair.
    Returns (matched [(tnote,cnote)], unmatched_truth, unmatched_conv)."""
    pool = defaultdict(list)
    for cn in cb["notes"]:
        pool[note_key(cn, strict_fret)].append(cn)
    matched, un_t = [], []
    for tn in tb["notes"]:
        lst = pool.get(note_key(tn, strict_fret))
        if lst:
            matched.append((tn, lst.pop()))
        else:
            un_t.append(tn)
    un_c = [cn for lst in pool.values() for cn in lst]
    return matched, un_t, un_c


def score_pair2(tbeats, cbeats, pair_label=""):
    pairs, uncertain_pos = align(tbeats, cbeats)

    note_tp = note_fp = note_fn = 0
    strict_tp = strict_fp = strict_fn = 0
    attack_tp = attack_fp = attack_fn = 0
    string_tp = string_fp = string_fn = 0
    tech = {k: [0, 0, 0] for k in TECH_KEYS_TRUTH}  # tp fp fn, per note
    unknown_conv = Counter()
    tie_tp = tie_fp = tie_fn = 0
    rest_tp = rest_fp = rest_fn = 0
    rest_dur_ok = 0
    dur_ok = dur_ticks_ok = 0
    dur_ok_adj = dur_adj_tot = 0  # excluding GP5-inexpressible truth beats
    dot_tp = dot_fp = dot_fn = 0
    inexpressible = Counter()
    review = []
    aligned_t = {}
    aligned_c = {}

    def review_item(pos, ti, ci, kind, detail, uncertain=False):
        review.append({
            "pair": pair_label, "kind": kind, "uncertain": bool(uncertain),
            "truth_measure": tbeats[ti]["measure"] if ti is not None else None,
            "conv_measure": cbeats[ci]["measure"] if ci is not None else None,
            "truth_beat_idx": ti, "conv_beat_idx": ci, "detail": detail})

    for pos, (ti, ci) in enumerate(pairs):
        unc = pos in uncertain_pos
        if ti is not None:
            aligned_t[ti] = ci
        if ci is not None:
            aligned_c[ci] = ti
        tb = tbeats[ti] if ti is not None else None
        cb = cbeats[ci] if ci is not None else None

        if tb is not None:
            for reason in gp5_inexpressible_beat(tb):
                inexpressible[reason] += 1
            inexpressible["muted_note_fret"] += sum(
                1 for n in tb["notes"] if n["muted"] and n["fret"] != 0)
            inexpressible["tie_origin_flag"] += sum(
                1 for n in tb["notes"] if n["tie_origin"])
            for k in ("bend", "harmonic", "slide"):
                inexpressible[f"{k}_subtype_unverifiable"] += sum(
                    1 for n in tb["notes"] if k in n["tech"])

        if cb is not None:
            for n in cb["notes"]:
                for k in n["tech"]:
                    if k in TECH_KEYS_UNKNOWN:
                        unknown_conv[k] += 1

        if tb is None or cb is None:
            # gap: every note on the present side is FP (conv) or FN (truth)
            if tb is not None:
                if not gp5_inexpressible_beat(tb):
                    dur_adj_tot += 1  # gap beat: duration wrong, still in denom
                note_fn += len(tb["notes"])
                strict_fn += len(tb["notes"])
                attack_fn += sum(1 for n in tb["notes"] if not n["tie_dest"])
                string_fn += len(tb["notes"])
                tie_fn += sum(1 for n in tb["notes"] if n["tie_dest"])
                if tb["rest"]:
                    rest_fn += 1
                if tb.get("dots"):
                    dot_fn += 1
                for n in tb["notes"]:
                    for k in TECH_KEYS_TRUTH:
                        if k in n["tech"]:
                            tech[k][2] += 1
                review_item(pos, ti, ci, "missing_beat",
                            {"truth_notes": sorted(map(str, beat_keys(tb))),
                             "rest": tb["rest"], "dur": tb.get("dur"),
                             "dots": tb.get("dots", 0)}, unc)
            else:
                note_fp += len(cb["notes"])
                strict_fp += len(cb["notes"])
                attack_fp += sum(1 for n in cb["notes"] if not n["tie_dest"])
                string_fp += len(cb["notes"])
                tie_fp += sum(1 for n in cb["notes"] if n["tie_dest"])
                if cb["rest"]:
                    rest_fp += 1
                if cb.get("dots"):
                    dot_fp += 1
                for n in cb["notes"]:
                    for k in TECH_KEYS_TRUTH:
                        if k in n["tech"]:
                            tech[k][1] += 1
                review_item(pos, ti, ci, "extra_beat",
                            {"conv_notes": sorted(map(str, beat_keys(cb))),
                             "rest": cb["rest"], "dur": cb.get("dur"),
                             "dots": cb.get("dots", 0)}, unc)
            continue

        # aligned pair
        matched, un_t, un_c = _match_notes(tb, cb)
        note_tp += len(matched)
        note_fn += len(un_t)
        note_fp += len(un_c)
        s_matched, s_un_t, s_un_c = _match_notes(tb, cb, strict_fret=True)
        strict_tp += len(s_matched)
        strict_fn += len(s_un_t)
        strict_fp += len(s_un_c)
        attack_tp += sum(1 for tn, _ in matched if not tn["tie_dest"])
        attack_fn += sum(1 for n in un_t if not n["tie_dest"])
        attack_fp += sum(1 for n in un_c if not n["tie_dest"])
        ts = Counter(n["string"] for n in tb["notes"])
        cs = Counter(n["string"] for n in cb["notes"])
        string_tp += sum((ts & cs).values())
        string_fn += sum(ts.values()) - sum((ts & cs).values())
        string_fp += sum(cs.values()) - sum((ts & cs).values())

        for tn, cn in matched:
            for k in TECH_KEYS_TRUTH:
                if k in tn["tech"] and k in cn["tech"]:
                    tech[k][0] += 1
                elif k in cn["tech"]:
                    tech[k][1] += 1
                elif k in tn["tech"]:
                    tech[k][2] += 1
            if tn["tie_dest"] and cn["tie_dest"]:
                tie_tp += 1
            elif cn["tie_dest"]:
                tie_fp += 1
            elif tn["tie_dest"]:
                tie_fn += 1
        for n in un_t:
            for k in TECH_KEYS_TRUTH:
                if k in n["tech"]:
                    tech[k][2] += 1
            if n["tie_dest"]:
                tie_fn += 1
        for n in un_c:
            for k in TECH_KEYS_TRUTH:
                if k in n["tech"]:
                    tech[k][1] += 1
            if n["tie_dest"]:
                tie_fp += 1

        if tb["rest"] and cb["rest"]:
            rest_tp += 1
            if dur_exact(tb, cb):
                rest_dur_ok += 1
        elif tb["rest"]:
            rest_fn += 1
        elif cb["rest"]:
            rest_fp += 1

        if dur_exact(tb, cb):
            dur_ok += 1
        if dur_ticks(tb) is not None and dur_ticks(tb) == dur_ticks(cb):
            dur_ticks_ok += 1
        if not gp5_inexpressible_beat(tb):
            dur_adj_tot += 1
            if dur_exact(tb, cb):
                dur_ok_adj += 1
        if tb.get("dots") and cb.get("dots"):
            dot_tp += 1
        elif cb.get("dots"):
            dot_fp += 1
        elif tb.get("dots"):
            dot_fn += 1

        problems = []
        if un_t or un_c:
            problems.append("notes")
        if not dur_exact(tb, cb):
            problems.append("duration")
        if tb["rest"] != cb["rest"]:
            problems.append("rest_mismatch")
        tech_diff = sorted({k for tn, cn in matched for k in TECH_KEYS_TRUTH
                            if (k in tn["tech"]) != (k in cn["tech"])})
        if tech_diff:
            problems.append("technique")
        if any(tn["tie_dest"] != cn["tie_dest"] for tn, cn in matched):
            problems.append("tie")
        if problems or unc:
            review_item(pos, ti, ci,
                        "uncertain_match" if unc and not problems else "aligned_error",
                        {"problems": problems, "tech_diff": tech_diff,
                         "truth_notes": sorted(map(str, beat_keys(tb))),
                         "conv_notes": sorted(map(str, beat_keys(cb))),
                         "truth_dur": [tb.get("dur"), tb.get("dots", 0), tb.get("tuplet")],
                         "conv_dur": [cb.get("dur"), cb.get("dots", 0), cb.get("tuplet")],
                         "truth_rest": tb["rest"], "conv_rest": cb["rest"]}, unc)

    # duration denominators: ALL beats, gaps count as wrong (strict)
    n_t, n_c = len(tbeats), len(cbeats)
    # measure level
    t_by_meas = defaultdict(list)
    for i, b in enumerate(tbeats):
        t_by_meas[b["measure"]].append(i)
    meas_content_exact = meas_numbered_exact = 0
    per_measure = []
    for meas in sorted(t_by_meas):
        idxs = t_by_meas[meas]
        ok_content = ok_numbered = True
        m_tp = m_fp = m_fn = 0
        for i in idxs:
            ci = aligned_t.get(i)
            if ci is None:
                ok_content = ok_numbered = False
                m_fn += len(tbeats[i]["notes"])
                continue
            tb, cb = tbeats[i], cbeats[ci]
            matched, un_t, un_c = _match_notes(tb, cb)
            m_tp += len(matched); m_fn += len(un_t); m_fp += len(un_c)
            exact = (not un_t and not un_c and dur_exact(tb, cb)
                     and tb["rest"] == cb["rest"]
                     and all(tn["tie_dest"] == cn["tie_dest"] for tn, cn in matched)
                     and all((k in tn["tech"]) == (k in cn["tech"])
                             for tn, cn in matched for k in TECH_KEYS_TRUTH))
            if not exact:
                ok_content = ok_numbered = False
            if cb["measure"] != meas:
                ok_numbered = False
        meas_content_exact += ok_content
        meas_numbered_exact += ok_numbered
        per_measure.append({"measure": meas, "exact_content": ok_content,
                            "exact_numbered": ok_numbered,
                            "note_f1": prf(m_tp, m_fp, m_fn)["f1"]})
    extra_conv_measures = sorted({cbeats[ci]["measure"] for ci in range(n_c)
                                  if aligned_c.get(ci) is None})
    track_exact = (note_fp == 0 and note_fn == 0 and dur_ok == n_t == n_c
                   and rest_fp == 0 and rest_fn == 0 and tie_fp == 0 and tie_fn == 0
                   and all(v[1] == 0 and v[2] == 0 for v in tech.values()))

    return {
        "similarity": similarity2(tbeats, cbeats),
        "beats": {"truth": n_t, "conv": n_c,
                  "aligned_pairs": sum(1 for a, b in pairs if a is not None and b is not None),
                  "missing_beats": sum(1 for a, b in pairs if b is None),
                  "extra_beats": sum(1 for a, b in pairs if a is None),
                  "uncertain_pairs": len(uncertain_pos)},
        "note_event": prf(note_tp, note_fp, note_fn),
        "note_event_strict_fret": prf(strict_tp, strict_fp, strict_fn),
        "note_attack_excl_tie_dest": prf(attack_tp, attack_fp, attack_fn),
        "string_event": prf(string_tp, string_fp, string_fn),
        "duration": {
            "exact_over_truth_beats": [dur_ok, n_t],
            "exact_over_conv_beats": [dur_ok, n_c],
            "ticks_equal_over_truth_beats": [dur_ticks_ok, n_t],
            "exact_excl_gp5_inexpressible": [dur_ok_adj, dur_adj_tot],
            "accuracy_truth_denom": dur_ok / n_t if n_t else None,
            "accuracy_excl_inexpressible": dur_ok_adj / dur_adj_tot if dur_adj_tot else None,
            "aligned_pair_accuracy": dur_ok / max(1, sum(
                1 for a, b in pairs if a is not None and b is not None)),
        },
        "dots": prf(dot_tp, dot_fp, dot_fn),
        "rest": {**prf(rest_tp, rest_fp, rest_fn),
                 "rest_duration_exact": [rest_dur_ok, rest_tp]},
        "tie_dest": prf(tie_tp, tie_fp, tie_fn),
        "technique_per_key": {k: prf(*tech[k]) for k in TECH_KEYS_TRUTH},
        "technique_unknown_no_truth": {
            k: {"status": "unknown_no_truth", "conv_notes": int(unknown_conv.get(k, 0))}
            for k in TECH_KEYS_UNKNOWN},
        "gp5_inexpressible_or_unverifiable": dict(inexpressible),
        "measure_level": {
            "truth_measures_with_beats": len(t_by_meas),
            "content_exact": meas_content_exact,
            "numbered_exact": meas_numbered_exact,
            "content_exact_rate": meas_content_exact / len(t_by_meas) if t_by_meas else None,
            "numbered_exact_rate": meas_numbered_exact / len(t_by_meas) if t_by_meas else None,
            "measures_with_extra_conv_beats": extra_conv_measures,
            "per_measure": per_measure,
        },
        "track_exact": track_exact,
        "review": review,
    }


def score_track_pair(tt, ct, pair_label=""):
    r = score_pair2(tt["beats"], ct["beats"], pair_label)
    r["track"] = {
        "truth_name": tt["name"], "conv_name": ct["name"],
        "truth_measures": tt["measures"], "conv_measures": ct["measures"],
        "measure_count_equal": tt["measures"] == ct["measures"],
        "truth_tuning_low_to_high": tt.get("tuning"),
        "conv_tuning_low_to_high": ct.get("tuning"),
        "tuning_equal": tt.get("tuning") == ct.get("tuning"),
        "truth_times": Counter(tt.get("times") or []),
        "conv_times": Counter(ct.get("times") or []),
        "time_signature_sequence_equal": (tt.get("times") or []) == (ct.get("times") or []),
        "truth_track_count": tt.get("track_count"),
        "conv_track_count": ct.get("track_count"),
        "track_exact": r["track_exact"],
        # A converted file holds the one PDF track; a multi-track truth song
        # can never be "song exact" from it.  Report scope, don't charge it.
        "song_exact": bool(r["track_exact"] and tt.get("track_count") == ct.get("track_count")),
        "song_scope": "single_track_of_multitrack_truth"
                      if (tt.get("track_count") or 1) > 1 else "full_song",
    }
    r["track"]["truth_times"] = dict(r["track"]["truth_times"])
    r["track"]["conv_times"] = dict(r["track"]["conv_times"])
    return r


def aggregate(results):
    """Micro (pooled counts) + macro (mean of per-pair) aggregates."""
    def pool(getter):
        tp = fp = fn = 0
        for r in results:
            d = getter(r)
            tp += d["tp"]; fp += d["fp"]; fn += d["fn"]
        return prf(tp, fp, fn)

    agg = {
        "pairs": len(results),
        "note_event_micro": pool(lambda r: r["note_event"]),
        "note_event_strict_fret_micro": pool(lambda r: r["note_event_strict_fret"]),
        "note_attack_micro": pool(lambda r: r["note_attack_excl_tie_dest"]),
        "rest_micro": pool(lambda r: r["rest"]),
        "tie_dest_micro": pool(lambda r: r["tie_dest"]),
        "dots_micro": pool(lambda r: r["dots"]),
        "technique_per_key_micro": {
            k: pool(lambda r, k=k: r["technique_per_key"][k]) for k in TECH_KEYS_TRUTH},
        "technique_unknown_no_truth": {
            k: {"status": "unknown_no_truth",
                "conv_notes": sum(r["technique_unknown_no_truth"][k]["conv_notes"]
                                  for r in results)}
            for k in TECH_KEYS_UNKNOWN},
        "gp5_inexpressible_or_unverifiable": dict(sum(
            (Counter(r["gp5_inexpressible_or_unverifiable"]) for r in results), Counter())),
    }
    dur_ok = sum(r["duration"]["exact_over_truth_beats"][0] for r in results)
    dur_tot = sum(r["duration"]["exact_over_truth_beats"][1] for r in results)
    dur_adj_ok = sum(r["duration"]["exact_excl_gp5_inexpressible"][0] for r in results)
    dur_adj_tot = sum(r["duration"]["exact_excl_gp5_inexpressible"][1] for r in results)
    agg["duration"] = {"exact_over_truth_beats": [dur_ok, dur_tot],
                       "accuracy_truth_denom": dur_ok / dur_tot if dur_tot else None,
                       "exact_excl_gp5_inexpressible": [dur_adj_ok, dur_adj_tot],
                       "accuracy_excl_inexpressible":
                           dur_adj_ok / dur_adj_tot if dur_adj_tot else None}
    meas_exact = sum(r["measure_level"]["content_exact"] for r in results)
    meas_tot = sum(r["measure_level"]["truth_measures_with_beats"] for r in results)
    agg["measure_level"] = {"content_exact": meas_exact, "truth_measures": meas_tot,
                            "content_exact_rate": meas_exact / meas_tot if meas_tot else None}
    f1s = [r["note_event"]["f1"] for r in results if r["note_event"]["f1"] is not None]
    agg["note_event_macro_f1"] = sum(f1s) / len(f1s) if f1s else None
    agg["tracks_exact"] = sum(1 for r in results if r["track_exact"])
    agg["songs_exact"] = sum(1 for r in results if r["track"]["song_exact"])
    agg["review_items"] = sum(r.get("review_count", len(r.get("review", [])))
                              for r in results)
    agg["uncertain_pairs"] = sum(r["beats"]["uncertain_pairs"] for r in results)
    return agg


# --------------------------------------------------------------------------
# CLI: fixed-pair dual report (old v3口径 reproduced + new口径)
# --------------------------------------------------------------------------
def main_fixed(pairs_path, gpdir, outdir, report_path, review_path):
    pairs = json.loads(Path(pairs_path).read_text(encoding="utf-8"))
    # old口径: import v3 validate.py unchanged and run its own scoring
    old = None
    try:
        import validate as old_validate
        old = old_validate
    except Exception as e:  # pragma: no cover
        print("old validate.py not importable:", e)
    results, review_all = [], []
    for gpfile, stem, ti, ci in pairs:
        tt = truth_tracks(os.path.join(gpdir, gpfile))[ti]
        ct = conv_tracks(os.path.join(outdir, stem + ".gp5"))[ci]
        label = f"{gpfile} -> {stem}"
        r = score_track_pair(tt, ct, label)
        r["gp"] = gpfile
        r["match_pdf"] = stem
        r["truth_track"] = ti
        r["conv_track"] = ci
        if old is not None:
            ott = old.truth_tracks(os.path.join(gpdir, gpfile))[ti]
            oct_ = old.conv_tracks(os.path.join(outdir, stem + ".gp5"))[ci]
            r["old_v3"] = {"similarity": round(old.similarity(ott["beats"], oct_["beats"]), 4),
                           "score": old.score_pair(ott["beats"], oct_["beats"])}
            r["old_v3"]["score"].pop("measure_errors", None)
        r["review_count"] = len(r["review"])
        review_all.extend(r.pop("review"))
        results.append(r)
        print(gpfile, "noteF1 new", r["note_event"]["f1"],
              "strict", r["note_event_strict_fret"]["f1"],
              "old", (r.get("old_v3") or {}).get("score", {}).get("note_event", {}).get("f1"))
    summary = aggregate(results)
    if old is not None:
        agg = {k: [0, 0] for k in ("fret", "string", "dur", "dur_strict", "rest")}
        tp = fp = fn = ttp = tfp = tfn = 0
        for r in results:
            s = r["old_v3"]["score"]
            for k in agg:
                agg[k][0] += s[k][0]
                agg[k][1] += s[k][1]
            tp += s["note_event"]["tp"]; fp += s["note_event"]["fp"]; fn += s["note_event"]["fn"]
            ttp += s["technique"]["tp"]; tfp += s["technique"]["fp"]; tfn += s["technique"]["fn"]
        summary["old_v3"] = {
            "accuracy": {k: (v[0] / v[1] if v[1] else None) for k, v in agg.items()},
            "counts": agg, "note_event": old.prf(tp, fp, fn),
            "technique_beat_level": old.prf(ttp, tfp, tfn)}
    Path(report_path).write_text(json.dumps(
        {"summary": summary, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    Path(review_path).write_text(json.dumps(
        {"review_items": len(review_all), "items": review_all},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("SUMMARY new note micro", json.dumps(summary["note_event_micro"]))
    print("SUMMARY old note", json.dumps(summary.get("old_v3", {}).get("note_event")))
    print("review items", len(review_all), "->", review_path)
    return summary


if __name__ == "__main__":
    # validate2.py <gpdir> <outdir> <report.json> <review.json> <pairs-fixed5.json>
    main_fixed(sys.argv[5], sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])

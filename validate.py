#!/usr/bin/env python3
"""Independent truth validation for pdf2gp conversions.

Truth GP files are used ONLY for scoring, never for conversion.
A pair is scored only when it is a confident same-version match
(note-multiset similarity >= 0.8, the pre-existing criterion);
otherwise it is reported as not-evaluable with the reason.
Metrics: fret/string accuracy, note-event P/R/F1, duration accuracy,
rest accuracy, technique P/R/F1, track/tuning/time-signature checks,
plus a per-measure error report.
"""
from __future__ import annotations
import json, sys, glob, os
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'vendor'))
from gp8truth import read_gp8
import guitarpro as gp

VAL = {'Whole':1,'Half':2,'Quarter':4,'Eighth':8,'16th':16,'32nd':32,'64th':64,'128th':128}
# Only keys the GP8 truth reader can actually extract; scoring vibrato/let_ring
# against a truth that never contains them would fabricate false positives.
TECH_KEYS = ('palm_muted','slide','harmonic','muted','hammer','bend')

def truth_tracks(path):
    d = read_gp8(path); out = []
    for tr in d['tracks']:
        beats = []
        for b in tr['beats']:
            notes = tuple(sorted((n['string_low'], n['fret']) for n in b['notes'] if n['fret'] >= 0))
            tech = frozenset(k for n in b['notes'] for k in TECH_KEYS if n.get(k))
            beats.append({'measure': b['measure'], 'dur': VAL.get(b['rhythm']),
                          'dots': b.get('dots', 0), 'tuplet': b.get('tuplet'),
                          'notes': notes, 'tech': tech, 'rest': len(b['notes']) == 0})
        out.append({'name': tr['name'], 'beats': beats, 'title': d['title'],
                    'measures': d['measures'], 'tuning': tr.get('tuning')})
    return out

def conv_tracks(path):
    song = gp.parse(str(path)); out = []
    for tr in song.tracks:
        beats = []
        for mi, m in enumerate(tr.measures):
            for v in m.voices:
                for b in v.beats:
                    notes = tuple(sorted((len(tr.strings) - n.string, n.value) for n in b.notes))
                    tech = set()
                    for n in b.notes:
                        e = n.effect
                        if getattr(e, 'palmMute', False): tech.add('palm_muted')
                        if getattr(e, 'letRing', False): tech.add('let_ring')
                        if getattr(e, 'slides', None): tech.add('slide')
                        if getattr(e, 'harmonic', None): tech.add('harmonic')
                        if getattr(e, 'hammer', False): tech.add('hammer')
                        if getattr(e, 'vibrato', False): tech.add('vibrato')
                        if getattr(e, 'bend', None): tech.add('bend')
                        if n.type == gp.NoteType.dead: tech.add('muted')
                    beats.append({'measure': mi + 1, 'dur': b.duration.value,
                                  'dots': 1 if b.duration.isDotted else 0,
                                  'tuplet': (b.duration.tuplet.enters, b.duration.tuplet.times)
                                            if b.duration.tuplet and b.duration.tuplet.enters != 1 else None,
                                  'notes': notes, 'tech': frozenset(tech),
                                  'rest': b.status == gp.BeatStatus.rest})
        out.append({'name': tr.name, 'beats': beats, 'measures': len(tr.measures),
                    'tuning': sorted(s.value for s in tr.strings)})
    return out

def seq(beats): return [n for b in beats for n in b['notes']]

def similarity(a, b):
    ca, cb = Counter(seq(a)), Counter(seq(b))
    return sum((ca & cb).values()) / max(1, min(sum(ca.values()), sum(cb.values())))

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return {'precision': p, 'recall': r, 'f1': f, 'tp': tp, 'fp': fp, 'fn': fn}

def score_pair(tbeats, cbeats):
    """Align by measure then beat index (non-rest beats), same as legacy compare.py
    for fret/dur/tech headline numbers; extra metrics are additive."""
    tm, cm = defaultdict(list), defaultdict(list)
    for b in tbeats:
        if b['notes']: tm[b['measure']].append(b)
    for b in cbeats:
        if b['notes']: cm[b['measure']].append(b)
    fret_ok = fret_tot = string_ok = dur_ok = dur_tot = dur_strict_ok = 0
    note_tp = note_fp = note_fn = 0
    tech_tp = tech_fp = tech_fn = 0
    rest_ok = rest_tot = 0
    measure_errors = []
    for m in sorted(set(tm) | set(cm)):
        errs = []
        for tb, cb in zip(tm.get(m, []), cm.get(m, [])):
            ts, cs = set(tb['notes']), set(cb['notes'])
            fret_ok += len(ts & cs); fret_tot += len(ts)
            tstrings = Counter(s for s, _ in tb['notes']); cstrings = Counter(s for s, _ in cb['notes'])
            string_ok += sum((tstrings & cstrings).values())
            note_tp += len(ts & cs); note_fp += len(cs - ts); note_fn += len(ts - cs)
            if ts != cs: errs.append({'type': 'notes', 'truth': sorted(ts), 'conv': sorted(cs)})
            if tb['dur'] and cb['dur']:
                dur_tot += 1
                ok = tb['dur'] == cb['dur'] and cb.get('dots', 0) == tb.get('dots', 0)
                dur_ok += ok
                dur_strict_ok += ok and (cb.get('tuplet') or None) == (tb.get('tuplet') or None)
                if not ok: errs.append({'type': 'duration', 'truth': [tb['dur'], tb.get('dots',0), tb.get('tuplet')],
                                        'conv': [cb['dur'], cb.get('dots',0), cb.get('tuplet')]})
            for k in TECH_KEYS:
                if k in tb['tech'] and k in cb['tech']: tech_tp += 1
                elif k in cb['tech']: tech_fp += 1
                elif k in tb['tech']: tech_fn += 1
        # unmatched beats in measure count against note recall/precision
        for tb in tm.get(m, [])[len(cm.get(m, [])):]:
            note_fn += len(tb['notes']); fret_tot += len(tb['notes'])
            errs.append({'type': 'missing_beat', 'truth': sorted(tb['notes'])})
        for cb in cm.get(m, [])[len(tm.get(m, [])):]:
            note_fp += len(cb['notes'])
            errs.append({'type': 'extra_beat', 'conv': sorted(cb['notes'])})
        if errs: measure_errors.append({'measure': m, 'errors': errs[:20]})
    # rest accuracy: per-measure rest-beat count equality
    tr_rest, cr_rest = Counter(), Counter()
    for b in tbeats:
        if b['rest']: tr_rest[b['measure']] += 1
    for b in cbeats:
        if b['rest']: cr_rest[b['measure']] += 1
    for m in set(tr_rest) | set(cr_rest):
        rest_tot += max(tr_rest[m], cr_rest[m]); rest_ok += min(tr_rest[m], cr_rest[m])
    return {
        'fret': [fret_ok, fret_tot], 'string': [string_ok, fret_tot],
        'dur': [dur_ok, dur_tot], 'dur_strict': [dur_strict_ok, dur_tot], 'rest': [rest_ok, rest_tot],
        'note_event': prf(note_tp, note_fp, note_fn),
        'technique': prf(tech_tp, tech_fp, tech_fn),
        'measure_errors': measure_errors,
    }

def main(gpdir, outdir, report_path='validation-results.json'):
    convs = {}
    for f in sorted(glob.glob(os.path.join(outdir, '*.gp5'))):
        try: convs[Path(f).stem] = conv_tracks(f)
        except Exception as e: print('conv parse fail', f, e)
    results, seen = [], set()
    for f in sorted(glob.glob(os.path.join(gpdir, '*.gp'))):
        try: tts = truth_tracks(f)
        except Exception as e:
            results.append({'gp': Path(f).name, 'evaluable': False, 'reason': f'truth parse: {e}'}); continue
        best = None
        for name, cts in convs.items():
            for ti, tt in enumerate(tts):
                if len(seq(tt['beats'])) < 20: continue
                for ci, ct in enumerate(cts):
                    s = similarity(tt['beats'], ct['beats'])
                    if best is None or s > best[0]: best = (s, name, ti, ci, tt, ct)
        if not best:
            results.append({'gp': Path(f).name, 'evaluable': False, 'reason': 'no track>=20 notes'}); continue
        s, name, ti, ci, tt, ct = best
        key = (name, ti, ci, round(s, 4), len(seq(tt['beats'])))
        dup = key in seen; seen.add(key)
        evaluable = s >= 0.8 and not dup
        r = {'gp': Path(f).name, 'title': tt['title'], 'match_pdf': name,
             'truth_track': ti, 'conv_track': ci, 'similarity': round(s, 4),
             'truth_notes': len(seq(tt['beats'])), 'conv_notes': len(seq(ct['beats'])),
             'truth_measures': tt['measures'], 'conv_measures': ct['measures'],
             'evaluable': evaluable,
             'reason': None if evaluable else ('duplicate of earlier pair' if dup else 'similarity<0.8: not same version')}
        if evaluable:
            r['score'] = score_pair(tt['beats'], ct['beats'])
            r['track_ok'] = tt['measures'] == ct['measures']
            r['tuning_truth'] = tt.get('tuning'); r['tuning_conv'] = ct.get('tuning')
        results.append(r); print({k: r[k] for k in ('gp','match_pdf','similarity','evaluable')})
    agg = {k: [0, 0] for k in ('fret','string','dur','dur_strict','rest')}
    tp = fp = fn = ttp = tfp = tfn = 0
    for r in results:
        if not r.get('evaluable'): continue
        for k in agg:
            agg[k][0] += r['score'][k][0]; agg[k][1] += r['score'][k][1]
        ne, te = r['score']['note_event'], r['score']['technique']
        tp += ne['tp']; fp += ne['fp']; fn += ne['fn']
        ttp += te['tp']; tfp += te['fp']; tfn += te['fn']
    summary = {'pairs_evaluable': sum(1 for r in results if r.get('evaluable')),
               'accuracy': {k: (v[0]/v[1] if v[1] else None) for k, v in agg.items()},
               'counts': agg, 'note_event': prf(tp, fp, fn), 'technique': prf(ttp, tfp, tfn)}
    Path(report_path).write_text(json.dumps({'summary': summary, 'results': results},
                                            ensure_ascii=False, indent=1), encoding='utf-8')
    print('SUMMARY', json.dumps(summary, ensure_ascii=False))
    return summary

def main_fixed(pairs_path, gpdir, outdir, report_path):
    """Score a fixed, human-verified same-version pair list:
    [[truth_gp, pdf_stem, truth_track, conv_track], ...].  This avoids
    auto-match drift (wrong track / different version scoring as credible)."""
    pairs = json.loads(Path(pairs_path).read_text(encoding='utf-8'))
    results = []
    for gpfile, stem, ti, ci in pairs:
        tt = truth_tracks(os.path.join(gpdir, gpfile))[ti]
        ct = conv_tracks(os.path.join(outdir, stem + '.gp5'))[ci]
        r = {'gp': gpfile, 'match_pdf': stem, 'truth_track': ti, 'conv_track': ci,
             'similarity': round(similarity(tt['beats'], ct['beats']), 4),
             'truth_measures': tt['measures'], 'conv_measures': ct['measures'],
             'evaluable': True, 'score': score_pair(tt['beats'], ct['beats'])}
        results.append(r); print(gpfile, r['score']['fret'], r['score']['dur'])
    agg = {k: [0, 0] for k in ('fret','string','dur','dur_strict','rest')}
    tp = fp = fn = ttp = tfp = tfn = 0
    for r in results:
        for k in agg:
            agg[k][0] += r['score'][k][0]; agg[k][1] += r['score'][k][1]
        ne, te = r['score']['note_event'], r['score']['technique']
        tp += ne['tp']; fp += ne['fp']; fn += ne['fn']
        ttp += te['tp']; tfp += te['fp']; tfn += te['fn']
    summary = {'pairs_evaluable': len(results),
               'accuracy': {k: (v[0]/v[1] if v[1] else None) for k, v in agg.items()},
               'counts': agg, 'note_event': prf(tp, fp, fn), 'technique': prf(ttp, tfp, tfn)}
    Path(report_path).write_text(json.dumps({'summary': summary, 'results': results},
                                            ensure_ascii=False, indent=1), encoding='utf-8')
    print('SUMMARY', json.dumps(summary, ensure_ascii=False))
    return summary

if __name__ == '__main__':
    if len(sys.argv) > 4:
        main_fixed(sys.argv[4], sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else '.',
             sys.argv[2] if len(sys.argv) > 2 else 'out',
             sys.argv[3] if len(sys.argv) > 3 else 'validation-results.json')

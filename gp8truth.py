"""Read-only GP8 .gp (GPIF zip) truth reader, used ONLY by the accuracy validation script.

The actual PDF→GP5 converter (omr.py/writer.py) never reads these original projects.
"""
from __future__ import annotations
import collections
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile


def _props(note):
    d = {}
    for p in note.find("Properties") or []:
        k = p.attrib.get("name")
        if len(p) == 1 and len(p[0]) == 0:
            v = (p[0].text or "").strip()
        elif len(p) == 1:
            v = ET.tostring(p[0], encoding="unicode")
        else:
            v = None
        d[k] = v
    return d


def read_gp8(path: str | Path) -> dict:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("Content/score.gpif"))
    tracks = []
    for tr in root.find("Tracks"):
        st = tr.find("./Staves/Staff/Properties")
        pit = st.find("./Property[@name='Tuning']/Pitches") if st is not None else None
        tuning = [int(x) for x in pit.text.split()] if pit is not None and pit.text else []
        tracks.append({"name": tr.findtext("Name") or "", "short": tr.findtext("ShortName") or "",
                       "tuning": tuning, "beats": []})
    def byid(tag):
        return {e.attrib["id"]: e for e in root.find(tag)}
    beats, notes, voices, bars, rhythms = map(byid, ("Beats", "Notes", "Voices", "Bars", "Rhythms"))
    for mi, mb in enumerate(root.find("MasterBars")):
        for ti, bid in enumerate((mb.findtext("Bars") or "").split()):
            if ti >= len(tracks):
                continue
            bar = bars[bid]
            for vid in (bar.findtext("Voices") or "").split():
                if vid == "-1":
                    continue
                for beid in (voices[vid].findtext("Beats") or "").split():
                    be = beats[beid]
                    rhythm = rhythms[be.find("Rhythm").attrib["ref"]]
                    evs = []
                    for nid in (be.findtext("Notes") or "").split():
                        n = notes[nid]
                        p = _props(n)
                        tie = n.find("Tie")
                        evs.append({"string_low": int(p.get("String", "-1")), "fret": int(p.get("Fret", "-1")),
                                    "midi": int(p.get("Midi", "-1")),
                                    "muted": ("Muted" in p) or ("Dead" in p),
                                    "tie_origin": tie is not None and tie.attrib.get("origin") == "true",
                                    "tie_dest": tie is not None and tie.attrib.get("destination") == "true",
                                    "palm_muted": "PalmMuted" in p, "slide": "Slide" in p, "harmonic": "Harmonic" in p,
                                    "hammer": "HopoOrigin" in p, "bend": "Bended" in p})
                    dot = rhythm.find("AugmentationDot")
                    tup = rhythm.find("PrimaryTuplet")
                    tracks[ti]["beats"].append({"measure": mi + 1, "rhythm": rhythm.findtext("NoteValue"),
                        "dots": int(dot.attrib.get("count", "1")) if dot is not None else 0,
                        "tuplet": (int(tup.attrib["num"]), int(tup.attrib["den"])) if tup is not None else None,
                        "notes": evs})
        # tempo may be in master track automations; skip here, not part of note evaluation
    return {"tracks": tracks, "measures": len(root.find("MasterBars")),
            "times": [mb.findtext("Time") for mb in root.find("MasterBars")],
            "title": root.findtext("./Score/Title") or ""}

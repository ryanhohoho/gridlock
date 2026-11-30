"""One counting session: marks, finished squares or fields, captures and the report.

Everything is written to the session folder as it happens, so a crash or a closed
laptop loses at most the mark being placed. A folder can be reopened to carry on.
"""

import csv
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass

from . import stats
from .chamber import UM3_PER_ML, Chamber

MARKS = "marks.csv"
UNITS = "done.csv"
CAPTURES = "captures.csv"
SUMMARY = "session.json"
REPORT = "report.txt"


@dataclass
class Mark:
    id: int
    x_um: float
    y_um: float
    kind: str
    t: float


@dataclass
class Capture:
    file: str
    x_um: float
    y_um: float
    square: str
    focus: float
    locked: bool
    t: float


def _write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _csv_text(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


class Session:
    """Counts against a chamber, either by whole squares or by fixed fields.

    A mark belongs to the square its point falls in, except that a cell touching
    the top or left line of a square counts for that square and one touching the
    bottom or right line counts for the next, the usual hemocytometer rule.
    """

    def __init__(self, chamber, folder, kinds=("cell",), field_um=None, touch_um=2.0,
                 dedupe_um=6.0, plan=None, seed=None, conf=0.95):
        self.chamber = chamber
        self.folder = folder
        self.kinds = list(kinds)
        self.field_um = field_um          # (w, h) when counting fields, None for squares
        self.touch_um = touch_um
        self.dedupe_um = dedupe_um
        self.plan = plan or []
        self.seed = seed
        self.conf = conf
        self.marks = []
        self.done = []                    # square labels, or field labels with their centres
        self.field_centres = {}
        self.captures = []
        self._next_id = 1
        os.makedirs(folder, exist_ok=True)
        self._load()

    # marks

    def add(self, x_um, y_um, kind=None):
        """Adds a mark, or returns None when one of the same kind is already there."""
        kind = kind or self.kinds[0]
        if kind not in self.kinds:
            raise ValueError(f"unknown kind {kind!r}, this session counts {self.kinds}")
        if not (0 <= x_um < self.chamber.width_um and 0 <= y_um < self.chamber.height_um):
            return None
        for m in self.marks:
            if m.kind == kind and math.hypot(m.x_um - x_um, m.y_um - y_um) < self.dedupe_um:
                return None
        m = Mark(self._next_id, round(x_um, 2), round(y_um, 2), kind, round(time.time(), 3))
        self._next_id += 1
        self.marks.append(m)
        self._save_marks()
        return m

    def remove_near(self, x_um, y_um, radius_um=15.0):
        best = min(self.marks, key=lambda m: math.hypot(m.x_um - x_um, m.y_um - y_um), default=None)
        if best is None or math.hypot(best.x_um - x_um, best.y_um - y_um) > radius_um:
            return None
        self.marks.remove(best)
        self._save_marks()
        return best

    def undo(self):
        if not self.marks:
            return None
        m = self.marks.pop()
        self._save_marks()
        return m

    def marks_near(self, x0, y0, x1, y1):
        return [m for m in self.marks if x0 <= m.x_um <= x1 and y0 <= m.y_um <= y1]

    # squares and fields

    def square_of(self, x_um, y_um):
        p, t = self.chamber.pitch_um, self.touch_um
        return int(math.floor((x_um + t) / p)), int(math.floor((y_um + t) / p))

    def toggle_square(self, col, row):
        label = self.chamber.label(col, row)
        if label is None:
            return None
        if label in self.done:
            self.done.remove(label)
        else:
            self.done.append(label)
        self._save_units()
        return label in self.done

    def finish_field(self, x_um, y_um, label):
        if self.field_um is None:
            raise ValueError("this session counts squares, not fields")
        if label not in self.done:
            self.done.append(label)
        self.field_centres[label] = (round(x_um, 2), round(y_um, 2))
        self._save_units()

    def _in_field(self, m, label):
        cx, cy = self.field_centres[label]
        fw, fh = self.field_um
        # same top and left rule as squares, on the field frame
        return (cx - fw / 2 - self.touch_um <= m.x_um < cx + fw / 2 - self.touch_um
                and cy - fh / 2 - self.touch_um <= m.y_um < cy + fh / 2 - self.touch_um)

    def counts(self, kind=None):
        """Count per done unit, in the order they were finished."""
        marks = [m for m in self.marks if kind is None or m.kind == kind]
        if self.field_um is not None:
            return {lab: sum(self._in_field(m, lab) for m in marks) for lab in self.done}
        per = dict.fromkeys(self.done, 0)
        for m in marks:
            label = self.chamber.label(*self.square_of(m.x_um, m.y_um))
            if label in per:
                per[label] += 1
        return per

    def unit_ml(self):
        if self.field_um is None:
            return self.chamber.square_ml
        return self.field_um[0] * self.field_um[1] * self.chamber.depth_um / UM3_PER_ML

    def volume_ml(self):
        return len(self.done) * self.unit_ml()

    # captures

    def add_capture(self, file, x_um, y_um, square, focus, locked):
        c = Capture(file, round(x_um, 2), round(y_um, 2), square or "", round(focus, 3), bool(locked),
                    round(time.time(), 3))
        self.captures.append(c)
        _write_atomic(self._path(CAPTURES), _csv_text([asdict(c) for c in self.captures],
                                                     list(Capture.__dataclass_fields__)))
        return c

    def next_capture_name(self, ext="png"):
        return f"capture-{len(self.captures) + 1:04d}.{ext}"

    # report

    def report(self):
        """Per kind densities with exact intervals, plus a clumping check on the per unit counts."""
        vol = self.volume_ml()
        rows = []
        for kind in [None] + (self.kinds if len(self.kinds) > 1 else []):
            per = self.counts(kind)
            n = sum(per.values())
            marked = sum(1 for m in self.marks if kind is None or m.kind == kind)
            row = {"kind": kind or "all", "count": n, "marked": marked, "units": len(per), "volume_ml": vol}
            if vol > 0:
                row["per_ml"], row["low"], row["high"] = stats.density(n, vol, self.conf)
            disp = stats.dispersion(list(per.values()))
            if disp is not None:
                row["dispersion"], row["p_clumped"], _ = disp
            rows.append(row)
        return rows

    def report_text(self):
        unit = "field" if self.field_um else "square"
        n = len(self.done)
        lines = [f"{self.chamber.name}, {n} {unit}{'' if n == 1 else 's'} counted, "
                 f"{self.volume_ml() * 1e3:.4g} uL in total"]
        if self.seed is not None:
            lines.append(f"plan seed {self.seed}")
        pct = round(self.conf * 100)
        for r in self.report():
            if "per_ml" not in r:
                lines.append(f"{r['kind']}: {r['marked']} marked, no {unit}s finished yet")
                continue
            lines.append(f"{r['kind']}: {r['count']} counted, {r['per_ml']:.4g} per mL "
                         f"({pct}% CI {r['low']:.4g} to {r['high']:.4g})")
            if "dispersion" in r:
                flag = ", clumped, so the interval is too narrow" if r["p_clumped"] < 0.05 else ""
                lines.append(f"  variance/mean {r['dispersion']:.2f}, p = {r['p_clumped']:.3g}{flag}")
        return "\n".join(lines) + "\n"

    def save_report(self):
        text = self.report_text()
        _write_atomic(self._path(REPORT), text)
        return text

    # files

    def _path(self, name):
        return os.path.join(self.folder, name)

    def _save_marks(self):
        _write_atomic(self._path(MARKS), _csv_text([asdict(m) for m in self.marks],
                                                  list(Mark.__dataclass_fields__)))

    def _save_units(self):
        rows = []
        for lab in self.done:
            cx, cy = self.field_centres.get(lab, ("", ""))
            rows.append({"unit": lab, "x_um": cx, "y_um": cy})
        _write_atomic(self._path(UNITS), _csv_text(rows, ["unit", "x_um", "y_um"]))
        self._save_summary()

    def _save_summary(self):
        meta = {
            "chamber": self.chamber.name,
            "pitch_um": self.chamber.pitch_um,
            "depth_um": self.chamber.depth_um,
            "cols": self.chamber.cols,
            "rows": self.chamber.rows,
            "major_every": self.chamber.major_every,
            "kinds": self.kinds,
            "field_um": list(self.field_um) if self.field_um else None,
            "seed": self.seed,
            "plan": [t.label for t in self.plan],
        }
        _write_atomic(self._path(SUMMARY), json.dumps(meta, indent=2) + "\n")

    def _load(self):
        meta_path = self._path(SUMMARY)
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            if meta["chamber"] != self.chamber.name:
                raise ValueError(f"{self.folder} holds a {meta['chamber']} session, "
                                 f"not {self.chamber.name}. Pick another folder.")
            for k in meta["kinds"]:
                if k not in self.kinds:
                    self.kinds.append(k)
        else:
            self._save_summary()
        if os.path.exists(self._path(MARKS)):
            with open(self._path(MARKS), newline="") as f:
                for r in csv.DictReader(f):
                    self.marks.append(Mark(int(r["id"]), float(r["x_um"]), float(r["y_um"]),
                                           r["kind"], float(r["t"])))
            self._next_id = max((m.id for m in self.marks), default=0) + 1
        if os.path.exists(self._path(UNITS)):
            with open(self._path(UNITS), newline="") as f:
                for r in csv.DictReader(f):
                    self.done.append(r["unit"])
                    if r["x_um"]:
                        self.field_centres[r["unit"]] = (float(r["x_um"]), float(r["y_um"]))
        if os.path.exists(self._path(CAPTURES)):
            with open(self._path(CAPTURES), newline="") as f:
                for r in csv.DictReader(f):
                    self.captures.append(Capture(r["file"], float(r["x_um"]), float(r["y_um"]), r["square"],
                                                 float(r["focus"]), r["locked"] == "True", float(r["t"])))


def open_folder(folder):
    """Reopens a session folder with the chamber and settings it was started with."""
    path = os.path.join(folder, SUMMARY)
    if not os.path.exists(path):
        raise ValueError(f"{folder} is not a gridlock session, it has no {SUMMARY}")
    with open(path) as f:
        meta = json.load(f)
    ch = Chamber(meta["chamber"], meta["pitch_um"], meta["depth_um"], meta["cols"], meta["rows"],
                 meta.get("major_every", 0))
    field = tuple(meta["field_um"]) if meta["field_um"] else None
    return Session(ch, folder, kinds=meta["kinds"], field_um=field, seed=meta["seed"])

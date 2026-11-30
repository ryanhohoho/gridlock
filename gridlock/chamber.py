"""Counting chamber geometry. Every chamber here is a uniform lattice of square cells."""

from dataclasses import dataclass

UM3_PER_ML = 1e12


@dataclass(frozen=True)
class Chamber:
    name: str
    pitch_um: float      # side of one counted square
    depth_um: float      # gap between the ruled floor and the cover glass
    cols: int
    rows: int
    major_every: int = 0  # squares between heavier rulings (triple lines), 0 if none

    @property
    def width_um(self):
        return self.cols * self.pitch_um

    @property
    def height_um(self):
        return self.rows * self.pitch_um

    @property
    def square_ml(self):
        return self.pitch_um * self.pitch_um * self.depth_um / UM3_PER_ML

    def contains(self, col, row):
        return 0 <= col < self.cols and 0 <= row < self.rows

    def label(self, col, row):
        if not self.contains(col, row):
            return None
        return f"{row_letters(row)}{col + 1}"

    def parse(self, label):
        """Inverse of label(), so "C12" -> (11, 2)."""
        label = label.strip().upper()
        i = 0
        while i < len(label) and label[i].isalpha():
            i += 1
        if i == 0 or i == len(label) or not label[i:].isdigit():
            raise ValueError(f"square labels look like C12, got {label!r}")
        row = 0
        for ch in label[:i]:
            row = row * 26 + (ord(ch) - ord("A") + 1)
        col, row = int(label[i:]) - 1, row - 1
        if not self.contains(col, row):
            raise ValueError(f"{label} is outside the {self.cols}x{self.rows} {self.name} grid")
        return col, row


def row_letters(row):
    # A..Z, then AA, AB, ... like spreadsheet columns
    s = ""
    row += 1
    while row:
        row, r = divmod(row - 1, 26)
        s = chr(ord("A") + r) + s
    return s


# the improved Neubauer is left out on purpose: its ruling mixes 1, 0.25, 0.2 and
# 0.05 mm squares, so there is no single lattice to lock onto
CHAMBERS = {
    # 4 x 4 mm ruled area, 16 large 1 mm squares each split into 16, triple lines
    # between the large squares, 0.2 mm deep
    "fuchs-rosenthal": Chamber("Fuchs-Rosenthal", 250.0, 200.0, 16, 16, major_every=4),
    # 50 x 20 mm, 1 mm squares, 1 mm deep, so each square holds 1 uL
    "sedgewick-rafter": Chamber("Sedgewick-Rafter", 1000.0, 1000.0, 50, 20),
}


def get(name, pitch_um=None, depth_um=None, cols=None, rows=None):
    if name == "custom":
        if None in (pitch_um, depth_um, cols, rows):
            raise ValueError("a custom chamber needs --pitch-um, --depth-um, --cols and --rows")
        return Chamber("custom", float(pitch_um), float(depth_um), int(cols), int(rows))
    if name not in CHAMBERS:
        raise ValueError(f"unknown chamber {name!r}, pick one of {sorted(CHAMBERS) + ['custom']}")
    return CHAMBERS[name]

"""gridlock: live position tracking on a counting chamber, locked to its ruled grid.

  python -m gridlock live                  camera 0
  python -m gridlock sim --drive           simulated chamber, i j k l move, , . focus
  python -m gridlock replay clip.mp4       a recorded sweep
  python -m gridlock plan --squares 10     print a random plan to count by hand
  python -m gridlock report sessions/x     densities for a saved session
  python -m gridlock bench                 tracking error against the simulator
"""

import argparse
import os
import random
import sys
import time

from . import bench, chamber, coverage, session, sources


def chamber_from(args):
    return chamber.get(args.chamber, args.pitch_um, args.depth_um, args.cols, args.rows)


def field_size(text):
    w, _, h = text.lower().partition("x")
    return float(w), float(h or w)


def make_plan(ch, args):
    if not (args.squares or args.fields):
        return [], args.seed
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(10000)
    if args.squares:
        return coverage.random_squares(ch, args.squares, seed), seed
    if args.field_um is None:
        raise ValueError("a field plan needs the field size, like --field-um 450")
    return coverage.random_fields(ch, args.fields, args.field_um, seed), seed


def open_session(ch, args, seed):
    folder = args.session or os.path.join("sessions", time.strftime("%Y-%m-%d_%H%M%S"))
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    return session.Session(ch, folder, kinds=kinds, field_um=args.field_um if args.fields else None,
                           seed=seed, conf=args.conf)


def open_source(args, ch):
    if args.cmd == "sim":
        return sources.SimSource(ch, um_per_px=args.um_per_px, seed=args.sim_seed, drive=args.drive)
    if args.cmd == "replay":
        return sources.VideoSource(args.video)
    if args.dinolite:
        return sources.DinoLiteSource()
    return sources.CameraSource(args.camera, args.width, args.height)


def cmd_count(args):
    from . import app
    ch = chamber_from(args)
    plan, seed = make_plan(ch, args)
    s = open_session(ch, args, seed)
    s.plan = plan
    src = open_source(args, ch)
    print(f"session folder {s.folder}", flush=True)
    if plan:
        print(f"plan seed {seed}: " + ", ".join(t.label for t in plan), flush=True)
    a = app.App(src, s, plan=plan, threaded=True)
    app.run(a)
    print(s.save_report(), end="")


def cmd_plan(args):
    ch = chamber_from(args)
    plan, seed = make_plan(ch, args)
    if not plan:
        raise ValueError("say how many, with --squares 10 or --fields 10 --field-um 450")
    print(f"{ch.name}, seed {seed}")
    for i, t in enumerate(plan, 1):
        where = t.label if t.kind == "square" else f"x {t.x_um:.0f} um, y {t.y_um:.0f} um (in {ch.label(t.col, t.row)})"
        print(f"{i:3d}  {where}")


def cmd_report(args):
    print(session.open_folder(args.folder).save_report(), end="")


def cmd_bench(args):
    ch = chamber_from(args)
    print(f"{ch.name}, {args.um_per_px} um/px, {args.frames} frames, seed {args.seed}")
    for snap in (True, False):
        r = bench.run(ch, args.um_per_px, args.frames, seed=args.seed, snap=snap).summary()
        name = "grid lock" if snap else "motion only"
        print(f"{name:12s} median {r['median_um']:6.2f} um  p95 {r['p95_um']:7.2f} um  "
              f"max {r['max_um']:7.1f} um  wrong square {r['wrong_square'] * 100:5.1f}%  "
              f"{r['ms_per_frame']:.1f} ms/frame")


def parser():
    ap = argparse.ArgumentParser(prog="gridlock", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def chamber_args(p):
        p.add_argument("--chamber", default="fuchs-rosenthal",
                       help="fuchs-rosenthal, sedgewick-rafter or custom. Default: fuchs-rosenthal")
        p.add_argument("--pitch-um", type=float, help="custom chamber: side of one square")
        p.add_argument("--depth-um", type=float, help="custom chamber: depth")
        p.add_argument("--cols", type=int, help="custom chamber: squares across")
        p.add_argument("--rows", type=int, help="custom chamber: squares down")

    def plan_args(p):
        p.add_argument("--squares", type=int, help="count this many random squares")
        p.add_argument("--fields", type=int, help="count this many random fields instead")
        p.add_argument("--field-um", type=field_size, help="field size, like 450 or 450x300")
        p.add_argument("--seed", type=int, help="plan seed, printed so the plan can be repeated")

    def count_args(p):
        chamber_args(p)
        plan_args(p)
        p.add_argument("--kinds", default="cell", help="what is counted, like ciliate,flagellate. Default: cell")
        p.add_argument("--session", help="session folder, reopened if it exists. Default: sessions/<time>")
        p.add_argument("--conf", type=float, default=0.95, help="interval confidence. Default: 0.95")

    live = sub.add_parser("live", help="count from a camera")
    count_args(live)
    live.add_argument("--camera", type=int, default=0, help="camera index. Default: 0")
    live.add_argument("--width", type=int, help="ask the camera for this width")
    live.add_argument("--height", type=int, help="ask the camera for this height")
    live.add_argument("--dinolite", action="store_true", help="old Dino-Lite through DinoCam's driver")

    simp = sub.add_parser("sim", help="count on a simulated chamber")
    count_args(simp)
    simp.add_argument("--drive", action="store_true", help="move the stage with i j k l instead of a set path")
    simp.add_argument("--um-per-px", type=float, default=1.05, help="simulated scale. Default: 1.05")
    simp.add_argument("--sim-seed", type=int, default=0, help="which simulated slide. Default: 0")

    rep = sub.add_parser("replay", help="count on a recorded video")
    count_args(rep)
    rep.add_argument("video")

    pl = sub.add_parser("plan", help="print a random plan")
    chamber_args(pl)
    plan_args(pl)

    r = sub.add_parser("report", help="densities for a saved session")
    r.add_argument("folder")

    b = sub.add_parser("bench", help="tracking error against the simulator")
    chamber_args(b)
    b.add_argument("--um-per-px", type=float, default=1.05, help="Default: 1.05")
    b.add_argument("--frames", type=int, default=1500, help="Default: 1500")
    b.add_argument("--seed", type=int, default=4, help="Default: 4")
    return ap


COMMANDS = {"live": cmd_count, "sim": cmd_count, "replay": cmd_count, "plan": cmd_plan,
            "report": cmd_report, "bench": cmd_bench}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        COMMANDS[args.cmd](args)
    except (ValueError, sources.SourceError) as e:
        print(f"gridlock: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

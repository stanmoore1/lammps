#!/usr/bin/env python3
"""Measure the LAMMPS examples and select those that make reliable tests.

    curate.py measure --lmp build/lmp --data measured.jsonl --jobs 2
    curate.py select  --lmp build/lmp --data measured.jsonl

"measure" runs every input several times: twice with the plain styles, then with
each KOKKOS profile, and once more with two threads per rank.  It can be stopped
and continued.  "select" turns the measurements into tests.jsonl (what
run_examples.py runs) and excluded.tsv (every other input with the reason).
See README.md in this folder.
"""

import argparse
import copy
import glob
import json
import os
import re
import shutil
import sys
import threading

import run_examples as rx

CAP = 100              # longest run, in steps
AGREE = 2.0e-7         # variants agree when no scaled difference is larger
MAX_SECONDS = 30.0     # slowest input to accept, with the plain styles
MAX_ROWS = 25          # rows of thermo output to store per input

# columns that always have to agree
CORE = {"Temp", "PotEng", "E_pair", "TotEng", "KinEng", "Press", "E_mol", "E_vdwl", "E_coul",
        "E_long", "Volume", "Pxx", "Pyy", "Pzz", "Atoms"}

MULTI = re.compile(r"^\s*(temper|temper/npt|temper/grem|neb|neb/spin|prd|tad|"
                   r"fix\s+\S+\s+\S+\s+(pimd|ipi|alchemy|gemc)\S*)\b"
                   r"|^\s*variable\s+\S+\s+(world|universe|uloop)\s", re.M)
LAYOUTS = [(4, "4x1"), (4, "2x2"), (3, "3x1"), (8, "8x1"), (2, "2x1")]

# ---------------------------------------------------------------------- measure


def variants():
    """name: (profile, threads)"""
    return {"cpu2": ("cpu", 1), "kk": ("kk", 1), "kk-half": ("kk-half", 1), "kk.t2": ("kk", 2),
            "kk-half.t2": ("kk-half", 2)}


def measure_one(space, path, opts, outdir):
    with open(os.path.join(rx.ROOT, path), errors="replace") as fh:
        multi = MULTI.search(fh.read())
    layouts = LAYOUTS if multi else [(4, "")]
    best = None
    for np, partition in layouts:
        for cap in (CAP, 0):
            test = {"input": path, "np": np, "partition": partition, "cap": cap}
            res = rx.run_input(space, test, "cpu", opts, outdir)
            res["test"] = test
            if best is None or res["status"] == "ok":
                best = res
            # an unmodified input is worth a try only when the shorter one stopped
            # with an error
            if res["status"] in ("ok", "notbuilt", "timeout"):
                break
        if best["status"] == "ok":
            break
    record = {"input": path, "test": best["test"], "runs": {"cpu": keep(best)}}
    if best["status"] != "ok" or best["seconds"] > 2.0 * MAX_SECONDS:
        return record
    record["styles"] = styles_used(best["log"], opts.styles)
    for name, (profile, threads) in variants().items():
        base = name.split(".")[0]
        if base != name and record["runs"][base]["status"] != "ok":
            continue
        o = opts
        if threads > 1:
            o = copy.copy(opts)
            o.kokkos = "on t %d" % threads
            # LAMMPS sets the number of threads from "t"; the cores are shared
        sub = os.path.join(outdir, name)
        os.makedirs(sub, exist_ok=True)
        record["runs"][name] = keep(rx.run_input(space, best["test"], profile, o, sub))
    return record


def keep(res):
    out = {k: res[k] for k in ("status", "seconds", "message")}
    out["seconds"] = round(out["seconds"], 1)
    out["rows"] = rx.read_thermo(res["log"])[:4 * MAX_ROWS] if res["status"] == "ok" else []
    return out


def style_table(helptext):
    """Styles in the executable, by category, from the output of lmp -h."""

    table, cat = {}, None
    for line in helptext.split("\n"):
        m = re.match(r"^\* (\w+) styles", line)
        if m:
            cat = m.group(1).lower()
            table[cat] = set()
        elif cat:
            table[cat].update(line.split())
    return table


def styles_used(log, table):
    """Styles named by the commands in a log file, as category:style."""

    used = set()
    where = {"pair_style": ("pair", 1), "bond_style": ("bond", 1), "angle_style": ("angle", 1),
             "dihedral_style": ("dihedral", 1), "improper_style": ("improper", 1),
             "kspace_style": ("kspace", 1), "atom_style": ("atom", 1), "min_style": ("minimize", 1),
             "run_style": ("integrate", 1), "fix": ("fix", 3), "compute": ("compute", 3),
             "region": ("region", 2)}
    with open(log, errors="replace") as fh:
        for line in fh:
            w = line.split()
            if not w or w[0] not in where:
                continue
            cat, pos = where[w[0]]
            known = table.get(cat, set())
            words = w[pos:pos + 1]
            if words and words[0].startswith("hybrid"):
                words = w[pos:]
            used.update(cat + ":" + s for s in words if s in known)
    return sorted(used)


def measure(opts):
    if opts.inputs:
        with open(opts.inputs) as fh:
            inputs = [line.strip() for line in fh if line.strip()]
    else:
        inputs = [os.path.relpath(p, rx.ROOT) for p in
                  glob.glob(os.path.join(rx.ROOT, "examples", "**", "in.*"), recursive=True)
                  if os.path.isfile(p) and "jenkins.tmp" not in p]
    done = set()
    if os.path.exists(opts.data):
        done = {r["input"] for r in rx.load_tests(opts.data)}
    inputs = [p for p in sorted(inputs) if p not in done and re.search(opts.filter, p)]
    print("%d inputs to measure, %d already done" % (len(inputs), len(done)), flush=True)
    outdir = os.path.abspath(opts.data) + ".logs"
    os.makedirs(outdir, exist_ok=True)
    lock = threading.Lock()

    def one(space, path):
        record = measure_one(space, path, opts, outdir)
        with lock, open(opts.data, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    for path, rec in rx.run_all(inputs, opts, outdir, one, opts.workdir):
        print("%s %s" % (path, " ".join("%s=%s/%d" % (k, v["status"], len(v["rows"]))
                                        for k, v in rec["runs"].items())), flush=True)
    shutil.rmtree(opts.workdir, ignore_errors=True)


# ---------------------------------------------------------------------- select


def horizon(ref, other, scale, skip):
    """Number of leading rows in which two runs agree; and what differs first."""

    n = min(len(ref), len(other))
    for i in range(n):
        err, where = rx.row_error(ref[i], other[i], scale, skip)
        if err > AGREE:
            return i, "%s at step %d differs by %.1e" % (where, ref[i].get("Step", -1), err)
    return n, "" if len(ref) == len(other) else "the runs have different lengths"


def odd_columns(ref, runs, scale, skip):
    """Columns that differ in the first row although energy and pressure agree.

    KOKKOS reports some counters, such as solver iterations, differently.  They
    are ignored for that profile only, and listed in excluded.tsv for review.
    """

    if not runs or not all(runs):
        return {}
    bad = {}
    for k in ref[0]:
        err = max(rx.row_error({k: ref[0][k]}, {k: r[0].get(k, float("nan"))}, scale, skip)[0]
                  for r in runs)
        if err > AGREE:
            bad[k] = err
    core = [k for k in ref[0] if k in CORE]
    if not core or any(k in bad for k in core):
        return {}
    return bad


def judge(rec):
    """Return (test or None, reason, {profile: reason})."""

    runs = rec["runs"]
    cpu = runs["cpu"]
    if cpu["status"] != "ok":
        return None, "%s: %s" % (cpu["status"], cpu["message"]), {}
    if cpu["seconds"] > MAX_SECONDS or "cpu2" not in runs:
        return None, "slow: %.0f seconds with the plain styles" % cpu["seconds"], {}
    if runs["cpu2"]["status"] != "ok":
        return None, "unreliable: %s" % runs["cpu2"]["message"], {}
    ref, rep = cpu["rows"], runs["cpu2"]["rows"]
    if not ref:
        return None, "no thermo output to compare", {}
    if any(rx.isbad(v) for v in ref[0].values()):
        return None, "thermo output is not a number", {}
    scale = rx.scales(ref)
    # a column that two identical runs do not reproduce in the first row holds
    # timings or random data and is ignored
    skip = {k for k in ref[0] if k != "Step" and rep and
            rx.row_error({k: ref[0][k]}, {k: rep[0].get(k, float("nan"))}, scale)[0] > AGREE}
    rows, why, ignore = {}, {}, {}
    ncpu, reason = horizon(ref, rep, scale, skip)
    if ncpu == 0:
        return None, "does not reproduce itself: " + reason, {}
    rows["cpu"] = ncpu
    for profile in ("kk", "kk-half"):
        res = runs[profile]
        if res["status"] != "ok":
            why[profile] = "%s: %s" % (res["status"], res["message"])
            continue
        t2 = runs.get(profile + ".t2")
        odd = odd_columns(ref, [r["rows"] for r in (res, t2) if r], scale, skip)
        n, reason = horizon(ref, res["rows"], scale, skip | set(odd))
        if t2 and t2["status"] != "ok":
            why[profile] = "with 2 threads: %s: %s" % (t2["status"], t2["message"])
            continue
        if t2:
            m, r2 = horizon(ref, t2["rows"], scale, skip | set(odd))
            if m < n:
                n, reason = m, "with 2 threads: " + r2
        if n == 0:
            why[profile] = "differs: " + reason
        else:
            rows[profile] = min(n, ncpu)
            if odd:
                ignore[profile] = sorted(odd)
                why[profile] = "selected, but ignores " + ", ".join(
                    "%s (differs by %.1e)" % (k, odd[k]) for k in sorted(odd))
    rows = {k: min(v, MAX_ROWS) for k, v in rows.items()}
    keepers = max(rows.values())
    columns = [k for k in ref[0] if k not in skip]
    test = dict(rec["test"], seconds=cpu["seconds"], tier="full", rows=rows, ignore=ignore,
                styles=rec["styles"],
                columns=columns, scale=[scale.get(k, 0.0) for k in columns],
                data=[[r.get(k) for k in columns] for r in ref[:keepers]])
    return test, "", why


def covered(test, table):
    """What a test exercises in KOKKOS: profile and style, for styles with /kk."""

    out = set()
    for profile, n in test["rows"].items():
        if profile == "cpu":
            continue
        for s in test["styles"]:
            cat, style = s.split(":")
            if style + "/kk" in table.get(cat, ()):
                out.add((profile, s))
                if n > 1:       # also compares the results of time steps
                    out.add((profile, s, "steps"))
    return out


def select(opts):
    records = {r["input"]: r for r in rx.load_tests(opts.data)}
    tests, excluded, partial = [], [], []
    for path in sorted(records):
        test, reason, why = judge(records[path])
        if test is None:
            excluded.append((path, "all", reason))
            continue
        tests.append(test)
        partial += [(path, k, v) for k, v in why.items()]

    # quick tier: smallest set, by time, that still covers every KOKKOS style the
    # full tier covers
    cover = {t["input"]: covered(t, opts.styles) for t in tests}
    todo = set().union(*cover.values()) if cover else set()
    total = len({x[1] for x in todo})
    while todo:
        t = max((t for t in tests),
                key=lambda t: (len(cover[t["input"]] & todo) / (2.0 + t["seconds"]), t["input"]))
        t["tier"] = "quick"
        todo -= cover[t["input"]]

    with open(opts.tests, "w") as fh:
        for t in tests:
            fh.write(json.dumps(t) + "\n")
    with open(opts.excluded, "w") as fh:
        fh.write("# input\tprofile\treason\n")
        for row in sorted(excluded + partial):
            line = "\t".join(row)
            fh.write("".join(c if ord(c) < 127 else "?" for c in line) + "\n")

    print("%d measured, %d selected, %d excluded" % (len(records), len(tests), len(excluded)))
    for profile in rx.PROFILES:
        sel = [t for t in tests if profile in t["rows"]]
        q = [t for t in sel if t["tier"] == "quick"]
        print("%-8s full %4d inputs %6.0f s, quick %4d inputs %6.0f s; more than one row: %d"
              % (profile, len(sel), sum(t["seconds"] for t in sel), len(q),
                 sum(t["seconds"] for t in q), sum(1 for t in sel if t["rows"][profile] > 1)))
    kk = sum(1 for cat in opts.styles for s in opts.styles[cat] if s.endswith("/kk"))
    print("KOKKOS styles covered: %d of %d" % (total, kk))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="action", required=True)
    m = sub.add_parser("measure")
    rx.add_run_options(m)
    m.set_defaults(timeout=60, workdir="curate-work")
    m.add_argument("--data", required=True)
    m.add_argument("--inputs", help="file with one input per line (default: all of examples/)")
    m.add_argument("--filter", default="")
    s = sub.add_parser("select")
    s.add_argument("--lmp", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--tests", default=os.path.join(rx.HERE, "tests.jsonl"))
    s.add_argument("--excluded", default=os.path.join(rx.HERE, "excluded.tsv"))
    s.set_defaults(workdir="curate-work")
    opts = p.parse_args()
    rx.finish_options(opts)
    opts.styles = style_table(opts.helptext)
    if opts.action == "measure":
        measure(opts)
    else:
        select(opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())

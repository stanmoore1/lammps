#!/usr/bin/env python3
"""Run a curated list of LAMMPS examples and compare them with stored results.

    run_examples.py --lmp build/lmp --profile kk --kokkos "on g 4" --tier quick

Every input runs in a private copy of examples/, so the checkout stays clean and
several inputs can run at the same time.  Results are written as JUnit XML.
Exit status: 0 = no failures, 1 = at least one failure, 2 = could not run.
See README.md in this folder.
"""

import argparse
import concurrent.futures
import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from xml.sax.saxutils import escape, quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# package settings of each profile; "cpu" uses the plain styles
GPULIKE = "comm device sort device atom/map device gpu/aware on"
PROFILES = {
    "cpu": None,
    "kk": "neigh full newton off " + GPULIKE,
    "kk-half": "neigh half newton on " + GPULIKE,
}

# columns that measure wall clock time
TIMING = {"S/CPU", "CPU", "CPULeft", "CPUleft", "T/CPU", "WallTime", "spcpu", "cpu",
          "cpuremain", "tpcpu", "wall"}

NOT_BUILT = re.compile(r"package which is not enabled|Unrecognized \w+ style|Unknown \w+ style"
                       r"|Unknown command|was not built with")
NUMBER = re.compile(r"^[0-9]+$")
RUN_VARS = ["nsteps", "nequil", "nprod", "maxiter", "maxeval"]

# ---------------------------------------------------------------------- inputs


def shorten(text, cap):
    """Limit the literal step counts of an input script to cap steps."""

    every = max(1, cap // 10)
    names = set()

    def cap_word(word, limit):
        m = re.match(r"^\$\{(\w+)\}$|^\$(\w)$|^v_(\w+)$", word)
        if m:
            names.add(next(g for g in m.groups() if g))
        return str(limit) if NUMBER.match(word) and int(word) > limit else word

    lines = text.split("\n")
    for i, line in enumerate(lines):
        w = line.split()
        if not w:
            continue
        if w[0] == "run" and len(w) > 1 and "upto" not in w:
            w[1] = cap_word(w[1], cap)
        elif w[0] == "minimize" and len(w) > 4:
            w[3], w[4] = cap_word(w[3], cap), cap_word(w[4], 10 * cap)
        elif w[0] == "thermo" and len(w) > 1:
            w[1] = cap_word(w[1], every)
        else:
            continue
        lines[i] = " ".join(w)
    for i, line in enumerate(lines):
        w = line.split()
        if (len(w) == 4 and w[0] == "variable" and w[1] in names
                and w[2] in ("equal", "index", "string", "internal")
                and NUMBER.match(w[3]) and int(w[3]) > cap):
            w[3] = str(cap)
            lines[i] = " ".join(w)
    return "\n".join(lines)


class Workspace:
    """A private copy of examples/ that is put back in order after each run."""

    def __init__(self, path):
        self.path = path
        self.tree = os.path.join(path, "examples")
        if os.path.isdir(path):
            shutil.rmtree(path)
        os.makedirs(path)
        shutil.copytree(os.path.join(ROOT, "examples"), self.tree, symlinks=True)
        for name in ("potentials", "bench", "python", "tools", "src", "lib", "doc"):
            os.symlink(os.path.join(ROOT, name), os.path.join(path, name))
        self.state = self.scan()

    def scan(self):
        state = {}
        for base, dirs, files in os.walk(self.tree):
            for name in files + [d for d in dirs if os.path.islink(os.path.join(base, d))]:
                p = os.path.join(base, name)
                st = os.lstat(p)
                state[p] = (st.st_size, st.st_mtime_ns, st.st_mode)
        return state

    def restore(self):
        now = self.scan()
        for p in now.keys() - self.state.keys():
            os.unlink(p)
        for p, old in self.state.items():
            if now.get(p) != old:
                if os.path.lexists(p):
                    os.unlink(p)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                src = os.path.join(ROOT, "examples", os.path.relpath(p, self.tree))
                shutil.copy2(src, p, follow_symlinks=False)
                st = os.lstat(p)
                self.state[p] = (st.st_size, st.st_mtime_ns, st.st_mode)


# ---------------------------------------------------------------------- running


def launch(cmd, cwd, env, timeout, outfile):
    """Run cmd; returns (exit status, seconds), status None after a timeout."""

    start = time.time()
    with open(outfile, "wb") as out:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break
    return rc, time.time() - start


def run_input(space, test, profile, opts, outdir):
    """Run one test; returns a dictionary with status, seconds, message, log."""

    path = test["input"]
    folder = os.path.join(space.path, os.path.dirname(path))
    tag = path[len("examples/"):].replace("/", "_") + "." + profile
    out = os.path.join(outdir, tag)
    with open(os.path.join(ROOT, path), errors="replace") as fh:
        text = fh.read()
    if test["cap"]:
        text = shorten(text, test["cap"])
    script = "in.jenkins.tmp"
    with open(os.path.join(folder, script), "w") as fh:
        fh.write(text)

    cmd = shlex.split(opts.mpirun.format(np=test["np"])) + [opts.lmp]
    if test.get("partition"):
        cmd += ["-partition", test["partition"]]
    cmd += ["-in", script, "-cite", "none", "-nocolor"] if opts.nocolor else \
           ["-in", script, "-cite", "none"]
    if PROFILES[profile] is not None:
        cmd += ["-k"] + shlex.split(opts.kokkos) + ["-sf", "kk", "-pk", "kokkos"]
        cmd += shlex.split(PROFILES[profile])
    if test["cap"]:
        # a variable from the command line replaces an index style variable, but
        # stops an input that defines the same name with another style
        for name in RUN_VARS:
            if not re.search(r"^\s*variable\s+%s\s+index\s" % name, text, re.M):
                continue
            cmd += ["-var", name, str(test["cap"])]
    cmd += ["-log", "log.jenkins.tmp"]

    env = dict(os.environ)
    env["LAMMPS_POTENTIALS"] = os.path.join(ROOT, "potentials")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OMP_PROC_BIND", "false")
    rc, seconds = launch(cmd, folder, env, opts.timeout, out + ".out")

    log = os.path.join(folder, "log.jenkins.tmp" + (".0" if test.get("partition") else ""))
    if os.path.isfile(log):
        shutil.copyfile(log, out + ".log")
    elif os.path.exists(out + ".log"):
        os.unlink(out + ".log")
    space.restore()

    result = {"seconds": seconds, "log": out + ".log", "status": "ok", "message": ""}
    with open(out + ".out", errors="replace") as fh:
        screen = fh.read()
    logtext = ""
    if os.path.isfile(out + ".log"):
        with open(out + ".log", errors="replace") as fh:
            logtext = fh.read()
    err = re.search(r"^ERROR.*$", screen, re.M) or re.search(r"^ERROR.*$", logtext, re.M)
    if rc is None:
        result.update(status="timeout", message="no result after %d seconds" % opts.timeout)
    elif rc != 0 or err:
        msg = err.group(0) if err else "exit status %s" % rc
        # an error message is not always the reason: a crash has a negative status
        # or a signal in the output of mpirun
        crash = re.search(r"(Segmentation fault|exited on signal \d+[^\n]*|Aborted|"
                          r"terminate called[^\n]*|what\(\):[^\n]*)", screen)
        kind = "error" if err or not crash else "crash"
        if kind == "crash":
            msg = crash.group(0)
        result.update(status=kind, message=msg.strip()[:200])
        if kind == "error" and NOT_BUILT.search(screen + logtext):
            result["status"] = "notbuilt"
    elif "Total wall time" not in screen + logtext:
        result.update(status="error", message="the run did not reach the end of the input")
    return result


# ---------------------------------------------------------------------- thermo output


def read_thermo(path):
    """Return the thermo output of a log file as a list of dictionaries."""

    rows, cols, multi, yaml = [], None, None, None
    try:
        with open(path, errors="replace") as fh:
            lines = fh.read().split("\n")
    except OSError:
        return []
    for line in lines:
        m = re.match(r"^-+ Step\s+(\d+)\s+-+\s+CPU\s*=", line)
        if m:
            multi = {"Step": float(m.group(1))}
            rows.append(multi)
            continue
        if multi is not None:
            pairs = re.findall(r"([A-Za-z_][\w/\[\]]*)\s*=\s*(-?[\d.]+(?:[eE][+-]?\d+)?|-?nan|-?inf)",
                               line)
            if pairs:
                multi.update((k, float(v)) for k, v in pairs if k not in TIMING)
                continue
            multi = None
        if line.startswith("keywords:"):
            yaml = [w.strip(" '\"") for w in line.split("[", 1)[1].rstrip(" ,]").split(",")]
            continue
        m = re.match(r"^\s+- \[(.*)\]\s*$", line)
        if yaml and m:
            words = [w.strip() for w in m.group(1).rstrip(" ,").split(",")]
            names = yaml
        else:
            words, names = line.split(), cols
            if words and words[0] == "Step" and len(words) > 1:
                cols = words
                continue
            if line.startswith("Loop time"):
                cols = None
                continue
        if names and len(words) == len(names):
            try:
                vals = [float(w) for w in words]
            except ValueError:
                continue
            rows.append({k: v for k, v in zip(names, vals) if k not in TIMING})
    return rows


def isbad(x):
    return x != x or x in (float("inf"), float("-inf"))


def scales(rows):
    """Largest magnitude of each column: the yardstick for its differences."""

    out = {}
    for row in rows:
        for k, v in row.items():
            if not isbad(v):
                out[k] = max(out.get(k, 0.0), abs(v))
    return out


def row_error(a, b, scale, skip=()):
    """Largest scaled difference of two rows and the column where it occurs."""

    worst, where = 0.0, ""
    if a.get("Step") != b.get("Step"):
        return float("inf"), "Step"
    for k, v in a.items():
        if k in skip or k == "Step":
            continue
        if k not in b:
            return float("inf"), k
        if v == b[k] or (v != v and b[k] != b[k]):
            continue
        s = max(scale.get(k, 0.0), abs(v), abs(b[k]))
        d = float("inf") if isbad(v) or isbad(b[k]) else abs(v - b[k]) / s
        if d > worst:
            worst, where = d, k
    return worst, where


def compare(ref, rows, nrows, rtol, skip=()):
    """Compare the first nrows rows; returns an error message or ''."""

    if len(rows) < nrows:
        return "only %d of %d expected rows of thermo output" % (len(rows), nrows)
    scale = dict(zip(ref["columns"], ref["scale"]))
    for i in range(nrows):
        old = dict(zip(ref["columns"], ref["data"][i]))
        old = {k: float(v) for k, v in old.items() if v is not None}
        err, where = row_error(old, rows[i], scale, skip)
        if err > rtol:
            return ("step %d, %s: expected %.10g, got %.10g (scaled difference %.2g, limit %.2g)"
                    % (old["Step"], where, old[where], rows[i].get(where, float("nan")), err, rtol))
    return ""


# ---------------------------------------------------------------------- driver


def load_tests(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_all(jobs, opts, outdir, func, workdir):
    """Call func(space, job) for all jobs with opts.jobs private workspaces."""

    free = queue.Queue()
    count = min(opts.jobs, max(1, len(jobs)))
    for i in range(count):
        free.put(Workspace(os.path.join(workdir, "w%d" % i)))

    def one(job):
        space = free.get()
        try:
            return func(space, job)
        finally:
            free.put(space)

    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        for job, res in zip(jobs, pool.map(one, jobs)):
            yield job, res


def junit(path, name, results):
    nfail = sum(1 for r in results if r["verdict"] == "FAILED")
    nskip = sum(1 for r in results if r["verdict"] == "SKIPPED")
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        fh.write('<testsuite name=%s tests="%d" failures="%d" skipped="%d" time="%.1f">\n'
                 % (quoteattr(name), len(results), nfail, nskip,
                    sum(r["seconds"] for r in results)))
        for r in results:
            folder, base = os.path.split(r["input"])
            fh.write('  <testcase classname=%s name=%s time="%.1f">'
                     % (quoteattr(name + "." + folder.replace("/", ".")), quoteattr(base),
                        r["seconds"]))
            msg = "".join(c if 32 <= ord(c) < 127 else "?" for c in r["message"])
            if r["verdict"] == "FAILED":
                fh.write("<failure message=%s>%s</failure>" % (quoteattr(msg), escape(r["log"])))
            elif r["verdict"] == "SKIPPED":
                fh.write("<skipped message=%s/>" % quoteattr(msg))
            fh.write("</testcase>\n")
        fh.write("</testsuite>\n")


def add_run_options(p):
    p.add_argument("--lmp", required=True, help="LAMMPS executable")
    p.add_argument("--mpirun", default="mpirun -np {np}",
                   help="launcher; {np} becomes the number of ranks (default: %(default)s)")
    p.add_argument("--kokkos", default="on t 1",
                   help='arguments of -k for the kk profiles, e.g. "on g 4" (default: %(default)s)')
    p.add_argument("--jobs", type=int, default=1, help="inputs to run at the same time")
    p.add_argument("--timeout", type=int, default=300, help="seconds per input")
    p.add_argument("--workdir", default="jenkins-examples-work",
                   help="folder for the copies of examples/ (default: %(default)s)")


def finish_options(opts):
    opts.lmp = os.path.abspath(opts.lmp)
    if not os.access(opts.lmp, os.X_OK):
        print("cannot run " + opts.lmp, file=sys.stderr)
        sys.exit(2)
    helptext = subprocess.run([opts.lmp, "-h"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).stdout
    opts.helptext = helptext.decode(errors="replace")
    opts.nocolor = "-nocolor" in opts.helptext
    opts.workdir = os.path.abspath(opts.workdir)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_run_options(p)
    p.add_argument("--profile", choices=sorted(PROFILES), default="kk")
    p.add_argument("--tier", choices=["quick", "full"], default="quick")
    p.add_argument("--tests", default=os.path.join(HERE, "tests.jsonl"))
    p.add_argument("--filter", default="", help="run only inputs matching this regular expression")
    p.add_argument("--shard", default="1/1", help="run part I of N, given as I/N")
    p.add_argument("--rtol", type=float, default=1.0e-5,
                   help="limit for the scaled difference; raise it for single precision builds "
                        "(default: %(default)s)")
    p.add_argument("--max-rows", type=int, default=0,
                   help="compare at most this many rows of thermo output")
    p.add_argument("--strict", action="store_true",
                   help="count inputs that need a missing package as failed, not as skipped")
    p.add_argument("--output", default="jenkins-examples-results")
    p.add_argument("--list", action="store_true", help="print the selected inputs and stop")
    opts = p.parse_args()

    tests = [t for t in load_tests(opts.tests)
             if opts.profile in t["rows"] and (opts.tier == "full" or t["tier"] == "quick")
             and re.search(opts.filter, t["input"])]
    part, parts = (int(x) for x in opts.shard.split("/"))
    tests = sorted(tests, key=lambda t: -t["seconds"])[part - 1::parts]
    if opts.list:
        for t in sorted(tests, key=lambda t: t["input"]):
            print("%-75s rows=%-3d %5.1fs" % (t["input"], t["rows"][opts.profile], t["seconds"]))
        return 0
    if not tests:
        print("no inputs selected", file=sys.stderr)
        return 2
    finish_options(opts)
    outdir = os.path.abspath(opts.output)
    os.makedirs(outdir, exist_ok=True)

    def one(space, test):
        res = run_input(space, test, opts.profile, opts, outdir)
        verdict = "PASSED"
        if res["status"] == "notbuilt" and not opts.strict:
            verdict = "SKIPPED"
        elif res["status"] != "ok":
            verdict = "FAILED"
        else:
            nrows = test["rows"][opts.profile]
            if opts.max_rows:
                nrows = min(nrows, opts.max_rows)
            res["message"] = compare(test, read_thermo(res["log"]), nrows, opts.rtol,
                                     test["ignore"].get(opts.profile, ()))
            if res["message"]:
                verdict = "FAILED"
        res.update(verdict=verdict, input=test["input"])
        return res

    results = []
    for test, res in run_all(tests, opts, outdir, one, opts.workdir):
        results.append(res)
        print("%-8s %6.1fs %s%s" % (res["verdict"], res["seconds"], test["input"],
                                    ": " + res["message"] if res["message"] else ""), flush=True)
    shutil.rmtree(opts.workdir)
    junit(os.path.join(outdir, "junit-%s.xml" % opts.profile), "examples-" + opts.profile, results)
    count = {v: sum(1 for r in results if r["verdict"] == v)
             for v in ("PASSED", "FAILED", "SKIPPED")}
    print("\n%(PASSED)d passed, %(FAILED)d failed, %(SKIPPED)d skipped" % count)
    if count["SKIPPED"] == len(results):
        print("every input was skipped: check the packages of this executable", file=sys.stderr)
        return 2
    return 1 if count["FAILED"] else 0


if __name__ == "__main__":
    sys.exit(main())

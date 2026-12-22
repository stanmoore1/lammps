# Handoff: KOKKOS bug fixing and split-memory testing

State as of 2026-12-22, for an agent or developer who was not part of the work.
Statements marked **[checked]** were verified on that date in a fresh container.
The rest comes from the record of the work, which ran 2026-09-11 to 2026-09-29.

## 1. Short version

- The goal was to find and fix KOKKOS bugs, mainly missing host/device
  transfers that only show on a GPU, without having a GPU.  The method is a CPU
  build that gives host and device separate memory ("split memory").
- Everything on the fix branch `bugfixes` is merged upstream **[checked]**.
  No fix is waiting there, and no pull request from it is known to be open.
- The debugging tools are NOT upstream.  They exist only on
  `claude/lammps-kokkos-dualview-debug-t9be12`, called "the debug branch" below.
  Upstream documentation and tests mention `-D KOKKOS_DEBUG_SYNC=on`, but the
  option itself is defined only on the debug branch **[checked]**.
- The debug branch is 1360 commits behind upstream develop **[checked]**.
  Updating it is the first thing to do before testing current code (section 6).
- Four small fixes on an older branch never went upstream (section 5).

Start with sections 3 (rules), 4 (how to run the tests) and 6 (next steps).

## 2. Repositories and branches

| repository | role | access |
|---|---|---|
| `lammps/lammps` | upstream; pull requests target `develop` | anonymous `git fetch` works; the GitHub API was refused, so PR pages and CI logs could not be read |
| `stanmoore1/lammps` | the fork; all work is pushed here | read and write |
| `stanmoore1/private` | attached, but not used for this work | read and write |

The fork's `develop` lags upstream.  Always take develop from upstream:

```bash
git fetch https://github.com/lammps/lammps.git develop:refs/remotes/upstream/develop
```

Branches on `stanmoore1/lammps` that belong to this work (tips checked
2026-12-22):

| branch | tip | content | status |
|---|---|---|---|
| `bugfixes` | `dc5065b3e` | fixes, one commit per bug | fully upstream: #5194 merged; its last commit is upstream as `b7b109f99`.  Restart it from upstream develop before new work |
| `claude/lammps-kokkos-dualview-debug-t9be12` | see `git log` | `bugfixes` plus the split-memory tools, this file, the sweep harness | live; never meant to be merged upstream as it is |
| `claude/dreamy-carson-fg7bdl` | `e2f8754c8` | September regression campaign over all packages: driver, configurations, report | tools never merged; four fixes not upstream (section 5) |
| `examples-parameterized` | `1ecb423d4` | one commit that lets `-var nsteps N` shorten long examples | not merged; whether to submit it is the user's decision |
| `worktree-kokkos-segfault-fixes`, `kokkos-step0-divergence-fixes`, `claude/kk-bug-sweep`, `claude/kk-sync-debug-run`, `claude/kokkos-dualview-debug-run` | - | earlier stages | superseded or not reviewed; compare with upstream before using |

## 3. Rules the user set

These were given explicitly and apply to all commits:

- Fixes go to `bugfixes`; debugging tools go to the debug branch only.  Carry
  each fix to the debug branch as well, by merging `bugfixes` into it.
- One commit per bug.  Author and committer `Stan Moore <stanmoore1@gmail.com>`,
  no trailer lines, no ssh signature.  A fresh container is configured
  differently (`Claude`, signing on) **[checked]**, so run in each clone:

  ```bash
  git config user.name  "Stan Moore"
  git config user.email stanmoore1@gmail.com
  git config commit.gpgsign false
  ```

- `.github/copilot-instructions.md` also forbids AI trailers in commits.  The
  "AI Tools Usage" section of the pull request template is where AI use is
  disclosed.
- Pull before committing, and resolve conflicts by understanding both sides.
  Other sessions push to `bugfixes` too.
- Find the root cause; do not patch the symptom.  Check sibling styles and all
  suffix variants for the same defect.  Bugs outside KOKKOS are in scope.
- Comments: terse, one or two lines, lowercase LAMMPS style, saying what is done
  and why.  Do not describe bugs that are already fixed, in comments or in docs.
- Do not sort atoms by sender after a box flip.  The user had that change
  reverted; the order of arriving messages stays as it is.
- Host sync calls in styles without KOKKOS support (`compute fep`, `fep/ta`,
  `fix numdiff`, `replicate`) stay.  The user considered a hard error instead
  and decided to keep them.
- Do not open a pull request unless asked.

Useful habits: test for the fault before fixing it, remove the fix afterwards to
see the fault return, and never leave files behind in `examples/`.

## 4. Running the tests

### 4.1 Setup

```bash
apt-get update && apt-get install -y --no-install-recommends \
    libopenmpi-dev openmpi-bin gfortran ccache mold libfftw3-dev libyaml-dev \
    python3-yaml python3-numpy zlib1g-dev libpng-dev libjpeg-dev

export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMP_PROC_BIND=false OMP_WAIT_POLICY=passive
```

`cmake`, `ninja` and `g++ 13` were already present **[checked]**.  Work in a
checkout of the debug branch:

```bash
git clone https://github.com/stanmoore1/lammps && cd lammps
git checkout claude/lammps-kokkos-dualview-debug-t9be12
```

There is no GPU here.  Nothing below replaces a run on real GPU hardware.

### 4.2 Which test answers which question

| test | question | time on 4 cores |
|---|---|---|
| style checks (4.3) | will the style CI pass? | seconds |
| `check-comm-host.sh` (4.5) | do the communication and exchange paths transfer data correctly? | build about 20 min, run 1 min |
| unit tests, split memory, single precision (4.6) | do the pair styles match their references when legacy, KOKKOS host and device arrays are all separate? | build about 20 min, run 1 min |
| unit tests as in CI (4.7) | will the unit test CI pass? | long; not timed here |
| detectors (4.8) | which array is stale, and who read it? | per input |
| example sweep, split against shared memory (4.9) | does any example change when memory is split? | many hours |
| all-packages regression (4.10) | do KOKKOS styles agree with the plain styles? | many hours |

For a normal KOKKOS fix run 4.3, 4.5 and 4.6 plus an input that shows the bug.
Run 4.9 and 4.10 after large changes such as updating the debug branch.

### 4.3 Style checks

```bash
cd src && make check        # or check-whitespace, check-permissions, ...
```

Four "Pending version tag" messages from `check-version` were there before this
work; `TBD` tags in new documentation are expected.

### 4.4 The split-memory builds

With `KOKKOS_DEBUG_SYNC=on` the device gets its own memory on a CPU, so a missing
transfer changes the results.  Add `KOKKOS_DEBUG_SYNC_SPLIT_HOST=on` for a real
difference between the host and device types; without it `comm host` cannot be
tested and reports false errors ("Lost atoms").  It needs both Kokkos backends.

Double precision, for 4.5 and 4.8:

```bash
cmake -S cmake -B build-split -G Ninja \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS=-g1 \
  -D BUILD_MPI=on -D BUILD_OMP=on -D DOWNLOAD_POTENTIALS=off \
  -D PKG_KOKKOS=on -D Kokkos_ENABLE_SERIAL=on -D Kokkos_ENABLE_OPENMP=on \
  -D KOKKOS_DEBUG_SYNC=on -D KOKKOS_DEBUG_SYNC_SPLIT_HOST=on \
  -D PKG_KSPACE=on -D PKG_MOLECULE=on -D PKG_EXTRA-FIX=on -D PKG_MANYBODY=on \
  -D PKG_RIGID=on -D PKG_GRANULAR=on -D PKG_REAXFF=on -D PKG_DPD-BASIC=on \
  -D PKG_GRAPHICS=on
ninja -C build-split -j4 lmp
```

Single precision with unit tests, for 4.6.  In this build `atom->f` and the
KOKKOS host copy are separate too, as on a GPU with a different memory layout.
It is the only build here that catches errors of the kind "Concurrent
modification of legacy host and Kokkos host views".

```bash
cmake -S cmake -B build-split-single -G Ninja \
  -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_FLAGS=-g1 \
  -D BUILD_MPI=on -D BUILD_OMP=on -D DOWNLOAD_POTENTIALS=off \
  -D PKG_KOKKOS=on -D Kokkos_ENABLE_SERIAL=on -D Kokkos_ENABLE_OPENMP=on \
  -D KOKKOS_DEBUG_SYNC=on -D KOKKOS_DEBUG_SYNC_SPLIT_HOST=on \
  -D KOKKOS_PREC=single -D ENABLE_TESTING=on \
  -D PKG_KSPACE=on -D PKG_MOLECULE=on -D PKG_EXTRA-FIX=on -D PKG_CORESHELL=on
ninja -C build-split-single -j4 lmp test_pair_style
```

If linking fails on a missing `LMPHostType` instantiation, a style's guard still
reads `#ifdef LMP_KOKKOS_GPU`.  On the debug branch it has to be
`#if defined(LMP_KOKKOS_GPU) || defined(LMP_KOKKOS_SPLIT_HOST)`.  Expect this for
KOKKOS styles that are new since the last merge.

### 4.5 Communication and exchange regression

```bash
tools/kokkos-sync-debug/check-comm-host.sh build-split/lmp
```

It checks two things:

1. `comm host` gives bit-identical thermo output to `comm device` for seven
   inputs: melt, melt with `comm_style tiled`, and the exchange of fix shake
   (two inputs), qeq/reaxff, wall/gran with neigh/history, and wall/flow.
2. Pair dpd at T = 0 with `fix deform remap v` on half of the atoms agrees with
   the plain CPU styles to 1e-10, on 1, 2 and 4 ranks.

**[checked]** All 25 cases pass on the debug branch.  As a control, removing the
force sync in `CommKokkos::reverse_comm_device()` and the declarations of
`k_buf_recv` in `exchange_device()` makes 10 cases fail: all inputs with the
default communication style, and pair dpd with `comm host` on 2 and 4 ranks.

This script was assembled for this handoff from the separate scripts and inputs
used in September, which lived in `/tmp` and are gone.

### 4.6 Unit tests on the single-precision split-memory build

`test_pair_style` runs one reference file at a time.  The KOKKOS cases are
`kokkos_omp` (half neighbor list) and `kokkos_omp_full`:

```bash
export LAMMPS_POTENTIALS=$PWD/potentials OMP_NUM_THREADS=2 OMP_WAIT_POLICY=passive
T=$PWD/build-split-single/test_pair_style
cd unittest/force-styles/tests
$T mol-pair-coul_long_cs_scaled.yaml --gtest_filter='PairStyle.*kokkos*'
```

All pair styles, four at a time; prints only what did not pass:

```bash
ls *-pair-*.yaml | xargs -P4 -I{} sh -c '
  o=$(OMP_NUM_THREADS=1 timeout 300 '$T' {} --gtest_filter="PairStyle.*kokkos*" 2>&1); r=$?
  echo "$o" | grep -q "OK \] PairStyle.*kokkos" && s=ran || s=skipped
  [ $r -eq 0 ] || s=FAILED; echo "$s {}"' > /tmp/kk-pair.txt
cut -d" " -f1 /tmp/kk-pair.txt | sort | uniq -c; grep FAILED /tmp/kk-pair.txt
```

**[checked]** 58 files ran, 330 were skipped, none failed.  Keep
`OMP_WAIT_POLICY=passive`: without it the threads spin while waiting and the same
loop takes 9 minutes instead of 1.


"skipped" means no KOKKOS case ran, mostly because a package is not in the
build.  ctest calls that "Passed", so count what really ran.  Useful arguments:
`-s` prints the error statistics, `-v` the LAMMPS output.  The
`kokkos_gpu` cases skip on every build without a GPU.

To put the GPU settings on all KOKKOS cases, set
`LAMMPS_KOKKOS_ARGS="-pk kokkos comm device sort device atom/map device gpu/aware on"`,
or configure with `-D ENABLE_KOKKOS_PROFILE_TESTS=on` to run every force style
through six combinations of settings.  Neither was used in the September work.

### 4.7 Unit tests as the CI ran them

Upstream removed its own unit test workflows on 2026-12-20 ("whose tests run
elsewhere now") **[checked]**; only the Windows one is left.  The copies on the
debug branch still show the configurations:

```bash
# all unit tests, 64-bit atom IDs (.github/workflows/unittest-linux.yml)
cmake -S cmake -B build-unit -G Ninja -C cmake/presets/gcc.cmake \
  -C cmake/presets/most.cmake -D BUILD_SHARED_LIBS=on -D LAMMPS_SIZES=bigbig \
  -D DOWNLOAD_POTENTIALS=off -D ENABLE_TESTING=on
cmake --build build-unit -j4 && (cd build-unit && ctest -j4 --output-on-failure)

# KOKKOS force styles; repeat with KOKKOS_PREC=mixed and single
# (.github/workflows/unittest-kokkos.yml)
cmake -S cmake -B build-kkunit -G Ninja -C cmake/presets/gcc.cmake \
  -C cmake/presets/kokkos-serial.cmake -C cmake/presets/kokkos-packages.cmake \
  -D BUILD_SHARED_LIBS=on -D DOWNLOAD_POTENTIALS=off -D ENABLE_TESTING=on \
  -D FFT=kiss -D KOKKOS_PREC=double
cmake --build build-kkunit -j4 && (cd build-kkunit && ctest -j4 --output-on-failure)
```

These two were read from the workflow files and not run for this handoff.  The
real Linux job adds more packages; see the file.

If a test fails on one platform only, look at the size of the error first.  The
relative error is taken per force component, so small components magnify last-bit
differences.  A Windows failure of 5.16e-9 against a limit of 5e-9 was fixed by
raising `epsilon` in five core/shell files, after Linux showed 3.7e-9.

### 4.8 Detectors

`.github/dev-docs/kokkos-sync-debugging.md` is the full guide.  In short, always
ask for the settings a GPU would use, because the CPU defaults avoid most of the
code in question:

```bash
GPU="-k on -sf kk -pk kokkos neigh full newton off comm device sort device atom/map device gpu/aware on"
```

| variable | reports | build |
|---|---|---|
| `LMP_KOKKOS_WATCH=atom:f` | a write that was never declared; the value is part of an array name | split |
| `LMP_KOKKOS_WATCH_BT=1` | adds a backtrace | split |
| `LMP_KOKKOS_WATCH= LMP_KOKKOS_STALE= LMP_KOKKOS_STALE_STRICT=1` | reads of an outdated copy | split |
| `LMP_KOKKOS_TRACE=atom:f` | every transfer and declaration of an array | split |
| `LMP_KOKKOS_AUDIT=1` | writes that a style did not declare | split |
| `LMP_KOKKOS_POISON=1` | any access to an outdated copy, at the exact line | needs `-D KOKKOS_DEBUG_SYNC_ASAN=on` |

With MPI, pass them as `mpirun -x LMP_KOKKOS_WATCH=...`.  A silent run proves
nothing unless the run finished and the input reaches the code in question.

### 4.9 Example sweep: split against shared memory

`run-sweep.sh`, `diff-divergence.sh`, `determinism.sh` and `pipeline.sh` contain
fixed paths from the original container: the repository at `/home/user/lammps`, a
settings file `/home/user/env.sh`, and a scratch directory in the variable `SP`
at the top of each script.  Edit those first.  `env.sh` was never committed; it
holds the `export` lines of section 4.1.  `run-sweep.sh` runs
`git checkout -- examples/` after every input, so **commit changes to examples
before starting it**.

```bash
# <binary> <tag> <list> <timeout> <ranks>; continues where it stopped
KKARGS="$GPU" tools/kokkos-sync-debug/run-sweep.sh build-plain/lmp plain LIST 360 4
KKARGS="$GPU" tools/kokkos-sync-debug/run-sweep.sh build-split/lmp split LIST 360 4
SP=<scratch>/sync A=plain B=split LIST=LIST tools/kokkos-sync-debug/diff-divergence.sh
```

`build-plain` is the same configuration without the two `KOKKOS_DEBUG_*` options.
`all-inputs.txt` lists all 869 inputs.  `compare-builds.sh` has no fixed paths
and runs each input twice on each build; prefer it for short lists (it expects
`build-plain` and `build-sync` in the repository root).

Reading the result:

- First rule out inputs that do not reproduce themselves.  `fix balance`
  defaults to `sort no`, which is documented to give up reproducibility, and
  `weight time` uses wall clock time.
- "UNCOMPARED" means no thermo output on either side, usually because KOKKOS
  rejected the input.  In September only 301 of 869 inputs were compared.
- The last full sweep left no unexplained difference.  `FINDINGS.md` has every
  case, including the hypotheses that turned out wrong.

### 4.10 All-packages regression: KOKKOS against the plain styles

On branch `claude/dreamy-carson-fg7bdl`:

```bash
tools/regression-tests/run-all-packages.sh          # everything
tools/regression-tests/run-all-packages.sh cpu      # or one stage: build-cpu,
                                                    # kim-models, build-kokkos,
                                                    # build-kokkos-omp, cpu,
                                                    # kokkos, kokkos-omp, classify
```

It builds 86 packages with and without KOKKOS, creates reference output with the
plain styles in `examples-ref/`, runs KOKKOS against it, and sorts the results.
An interrupted run continues.  It needs more packages than 4.1; the `cmake`
output names them.  Not run for this handoff.

September results, with details in `.github/dev-docs/example-regression-report.md`
on that branch: 664 of 725 inputs ran with the plain styles and none failed.
Under KOKKOS Serial, 315 agreed, 76 stopped with a clear error, 1 crashed, and
150 differed.  The numerical differences examined were explained by chaotic
growth of rounding, different random numbers, or loosely converged charge
solvers, not by KOKKOS defects.

## 5. What was fixed, and what is open

Fixed and upstream (the later part of the work; `git log` has the details):

| problem | fix |
|---|---|
| `comm host`: atoms lost, PPPM errors or crashes, because fixes unpacked an outdated exchange buffer | declare the receive buffer and new atom indices after MPI writes them |
| qeq/reaxff, neigh/history, wall/gran and wall/flow sent an outdated exchange buffer | make the buffer current where MPI reads it |
| wall/gran history lost when atoms leave | declare the moved rows as modified |
| ghost velocities shifted for all atoms with `fix deform remap v` | test the fix group of the right atom |
| ghost positions and forces sent or received by MPI without a transfer, brick and tiled | sync and declare around the MPI calls |
| abort in `VerletKokkos::run()` with `fix adapt` | sync forces before excluding them from the overlapping force region |

On `claude/dreamy-carson-fg7bdl` but **not upstream [checked]**:

1. `0b719bad0`: the copy of rigid bodies from device to host overwrites the host's
   `Body::ilocal`; crashed `examples/mc/in.gcmc.co2`.  Upstream now refuses that
   combination, so it may be hidden; check whether it can still occur.
2. `d36cbf02a`: the library functions for neighbor lists report a KOKKOS list as
   empty instead of as not readable.
3. `d36cbf02a`: `fix wall/gran/kk` calls valid damping models "illegal".
4. The ML-HDNNP build fails under `make -C`; needs `--no-print-directory` in
   `cmake/Modules/Packages/ML-HDNNP.cmake`.

Open questions, none of them started:

- `lj/charmm/coul/charmm`: forces differ from the numerical derivative of the
  energy by 12% of the RMS force, while the `implicit` variant agrees to 3.5e-9.
  It is not known whether this is a bug or intended.  Reproduce by adding
  `numdiff` to `tags:` in `mol-pair-lj_charmm_coul_charmm.yaml` and running the
  `PairStyle.numdiff` case (needs EXTRA-FIX).
- The `numdiff` test is on for only a few pair styles.  About 85 more passed
  with a margin of 10 or better in September.  The user was offered this and the
  item above and has not answered.
- `fix rigid/small/kk` refuses to run with the Monte Carlo fixes, `fix hmc`, and
  atom creation on a GPU, because the body data is outside the transfer
  bookkeeping.  Five attempts at a real fix failed; `FINDINGS.md` says why.
- KOKKOS pair styles declare forces as modified before the kernel runs.  With
  automatic syncing on, that can copy old values.  No failure is known.

## 6. Suggested next steps

1. Merge upstream develop into the debug branch.  A trial merge **[checked]**
   conflicts in two files:
   - `src/KOKKOS/modify_kokkos.cpp`, 32 places with one cause: upstream moved all
     fix calls into `ModifyKokkos::for_each_fix_kk()`.  Take the upstream version
     and put the `DatamaskAudit` line once into the helper it calls,
     `sync_call()`, instead of at every call.
   - `.github/copilot-instructions.md`, one place.  Take upstream and keep the
     line that points to `kokkos-sync-debugging.md`.

   `src/KOKKOS/verlet_kokkos.cpp` merges without a conflict, but upstream changed
   the overlapping force region in November (`31d4f0de7`, `98a9c97d1`,
   `3453ed7a7`), so read the result.  Then build, fix missing guards (4.4), and
   run 4.5 and 4.6.
2. Restart `bugfixes` from upstream develop.
3. Ask the user which open items of section 5 they want.  Porting the four
   leftover fixes is small.
4. Run the sweep of 4.9 on the updated branch.  120 commits touched `src/KOKKOS`
   since the last sweep.

## 7. Practical notes

- Containers are replaced without warning, and only pushed commits survive.  Keep
  scripts in the repository, not in `/tmp`.
- A full disk shows up as a failing `ar` or link step.  A split-memory build takes
  1 to 2 GB, an AddressSanitizer build with many packages 11 GB.
- `pkill -f <pattern>` can match the shell that runs it.
- Never compare two runs that both failed: check for `Loop time` or
  `Total wall time` first.  Empty output is not agreement.

## 8. Where to read more

On the debug branch: `tools/kokkos-sync-debug/README.md` and `FINDINGS.md`,
`.github/dev-docs/kokkos-sync-debugging.md`, `.github/dev-docs/kokkos-sync-sweep/`
(a campaign that removed sync calls one by one to test the detectors), and
"KOKKOS_DEBUG_SYNC" in `doc/src/Build_extras.rst`.  `.claude-campaign/` is
leftover scaffolding.  General guides are in `.github/dev-docs/` and
`.github/instructions/`.

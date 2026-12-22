# Curated examples for Jenkins

Runs the inputs in `examples/` that make reliable regression tests and compares
their thermo output with stored results.

    tools/jenkins-examples/run_examples.py --lmp build/lmp --profile kk \
        --kokkos "on g 4" --tier quick

Results go to `jenkins-examples-results/`: the output of every input and
`junit-<profile>.xml`.  The exit status is 0 when nothing failed, 1 when an input
failed, and 2 when nothing could be run.  `Jenkinsfile.example` is a pipeline to
start from.  Python 3.9 or later is needed, without extra modules.

## Profiles and tiers

| profile | styles | package settings |
|---|---|---|
| `cpu` | plain | - |
| `kk` | KOKKOS | `neigh full newton off`, communication, sorting and atom map on the device |
| `kk-half` | KOKKOS | `neigh half newton on`, the rest as above |

Both KOKKOS profiles are needed: bonded styles and most manybody potentials stop
with an error under `kk`, and `kk` is the default for pair styles on GPUs.

`--tier quick` is the cheapest set of inputs found that covers every KOKKOS style
the full tier covers.  `--tier full` runs all selected inputs.

## Useful options

| option | purpose |
|---|---|
| `--kokkos "on g 4"` | arguments of `-k`; the default `on t 1` is for a build without GPU |
| `--mpirun "srun -n {np}"` | other launcher; most inputs use 4 ranks |
| `--jobs N` | inputs to run at the same time |
| `--shard I/N` | split the list over N Jenkins agents |
| `--rtol X` | limit for differences, default 1e-5; raise it for mixed or single precision |
| `--max-rows 1` | compare the first row only |
| `--strict` | an input that needs a missing package fails instead of being skipped |
| `--filter REGEX`, `--list` | select inputs, show the selection |

The build needs `-D DOWNLOAD_POTENTIALS=on`, or the inputs with large potential
files fail.

## What is compared

Trajectories of the same system separate after some time, because rounding differs
between plain styles, KOKKOS and thread counts.  Every test therefore stores, for
each profile, the number of leading rows of thermo output that agreed in all
measured variants (to 2e-7).  Only those rows are compared, with the wider limit
1e-5.  An input whose KOKKOS version uses other random numbers is compared in its
first row only, but still has to run to the end.

A difference is scaled by the largest magnitude of its column during the run, so
that a pressure near zero does not fail on rounding.

Long inputs are shortened to 100 steps in the working copy: step counts of `run`
and `minimize` and the interval of `thermo`.  Files in `examples/` are never
changed.  An input that does not work shortened runs unmodified (`"cap": 0`).

## Files

- `tests.jsonl`: one line per selected input, with its settings, the rows to
  compare for each profile, the styles it uses, and the reference values from the
  plain styles
- `excluded.tsv`: every input, or profile of an input, that is not tested, with the
  reason; also the columns that are ignored
- `curate.py`: creates both files

## Updating the list

    curate.py measure --lmp build/lmp --data measured.jsonl --jobs 2
    curate.py select  --lmp build/lmp --data measured.jsonl

`measure` takes hours; it continues where it stopped, and `--filter` limits it to
some inputs.  Use a build with double precision and both plain and KOKKOS styles.
Run it for new examples, or after an intended change of results, and review the
difference of `excluded.tsv`: an input that moved there may be a bug.

An input is selected when it finishes within 30 seconds, gives the same first row
twice, and, for each KOKKOS profile, agrees with the plain styles with one and with
two threads.

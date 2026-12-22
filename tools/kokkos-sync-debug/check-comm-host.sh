#!/bin/bash
# Quick regression for the KOKKOS communication and exchange paths.
#
#   check-comm-host.sh <lmp built with KOKKOS_DEBUG_SYNC_SPLIT_HOST> [outdir]
#
# Part 1: "package kokkos comm host" has to give exactly the thermo output of
# "comm device".  Part 2: ghost velocities under fix deform remap v with only
# half of the atoms in the fix group have to agree with the plain CPU styles.
#
# The binary needs KSPACE, MOLECULE, RIGID, GRANULAR, REAXFF, EXTRA-FIX and
# DPD-BASIC.  Takes about a minute on 4 cores.  Exit status 0 means all passed.

set -u
LMP=$(realpath "${1:?usage: $0 <lmp binary> [outdir]}")
OUT=${2:-$(mktemp -d)}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
EX=$ROOT/examples
NP=${NP:-4}
mkdir -p "$OUT" && OUT=$(realpath "$OUT") && cd "$OUT" || exit 1

export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
export LAMMPS_POTENTIALS=$ROOT/potentials

# ---- inputs, derived from the examples so nothing under examples/ is written

FMT='thermo_modify   format float %22.15g'

# pair lj/cut: MPI sends and receives directly from x and f
sed -e 's/^run .*/run 500/' -e "s/^thermo .*/thermo 25\n$FMT/" \
    "$EX/melt/in.melt" > in.melt
sed 's/^units .*lj/units lj\ncomm_style tiled/' in.melt > in.tiled

# fix shake exchange, few steps
sed 's/^run .*/run 40/' "$EX/wall/in.wall.block" > in.wall
cp "$EX"/wall/tip3p.mol .

# fix shake with pppm
cp "$EX"/peptide/in.peptide in.pep
cp "$EX"/peptide/data.peptide .

# fix qeq/reaxff exchange
cp "$EX"/reaxff/{data.tatb,ffield.reax,control.reax_c.tatb} .
sed -e '/^dump/d' -e '/^fix *[34] /d' -e '/reaxff\/species/d' \
    -e 's/^run .*/run 400/' -e 's/^thermo  *5/thermo 20/' \
    "$EX/reaxff/in.reaxff.tatb" > in.tatb

# fix wall/flow exchange
sed -e 's/^variable nrun equal 1000/variable nrun equal 200/' \
    -e '/^dump/d' -e '/^restart/d' "$EX/wall/in.wall.flow" > in.flow

# fix wall/gran and fix neigh/history exchange
cat > in.gran <<'EOF'
units           lj
newton          off
atom_style      sphere
boundary        p p fm
comm_modify     vel yes
lattice         sc 1.0
region          box block 0 16 0 16 0 24
create_box      1 box
region          fill block 0 16 0 16 1 12
create_atoms    1 region fill
set             type 1 diameter 1.0
set             type 1 density 1.9
velocity        all create 2.0 87287 loop geom
pair_style      gran/hooke/history 2000.0 NULL 50.0 NULL 0.5 1
pair_coeff      * *
neighbor        0.3 bin
neigh_modify    delay 0 every 1 check yes
timestep        0.001
fix             1 all nve/sphere
fix             2 all gravity 1.0 vector 0 0 -1
fix             3 all wall/gran hooke/history 2000.0 NULL 50.0 NULL 0.5 1 zplane 0.0 NULL
compute         rke all erotate/sphere
thermo_style    custom step atoms ke c_rke press
thermo_modify   format float %20.15g
thermo          100
run             3000
EOF

# pair dpd at T = 0 is deterministic and reads ghost velocities
cat > in.dpd <<'EOF'
variable        grp index half
units           lj
atom_style      atomic
comm_modify     vel yes
lattice         fcc 3.0
region          box prism 0 8 0 8 0 8 0 0 0
create_box      1 box
create_atoms    1 box
mass            1 1.0
region          lower block INF INF INF INF INF 4 units lattice
group           half region lower
velocity        all create 1.0 87287 loop geom
pair_style      dpd 0.0 1.0 34387
pair_coeff      1 1 25.0 4.5 1.0
neighbor        0.3 bin
neigh_modify    delay 0 every 1 check yes
fix             1 all nve
fix             2 ${grp} deform 1 xy erate 0.05 remap v
thermo_style    custom step temp pe press pxy
thermo_modify   format float %22.15g
thermo          50
run             500
EOF

# ---- helpers

run() { # <output> <ranks> <lmp arguments...>
  local o=$1 n=$2
  shift 2
  timeout "${TIMEOUT:-900}" mpirun -np "$n" "$LMP" -log none -echo none "$@" \
    > "$o" 2>&1 < /dev/null
}

# numbers that describe the state, without the wall clock columns
thermo() { # <output> <case>
  case $2 in
    pep)  grep -E 'TotEng|PotEng|E_dihed|E_coul|Bond:|Angle:' "$1" ;;
    wall) awk '/^ *Step/{p=1} /^Loop time/{p=0} p' "$1" | grep -E '^ *[0-9]+ ' \
            | awk '{$3="";print}' ;;
    *)    awk '/^ *Step/{p=1} /^Loop time/{p=0} p' "$1" | grep -E '^ *[0-9]+ ' ;;
  esac
}

fail=0

# ---- part 1: comm host against comm device, bit for bit

for t in melt tiled wall pep gran tatb flow; do
  for c in device host; do
    run "$t.$c.out" "$NP" -k on t 1 -sf kk -pk kokkos comm "$c" -in "in.$t"
  done
  thermo "$t.device.out" "$t" > "$t.device.th"
  thermo "$t.host.out" "$t" > "$t.host.th"
  rows=$(wc -l < "$t.device.th")
  # no rows on either side is a failed run, not agreement
  if [ "$rows" -gt 1 ] && cmp -s "$t.device.th" "$t.host.th" \
      && grep -q '^Loop time' "$t.host.out"; then
    echo "PASS comm-host $t ($rows rows identical)"
  else
    echo "FAIL comm-host $t ($rows rows) $(grep -h -m1 ERROR "$t".*.out | head -1)"
    fail=1
  fi
done

# ---- part 2: ghost velocities against the plain styles, within 1e-10

for g in half all; do
  for n in 1 2 4; do
    run "dpd.$g.$n.cpu.out" "$n" -var grp "$g" -in in.dpd
    for c in device host no; do
      run "dpd.$g.$n.$c.out" "$n" -k on t 1 -sf kk -pk kokkos comm "$c" -var grp "$g" -in in.dpd
      thermo "dpd.$g.$n.cpu.out" dpd > a.th
      thermo "dpd.$g.$n.$c.out" dpd > b.th
      if [ "$(wc -l < a.th)" -eq 11 ] && [ "$(wc -l < b.th)" -eq 11 ] \
          && paste a.th b.th | awk '{for (i=2;i<=5;i++) {d=$i-$(i+5); if (d<0) d=-d;
               m=$i<0?-$i:$i; if (d > 1e-10*(1+m)) bad=1}} END {exit bad}'; then
        echo "PASS deform-vremap group=$g ranks=$n comm=$c"
      else
        echo "FAIL deform-vremap group=$g ranks=$n comm=$c"
        fail=1
      fi
    done
  done
done

echo "output in $OUT"
[ $fail -eq 0 ] && echo "ALL PASSED" || echo "SOME FAILED"
exit $fail

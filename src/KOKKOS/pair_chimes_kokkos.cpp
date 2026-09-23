// clang-format off
/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Stan Moore (SNL)
------------------------------------------------------------------------- */

#include "math.h"
#include "stdio.h"
#include "stdlib.h"
#include "string.h"
#include "mpi.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "force.h"
#include "kokkos.h"
#include "comm.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "my_page.h"
#include "math_const.h"
#include "math_special.h"
#include "memory_kokkos.h"
#include "error.h"
#include "pair_chimes_kokkos.h"
#include "group.h"
#include "update.h" // Needed for mb neighlist updates and info printing for fitting
#include "output.h" // Needed for infor printing for fitting -- dump 1 must be the "main" dump file used for fitting
#include "utils.h"  // Needed for infor printing for fitting
//#include <iostream>
//#include <sstream>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairCHIMESKokkos<DeviceType>::PairCHIMESKokkos(LAMMPS *lmp) : PairCHIMES(lmp)
{
  respa_enable = 0;

  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;

#ifdef TABULATION
 error->all(FLERR,"Cannot (yet) use tabulation with pair_style chimes/kk");
#endif

#ifdef FINGERPRINT
 error->all(FLERR,"Cannot (yet) use fingerprint with pair_style chimes/kk");
#endif

  chimes_calculatorKK.init(comm->me);   // chimesFF instance

  delete chimes_calculator;
  chimes_calculator = (chimesFF*) (&chimes_calculatorKK);

  d_size_3mers = typename AT::t_int_scalar("pair:size_3mers");
  d_size_4mers = typename AT::t_int_scalar("pair:size_4mers");
  d_size_3mers_4b = typename AT::t_int_scalar("pair:size_3mers_4b");

  max_2mers = 1;
  max_3mers = 1;
  max_4mers = 1;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairCHIMESKokkos<DeviceType>::~PairCHIMESKokkos()
{
  if (copymode) return;

  chimes_calculator = nullptr;

  /*if (allocated)
  {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }*/

  memoryKK->destroy_kokkos(k_eatom,eatom);
  memoryKK->destroy_kokkos(k_vatom,vatom);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::allocate()
{
  PairCHIMES::allocate();
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::init_style()
{
  PairCHIMES::init_style();

  // adjust neighbor list request for KOKKOS

  auto request = neighbor->find_request(this);

  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);

  neighflag = lmp->kokkos->neighflag;

  if (neighflag == FULL)
    error->all(FLERR,"Must use half neighbor list style with pair chimes/kk");
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::coeff(int narg, char **arg)
{
  PairCHIMES::coeff(narg,arg);

  if (chimes_calculatorKK.poly_orders[0]+1 > MAX_2B_POLY)
    lmp->error->all(FLERR,"Exceeded maximum poly order for 2-body interactions, "
                    "increase value of MAX_2B_POLY in src/KOKKOS/chimes_kokkos.h "
                    "and recompile");

  if (chimes_calculatorKK.poly_orders[1]+1 > MAX_3B_POLY)
    lmp->error->all(FLERR,"Exceeded maximum poly order for 3-body interactions, "
                    "increase value of MAX_3B_POLY in src/KOKKOS/chimes_kokkos.h "
                    "and recompile");

  if (chimes_calculatorKK.poly_orders[2]+1 > MAX_4B_POLY)
    lmp->error->all(FLERR,"Exceeded maximum poly order for 4-body interactions, "
                    "increase value of MAX_4B_POLY in src/KOKKOS/chimes_kokkos.h "
                    "and recompile");

  // chimes_type

  int size = chimes_type.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_type,"chimes:chimes_type",size);

  auto h_chimes_type = Kokkos::create_mirror_view(d_chimes_type);

  for (int i = 0; i < size; i++)
    h_chimes_type[i] = chimes_type[i];

  Kokkos::deep_copy(d_chimes_type,h_chimes_type);

  // Build the coefficient-tree ("grouped") tables now that read_parameters and
  // build_pair_int_trip_map/quad_map (called via PairCHIMES::coeff above) have
  // populated the maps the tree is keyed on.
  chimes_calculatorKK.build_grouped_tables();

  // Tabulate the Morse transform constants the Chebyshev setup would otherwise
  // re-derive on every interaction.  Same prerequisites as above.
  chimes_calculatorKK.build_slot_tables();
  chimes_calculatorKK.check_slot_tables();
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT PairCHIMESKokkos<DeviceType>::get_dist(int i, int j, KK_FLOAT *dr) const
{
  dr[0] = x(j,0) - x(i,0);
  dr[1] = x(j,1) - x(i,1);
  dr[2] = x(j,2) - x(i,2);

  return sqrt(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT PairCHIMESKokkos<DeviceType>::get_dist(int i, int j) const
{
  KK_FLOAT dummy_dr[3];

  return get_dist(i,j, dummy_dr);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT PairCHIMESKokkos<DeviceType>::get_distsq(int i, int j) const
{
  const KK_FLOAT dx = x(j,0) - x(i,0);
  const KK_FLOAT dy = x(j,1) - x(i,1);
  const KK_FLOAT dz = x(j,2) - x(i,2);

  return dx*dx + dy*dy + dz*dz;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::build_mb_neighlists()
{
  if (maxcut_3b > maxcut_2b)
    error->all(FLERR,"KOKKOS ChIMES assumes 2-body cutoffs >= 3-body cutoffs");

  if (maxcut_4b > maxcut_3b)
    error->all(FLERR,"KOKKOS ChIMES assumes 3-body cutoffs >= 4-body cutoffs");

  // The many-body (2/3/4-mer) lists are rebuilt from the LAMMPS half list on
  // every step, using the exact cutoffs, so no skin padding is needed here.
  //
  // (An earlier design rebuilt these lists only at reneighbor (neighbor->ago==0)
  // and padded the build cutoffs by the neighbor skin so they stayed valid
  // between rebuilds.  On TATB that was a net slowdown: the 4-body cutoff is
  // small relative to the skin, so padding inflated the 4-mer list ~3x and the
  // extra per-step compute over that larger candidate set cost far more than the
  // saved neighbor-list builds.  Rebuilding tight lists every step is cheaper on
  // the GPU, where the build kernels are fast and well-occupied.)

  mb_skin = 0.0;
  maxcut_3b_padded = maxcut_3b + mb_skin;
  maxcut_4b_padded = maxcut_4b + mb_skin;

  // Squared padded cutoffs: the neighbor-list build only compares distances to
  // cutoffs (it never needs the distance itself), so it works entirely in
  // squared space and avoids a sqrt per candidate pair.
  maxcut_2b_padded_sq = (maxcut_2b + mb_skin) * (maxcut_2b + mb_skin);
  maxcut_3b_padded_sq = maxcut_3b_padded * maxcut_3b_padded;
  maxcut_4b_padded_sq = maxcut_4b_padded * maxcut_4b_padded;

  // List gets built based on atoms owned by calling proc

  if (d_neighborlist_2mers.extent(0) < max_2mers)
    LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_2mers,"chimes:neighborlist_2mers",max_2mers);

  if (d_neighborlist_3mers.extent(0) < max_3mers)
    LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers,"chimes:neighborlist_3mers",max_3mers);

  if (d_neighborlist_4mers.extent(0) < max_4mers)
    LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_4mers,"chimes:neighborlist_4mers",max_4mers);

  // try building 2-body list, resize if necessary

  int resize = 1;
  while (resize) {
    resize = 0;

    PairCHIMESComputeNeigh2BodyFunctor<DeviceType> neigh_2B_functor(this);
    Kokkos::parallel_scan("ComputeNeigh2Body", inum, neigh_2B_functor,size_2mers);

    resize = size_2mers > max_2mers;
    if (resize) {
      max_2mers = MAX(max_2mers+MAX(1,max_2mers*0.1),size_2mers);
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_2mers,"chimes:neighborlist_2mers",max_2mers);
    }
  }

  // try building 3-body list, resize if necessary.  The same pass appends the
  // 4-body candidate sub-list, so no separate compaction is needed.

  if (chimes_calculatorKK.poly_orders[1] > 0 || chimes_calculatorKK.poly_orders[2] > 0) {
    resize = 1;
    while (resize) {
      resize = 0;

      if (d_neighborlist_3mers_4b.extent(0) < (size_t) max_3mers)
        LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers_4b,"chimes:neighborlist_3mers_4b",max_3mers);

      Kokkos::deep_copy(d_size_3mers,0);
      Kokkos::deep_copy(d_size_3mers_4b,0);

      typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESComputeNeigh3Body> policy_neigh(0,size_2mers);
      Kokkos::parallel_for("ComputeNeigh3Body",policy_neigh,*this);

      auto h_size_3mers = Kokkos::create_mirror_view_and_copy(LMPHostType(),d_size_3mers);
      auto h_size_3mers_4b = Kokkos::create_mirror_view_and_copy(LMPHostType(),d_size_3mers_4b);
      size_3mers = h_size_3mers();
      size_3mers_4b = h_size_3mers_4b();

      resize = size_3mers > max_3mers;
      if (resize) {
        max_3mers = MAX(max_3mers+MAX(1,max_3mers*0.1),size_3mers);
        LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers,"chimes:neighborlist_3mers",max_3mers);
      }
    }
  }

  // try building 4-body list, resize if necessary

  if (chimes_calculatorKK.poly_orders[2] > 0) {
    resize = 1;
    while (resize) {
      resize = 0;

      Kokkos::deep_copy(d_size_4mers,0.0);

      typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESComputeNeigh4Body> policy_neigh(0,size_3mers_4b);
      Kokkos::parallel_for("ComputeNeigh4Body",policy_neigh,*this);

      auto h_size_4mers = Kokkos::create_mirror_view_and_copy(LMPHostType(),d_size_4mers);

      size_4mers = h_size_4mers();
      resize = size_4mers > max_4mers;
      if (resize) {
        max_4mers = MAX(max_4mers+MAX(1,max_4mers*0.1),size_4mers);
        LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_4mers,"chimes:neighborlist_4mers",max_4mers);
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::neigh_2B_item(const int& ii, int &offset, const bool &final) const
{
  const int i = d_ilist[ii];
  const tagint itag = tag[i];
  const int jnum = d_numneigh[i];

  int typ_idxs[2];
  typ_idxs[0] = d_chimes_type[type[i]-1]; // Type (index) of the current atom

  const int natmtyps = chimes_calculatorKK.natmtyps;

  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors(i,jj);
    j &= NEIGHMASK;
    const tagint jtag = tag[j];

    if (j == i) continue;
    if (jtag <= itag) continue; // only allow calculation for j<i, since we've requested a f

    // Check ij distance (squared, to avoid a sqrt per candidate)

    const KK_FLOAT distsq_ij = get_distsq(i,j);

    if (distsq_ij >= maxcut_2b_padded_sq) continue;   // cheap reject vs. global max

    typ_idxs[1] = d_chimes_type[type[j]-1];

    const int pair_idx = chimes_calculatorKK.c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);

    const KK_FLOAT cutoff_ij = chimes_calculatorKK.c_chimes_2b_cutoff(pair_idx,1) + mb_skin;
    if (distsq_ij >= cutoff_ij*cutoff_ij) continue;

    if (final) {
      if (offset < max_2mers) {
        d_neighborlist_2mers(offset,0) = i;
        d_neighborlist_2mers(offset,1) = j;
      }
    }

    offset++;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESComputeNeigh3Body, const int& ii) const
{
  const int i = d_neighborlist_2mers(ii,0);
  const int j = d_neighborlist_2mers(ii,1);

  // Work in squared distance: the build only compares to cutoffs, so no sqrt is
  // needed.  Padded cutoffs let the list stay valid if it is ever built less
  // often than every step (mb_skin is currently 0); the compute kernel re-applies
  // the exact cutoffs regardless.
  const KK_FLOAT skin = mb_skin;

  const KK_FLOAT distsq_ij = get_distsq(i,j);
  if (distsq_ij >= maxcut_3b_padded_sq) return;

  const tagint itag = tag[i];
  const tagint jtag = tag[j];

  const int natmtyps = chimes_calculatorKK.natmtyps;
  const auto &d_atom_int_trip_map = chimes_calculatorKK.c_atom_int_trip_map;
  const auto &d_pair_int_trip_map = chimes_calculatorKK.c_pair_int_trip_map;
  const auto &d_chimes_3b_cutoff = chimes_calculatorKK.c_chimes_3b_cutoff;

  int typ_idxs[3];
  typ_idxs[0] = d_chimes_type[type[i]-1];
  typ_idxs[1] = d_chimes_type[type[j]-1];

  // ChIMES assumes all atoms must be within cutoff of each other for a valid interaction
  const int knum = d_numneigh[i];

  // Accepted third atoms are buffered so a run of 3-mers can be appended with a
  // single atomic reservation instead of one atomic each.  The 4-body-eligible
  // subset is buffered alongside them, which lets this pass write the 4-body
  // candidate list directly and removes the separate compaction pass.
  // 64 was the flat part of an 8/16/32/64/96/128 sweep on MI300A
  // (3.92 / 3.46 / 3.30 / 3.22 / 3.24 / 3.23 s).
  constexpr int BUF = 64;
  int kbuf[BUF];
  int nbuf = 0;
  int kbuf_4b[BUF];
  int nbuf_4b = 0;

  for (int kk = 0; kk < knum; kk++) {
    int k = d_neighbors(i,kk);
    k &= NEIGHMASK;
    const tagint ktag = tag[k];

    if ((k == i) || (k == j)) continue;

    if ((ktag < itag) || (ktag < jtag)) continue;

    // Check ik distance

    const KK_FLOAT distsq_ik = get_distsq(i,k);

    if (distsq_ik >= maxcut_3b_padded_sq) continue;

    // Check jk distance

    const KK_FLOAT distsq_jk = get_distsq(j,k);

    if ((distsq_ij < maxcut_3b_padded_sq) && (distsq_ik < maxcut_3b_padded_sq) && (distsq_jk < maxcut_3b_padded_sq))
    {
      typ_idxs[2] = d_chimes_type[type[k]-1];

      const int type_idx = typ_idxs[0]*natmtyps*natmtyps + typ_idxs[1]*natmtyps + typ_idxs[2];
      const int tripidx = d_atom_int_trip_map[type_idx];

      if (tripidx < 0) // Skipping an excluded interaction
        continue;

      // Check whether cutoffs are within allowed ranges (padded by skin, squared)
      //auto d_mapped_pair_idx = d_pair_int_trip_map[type_idx];

      const KK_FLOAT cutoff_0 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,0),1) + skin;
      if (distsq_ij >= cutoff_0*cutoff_0) // ij
        continue;

      const KK_FLOAT cutoff_1 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,1),1) + skin;
      if (distsq_ik >= cutoff_1*cutoff_1) // ik
        continue;

      const KK_FLOAT cutoff_2 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,2),1) + skin;
      if (distsq_jk >= cutoff_2*cutoff_2) // jk
        continue;

      // If we're here and valid_3mer == true, then add the triplet to the chimes neigh list

      kbuf[nbuf++] = k;

      // A 3-mer can seed a 4-mer only if all three of its distances are inside
      // the (padded) 4-body cutoff.  They are already in hand here, so the
      // candidate is recorded now rather than flagged for a later pass.
      if ((distsq_ij < maxcut_4b_padded_sq) && (distsq_ik < maxcut_4b_padded_sq) &&
          (distsq_jk < maxcut_4b_padded_sq))
        kbuf_4b[nbuf_4b++] = k;

      if (nbuf == BUF) {
        flush_3mers(i,j,kbuf,nbuf,kbuf_4b,nbuf_4b);
        nbuf = 0;
        nbuf_4b = 0;
      }
    }
  }

  // flush the partial runs

  if (nbuf > 0) flush_3mers(i,j,kbuf,nbuf,kbuf_4b,nbuf_4b);
}

/* ----------------------------------------------------------------------
   Append a run of 3-mers, and the 4-body-eligible subset of it, each with a
   single atomic reservation.
------------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::flush_3mers(const int i, const int j,
                                               const int *kbuf, const int nbuf,
                                               const int *kbuf_4b, const int nbuf_4b) const
{
  const int base = Kokkos::atomic_fetch_add(&d_size_3mers(),nbuf);
  for (int b = 0; b < nbuf; b++) {
    const int offset = base + b;
    if (offset < max_3mers) {
      d_neighborlist_3mers(offset,0) = i;
      d_neighborlist_3mers(offset,1) = j;
      d_neighborlist_3mers(offset,2) = kbuf[b];
    }
  }

  if (nbuf_4b > 0) {
    const int base_4b = Kokkos::atomic_fetch_add(&d_size_3mers_4b(),nbuf_4b);
    for (int b = 0; b < nbuf_4b; b++) {
      const int offset = base_4b + b;
      if (offset < max_3mers) {
        d_neighborlist_3mers_4b(offset,0) = i;
        d_neighborlist_3mers_4b(offset,1) = j;
        d_neighborlist_3mers_4b(offset,2) = kbuf_4b[b];
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESComputeNeigh4Body, const int& ii) const
{
  // Iterate the 4-body candidate sub-list: these triplets already passed the
  // maxcut_4b test when the 3-mer list was built, so there is nothing to reject
  // here and their three distances are recomputed only because the per-type
  // cutoff tests below need them.
  const int i = d_neighborlist_3mers_4b(ii,0);
  const int j = d_neighborlist_3mers_4b(ii,1);
  const int k = d_neighborlist_3mers_4b(ii,2);

  // Work in squared distance (compute re-applies exact cutoffs; no sqrt here).
  const KK_FLOAT skin = mb_skin;

  const KK_FLOAT distsq_ij = get_distsq(i,j);
  const KK_FLOAT distsq_ik = get_distsq(i,k);
  const KK_FLOAT distsq_jk = get_distsq(j,k);

  const tagint itag = tag[i];
  const tagint jtag = tag[j];
  const tagint ktag = tag[k];

  const int natmtyps = chimes_calculatorKK.natmtyps;
  const auto &d_atom_int_quad_map = chimes_calculatorKK.c_atom_int_quad_map;
  const auto &d_pair_int_quad_map = chimes_calculatorKK.c_pair_int_quad_map;
  const auto &d_chimes_4b_cutoff = chimes_calculatorKK.c_chimes_4b_cutoff;

  int typ_idxs[4];
  typ_idxs[0] = d_chimes_type[type[i]-1];
  typ_idxs[1] = d_chimes_type[type[j]-1];
  typ_idxs[2] = d_chimes_type[type[k]-1];

  // Now decide if we should continue on to 4-body neighbor list construction

  const int lnum = d_numneigh[i];

  // Accepted fourth atoms are buffered so that a run of them can be appended
  // with a single atomic reservation.  32 was the flat part of a 4/8/16/32/48/64
  // sweep on MI300A (4.39 / 4.11 / 4.09 / 4.02 / 4.00 / 4.03 s).
  constexpr int BUF = 32;
  int lbuf[BUF];
  int nbuf = 0;

  for (int ll = 0; ll < lnum; ll++)
  {
    int l = d_neighbors(i,ll);
    const tagint ltag = tag[l];
    l &= NEIGHMASK;

    if ((l == i) || (l == j) || (l == k)) continue;

    if ((ltag < itag) || (ltag < jtag) || (ltag < ktag))
      continue;

    // Check il distance

    const KK_FLOAT distsq_il = get_distsq(i,l);
    if (distsq_il >= maxcut_4b_padded_sq) continue;

    // Check jl distance

    const KK_FLOAT distsq_jl = get_distsq(j,l);
    if (distsq_jl >= maxcut_4b_padded_sq) continue;

    // Check kl distance

    const KK_FLOAT distsq_kl = get_distsq(k,l);
    if (distsq_kl >= maxcut_4b_padded_sq) continue;

    typ_idxs[3] = d_chimes_type[type[l]-1];

    const int idx = typ_idxs[0]*natmtyps*natmtyps*natmtyps
        + typ_idxs[1]*natmtyps*natmtyps + typ_idxs[2]*natmtyps + typ_idxs[3];

    const int quadidx = d_atom_int_quad_map[idx];

    if (quadidx < 0) continue; // Skipping an excluded interaction

    const KK_FLOAT cutoff_0 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,0),1) + skin;
    if (distsq_ij >= cutoff_0*cutoff_0) continue; // ij

    const KK_FLOAT cutoff_1 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,1),1) + skin;
    if (distsq_ik >= cutoff_1*cutoff_1) continue; // ik

    const KK_FLOAT cutoff_2 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,2),1) + skin;
    if (distsq_il >= cutoff_2*cutoff_2) continue; // il

    const KK_FLOAT cutoff_3 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,3),1) + skin;
    if (distsq_jk >= cutoff_3*cutoff_3) continue; // jk

    const KK_FLOAT cutoff_4 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,4),1) + skin;
    if (distsq_jl >= cutoff_4*cutoff_4) continue; // jl

    const KK_FLOAT cutoff_5 = d_chimes_4b_cutoff(quadidx,d_pair_int_quad_map(idx,5),1) + skin;
    if (distsq_kl >= cutoff_5*cutoff_5) continue; // kl

    // If we're here and valid_4mer == true, then add the quadruplet to the chimes neigh list.
    // Rather than one atomic per 4-mer on a single counter (which was 10 M
    // serialized updates per step and scattered the output), buffer the accepted
    // fourth atoms and reserve a contiguous run of slots with one atomic per
    // BUF of them.  The 4-mers of one 3-mer then land next to each other, which
    // the 4-body compute kernel reads far more coherently.
    lbuf[nbuf++] = l;

    if (nbuf == BUF) {
      const int base = Kokkos::atomic_fetch_add(&d_size_4mers(),BUF);
      for (int b = 0; b < BUF; b++) {
        const int offset = base + b;
        if (offset < max_4mers) {
          d_neighborlist_4mers(offset,0) = i;
          d_neighborlist_4mers(offset,1) = j;
          d_neighborlist_4mers(offset,2) = k;
          d_neighborlist_4mers(offset,3) = lbuf[b];
        }
      }
      nbuf = 0;
    }
  }

  // flush the partial run

  if (nbuf > 0) {
    const int base = Kokkos::atomic_fetch_add(&d_size_4mers(),nbuf);
    for (int b = 0; b < nbuf; b++) {
      const int offset = base + b;
      if (offset < max_4mers) {
        d_neighborlist_4mers(offset,0) = i;
        d_neighborlist_4mers(offset,1) = j;
        d_neighborlist_4mers(offset,2) = k;
        d_neighborlist_4mers(offset,3) = lbuf[b];
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  copymode = 1;

  // Vars for access to chimesFF compute_XB functions

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);

  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  tag = atomKK->k_tag.view<DeviceType>();

  // Set up vars controlling if energy/pressure (virial) contributions are computed

  eflag = eflag_in;
  vflag = vflag_in;

  if (neighflag == FULL) no_virial_fdotr_compute = 1;

  ev_init(eflag,vflag,0);

  // reallocate per-atom arrays if necessary

  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom,eatom);
    memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
    d_eatom = k_eatom.view<DeviceType>();
  }
  if (vflag_atom) {
    memoryKK->destroy_kokkos(k_vatom,vatom);
    memoryKK->create_kokkos(k_vatom,vatom,maxvatom,"pair:vatom");
    d_vatom = k_vatom.view<DeviceType>();
  }

  if (eflag || vflag) {
    ev_setup(eflag,vflag);
  } else {
    evflag = 0;
    vflag_fdotr = 0;
    vflag_atom = 0;
  }

  chimes_calculatorKK.eflag = eflag_either;
  chimes_calculatorKK.vflag = vflag_either;

  ////////////////////////////////////////
  // Access to (2-body) neighbor list vars
  ////////////////////////////////////////

  NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  d_ilist = k_list->d_ilist;
  inum = list->inum;

  need_dup = lmp->kokkos->need_dup<DeviceType>();
  if (need_dup) {
    dup_f     = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterDuplicated>(f);
    dup_eatom = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterDuplicated>(d_eatom);
    dup_vatom = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterDuplicated>(d_vatom);
  } else {
    ndup_f     = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterNonDuplicated>(f);
    ndup_eatom = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterNonDuplicated>(d_eatom);
    ndup_vatom = Kokkos::Experimental::create_scatter_view<Kokkos::Experimental::ScatterSum, Kokkos::Experimental::ScatterNonDuplicated>(d_vatom);
  }

  // Build the ChIMES many-body neighbor lists.. only do so when LAMMPS neighborlist has been updated

  if (0 && chimes_calculatorKK.rank == 0)
    std::cout << "Updating chimesFF neighbor lists..." << std::endl;

  build_mb_neighlists();

  if (0 && chimes_calculatorKK.rank == 0) {
    std::cout << "      Rank " << comm->me << " 2-body list size: " << size_2mers << std::endl;
    std::cout << "      Rank " << comm->me << " 3-body list size: " << size_3mers << std::endl;
    std::cout << "      Rank " << comm->me << " 4-body list size: " << size_4mers << std::endl;
    std::cout << "      ...update complete" << std::endl;
  }

  EV_FLOAT ev, ev_tmp;

  //Compute1Body
  {
    if (eflag_either) {
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute1Body<HALF> > policy_2body(0,inum);
        Kokkos::parallel_reduce("Compute1Body", policy_2body, *this, ev_tmp);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute1Body<HALFTHREAD> > policy_2body(0,inum);
        Kokkos::parallel_reduce("Compute1Body", policy_2body, *this, ev_tmp);
      }
    }
  }
  ev += ev_tmp;

  //Compute2Body
  {
    if (evflag) {
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute2Body<HALF,1> > policy_2body(0,size_2mers);
        Kokkos::parallel_reduce("Compute2Body", policy_2body, *this, ev_tmp);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute2Body<HALFTHREAD,1> > policy_2body(0,size_2mers);
        Kokkos::parallel_reduce("Compute2Body", policy_2body, *this, ev_tmp);
      }
    } else {
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute2Body<HALF,0> > policy_2body(0,size_2mers);
        Kokkos::parallel_for("Compute2Body", policy_2body, *this);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute2Body<HALFTHREAD,0> > policy_2body(0,size_2mers);
        Kokkos::parallel_for("Compute2Body", policy_2body, *this);
      }
    }
  }
  ev += ev_tmp;

  //Compute3Body
  if (chimes_calculatorKK.poly_orders[1] > 0)
  {
    if (evflag) {
      // The energy/virial (parallel_reduce) variants are separate kernel
      // instantiations from the parallel_for ones below and need their own
      // bounds, on both backends -- and the same value happens to suit both.
      // They only run on thermo steps, so a benchmark with infrequent output
      // hides this: with `thermo 1` on H100 these bounds are worth 3.2% of Loop
      // time (2.82 s -> 2.73 s, winning all three interleaved rounds), and at
      // `thermo 10` they are within noise.
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
      using Chimes3BodyEVBounds = Kokkos::LaunchBounds<256,2>;
#else
      using Chimes3BodyEVBounds = Kokkos::LaunchBounds<>;
#endif
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute3Body<HALF,1>,Chimes3BodyEVBounds> policy_3body(0,size_3mers);
        Kokkos::parallel_reduce("Compute3Body", policy_3body, *this, ev_tmp);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute3Body<HALFTHREAD,1>,Chimes3BodyEVBounds> policy_3body(0,size_3mers);
        Kokkos::parallel_reduce("Compute3Body", policy_3body, *this, ev_tmp);
      }
    } else {
      // The 3-body kernel needs different launch bounds per backend.  On HIP
      // (MI300A, gfx942) capping the block size makes the compiler spill the
      // Chebyshev arrays to scratch memory, so ask for two workgroups per CU and
      // let it keep more registers.  On CUDA leave the block size unconstrained:
      // an earlier `LaunchBounds<128,6>` here was tuned before the 3-body term
      // moved to the permutation-baked dense table, and on H100 it now *costs*
      // 7% (Loop 2.61 s vs 2.43 s unbounded) because the dense evaluator needs
      // more registers than the old coefficient tree did.  `<128,2>` measured
      // equal to unbounded over interleaved rebuilds, so do not pin a value the
      // next code change would invalidate again.  Measured on TATB for both.
#if defined(KOKKOS_ENABLE_HIP)
      using Chimes3BodyBounds = Kokkos::LaunchBounds<256,2>;
#else
      using Chimes3BodyBounds = Kokkos::LaunchBounds<>;
#endif
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute3Body<HALF,0>,Chimes3BodyBounds> policy_3body(0,size_3mers);
        Kokkos::parallel_for("Compute3Body", policy_3body, *this);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute3Body<HALFTHREAD,0>,Chimes3BodyBounds> policy_3body(0,size_3mers);
        Kokkos::parallel_for("Compute3Body", policy_3body, *this);
      }
    }
  }
  ev += ev_tmp;

  //Compute4Body
  if (chimes_calculatorKK.poly_orders[2] > 0)
  {
    if (evflag) {
      // See the 3-body energy/virial dispatch above: these reduce variants need
      // their own bounds on both backends.
#if defined(KOKKOS_ENABLE_HIP)
      using Chimes4BodyEVBounds = Kokkos::LaunchBounds<128,2>;
#elif defined(KOKKOS_ENABLE_CUDA)
      using Chimes4BodyEVBounds = Kokkos::LaunchBounds<256,2>;
#else
      using Chimes4BodyEVBounds = Kokkos::LaunchBounds<>;
#endif
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute4Body<HALF,1>,Chimes4BodyEVBounds> policy_4body(0,size_4mers);
        Kokkos::parallel_reduce("Compute4Body", policy_4body, *this, ev_tmp);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute4Body<HALFTHREAD,1>,Chimes4BodyEVBounds> policy_4body(0,size_4mers);
        Kokkos::parallel_reduce("Compute4Body",policy_4body, *this, ev_tmp);
      }
    } else {
      // See the 3-body dispatch: the HIP compiler needs to be told it may use
      // more registers per thread, or it spills the Chebyshev arrays to scratch.
      // CUDA wants bounds here too, but different ones -- on H100 the 4-body
      // kernel is the one that benefits from a cap (Loop 2.43 s unbounded ->
      // 2.32 s at <256,2>, winning all three interleaved rounds), the opposite of
      // the 3-body kernel above, which is fastest unbounded.
#if defined(KOKKOS_ENABLE_HIP)
      using Chimes4BodyBounds = Kokkos::LaunchBounds<128,2>;
#elif defined(KOKKOS_ENABLE_CUDA)
      using Chimes4BodyBounds = Kokkos::LaunchBounds<256,2>;
#else
      using Chimes4BodyBounds = Kokkos::LaunchBounds<>;
#endif
      if (neighflag == HALF) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute4Body<HALF,0>,Chimes4BodyBounds> policy_4body(0,size_4mers);
        Kokkos::parallel_for("Compute4Body", policy_4body, *this);
      } else if (neighflag == HALFTHREAD) {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESCompute4Body<HALFTHREAD,0>,Chimes4BodyBounds> policy_4body(0,size_4mers);
        Kokkos::parallel_for("Compute4Body", policy_4body, *this);
      }
    }
  }
  ev += ev_tmp;

  if (need_dup)
    Kokkos::Experimental::contribute(f, dup_f);

  if (eflag_global) eng_vdwl += ev.evdwl;
  if (vflag_global) {
    virial[0] += ev.v[0];
    virial[1] += ev.v[1];
    virial[2] += ev.v[2];
    virial[3] += ev.v[3];
    virial[4] += ev.v[4];
    virial[5] += ev.v[5];
  }

  if (vflag_fdotr) pair_virial_fdotr_compute(this);

  if (eflag_atom) {
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }

  if (vflag_atom) {
    if (need_dup)
      Kokkos::Experimental::contribute(d_vatom, dup_vatom);
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }

  atomKK->modified(execution_space,F_MASK);

  copymode = 0;

  // free duplicated memory

  if (need_dup) {
    dup_f     = {};
    dup_vatom = {};
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute1Body<NEIGHFLAG>, const int& ii, EV_FLOAT& ev) const
{
  ////////////////////////////////////////
  // Compute 1-body interactions
  ////////////////////////////////////////

  // First, get the single-atom energy contribution

  const int i = d_ilist[ii /*+ chunk_offset*/];

  KK_FLOAT energy = 0.0;
  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_1B(type[i]-1, energy);

  int atmidxlst[6][2];
  atmidxlst[0][0] = i;

  ev_tally_mb<NEIGHFLAG>(1, 0, atmidxlst, energy, stensor, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute2Body<NEIGHFLAG,EVFLAG>, const int& ii, EV_FLOAT& ev) const
{
  ////////////////////////////////////////
  // Compute 2-body interactions
  ////////////////////////////////////////

  // Now move on to two-body force, stress, and energy

  // The f array is duplicated for OpenMP, atomic for GPU, and neither for Serial
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  const int i = d_neighborlist_2mers(ii,0);
  const int j = d_neighborlist_2mers(ii,1);

  const int itype = type(i);
  const tagint itag = tag(i);

  const int ncount = d_numneigh[i];

  const tagint jtag = tag[j]; // Get j's global atom index (sort of like its "parent")

  //if (jtag <= itag) // only allow calculation for j<i, since we've requested a full neighbor list
  //  return;

  // Get distance using ghost atoms... don't need MIC since we're using ghost atoms

  KK_FLOAT dr[3];
  const KK_FLOAT dist = get_dist(i,j,&dr[0]);

  int typ_idxs_2b[2];
  typ_idxs_2b[0] = d_chimes_type[type[i]-1]; // Type (index) of the current atom... subtract 1 to account for chimesFF vs LAMMPS numbering convention
  typ_idxs_2b[1] = d_chimes_type[type[j]-1];

  KK_FLOAT energy = 0.0;

  KK_FLOAT force_2b[2*CHDIM];
  for (int idx = 0; idx < 3; idx++) {
    force_2b[idx] = 0.0;
    force_2b[CHDIM+idx] = 0.0;
  }

  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_2B(dist, dr, typ_idxs_2b, force_2b, stensor, energy);      // Auto-updates badness

  for (int idx = 0; idx < 3; idx++) {
    a_f(i,idx) += force_2b[idx];
    a_f(j,idx) += force_2b[CHDIM+idx];
  }

  // "Save"/tally up the energy and stresses to the global virial/energy data objects (see pair.cpp ~ line 1000)
  // Compute pressure, (in contrast to chimes_md) AFTER penalty has been added

  int atmidxlst[6][2];
  if (EVFLAG && vflag_atom)
  {
    atmidxlst[0][0] = i;
    atmidxlst[0][1] = j;
  }

  if (EVFLAG)
    ev_tally_mb<NEIGHFLAG>(2, 1, atmidxlst, energy, stensor, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute2Body<NEIGHFLAG,EVFLAG>,const int& ii) const {
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG>(TagPairCHIMESCompute2Body<NEIGHFLAG,EVFLAG>(), ii, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute3Body<NEIGHFLAG,EVFLAG>, const int& ii, EV_FLOAT& ev) const
{
  ////////////////////////////////////////
  // Compute 3-body interactions
  ////////////////////////////////////////

  // The f array is duplicated for OpenMP, atomic for GPU, and neither for Serial
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  const int i = d_neighborlist_3mers(ii,0);
  const int j = d_neighborlist_3mers(ii,1);
  const int k = d_neighborlist_3mers(ii,2);

  KK_FLOAT dist_3b[3], dr_3b[3*CHDIM];
  dist_3b[0] = get_dist(i,j,&dr_3b[0*CHDIM]);
  dist_3b[1] = get_dist(i,k,&dr_3b[CHDIM]);
  dist_3b[2] = get_dist(j,k,&dr_3b[2*CHDIM]);

  int typ_idxs_3b[3];
  typ_idxs_3b[0] = d_chimes_type[type[i]-1];
  typ_idxs_3b[1] = d_chimes_type[type[j]-1];
  typ_idxs_3b[2] = d_chimes_type[type[k]-1];

  KK_FLOAT energy = 0.0;

  KK_FLOAT force_3b[3*CHDIM];
  for (int idx = 0; idx < 3; idx++)
  {
    force_3b[idx] = 0.0;
    force_3b[CHDIM+idx] = 0.0;
    force_3b[2*CHDIM+idx] = 0.0;
  }

  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_3B(dist_3b, dr_3b, typ_idxs_3b, force_3b, stensor, energy);

  for (int idx = 0; idx < 3; idx++)
  {
    a_f(i,idx) += force_3b[idx];
    a_f(j,idx) += force_3b[CHDIM+idx];
    a_f(k,idx) += force_3b[2*CHDIM+idx];
  }

  int atmidxlst[6][2];

  if (EVFLAG && vflag_atom)
  {
    atmidxlst[0][0] = i;
    atmidxlst[0][1] = j;
    atmidxlst[1][0] = i;
    atmidxlst[1][1] = k;
    atmidxlst[2][0] = j;
    atmidxlst[2][1] = k;
  }

  if (EVFLAG)
    ev_tally_mb<NEIGHFLAG>(3, 3, atmidxlst, energy, stensor, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute3Body<NEIGHFLAG,EVFLAG>,const int& ii) const {
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG>(TagPairCHIMESCompute3Body<NEIGHFLAG,EVFLAG>(), ii, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute4Body<NEIGHFLAG,EVFLAG>, const int& ii, EV_FLOAT& ev) const
{
  ////////////////////////////////////////
  // Compute 4-body interactions
  ////////////////////////////////////////

  // The f array is duplicated for OpenMP, atomic for GPU, and neither for Serial
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  const int i = d_neighborlist_4mers(ii,0);
  const int j = d_neighborlist_4mers(ii,1);
  const int k = d_neighborlist_4mers(ii,2);
  const int l = d_neighborlist_4mers(ii,3);

  KK_FLOAT dist_4b[6], dr_4b[6*CHDIM];
  dist_4b[0] = get_dist(i,j,&dr_4b[0*CHDIM]);
  dist_4b[1] = get_dist(i,k,&dr_4b[CHDIM]);
  dist_4b[2] = get_dist(i,l,&dr_4b[2*CHDIM]);
  dist_4b[3] = get_dist(j,k,&dr_4b[3*CHDIM]);
  dist_4b[4] = get_dist(j,l,&dr_4b[4*CHDIM]);
  dist_4b[5] = get_dist(k,l,&dr_4b[5*CHDIM]);

  int typ_idxs_4b[4];
  typ_idxs_4b[0] = d_chimes_type[type[i]-1];
  typ_idxs_4b[1] = d_chimes_type[type[j]-1];
  typ_idxs_4b[2] = d_chimes_type[type[k]-1];
  typ_idxs_4b[3] = d_chimes_type[type[l]-1];

  KK_FLOAT energy = 0.0;

  KK_FLOAT force_4b[4*CHDIM];
  for (int idx = 0; idx < 3; idx++) {
    force_4b[idx] = 0.0;
    force_4b[CHDIM+idx] = 0.0;
    force_4b[2*CHDIM+idx] = 0.0;
    force_4b[3*CHDIM+idx] = 0.0;
  }

  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_4B(dist_4b, dr_4b, typ_idxs_4b, force_4b, stensor, energy);

  for (int idx = 0; idx < 3; idx++) {
    a_f(i,idx) += force_4b[idx];
    a_f(j,idx) += force_4b[CHDIM+idx];
    a_f(k,idx) += force_4b[2*CHDIM+idx];
    a_f(l,idx) += force_4b[3*CHDIM+idx];
  }

  int atmidxlst[6][2];

  if (EVFLAG && vflag_atom) {
    atmidxlst[0][0] = i;
    atmidxlst[0][1] = j;
    atmidxlst[1][0] = i;
    atmidxlst[1][1] = k;
    atmidxlst[2][0] = i;
    atmidxlst[2][1] = l;
    atmidxlst[3][0] = j;
    atmidxlst[3][1] = k;
    atmidxlst[4][0] = j;
    atmidxlst[4][1] = l;
    atmidxlst[5][0] = k;
    atmidxlst[5][1] = l;
  }

  if (EVFLAG)
    ev_tally_mb<NEIGHFLAG>(4, 6, atmidxlst, energy, stensor, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESCompute4Body<NEIGHFLAG,EVFLAG>,const int& ii) const {
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG>(TagPairCHIMESCompute4Body<NEIGHFLAG,EVFLAG>(), ii, ev);
}

/* ----------------------------------------------------------------------
   general ev tally function for many-body models where per-atom assignments
   do not make sense. Expects newton_pair = 1.
 ------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::ev_tally_mb(int ninteractionatoms, int npairs,
                                               int atmpairidxlst[6][2],
                                               KK_FLOAT evdwl, KK_FLOAT stress[6],
                                               EV_FLOAT &ev) const
{
  // Assumes newton pair is always true
  // Assumes a full neighbor list is always true (hard coded in pair_chimes.cpp)
  // Modeled after ev_tally_full and ev_tally3 (to get MB handling)
  // force and distance vector are flattened 2d vectors, e.g., atom_idx*3 + [0,1,2 == x,y,z dims]

  // The vatom array is duplicated for OpenMP, atomic for GPU, and neither for Serial

  auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_eatom),decltype(ndup_eatom)>::get(dup_eatom,ndup_eatom);
  auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_vatom),decltype(ndup_vatom)>::get(dup_vatom,ndup_vatom);
  auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  int atmlist[4];

  atmlist[0] = atmpairidxlst[0][0];       // i

  if (ninteractionatoms > 1) // 2, 3, and/or 4b
    atmlist[1] = atmpairidxlst[0][1];   // j

  if (ninteractionatoms > 2) // 3 and/or 4b
    atmlist[2] = atmpairidxlst[1][1];   // k

  if (ninteractionatoms > 3) // 4b only
    atmlist[3] = atmpairidxlst[2][1];   // l

  if (eflag_global)
    ev.evdwl += evdwl;

  if (eflag_atom)
    for (int atm = 0; atm < ninteractionatoms; atm++)
      a_eatom[atmlist[atm]] += evdwl/ninteractionatoms;

  if (ninteractionatoms < 2)
    return;

  if (!vflag_either)
    return;

  // FYI, stress calculations follow strategy described here: https://docs.lammps.org/compute_stress_atom.html

  if (vflag_global) {
    ev.v[0] += stress[0];
    ev.v[1] += stress[3];
    ev.v[2] += stress[5];
    ev.v[3] += stress[1];
    ev.v[4] += stress[2];
    ev.v[5] += stress[4];
  }

  if (vflag_atom) {
    for (int a = 0; a < ninteractionatoms; a++) {
      a_vatom(atmlist[a],0) += stress[0]/ninteractionatoms;
      a_vatom(atmlist[a],1) += stress[3]/ninteractionatoms;
      a_vatom(atmlist[a],2) += stress[5]/ninteractionatoms;
      a_vatom(atmlist[a],3) += stress[1]/ninteractionatoms;
      a_vatom(atmlist[a],4) += stress[2]/ninteractionatoms;
      a_vatom(atmlist[a],5) += stress[4]/ninteractionatoms;
    }
  }
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class PairCHIMESKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairCHIMESKokkos<LMPHostType>;
#endif
}

/*
  ChIMES Calculator
  Copyright (C) 2020 Rebecca K. Lindsey, Nir Goldman, and Laurence E. Fried
  Contributing Author: Stan Moore (2025)
*/

#include<array>
#include<iostream>
#include<iomanip>
#include<fstream>
#include<string>
#include<sstream>
#include<cstdlib>
#include<algorithm>
#include<cmath>
#include<map>

#include "memory_kokkos.h"

/* ---------------------------------------------------------------------- */

template<class DeviceType>
chimesFFKokkos<DeviceType>::chimesFFKokkos() : chimesFF()
{
 eflag = vflag = 1;
}

/* ---------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Lean copy.  This object is a by-value member of PairCHIMESKokkos, which Kokkos
   copies on every kernel launch.  The base chimesFF holds ~45 host vectors, maps
   and strings (the parsed parameter file, lookup maps and the host-path
   evaluator tables) that no device kernel reads; deep-copying them cost ~300 us
   of host time per launch -- measured -- during which the GPU sat idle, ~20
   launches per step.  So the base is copied with chimesFF::LeanCopy, which keeps
   only its scalar configuration and poly_orders, and every member of this class
   (the Views and device scalars the kernels read) is copied as usual.

   Every data member of chimesFFKokkos must appear in this list.  A member left
   out would silently be default-constructed in the copies the kernels run on.
------------------------------------------------------------------------- */

template<class DeviceType>
chimesFFKokkos<DeviceType>::chimesFFKokkos(const chimesFFKokkos &o) :
  chimesFF(o, chimesFF::LeanCopy()),
  eflag(o.eflag),
  vflag(o.vflag),
  d_morse_var(o.d_morse_var),
  c_morse_var(o.c_morse_var),
  smooth_kk(o.smooth_kk),
  fcut_var_kk(o.fcut_var_kk),
  d_energy_offsets(o.d_energy_offsets),
  c_energy_offsets(o.c_energy_offsets),
  d_atom_int_pair_map(o.d_atom_int_pair_map),
  c_atom_int_pair_map(o.c_atom_int_pair_map),
  d_atom_int_trip_map(o.d_atom_int_trip_map),
  c_atom_int_trip_map(o.c_atom_int_trip_map),
  d_pair_int_trip_map(o.d_pair_int_trip_map),
  c_pair_int_trip_map(o.c_pair_int_trip_map),
  d_atom_int_quad_map(o.d_atom_int_quad_map),
  c_atom_int_quad_map(o.c_atom_int_quad_map),
  d_pair_int_quad_map(o.d_pair_int_quad_map),
  c_pair_int_quad_map(o.c_pair_int_quad_map),
  d_ncoeffs_2b(o.d_ncoeffs_2b),
  c_ncoeffs_2b(o.c_ncoeffs_2b),
  d_chimes_2b_pows(o.d_chimes_2b_pows),
  c_chimes_2b_pows(o.c_chimes_2b_pows),
  d_chimes_2b_params(o.d_chimes_2b_params),
  c_chimes_2b_params(o.c_chimes_2b_params),
  d_chimes_2b_cutoff(o.d_chimes_2b_cutoff),
  c_chimes_2b_cutoff(o.c_chimes_2b_cutoff),
  d_ncoeffs_3b(o.d_ncoeffs_3b),
  c_ncoeffs_3b(o.c_ncoeffs_3b),
  d_chimes_3b_powers(o.d_chimes_3b_powers),
  c_chimes_3b_powers(o.c_chimes_3b_powers),
  d_chimes_3b_params(o.d_chimes_3b_params),
  c_chimes_3b_params(o.c_chimes_3b_params),
  d_chimes_3b_cutoff(o.d_chimes_3b_cutoff),
  c_chimes_3b_cutoff(o.c_chimes_3b_cutoff),
  d_ncoeffs_4b(o.d_ncoeffs_4b),
  c_ncoeffs_4b(o.c_ncoeffs_4b),
  d_chimes_4b_powers(o.d_chimes_4b_powers),
  c_chimes_4b_powers(o.c_chimes_4b_powers),
  d_chimes_4b_params(o.d_chimes_4b_params),
  c_chimes_4b_params(o.c_chimes_4b_params),
  d_chimes_4b_cutoff(o.d_chimes_4b_cutoff),
  c_chimes_4b_cutoff(o.c_chimes_4b_cutoff),
  d_g3_l0_beg(o.d_g3_l0_beg),
  d_g3_l0_end(o.d_g3_l0_end),
  c_g3_l0_beg(o.c_g3_l0_beg),
  c_g3_l0_end(o.c_g3_l0_end),
  d_g3_l0_pow(o.d_g3_l0_pow),
  d_g3_l0_cbeg(o.d_g3_l0_cbeg),
  d_g3_l0_cend(o.d_g3_l0_cend),
  c_g3_l0_pow(o.c_g3_l0_pow),
  c_g3_l0_cbeg(o.c_g3_l0_cbeg),
  c_g3_l0_cend(o.c_g3_l0_cend),
  d_g3_l1_pow(o.d_g3_l1_pow),
  d_g3_l1_cbeg(o.d_g3_l1_cbeg),
  d_g3_l1_cend(o.d_g3_l1_cend),
  c_g3_l1_pow(o.c_g3_l1_pow),
  c_g3_l1_cbeg(o.c_g3_l1_cbeg),
  c_g3_l1_cend(o.c_g3_l1_cend),
  d_g3_leaf_pow(o.d_g3_leaf_pow),
  c_g3_leaf_pow(o.c_g3_leaf_pow),
  d_g3_leaf_c(o.d_g3_leaf_c),
  c_g3_leaf_c(o.c_g3_leaf_c),
  d_dense3_params(o.d_dense3_params),
  c_dense3_params(o.c_dense3_params),
  dense3_dim(o.dense3_dim),
  d_dense3_mono(o.d_dense3_mono),
  c_dense3_mono(o.c_dense3_mono),
  dense3_mono_ok(o.dense3_mono_ok),
  d_dense3_mono2(o.d_dense3_mono2),
  c_dense3_mono2(o.c_dense3_mono2),
  dense3_mono2_ok(o.dense3_mono2_ok),
  d_slot_2b(o.d_slot_2b),
  c_slot_2b(o.c_slot_2b),
  slot_tables_ok(o.slot_tables_ok),
  d_team3_cut(o.d_team3_cut),
  c_team3_cut(o.c_team3_cut),
  team3_ok(o.team3_ok),
  d_dense2(o.d_dense2),
  c_dense2(o.c_dense2),
  dense2_ok(o.dense2_ok),
  d_perm4_beg(o.d_perm4_beg),
  d_perm4_end(o.d_perm4_end),
  c_perm4_beg(o.c_perm4_beg),
  c_perm4_end(o.c_perm4_end),
  d_perm4_pow(o.d_perm4_pow),
  c_perm4_pow(o.c_perm4_pow),
  d_perm4_c(o.d_perm4_c),
  c_perm4_c(o.c_perm4_c),
  perm4_built(o.perm4_built),
  d_t4_pair(o.d_t4_pair),
  d_t4_vmask(o.d_t4_vmask),
  d_t4_bkt(o.d_t4_bkt),
  d_t4_rec(o.d_t4_rec),
  d_t4_hrec(o.d_t4_hrec),
  d_t4_hbeg(o.d_t4_hbeg),
  d_t4_hend(o.d_t4_hend),
  team4b_ok(o.team4b_ok),
  d_g4_l0_beg(o.d_g4_l0_beg),
  d_g4_l0_end(o.d_g4_l0_end),
  c_g4_l0_beg(o.c_g4_l0_beg),
  c_g4_l0_end(o.c_g4_l0_end),
  d_g4_l0_pow(o.d_g4_l0_pow),
  d_g4_l0_cbeg(o.d_g4_l0_cbeg),
  d_g4_l0_cend(o.d_g4_l0_cend),
  c_g4_l0_pow(o.c_g4_l0_pow),
  c_g4_l0_cbeg(o.c_g4_l0_cbeg),
  c_g4_l0_cend(o.c_g4_l0_cend),
  d_g4_l1_pow(o.d_g4_l1_pow),
  d_g4_l1_cbeg(o.d_g4_l1_cbeg),
  d_g4_l1_cend(o.d_g4_l1_cend),
  c_g4_l1_pow(o.c_g4_l1_pow),
  c_g4_l1_cbeg(o.c_g4_l1_cbeg),
  c_g4_l1_cend(o.c_g4_l1_cend),
  d_g4_l2_pow(o.d_g4_l2_pow),
  d_g4_l2_cbeg(o.d_g4_l2_cbeg),
  d_g4_l2_cend(o.d_g4_l2_cend),
  c_g4_l2_pow(o.c_g4_l2_pow),
  c_g4_l2_cbeg(o.c_g4_l2_cbeg),
  c_g4_l2_cend(o.c_g4_l2_cend),
  d_g4_l3_pow(o.d_g4_l3_pow),
  d_g4_l3_cbeg(o.d_g4_l3_cbeg),
  d_g4_l3_cend(o.d_g4_l3_cend),
  c_g4_l3_pow(o.c_g4_l3_pow),
  c_g4_l3_cbeg(o.c_g4_l3_cbeg),
  c_g4_l3_cend(o.c_g4_l3_cend),
  d_g4_l4_pow(o.d_g4_l4_pow),
  d_g4_l4_cbeg(o.d_g4_l4_cbeg),
  d_g4_l4_cend(o.d_g4_l4_cend),
  c_g4_l4_pow(o.c_g4_l4_pow),
  c_g4_l4_cbeg(o.c_g4_l4_cbeg),
  c_g4_l4_cend(o.c_g4_l4_cend),
  d_g4_leaf_pow(o.d_g4_leaf_pow),
  c_g4_leaf_pow(o.c_g4_leaf_pow),
  d_g4_leaf_c(o.d_g4_leaf_c),
  c_g4_leaf_c(o.c_g4_leaf_c)
{
  for (int i = 0; i < 3; i++) d_poly_orders[i] = o.d_poly_orders[i];
  for (int i = 0; i < 2; i++) d_penalty_params[i] = o.d_penalty_params[i];
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
chimesFFKokkos<DeviceType>::~chimesFFKokkos()
{

}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::read_parameters(std::string paramfile)
{
  int size, max_j, max_k;

  chimesFF::read_parameters(paramfile);

  // poly_orders

  size = poly_orders.size();

  for (int i = 0; i < size; i++)
    d_poly_orders[i] = poly_orders[i];


  // morse_var

  size = morse_var.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_morse_var,"chimesFF:morse_var",size);

  auto h_morse_var = Kokkos::create_mirror_view(d_morse_var);

  for (int i = 0; i < size; i++)
    h_morse_var[i] = morse_var[i];

  Kokkos::deep_copy(d_morse_var,h_morse_var);
  c_morse_var = d_morse_var;


  // penalty_params

  d_penalty_params[0] = penalty_params[0];
  d_penalty_params[1] = penalty_params[1];

  smooth_kk = inner_smooth_distance;
  fcut_var_kk = fcut_var;


  // ncoeffs_2b

  size = ncoeffs_2b.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_ncoeffs_2b,"chimesFF:ncoeffs_2b",size);

  auto h_ncoeffs_2b = Kokkos::create_mirror_view(d_ncoeffs_2b);

  for (int i = 0; i < size; i++)
    h_ncoeffs_2b[i] = ncoeffs_2b[i];

  Kokkos::deep_copy(d_ncoeffs_2b,h_ncoeffs_2b);
  c_ncoeffs_2b = d_ncoeffs_2b;


  // chimes_2b_pows

  size = chimes_2b_pows.size();
  max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,chimes_2b_pows[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_2b_pows,"chimesFF:chimes_2b_pows",size,max_j);

  auto h_chimes_2b_pows = Kokkos::create_mirror_view(d_chimes_2b_pows);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_2b_pows[i].size();
    for (int j = 0; j < size_j; j++) {
      h_chimes_2b_pows(i,j) = chimes_2b_pows[i][j];
    }
  }

  Kokkos::deep_copy(d_chimes_2b_pows,h_chimes_2b_pows);
  c_chimes_2b_pows = d_chimes_2b_pows;

  // chimes_2b_params

  size = chimes_2b_params.size();
  max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,chimes_2b_params[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_2b_params,"chimesFF:chimes_2b_params",size,max_j);

  auto h_chimes_2b_params = Kokkos::create_mirror_view(d_chimes_2b_params);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_2b_params[i].size();
    for (int j = 0; j < size_j; j++) {
      h_chimes_2b_params(i,j) = chimes_2b_params[i][j];
    }
  }

  Kokkos::deep_copy(d_chimes_2b_params,h_chimes_2b_params);
  c_chimes_2b_params = d_chimes_2b_params;

  // chimes_2b_cutoff

  size = chimes_2b_cutoff.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_2b_cutoff,"chimesFF:chimes_2b_cutoff",size);

  auto h_chimes_2b_cutoff = Kokkos::create_mirror_view(d_chimes_2b_cutoff);

  for (int i = 0; i < size; i++) {
    h_chimes_2b_cutoff(i,0) = chimes_2b_cutoff[i][0];
    h_chimes_2b_cutoff(i,1) = chimes_2b_cutoff[i][1];
  }

  Kokkos::deep_copy(d_chimes_2b_cutoff,h_chimes_2b_cutoff);
  c_chimes_2b_cutoff = d_chimes_2b_cutoff;

  // ncoeffs_3b

  size = ncoeffs_3b.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_ncoeffs_3b,"chimesFF:ncoeffs_3b",size);

  auto h_ncoeffs_3b = Kokkos::create_mirror_view(d_ncoeffs_3b);

  for (int i = 0; i < size; i++)
    h_ncoeffs_3b[i] = ncoeffs_3b[i];

  Kokkos::deep_copy(d_ncoeffs_3b,h_ncoeffs_3b);
  c_ncoeffs_3b = d_ncoeffs_3b;


  // chimes_3b_powers

  size = chimes_3b_powers.size();
  max_j = 0;
  max_k = 0;
  for (int i = 0; i < size; i++) {
    int size_j = chimes_3b_powers[i].size();
    max_j = MAX(max_j,size_j);
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_3b_powers[i][j].size();
      max_k = MAX(max_k,size_k);
    }
  }

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_3b_powers,"chimesFF:chimes_3b_powers",size,max_j,max_k);

  auto h_chimes_3b_powers = Kokkos::create_mirror_view(d_chimes_3b_powers);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_3b_powers[i].size();
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_3b_powers[i][j].size();
      for (int k = 0; k < size_k; k++) {
        h_chimes_3b_powers(i,j,k) = chimes_3b_powers[i][j][k];
      }
    }
  }

  Kokkos::deep_copy(d_chimes_3b_powers,h_chimes_3b_powers);
  c_chimes_3b_powers = d_chimes_3b_powers;


  // chimes_3b_params

  size = chimes_3b_params.size();
  max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,chimes_3b_params[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_3b_params,"chimesFF:chimes_3b_params",size,max_j);

  auto h_chimes_3b_params = Kokkos::create_mirror_view(d_chimes_3b_params);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_3b_params[i].size();
    for (int j = 0; j < size_j; j++) {
      h_chimes_3b_params(i,j) = chimes_3b_params[i][j];
    }
  }

  Kokkos::deep_copy(d_chimes_3b_params,h_chimes_3b_params);
  c_chimes_3b_params = d_chimes_3b_params;


  // chimes_3b_cutoff

  size = chimes_3b_cutoff.size();
  max_j = 0;
  max_k = 0;
  for (int i = 0; i < size; i++) {
    int size_j = chimes_3b_cutoff[i].size();
    max_j = MAX(max_j,size_j);
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_3b_cutoff[i][j].size();
      max_k = MAX(max_k,size_k);
    }
  }

  // last 2 indices are switched from the CPU code

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_3b_cutoff,"chimesFF:chimes_3b_cutoff",size,max_k,max_j);

  auto h_chimes_3b_cutoff = Kokkos::create_mirror_view(d_chimes_3b_cutoff);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_3b_cutoff[i].size();
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_3b_cutoff[i][j].size();
      for (int k = 0; k < size_k; k++) {
        h_chimes_3b_cutoff(i,k,j) = chimes_3b_cutoff[i][j][k];
      }
    }
  }

  Kokkos::deep_copy(d_chimes_3b_cutoff,h_chimes_3b_cutoff);
  c_chimes_3b_cutoff = d_chimes_3b_cutoff;


  // ncoeffs_4b

  size = ncoeffs_4b.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_ncoeffs_4b,"chimesFF:ncoeffs_4b",size);

  auto h_ncoeffs_4b = Kokkos::create_mirror_view(d_ncoeffs_4b);

  for (int i = 0; i < size; i++)
    h_ncoeffs_4b[i] = ncoeffs_4b[i];

  Kokkos::deep_copy(d_ncoeffs_4b,h_ncoeffs_4b);
  c_ncoeffs_4b = d_ncoeffs_4b;


  // chimes_4b_powers

  size = chimes_4b_powers.size();
  max_j = 0;
  max_k = 0;
  for (int i = 0; i < size; i++) {
    int size_j = chimes_4b_powers[i].size();
    max_j = MAX(max_j,size_j);
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_4b_powers[i][j].size();
      max_k = MAX(max_k,size_k);
    }
  }

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_4b_powers,"chimesFF:chimes_4b_powers",size,max_j,max_k);

  auto h_chimes_4b_powers = Kokkos::create_mirror_view(d_chimes_4b_powers);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_4b_powers[i].size();
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_4b_powers[i][j].size();
      for (int k = 0; k < size_k; k++) {
        h_chimes_4b_powers(i,j,k) = chimes_4b_powers[i][j][k];
      }
    }
  }

  Kokkos::deep_copy(d_chimes_4b_powers,h_chimes_4b_powers);
  c_chimes_4b_powers = d_chimes_4b_powers;


  // chimes_4b_params

  size = chimes_4b_params.size();
  max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,chimes_4b_params[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_4b_params,"chimesFF:chimes_4b_params",size,max_j);

  auto h_chimes_4b_params = Kokkos::create_mirror_view(d_chimes_4b_params);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_4b_params[i].size();
    for (int j = 0; j < size_j; j++) {
      h_chimes_4b_params(i,j) = chimes_4b_params[i][j];
    }
  }

  Kokkos::deep_copy(d_chimes_4b_params,h_chimes_4b_params);
  c_chimes_4b_params = d_chimes_4b_params;


  // chimes_4b_cutoff

  size = chimes_4b_cutoff.size();
  max_j = 0;
  max_k = 0;
  for (int i = 0; i < size; i++) {
    int size_j = chimes_4b_cutoff[i].size();
    max_j = MAX(max_j,size_j);
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_4b_cutoff[i][j].size();
      max_k = MAX(max_k,size_k);
    }
  }

  // last 2 indices are switched from the CPU code

  LAMMPS_NS::MemKK::realloc_kokkos(d_chimes_4b_cutoff,"chimesFF:chimes_4b_cutoff",size,max_k,max_j);

  auto h_chimes_4b_cutoff = Kokkos::create_mirror_view(d_chimes_4b_cutoff);

  for (int i = 0; i < size; i++) {
    int size_j = chimes_4b_cutoff[i].size();
    for (int j = 0; j < size_j; j++) {
      int size_k = chimes_4b_cutoff[i][j].size();
      for (int k = 0; k < size_k; k++) {
        h_chimes_4b_cutoff(i,k,j) = chimes_4b_cutoff[i][j][k];
      }
    }
  }

  Kokkos::deep_copy(d_chimes_4b_cutoff,h_chimes_4b_cutoff);
  c_chimes_4b_cutoff = d_chimes_4b_cutoff;


  // energy_offsets

  size = energy_offsets.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_energy_offsets,"chimesFF:energy_offsets",size);

  auto h_energy_offsets = Kokkos::create_mirror_view(d_energy_offsets);

  for (int i = 0; i < size; i++)
    h_energy_offsets[i] = energy_offsets[i];

  Kokkos::deep_copy(d_energy_offsets,h_energy_offsets);
  c_energy_offsets = d_energy_offsets;


  // atom_int_pair_map

  size = atom_int_pair_map.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_atom_int_pair_map,"chimesFF:atom_int_pair_map",size);

  auto h_atom_int_pair_map = Kokkos::create_mirror_view(d_atom_int_pair_map);

  for (int i = 0; i < size; i++)
    h_atom_int_pair_map[i] = atom_int_pair_map[i];

  Kokkos::deep_copy(d_atom_int_pair_map,h_atom_int_pair_map);
  c_atom_int_pair_map = d_atom_int_pair_map;


  // atom_int_trip_map

  size = atom_int_trip_map.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_atom_int_trip_map,"chimesFF:",size);

  auto h_atom_int_trip_map = Kokkos::create_mirror_view(d_atom_int_trip_map);

  for (int i = 0; i < size; i++)
    h_atom_int_trip_map[i] = atom_int_trip_map[i];

  Kokkos::deep_copy(d_atom_int_trip_map,h_atom_int_trip_map);
  c_atom_int_trip_map = d_atom_int_trip_map;


  // atom_int_quad_map

  size = atom_int_quad_map.size();
  LAMMPS_NS::MemKK::realloc_kokkos(d_atom_int_quad_map,"chimesFF:",size);

  auto h_atom_int_quad_map = Kokkos::create_mirror_view(d_atom_int_quad_map);

  for (int i = 0; i < size; i++)
    h_atom_int_quad_map[i] = atom_int_quad_map[i];

  Kokkos::deep_copy(d_atom_int_quad_map,h_atom_int_quad_map);
  c_atom_int_quad_map = d_atom_int_quad_map;
}

/* ----------------------------------------------------------------------
   Build the coefficient-tree ("grouped") representation of poly_3B on the host
   and flatten it into device Views.  Mirrors build_grouped +
   build_interaction_tables (3-body part) in src/MANYBODY/chimesFF.cpp, but keyed
   by the packed atom-type index type_idx that compute_3B already forms, and
   emitted as explicit parent->child global-index ranges.  Must run after the
   base read_parameters and build_pair_int_trip_map (the maps it reads).
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Tabulate the Morse transform constants that set_cheby_polys otherwise
   re-derives on every interaction, per (pair parameter slot, body order).

   Keyed by body order as well as pair slot because a model may give the same
   pair different cutoffs in the 2-, 3- and 4-body terms -- the published TATB
   parameters use 6 / 5 / 4 -- and the transform bounds depend on the cutoffs.

   Verifies the one assumption it rests on: that within a body order, every
   cluster type sharing a pair slot agrees on that slot's cutoffs.  If any
   disagrees the table is abandoned (slot_tables_ok stays false) and the
   evaluators keep re-deriving, rather than quietly evaluating a different
   potential.  Must run after read_parameters and the build_pair_int_*_map calls.
------------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_slot_tables()
{
  const int npairs = (int) morse_var.size();

  if (npairs == 0) return;

  // Collect each (pair slot, body) cutoff pair, checking consistency as we go.
  // -1 marks "not yet seen".
  std::vector<double> inner((size_t) npairs * 3, -1.0), outer((size_t) npairs * 3, -1.0);

  bool consistent = true;

  auto record = [&](int pair_idx, int body, double in, double out) {
    const size_t r = (size_t) pair_idx * 3 + body;

    if (inner[r] < 0.0) {
      inner[r] = in;
      outer[r] = out;
    } else if ((inner[r] != in) || (outer[r] != out))
      consistent = false;
  };

  for (int i = 0; i < npairs; i++) record(i, 0, chimes_2b_cutoff[i][0], chimes_2b_cutoff[i][1]);

  const int n = natmtyps;

  if (poly_orders[1] > 0)
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++) {
          const int type_idx = (i * n + j) * n + k;
          const int tripidx = atom_int_trip_map[type_idx];

          if (tripidx < 0) continue;

          const std::vector<int> &map = pair_int_trip_map[type_idx];
          const int pidx[3] = {atom_int_pair_map[i * n + j], atom_int_pair_map[i * n + k],
                               atom_int_pair_map[j * n + k]};

          for (int p = 0; p < 3; p++)
            record(pidx[p], 1, chimes_3b_cutoff[tripidx][0][map[p]],
                   chimes_3b_cutoff[tripidx][1][map[p]]);
        }

  if (poly_orders[2] > 0)
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++)
          for (int l = 0; l < n; l++) {
            const int idx = ((i * n + j) * n + k) * n + l;
            const int quadidx = atom_int_quad_map[idx];

            if (quadidx < 0) continue;

            const std::vector<int> &map = pair_int_quad_map[idx];
            const int pidx[6] = {atom_int_pair_map[i * n + j], atom_int_pair_map[i * n + k],
                                 atom_int_pair_map[i * n + l], atom_int_pair_map[j * n + k],
                                 atom_int_pair_map[j * n + l], atom_int_pair_map[k * n + l]};

            for (int p = 0; p < 6; p++)
              record(pidx[p], 2, chimes_4b_cutoff[quadidx][0][map[p]],
                     chimes_4b_cutoff[quadidx][1][map[p]]);
          }

  if (!consistent) return;   // slot_tables_ok stays false; evaluators re-derive

  LAMMPS_NS::MemKK::realloc_kokkos(d_slot_2b, "chimesFF:slot_2b", npairs * 3, (int) SLOT_NFIELD);

  auto h_slot = Kokkos::create_mirror_view(d_slot_2b);

  for (int r = 0; r < npairs * 3; r++) {
    const double morse = morse_var[r / 3];

    // Expressions copied verbatim from set_cheby_polys, so the tabulated values
    // are the same bits it computed inline.
    const double inv_morse = 1.0 / morse;

    const double in = (inner[r] < 0.0) ? 0.0 : inner[r];
    const double out = (outer[r] < 0.0) ? 0.0 : outer[r];

    const double x_min = exp(-in * inv_morse);
    const double x_max = exp(-out * inv_morse);

    const double x_avg = 0.5 * (x_max + x_min);
    const double x_diff = -0.5 * (x_max - x_min);   // negated: special for Morse style

    h_slot(r, SLOT_X_AVG) = x_avg;
    h_slot(r, SLOT_INV_X_DIFF) = (x_diff == 0.0) ? 0.0 : (1.0 / x_diff);
    h_slot(r, SLOT_INV_MORSE) = inv_morse;
  }

  Kokkos::deep_copy(d_slot_2b, h_slot);
  c_slot_2b = d_slot_2b;
  slot_tables_ok = true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::check_slot_tables() const
{
  // The slot-table evaluators are selected at compile time and cannot fall back
  // per cluster type, so if the table was rejected there is nothing for them to
  // read.  Say so rather than reading stale values.
  if (use_slot_tables_3B && !slot_tables_ok)
    Kokkos::abort("chimesFF/kk: built with CHIMES_SLOT_TABLES_3B, but this parameter file gives "
                  "a pair different cutoffs within one body order, so the tabulated transform "
                  "constants would not be unique");
}

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_grouped_tables()
{
  const int n = natmtyps;

  // Cost model constants, matching the CPU build_grouped.
  const double NODE_COST = 6.0;

  // Mirror helpers.  Guarantee at least length 1 so empty arrays still allocate
  // a valid device pointer (compute reads l0_beg unconditionally).
  auto copy_int = [&](typename AT::t_int_1d &d, typename AT::t_int_1d_const_um &c,
                      const std::vector<int> &h, const char *name) {
    const int len = std::max((int) h.size(), 1);
    LAMMPS_NS::MemKK::realloc_kokkos(d, name, len);
    auto hv = Kokkos::create_mirror_view(d);
    for (int m = 0; m < (int) h.size(); m++) hv[m] = h[m];
    Kokkos::deep_copy(d, hv);
    c = d;
  };
  auto copy_flt = [&](typename AT::t_kkfloat_1d &d, typename AT::t_kkfloat_1d_const_um &c,
                      const std::vector<double> &h, const char *name) {
    const int len = std::max((int) h.size(), 1);
    LAMMPS_NS::MemKK::realloc_kokkos(d, name, len);
    auto hv = Kokkos::create_mirror_view(d);
    for (int m = 0; m < (int) h.size(); m++) hv[m] = h[m];
    Kokkos::deep_copy(d, hv);
    c = d;
  };

  // Build one cluster type's tree over the leading npairs-1 powers and append it
  // to the per-level flattened arrays; returns false (leaving beg=-1) if the tree
  // is rejected by the cost model.  h_pow[d]/h_cbeg[d]/h_cend[d] hold level-d
  // nodes; h_leaf_pow/h_leaf_c hold the leaves.  flatpow[c*npairs+p] is the power
  // of runtime pair-slot p for sorted-input coefficient c; params[c] its value.
  auto build_one = [&](int npairs, int ncoeffs, const std::vector<int> &flatpow_in,
                       const std::vector<double> &params,
                       std::vector<int> *h_pow, std::vector<int> *h_cbeg,
                       std::vector<int> *h_cend, std::vector<int> &h_leaf_pow,
                       std::vector<double> &h_leaf_c, int &out_beg, int &out_end) -> void {
    const int nlevels = npairs - 1;

    // Sort coefficients lexicographically by power tuple so every subtree is a
    // contiguous run.
    std::vector<int> order(ncoeffs);
    for (int c = 0; c < ncoeffs; c++) order[c] = c;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      for (int p = 0; p < npairs; p++) {
        const int pa = flatpow_in[(size_t) a * npairs + p];
        const int pb = flatpow_in[(size_t) b * npairs + p];
        if (pa != pb) return pa < pb;
      }
      return false;
    });

    // Leaves (last pair index), in sorted order.
    std::vector<int> leaf_pow(ncoeffs);
    std::vector<double> leaf_c(ncoeffs);
    for (int c = 0; c < ncoeffs; c++) {
      leaf_pow[c] = flatpow_in[(size_t) order[c] * npairs + nlevels];
      leaf_c[c] = params[order[c]];
    }

    // Split the sorted range level by level.  level_start[d] is the CSR from
    // level d to level d+1 (or to leaves for d == nlevels-1).
    std::vector<std::vector<int>> level_pow(nlevels), level_start(nlevels);
    std::vector<std::pair<int,int>> ranges(1, std::make_pair(0, ncoeffs));

    for (int d = 0; d < nlevels; d++) {
      std::vector<std::pair<int,int>> child;
      for (size_t r = 0; r < ranges.size(); r++) {
        int c = ranges[r].first;
        while (c < ranges[r].second) {
          const int v = flatpow_in[(size_t) order[c] * npairs + d];
          int c2 = c;
          while ((c2 < ranges[r].second) &&
                 (flatpow_in[(size_t) order[c2] * npairs + d] == v)) c2++;
          level_pow[d].push_back(v);
          child.push_back(std::make_pair(c, c2));
          c = c2;
        }
      }
      if (d > 0) {
        level_start[d - 1].assign(ranges.size() + 1, 0);
        size_t node = 0, done = 0;
        for (size_t r = 0; r < ranges.size(); r++) {
          while ((node < child.size()) && (child[node].first < ranges[r].second)) {
            node++; done++;
          }
          level_start[d - 1][r + 1] = done;
        }
      }
      ranges.swap(child);
    }

    // Deepest level's children are the leaf coefficients themselves.
    level_start[nlevels - 1].assign(ranges.size() + 1, 0);
    for (size_t r = 0; r < ranges.size(); r++)
      level_start[nlevels - 1][r] = ranges[r].first;
    level_start[nlevels - 1][ranges.size()] = ncoeffs;

    // Cost model: keep the tree only when it clearly beats the flat loop.
    const double flat_cost = (double) ncoeffs * (npairs * npairs + 3);
    double grouped_cost = 4.0 * ncoeffs;
    for (int d = nlevels - 1; d >= 0; d--) {
      const double nacc = nlevels - d + 1;
      grouped_cost += (double) level_pow[d].size() * (2.0 * nacc + NODE_COST);
    }
    if (grouped_cost * 1.25 > flat_cost) return;     // leave flat, beg stays -1

    // Emit deepest-first so each level points at absolute child ranges: leaves
    // first, then level nlevels-1 ... level 0.
    std::vector<int> base(nlevels);
    const int leaf_base = (int) h_leaf_pow.size();
    for (int c = 0; c < ncoeffs; c++) {
      h_leaf_pow.push_back(leaf_pow[c]);
      h_leaf_c.push_back(leaf_c[c]);
    }
    for (int d = nlevels - 1; d >= 0; d--) {
      const int child_base = (d == nlevels - 1) ? leaf_base : base[d + 1];
      base[d] = (int) h_pow[d].size();
      const int nd = (int) level_pow[d].size();
      for (int r = 0; r < nd; r++) {
        h_pow[d].push_back(level_pow[d][r]);
        h_cbeg[d].push_back(child_base + level_start[d][r]);
        h_cend[d].push_back(child_base + level_start[d][r + 1]);
      }
    }
    out_beg = base[0];
    out_end = base[0] + (int) level_pow[0].size();
  };

  // ---- 3-body: two group levels (ij, ik) over a leaf (jk) ----
  {
    const int npairs = 3;
    const int ntypes3 = n * n * n;
    std::vector<int> h_l0_beg(ntypes3, -1), h_l0_end(ntypes3, 0);
    std::vector<int> h_pow[2], h_cbeg[2], h_cend[2];
    std::vector<int> h_leaf_pow;
    std::vector<double> h_leaf_c;

    if (poly_orders[1] > 0) {
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          for (int k = 0; k < n; k++) {
            const int type_idx = (i * n + j) * n + k;
            const int tripidx = atom_int_trip_map[type_idx];
            if (tripidx < 0) continue;
            const int ncoeffs = ncoeffs_3b[tripidx];
            if (ncoeffs <= 0) continue;

            const std::vector<int> &map = pair_int_trip_map[type_idx];
            std::vector<int> flatpow((size_t) ncoeffs * npairs);
            std::vector<double> params(ncoeffs);
            for (int c = 0; c < ncoeffs; c++) {
              for (int p = 0; p < npairs; p++)
                flatpow[(size_t) c * npairs + p] = chimes_3b_powers[tripidx][c][map[p]];
              params[c] = chimes_3b_params[tripidx][c];
            }
            build_one(npairs, ncoeffs, flatpow, params, h_pow, h_cbeg, h_cend,
                      h_leaf_pow, h_leaf_c, h_l0_beg[type_idx], h_l0_end[type_idx]);
          }
    }

    copy_int(d_g3_l0_beg, c_g3_l0_beg, h_l0_beg, "chimes:g3_l0_beg");
    copy_int(d_g3_l0_end, c_g3_l0_end, h_l0_end, "chimes:g3_l0_end");
    copy_int(d_g3_l0_pow, c_g3_l0_pow, h_pow[0], "chimes:g3_l0_pow");
    copy_int(d_g3_l0_cbeg, c_g3_l0_cbeg, h_cbeg[0], "chimes:g3_l0_cbeg");
    copy_int(d_g3_l0_cend, c_g3_l0_cend, h_cend[0], "chimes:g3_l0_cend");
    copy_int(d_g3_l1_pow, c_g3_l1_pow, h_pow[1], "chimes:g3_l1_pow");
    copy_int(d_g3_l1_cbeg, c_g3_l1_cbeg, h_cbeg[1], "chimes:g3_l1_cbeg");
    copy_int(d_g3_l1_cend, c_g3_l1_cend, h_cend[1], "chimes:g3_l1_cend");
    copy_int(d_g3_leaf_pow, c_g3_leaf_pow, h_leaf_pow, "chimes:g3_leaf_pow");
    copy_flt(d_g3_leaf_c, c_g3_leaf_c, h_leaf_c, "chimes:g3_leaf_c");
  }

  // ---- Dense 3-body table with the pair permutation baked in ----
  //
  // For each packed atom-type index, scatter the sparse coefficients of its
  // triplet type into a dense dim^3 cube indexed by the powers of (ij, ik, jk) in
  // *runtime* pair order.  Because the permutation is applied here, the device
  // evaluator can subscript Tn_ij/Tn_ik/Tn_jk directly instead of going through a
  // run-time pointer table -- which is what allows those arrays to be promoted out
  // of scratch memory.  Memory cost is ntypes3 * dim^3 doubles, which for a
  // 4-element model at order 8 is 64 * 729 * 8 B = 373 kB.
  if (poly_orders[1] > 0) {
    // ChIMES numbers the Chebyshev powers of an order-N expansion 0 .. N-1, so the
    // cube only needs to span the largest power that actually appears.  Scan for it
    // rather than assuming poly_orders[1]+1: for the published TATB model that is
    // 8 instead of 9, which cuts the evaluator's fully unrolled triple loop from
    // 729 to 512 iterations (-30%) and the table from 373 kB to 262 kB.
    int maxpow = 0;
    for (int t = 0; t < (int) chimes_3b_powers.size(); t++)
      for (int c = 0; c < (int) chimes_3b_powers[t].size(); c++)
        for (int p = 0; p < (int) chimes_3b_powers[t][c].size(); p++)
          if (chimes_3b_powers[t][c][p] > maxpow) maxpow = chimes_3b_powers[t][c][p];

    // Clamp to [2, poly_orders[1]+1]: the templated evaluator is instantiated for
    // widths 2..MAX_3B_POLY, and a degenerate model with only a constant term must
    // still land on a supported instantiation.
    int dim = maxpow + 1;
    if (dim > poly_orders[1] + 1) dim = poly_orders[1] + 1;
    if (dim < 2) dim = 2;
    const int ntypes3 = n * n * n;
    const size_t cube = (size_t) dim * dim * dim;

    std::vector<double> h_dense((size_t) ntypes3 * cube, 0.0);

    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++) {
          const int type_idx = (i * n + j) * n + k;
          const int tripidx = atom_int_trip_map[type_idx];
          if (tripidx < 0) continue;

          const std::vector<int> &map = pair_int_trip_map[type_idx];
          const int ncoeffs = ncoeffs_3b[tripidx];

          for (int c = 0; c < ncoeffs; c++) {
            // Powers of the three runtime pair slots for this coefficient.
            const int q_ij = chimes_3b_powers[tripidx][c][map[0]];
            const int q_ik = chimes_3b_powers[tripidx][c][map[1]];
            const int q_jk = chimes_3b_powers[tripidx][c][map[2]];

            if ((q_ij >= dim) || (q_ik >= dim) || (q_jk >= dim)) continue;   // defensive

            const size_t off = ((size_t) q_ij * dim + q_ik) * dim + q_jk;
            h_dense[(size_t) type_idx * cube + off] += chimes_3b_params[tripidx][c];
          }
        }

    LAMMPS_NS::MemKK::realloc_kokkos(d_dense3_params, "chimes:dense3_params", ntypes3, cube);
    auto h_view = Kokkos::create_mirror_view(d_dense3_params);
    for (int t = 0; t < ntypes3; t++)
      for (size_t q = 0; q < cube; q++)
        h_view(t, q) = h_dense[(size_t) t * cube + q];
    Kokkos::deep_copy(d_dense3_params, h_view);
    c_dense3_params = d_dense3_params;
    dense3_dim = dim;

    // Rewrite each innermost (jk) row as a plain polynomial in the transformed
    // coordinate, so the evaluator can take that sum by Horner's rule and the jk
    // basis arrays need not be materialized at all.  The row is a Chebyshev
    // series, sum_p a_p T_p(x); applying the fixed integer matrix of monomial
    // coefficients of T_p turns it into sum_k r_k x^k.
    //
    // Exact in real arithmetic, so the potential is unchanged and the forces are
    // still exactly its gradient.  What it costs is conditioning: the rewritten
    // coefficients alternate in sign and grow, and the growth is roughly how much
    // of the working precision goes to cancellation.  Accept only if every row
    // stays within mono_max_growth, which "pair_style chimesFF exact yes" sets to
    // zero -- the evaluator is picked at compile time, so this is all or nothing.

    std::vector<double> M((size_t) dim * dim, 0.0);

    M[0] = 1.0;
    if (dim > 1) M[1 * dim + 1] = 1.0;

    for (int pp = 2; pp < dim; pp++) {
      for (int k = 1; k < dim; k++)
        M[(size_t) pp * dim + k] = 2.0 * M[(size_t) (pp - 1) * dim + k - 1];

      for (int k = 0; k < dim; k++) M[(size_t) pp * dim + k] -= M[(size_t) (pp - 2) * dim + k];
    }

    std::vector<double> h_mono((size_t) ntypes3 * cube, 0.0);

    double amp_num = 0.0, amp_den = 0.0;

    for (int t = 0; t < ntypes3; t++)
      for (int a = 0; a < dim; a++)
        for (int b = 0; b < dim; b++) {
          const size_t row = ((size_t) t * cube) + ((size_t) a * dim + b) * dim;

          for (int p = 0; p < dim; p++) {
            const double v = h_dense[row + p];

            if (v == 0.0) continue;

            amp_den += fabs(v);

            for (int k = 0; k <= p; k++) h_mono[row + k] += v * M[(size_t) p * dim + k];
          }

          for (int k = 0; k < dim; k++) amp_num += fabs(h_mono[row + k]);
        }

    // Same gate the host uses, and the same member, so "pair_style chimesFF
    // exact yes" (which sets mono_max_growth to zero) reaches the device path too.
    // With single-precision device arithmetic (KOKKOS_PREC mixed or single) the
    // growth is paid against a 2^-24 unit round-off rather than 2^-53: the
    // TATB model (growth near 1000) then loses a factor of 25 in force accuracy
    // (|dF|/|F| up to 2e-3), so the device path takes the rewrite only for well
    // conditioned models there.
    const double max_growth = (sizeof(KK_FLOAT) < sizeof(double)) ?
      std::min(mono_max_growth, CHIMES_MONO_MAX_GROWTH_SP) : mono_max_growth;
    dense3_mono_ok = (max_growth > 0.0) && (amp_num <= max_growth * amp_den);

    if (dense3_mono_ok) {
      LAMMPS_NS::MemKK::realloc_kokkos(d_dense3_mono, "chimes:dense3_mono", ntypes3, cube);
      auto h_mview = Kokkos::create_mirror_view(d_dense3_mono);
      for (int t = 0; t < ntypes3; t++)
        for (size_t q = 0; q < cube; q++)
          h_mview(t, q) = h_mono[(size_t) t * cube + q];
      Kokkos::deep_copy(d_dense3_mono, h_mview);
      c_dense3_mono = d_dense3_mono;
    }

    // The same rewrite applied to the ik axis of the jk-rewritten cube, for the
    // team kernel's stage 2, which then needs no Chebyshev values of the k
    // slot at all.  Its growth is that of both rewrites together.
    {
      std::vector<double> h_mono2((size_t) ntypes3 * cube, 0.0);
      double amp2_num = 0.0;

      for (int t = 0; t < ntypes3; t++)
        for (int a = 0; a < dim; a++)
          for (int c = 0; c < dim; c++) {
            const size_t col = ((size_t) t * cube) + (size_t) a * dim * dim + c;

            for (int p = 0; p < dim; p++) {
              const double v = h_mono[col + (size_t) p * dim];

              if (v == 0.0) continue;

              for (int k = 0; k <= p; k++) h_mono2[col + (size_t) k * dim] += v * M[(size_t) p * dim + k];
            }

            for (int k = 0; k < dim; k++) amp2_num += fabs(h_mono2[col + (size_t) k * dim]);
          }

      dense3_mono2_ok = (max_growth > 0.0) && (amp2_num <= max_growth * amp_den);

      if (dense3_mono2_ok) {
        LAMMPS_NS::MemKK::realloc_kokkos(d_dense3_mono2, "chimes:dense3_mono2", ntypes3, cube);
        auto h_m2view = Kokkos::create_mirror_view(d_dense3_mono2);
        for (int t = 0; t < ntypes3; t++)
          for (size_t q = 0; q < cube; q++)
            h_m2view(t, q) = h_mono2[(size_t) t * cube + q];
        Kokkos::deep_copy(d_dense3_mono2, h_m2view);
        c_dense3_mono2 = d_dense3_mono2;
      }
    }

    // The Horner evaluator is selected at compile time, so it cannot fall back
    // per cluster type; if the rewrite was refused there is nothing for it to
    // read.  Say so rather than reading an unbound View.
    if (use_horner_3B && !dense3_mono_ok)
      Kokkos::abort("chimesFF/kk: built with CHIMES_HORNER_3B, but the coefficient "
                    "rewrite was refused (exact yes, or coefficient growth over the limit)");
  }

  // ---- Sparse 4-body coefficients with the pair permutation baked in ----
  //
  // One contiguous run per packed atom-type index, holding that type's non-zero
  // coefficients with the six powers already reordered into runtime pair order.
  // This removes the per-coefficient 2D power lookup through pair_int_quad_map
  // that poly_4B performs (see the declaration for why this stays sparse rather
  // than becoming a dense cube like the 3-body table).
  if (poly_orders[2] > 0) {
    const int ntypes4 = n * n * n * n;

    std::vector<int> h_beg(ntypes4, -1), h_end(ntypes4, 0);
    std::vector<int> h_pow;      // flattened [slot*6 + p]
    std::vector<double> h_c;

    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++)
          for (int l = 0; l < n; l++) {
            const int type_idx = ((i * n + j) * n + k) * n + l;
            const int quadidx = atom_int_quad_map[type_idx];
            if (quadidx < 0) continue;

            const std::vector<int> &map = pair_int_quad_map[type_idx];
            const int ncoeffs = ncoeffs_4b[quadidx];

            const int beg = (int) h_c.size();

            for (int c = 0; c < ncoeffs; c++) {
              const double coeff = chimes_4b_params[quadidx][c];
              if (coeff == 0.0) continue;         // keep only the non-zeros

              for (int p = 0; p < 6; p++)
                h_pow.push_back(chimes_4b_powers[quadidx][c][map[p]]);
              h_c.push_back(coeff);
            }

            h_beg[type_idx] = beg;
            h_end[type_idx] = (int) h_c.size();
          }

    const int nslots = std::max((int) h_c.size(), 1);

    copy_int(d_perm4_beg, c_perm4_beg, h_beg, "chimes:perm4_beg");
    copy_int(d_perm4_end, c_perm4_end, h_end, "chimes:perm4_end");

    LAMMPS_NS::MemKK::realloc_kokkos(d_perm4_pow, "chimes:perm4_pow", nslots, 6);
    auto h_pv = Kokkos::create_mirror_view(d_perm4_pow);
    for (int t = 0; t < (int) h_c.size(); t++)
      for (int p = 0; p < 6; p++) h_pv(t, p) = h_pow[(size_t) t * 6 + p];
    Kokkos::deep_copy(d_perm4_pow, h_pv);
    c_perm4_pow = d_perm4_pow;

    copy_flt(d_perm4_c, c_perm4_c, h_c, "chimes:perm4_c");

    perm4_built = true;
  }

  // ---- 4-body: five group levels (ij, ik, il, jk, jl) over a leaf (kl) ----
  {
    const int npairs = 6;
    const int ntypes4 = n * n * n * n;
    std::vector<int> h_l0_beg(ntypes4, -1), h_l0_end(ntypes4, 0);
    std::vector<int> h_pow[5], h_cbeg[5], h_cend[5];
    std::vector<int> h_leaf_pow;
    std::vector<double> h_leaf_c;

    if (poly_orders[2] > 0) {
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
          for (int k = 0; k < n; k++)
            for (int l = 0; l < n; l++) {
              const int type_idx = ((i * n + j) * n + k) * n + l;
              const int quadidx = atom_int_quad_map[type_idx];
              if (quadidx < 0) continue;
              const int ncoeffs = ncoeffs_4b[quadidx];
              if (ncoeffs <= 0) continue;

              const std::vector<int> &map = pair_int_quad_map[type_idx];
              std::vector<int> flatpow((size_t) ncoeffs * npairs);
              std::vector<double> params(ncoeffs);
              for (int c = 0; c < ncoeffs; c++) {
                for (int p = 0; p < npairs; p++)
                  flatpow[(size_t) c * npairs + p] = chimes_4b_powers[quadidx][c][map[p]];
                params[c] = chimes_4b_params[quadidx][c];
              }
              build_one(npairs, ncoeffs, flatpow, params, h_pow, h_cbeg, h_cend,
                        h_leaf_pow, h_leaf_c, h_l0_beg[type_idx], h_l0_end[type_idx]);
            }
    }

    copy_int(d_g4_l0_beg, c_g4_l0_beg, h_l0_beg, "chimes:g4_l0_beg");
    copy_int(d_g4_l0_end, c_g4_l0_end, h_l0_end, "chimes:g4_l0_end");
    copy_int(d_g4_l0_pow, c_g4_l0_pow, h_pow[0], "chimes:g4_l0_pow");
    copy_int(d_g4_l0_cbeg, c_g4_l0_cbeg, h_cbeg[0], "chimes:g4_l0_cbeg");
    copy_int(d_g4_l0_cend, c_g4_l0_cend, h_cend[0], "chimes:g4_l0_cend");
    copy_int(d_g4_l1_pow, c_g4_l1_pow, h_pow[1], "chimes:g4_l1_pow");
    copy_int(d_g4_l1_cbeg, c_g4_l1_cbeg, h_cbeg[1], "chimes:g4_l1_cbeg");
    copy_int(d_g4_l1_cend, c_g4_l1_cend, h_cend[1], "chimes:g4_l1_cend");
    copy_int(d_g4_l2_pow, c_g4_l2_pow, h_pow[2], "chimes:g4_l2_pow");
    copy_int(d_g4_l2_cbeg, c_g4_l2_cbeg, h_cbeg[2], "chimes:g4_l2_cbeg");
    copy_int(d_g4_l2_cend, c_g4_l2_cend, h_cend[2], "chimes:g4_l2_cend");
    copy_int(d_g4_l3_pow, c_g4_l3_pow, h_pow[3], "chimes:g4_l3_pow");
    copy_int(d_g4_l3_cbeg, c_g4_l3_cbeg, h_cbeg[3], "chimes:g4_l3_cbeg");
    copy_int(d_g4_l3_cend, c_g4_l3_cend, h_cend[3], "chimes:g4_l3_cend");
    copy_int(d_g4_l4_pow, c_g4_l4_pow, h_pow[4], "chimes:g4_l4_pow");
    copy_int(d_g4_l4_cbeg, c_g4_l4_cbeg, h_cbeg[4], "chimes:g4_l4_cbeg");
    copy_int(d_g4_l4_cend, c_g4_l4_cend, h_cend[4], "chimes:g4_l4_cend");
    copy_int(d_g4_leaf_pow, c_g4_leaf_pow, h_leaf_pow, "chimes:g4_leaf_pow");
    copy_flt(d_g4_leaf_c, c_g4_leaf_c, h_leaf_c, "chimes:g4_leaf_c");
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::set_polys_out_of_range(KK_FLOAT* Tn, KK_FLOAT* Tnd, KK_FLOAT dx, KK_FLOAT x, int poly_order, KK_FLOAT inner_cutoff, KK_FLOAT exprlen, KK_FLOAT dx_dr) const
{
  //  Sets the value of the Chebyshev polynomials (Tn) and their derivatives (Tnd) when dx is < inner_cutoff.
  //  Tnd is the derivative with respect to the interatomic distance, not the transformed distance (x).
  //
  //  The derivative Tnd is continuously set to zero inside the cutoff.
  //  The exponential smoothing distance is set to ChimesFF::inner_smooth_distance.
  //  x, exprlen, and dx_dr are evaluated at the inner cutoff.
  //
  //  dx is the pair distance, which is assumed to be less than inner_cutoff.
  Tn[0] = 1.0;
  Tn[1] = x;

  // Start the derivative setup. Set the first two 1st-kind Cheby's equal to the first two of the 2nd-kind

  Tnd[0] = 1.0;
  Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;

  // Use recursion to set up the higher n-value Tn and Tnd's
  for (int i = 2; i <= poly_order; i++) {
    Tn[i] = static_cast<KK_FLOAT>(2.0) * x * Tn[i-1] - Tn[i-2];
    Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
  }

  // Now multiply by n to convert Tnd's to actual derivatives of Tn

  for (int i = poly_order; i >= 1; i--)
    Tnd[i] = i * dx_dr * Tnd[i-1];

  Tnd[0] = 0.0;

  // Exponential damping of the derivative.
  const KK_FLOAT damp_fac = exp((dx-inner_cutoff) / smooth_kk);

  // Correct Tn outside of the range using the damping factor.
  for (int i = 0 ; i <= poly_order ; i++) {
    Tn[i] += smooth_kk * (damp_fac-static_cast<KK_FLOAT>(1.0))  * Tnd[i];
    Tnd[i] *= damp_fac;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT chimesFFKokkos<DeviceType>::dr2_3B(const KK_FLOAT *dr2, int i, int j, int k, int l) const
{
  // Access the dr2 distance tensor for a 3 body interaction

  return(dr2[i*CHDIM*3*CHDIM + j*3*CHDIM + k*CHDIM + l]);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT chimesFFKokkos<DeviceType>::dr2_4B(const KK_FLOAT *dr2, int i, int j, int k, int l) const
{
  // Access the dr2 distance tensor for a 4 body interaction

  return(dr2[i*CHDIM*6*CHDIM + j*6*CHDIM + k*CHDIM + l]);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::init_distance_tensor(KK_FLOAT *dr2, const KK_FLOAT* dr, int npairs) const
{
  for (int i = 0; i < npairs; i++ )
    for (int j = 0; j < CHDIM; j++ )
      for (int k = 0; k < npairs; k++ )
        for (int l = 0; l < CHDIM; l++ )
          dr2[i* CHDIM * npairs * CHDIM + j * npairs * CHDIM + k * CHDIM + l] = dr[i*CHDIM+j] * dr[k*CHDIM+l];
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_1B(const int typ_idx, KK_FLOAT & energy ) const
{
  // Compute 1b (input: a single atom type index... outputs (updates) energy

  energy += c_energy_offsets[typ_idx];
}

/* ---------------------------------------------------------------------- */

// Overload for calls from LAMMPS

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_2B(const KK_FLOAT dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const
{
  KK_FLOAT dummy_force_scalar;
  compute_2B(dx, dr, typ_idxs, force, stress, energy, dummy_force_scalar);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_2B(const KK_FLOAT dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT& force_scalar) const
{
  // Compute 2b (input: 2 atoms or distances, corresponding types... outputs (updates) force, acceleration, energy, stress
  //
  // Input parameters:
  //
  // dx: Scalar (pair distance)
  // dr: 1d-Array (pair distance: [x, y, and z-component])
  // Force: [natoms in interaction set][x,y, and z-component] *note
  // Stress [sxx, sxy, sxz, syy, syz, szz]  *note
  // Energy: Scalar; energy for interaction set
  // Tmp: Temporary storage for calculation.

  // Assumes atom indices start from zero
  // Assumes distances are atom_2 - atom_1
  //
  // *note: force is a packed array of coordinates.

  // Factored the Chebyshev polynomial and its derivatives from the cutoff function. (LEF 3/11/26)

  KK_FLOAT fcut;
  KK_FLOAT fcutderiv;

  // Use references for readability

  KK_FLOAT Tn[MAX_2B_POLY];
  KK_FLOAT Tnd[MAX_2B_POLY];

  const int pair_idx = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);

  // The 2-body list is a skin-padded superset (rebuilt only at reneighbor), so
  // apply the exact cutoff here.
  if (dx >= c_chimes_2b_cutoff(pair_idx,1)) return;

  set_cheby_polys(Tn, Tnd, dx, c_morse_var[pair_idx], c_chimes_2b_cutoff(pair_idx,0), c_chimes_2b_cutoff(pair_idx,1), d_poly_orders[0]);

  get_fcut(dx, c_chimes_2b_cutoff(pair_idx,1), fcut, fcutderiv);

  KK_FLOAT poly, dpoly_dx;

  poly_2B(poly, dpoly_dx, c_ncoeffs_2b[pair_idx], pair_idx, Tn, Tnd);

  if (eflag)
    energy += poly * fcut;

  force_scalar = (fcut * dpoly_dx + fcutderiv * poly) / dx;

  force[0] += force_scalar * dr[0];
  force[1] += force_scalar * dr[1];
  force[2] += force_scalar * dr[2];

  force[CHDIM+0] -= force_scalar * dr[0];
  force[CHDIM+1] -= force_scalar * dr[1];
  force[CHDIM+2] -= force_scalar * dr[2];

  // xx xy xz yy yz zz
  // 0  1  2  3  4  5

  // xx xy xz yx yy yz zx zy zz
  // 0  1  2  3  4  5  6  7  8
  // *           *           *

  if (vflag) {
    stress[0] -= force_scalar * dr[0] * dr[0]; // xx tensor component
    stress[1] -= force_scalar * dr[0] * dr[1]; // xy tensor component
    stress[2] -= force_scalar * dr[0] * dr[2]; // xz tensor component
    stress[3] -= force_scalar * dr[1] * dr[1]; // yy tensor component
    stress[4] -= force_scalar * dr[1] * dr[2]; // yz tensor component
    stress[5] -= force_scalar * dr[2] * dr[2]; // zz tensor component
  }

  KK_FLOAT E_penalty = 0.0;
  get_penalty(dx, pair_idx, E_penalty, force_scalar);

  if (E_penalty > static_cast<KK_FLOAT>(0.0) )
  {
    if (eflag)
      energy += E_penalty;

    force_scalar /= dx;

    // Note: force_scalar is negative (LEF) 7/30/21

    force[0] += force_scalar * dr[0];
    force[1] += force_scalar * dr[1];
    force[2] += force_scalar * dr[2];

    force[CHDIM+0] -= force_scalar * dr[0];
    force[CHDIM+1] -= force_scalar * dr[1];
    force[CHDIM+2] -= force_scalar * dr[2];

    // Update stress according to penalty force. (LEF) 07/30/21

    if (vflag) {
      stress[0] -= force_scalar * dr[0] * dr[0]; // xx tensor component
      stress[1] -= force_scalar * dr[0] * dr[1]; // xy tensor component
      stress[2] -= force_scalar * dr[0] * dr[2]; // xz tensor component
      stress[3] -= force_scalar * dr[1] * dr[1]; // yy tensor component
      stress[4] -= force_scalar * dr[1] * dr[2]; // yz tensor component
      stress[5] -= force_scalar * dr[2] * dr[2]; // zz tensor component
    }
  }
}

/* ---------------------------------------------------------------------- */

// Overload for calls from LAMMPS

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_3B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const
{
  KK_FLOAT dummy_force_scalar[3];
  compute_3B(dx, dr, typ_idxs, force, stress, energy, dummy_force_scalar);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_3B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT* force_scalar) const
{
  // Compute 3b (input: 3 atoms or distances, corresponding types... outputs (updates) force, acceleration, energy, stress
  //
  // Input parameters:
  //
  // dx_ij: Scalar (pair distance)
  // dr_ij: 1d-Array (pair distance: [x, y, and z-component])
  // Force: [natoms in interaction set][x,y, and z-component] *note
  // Stress [sxx, sxy, sxz, syy, syz, szz]
  // Energy: Scalar; energy for interaction set
  // Tmp: Temporary storage for 3-body interactions.

  // Assumes atom indices start from zero
  // Assumes distances are atom_2 - atom_1
  //
  // *note: force and dr are packed vectors of coordinates.

  // Factored the Chebyshev polynomial and its derivatives from the cutoff function. (LEF 3/11/26)

  constexpr int natoms = 3;                   // Number of atoms in an interaction set
  constexpr int npairs = natoms*(natoms-1)/2; // Number of pairs in an interaction set

  // The ij axis is only materialized on backends that do not stream it: when
  // use_streamed_3B is true, poly_3B_dense_streamed regenerates it from its
  // Chebyshev recurrence, which is what takes the HIP scratch frame below the
  // all-arrays version's.  Declaring it unconditionally is harmless -- the
  // streamed branch never writes it, so the compiler drops it.
  KK_FLOAT Tn_ij[MAX_3B_POLY];
  KK_FLOAT Tnd_ij[MAX_3B_POLY];
  KK_FLOAT Tn_ik[MAX_3B_POLY];
  KK_FLOAT Tnd_ik[MAX_3B_POLY];
  KK_FLOAT Tn_jk[MAX_3B_POLY];
  KK_FLOAT Tnd_jk[MAX_3B_POLY];

  // Avoid allocating vector quantities.  Heap memory allocation is slow on the GPU.
  // fixed-length C arrays are allocated on the stack

  KK_FLOAT fcut[npairs];
  KK_FLOAT fcutderiv[npairs];
  KK_FLOAT deriv[npairs];

  const int type_idx = typ_idxs[0]*natmtyps*natmtyps + typ_idxs[1]*natmtyps + typ_idxs[2];
  const int tripidx = c_atom_int_trip_map[type_idx];

  // The many-body list is a skin-padded superset (rebuilt only at reneighbor),
  // so apply the exact cutoffs here.  Any pair beyond its cutoff makes the whole
  // triplet contribute nothing.
  const KK_FLOAT cutoff_00 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,0),0);
  const KK_FLOAT cutoff_0 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,0),1);

  if (dx[0] >= cutoff_0) return; // ij

  const KK_FLOAT cutoff_01 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,1),0);
  const KK_FLOAT cutoff_1 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,1),1);

  if (dx[1] >= cutoff_1) return; // ik

  const KK_FLOAT cutoff_02 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,2),0);
  const KK_FLOAT cutoff_2 = c_chimes_3b_cutoff(tripidx,c_pair_int_trip_map(type_idx,2),1);

  if (dx[2] >= cutoff_2) return; // jk

 const int pair_type_1 = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);
 const int pair_type_2 = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[2]);
 const int pair_type_3 = c_atom_int_pair_map(typ_idxs[1]*natmtyps + typ_idxs[2]);
 const int order = d_poly_orders[1];

  // At this point, all distances are within allowed ranges. We can now proceed to the force/stress/energy calculation

#if USE_DISTANCE_TENSOR
  // Tensor product of displacement vectors

  KK_FLOAT dr2[CHDIM*CHDIM*npairs*npairs];
  if (vflag)
    init_distance_tensor(dr2, dr, npairs);
#endif

  // Set up the polynomials.
  //
  // CHIMES_PERM3 evaluates the whole 3-body term -- Chebyshev fill and polynomial
  // sum -- with the polynomial order fixed at compile time, over the
  // permutation-baked dense coefficient cube.
  //
  // Two evaluators, selected at compile time by use_streamed_3B (see the header):
  // on HIP the outermost (ij) axis is streamed from its recurrence rather than
  // stored, trading arithmetic for a smaller scratch frame on gfx942; on CUDA all
  // six arrays stay materialized, which is slightly faster there because they fit
  // without spilling.  Both give bitwise-identical results.  The unused branch is
  // discarded by `if constexpr`, so only one evaluator is compiled into the kernel
  // -- which matters: a second evaluator in this kernel enlarges its scratch frame.
#define CHIMES_PERM3(N)                                                                        \
  do {                                                                                         \
    if constexpr (use_horner_3B) {                                                             \
      const ChebyAxis ax_ij =                                                                  \
        init_cheby_axis(dx[0], c_morse_var[pair_type_1], cutoff_00, cutoff_0);                 \
      const ChebyAxis ax_jk =                                                                  \
        init_cheby_axis(dx[2], c_morse_var[pair_type_3], cutoff_02, cutoff_2);                 \
      set_cheby_polys<N>(Tn_ik, Tnd_ik, dx[1], c_morse_var[pair_type_2], cutoff_01, cutoff_1); \
      get_fcut(dx[0], cutoff_0, fcut[0], fcutderiv[0]);                                        \
      get_fcut(dx[1], cutoff_1, fcut[1], fcutderiv[1]);                                        \
      get_fcut(dx[2], cutoff_2, fcut[2], fcutderiv[2]);                                        \
      poly_3B_dense_horner<N>(poly, dpoly_dx, type_idx, ax_ij, ax_jk, Tn_ik, Tnd_ik);          \
    } else if constexpr (use_slot_tables_3B) {                                                  \
      /* Streamed, but with the Morse transform constants read from the slot    */             \
      /* table instead of re-derived: two of three exp() per pair go away.      */             \
      const ChebyAxis ax_ij =                                                                  \
        init_cheby_axis_slot(dx[0], pair_type_1 * 3 + 1, cutoff_00);                           \
      set_cheby_polys_slot<N>(Tn_ik, Tnd_ik, dx[1], pair_type_2 * 3 + 1, cutoff_01);           \
      set_cheby_polys_slot<N>(Tn_jk, Tnd_jk, dx[2], pair_type_3 * 3 + 1, cutoff_02);           \
      get_fcut(dx[0], cutoff_0, fcut[0], fcutderiv[0]);                                        \
      get_fcut(dx[1], cutoff_1, fcut[1], fcutderiv[1]);                                        \
      get_fcut(dx[2], cutoff_2, fcut[2], fcutderiv[2]);                                        \
      poly_3B_dense_streamed<N>(poly, dpoly_dx, type_idx,                                      \
                                ax_ij, Tn_ik, Tnd_ik, Tn_jk, Tnd_jk);                          \
    } else if constexpr (use_streamed_3B) {                                                    \
      const ChebyAxis ax_ij =                                                                  \
        init_cheby_axis(dx[0], c_morse_var[pair_type_1], cutoff_00, cutoff_0);                 \
      set_cheby_polys<N>(Tn_ik, Tnd_ik, dx[1], c_morse_var[pair_type_2], cutoff_01, cutoff_1); \
      set_cheby_polys<N>(Tn_jk, Tnd_jk, dx[2], c_morse_var[pair_type_3], cutoff_02, cutoff_2); \
      get_fcut(dx[0], cutoff_0, fcut[0], fcutderiv[0]);                                        \
      get_fcut(dx[1], cutoff_1, fcut[1], fcutderiv[1]);                                        \
      get_fcut(dx[2], cutoff_2, fcut[2], fcutderiv[2]);                                        \
      poly_3B_dense_streamed<N>(poly, dpoly_dx, type_idx,                                      \
                                ax_ij, Tn_ik, Tnd_ik, Tn_jk, Tnd_jk);                          \
    } else {                                                                                   \
      set_cheby_polys<N>(Tn_ij, Tnd_ij, dx[0], c_morse_var[pair_type_1], cutoff_00, cutoff_0); \
      set_cheby_polys<N>(Tn_ik, Tnd_ik, dx[1], c_morse_var[pair_type_2], cutoff_01, cutoff_1); \
      set_cheby_polys<N>(Tn_jk, Tnd_jk, dx[2], c_morse_var[pair_type_3], cutoff_02, cutoff_2); \
      get_fcut(dx[0], cutoff_0, fcut[0], fcutderiv[0]);                                        \
      get_fcut(dx[1], cutoff_1, fcut[1], fcutderiv[1]);                                        \
      get_fcut(dx[2], cutoff_2, fcut[2], fcutderiv[2]);                                        \
      poly_3B_dense_permuted<N>(poly, dpoly_dx, type_idx,                                      \
                                Tn_ij, Tn_ik, Tn_jk, Tnd_ij, Tnd_ik, Tnd_jk);                  \
    }                                                                                          \
  } while (0)

  KK_FLOAT poly, dpoly_dx[npairs];

  // The dense cube spans dense3_dim powers per pair (see build_grouped_tables: the
  // largest power actually present, which is normally poly_orders[1] rather than
  // poly_orders[1]+1).  Instantiate the evaluator for that width, not the nominal
  // order, so the unrolled loop does not run over a plane of structural zeros.
  bool done_3b = false;
  if ((dense3_dim >= 1) && (dense3_dim <= order + 1)) {
    done_3b = true;
    switch (dense3_dim - 1) {
      case 1: CHIMES_PERM3(1); break;
      case 2: CHIMES_PERM3(2); break;
      case 3: CHIMES_PERM3(3); break;
      case 4: CHIMES_PERM3(4); break;
      case 5: CHIMES_PERM3(5); break;
      case 6: CHIMES_PERM3(6); break;
      case 7: CHIMES_PERM3(7); break;
      case 8: CHIMES_PERM3(8); break;
      default: done_3b = false;
    }
  }
#undef CHIMES_PERM3

  if (!done_3b) {
    // Unreachable for supported models: the switch above covers every order the
    // Tn/Tnd arrays can hold (1 .. MAX_3B_POLY-1).  Do not reinstate a run-time
    // fallback here -- compiling a second evaluator into this kernel enlarges its
    // scratch frame and measurably slows the common path on MI300A.
    Kokkos::abort("chimesFF/kk: unsupported 3-body polynomial order; "
                  "increase MAX_3B_POLY in src/KOKKOS/chimesFF_kokkos.h");
  }

  const KK_FLOAT fcut_all = fcut[0] * fcut[1] * fcut[2];

  if (eflag)
    energy += poly * fcut_all;

  force_scalar[0] = (fcut_all * dpoly_dx[0] + fcutderiv[0] * fcut[1] * fcut[2] * poly) / dx[0];
  force_scalar[1] = (fcut_all * dpoly_dx[1] + fcutderiv[1] * fcut[0] * fcut[2] * poly) / dx[1];
  force_scalar[2] = (fcut_all * dpoly_dx[2] + fcutderiv[2] * fcut[0] * fcut[1] * poly) / dx[2];

  const KK_FLOAT &fscalar_0 = force_scalar[0];
  const KK_FLOAT &fscalar_1 = force_scalar[1];
  const KK_FLOAT &fscalar_2 = force_scalar[2];

  // Accumulate forces/stresses on/from the ij pair

  force[0] += fscalar_0 * dr[0];
  force[1] += fscalar_0 * dr[1];
  force[2] += fscalar_0 * dr[2];

  force[CHDIM+0] -= fscalar_0 * dr[0];
  force[CHDIM+1] -= fscalar_0 * dr[1];
  force[CHDIM+2] -= fscalar_0 * dr[2];

  // dr2_3B looks like a function call, but the optimizer should remove it entirely
  if (vflag) {
#if USE_DISTANCE_TENSOR
    // New stress code

    stress[0] -= fscalar_0 * dr2_3B(dr2,0,0,0,0); // xx tensor component
    stress[1] -= fscalar_0 * dr2_3B(dr2,0,0,0,1); // xy tensor component
    stress[2] -= fscalar_0 * dr2_3B(dr2,0,0,0,2); // xz tensor component
    stress[3] -= fscalar_0 * dr2_3B(dr2,0,1,0,1); // yy tensor component
    stress[4] -= fscalar_0 * dr2_3B(dr2,0,1,0,2); // yz tensor component
    stress[5] -= fscalar_0 * dr2_3B(dr2,0,2,0,2); // zz tensor component

#else
    stress[0] -= fscalar_0 * dr[0] * dr[0]; // xx tensor component
    stress[1] -= fscalar_0 * dr[0] * dr[1]; // xy tensor component
    stress[2] -= fscalar_0 * dr[0] * dr[2]; // xz tensor component
    stress[3] -= fscalar_0 * dr[1] * dr[1]; // yy tensor component
    stress[4] -= fscalar_0 * dr[1] * dr[2]; // yz tensor component
    stress[5] -= fscalar_0 * dr[2] * dr[2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the ik pair

  force[0] += fscalar_1 * dr[CHDIM+0];
  force[1] += fscalar_1 * dr[CHDIM+1];
  force[2] += fscalar_1 * dr[CHDIM+2];

  force[2*CHDIM+0] -= fscalar_1 * dr[CHDIM+0];
  force[2*CHDIM+1] -= fscalar_1 * dr[CHDIM+1];
  force[2*CHDIM+2] -= fscalar_1 * dr[CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_1 * dr2_3B(dr2,1,0,1,0); // xx tensor component
    stress[1] -= fscalar_1 * dr2_3B(dr2,1,0,1,1); // xy tensor component
    stress[2] -= fscalar_1 * dr2_3B(dr2,1,0,1,2); // xz tensor component
    stress[3] -= fscalar_1 * dr2_3B(dr2,1,1,1,1); // yy tensor component
    stress[4] -= fscalar_1 * dr2_3B(dr2,1,1,1,2); // yz tensor component
    stress[5] -= fscalar_1 * dr2_3B(dr2,1,2,1,2); // zz tensor component
#else
    stress[0] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_1 * dr[CHDIM+2] * dr[CHDIM+2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the jk pair

  force[CHDIM+0] += fscalar_2 * dr[2*CHDIM+0];
  force[CHDIM+1] += fscalar_2 * dr[2*CHDIM+1];
  force[CHDIM+2] += fscalar_2 * dr[2*CHDIM+2];

  force[2*CHDIM+0] -= fscalar_2 * dr[2*CHDIM+0];
  force[2*CHDIM+1] -= fscalar_2 * dr[2*CHDIM+1];
  force[2*CHDIM+2] -= fscalar_2 * dr[2*CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_2 * dr2_3B(dr2,2,0,2,0); // xx tensor component
    stress[1] -= fscalar_2 * dr2_3B(dr2,2,0,2,1); // xy tensor component
    stress[2] -= fscalar_2 * dr2_3B(dr2,2,0,2,2); // xz tensor component
    stress[3] -= fscalar_2 * dr2_3B(dr2,2,1,2,1); // yy tensor component
    stress[4] -= fscalar_2 * dr2_3B(dr2,2,1,2,2); // yz tensor component
    stress[5] -= fscalar_2 * dr2_3B(dr2,2,2,2,2); // zz tensor component
#else
    stress[0] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_2 * dr[2*CHDIM+2] * dr[2*CHDIM+2]; // zz tensor component
#endif
  }
}

/* ----------------------------------------------------------------------
   Owner-atom team 3-body path: tables and per-triplet evaluator.
------------------------------------------------------------------------- */

// Record each pair type's 3-body (inner, outer) cutoffs and check that every
// triplet type containing that pair type agrees on them -- the property that
// lets the team path compute a pair's Chebyshev axis and cutoff function once
// per (owner, neighbor) instead of once per triplet.  Same walk as the 3-body
// part of build_slot_tables, but independent of the 2- and 4-body terms.

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_team3_tables()
{
  team3_ok = false;

  const int npairs = (int) morse_var.size();
  const int n = natmtyps;

  if ((poly_orders[1] <= 0) || (npairs == 0)) return;

  std::vector<double> inner(npairs, -1.0), outer(npairs, -1.0);
  bool consistent = true;

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++) {
        const int type_idx = (i * n + j) * n + k;
        const int tripidx = atom_int_trip_map[type_idx];

        if (tripidx < 0) continue;

        const std::vector<int> &map = pair_int_trip_map[type_idx];
        const int pidx[3] = {atom_int_pair_map[i * n + j], atom_int_pair_map[i * n + k],
                             atom_int_pair_map[j * n + k]};

        for (int p = 0; p < 3; p++) {
          const double in = chimes_3b_cutoff[tripidx][0][map[p]];
          const double out = chimes_3b_cutoff[tripidx][1][map[p]];

          if (outer[pidx[p]] < 0.0) {
            inner[pidx[p]] = in;
            outer[pidx[p]] = out;
          } else if ((inner[pidx[p]] != in) || (outer[pidx[p]] != out))
            consistent = false;
        }
      }

  if (!consistent) return;

  LAMMPS_NS::MemKK::realloc_kokkos(d_team3_cut, "chimesFF:team3_cut", npairs);
  auto h_cut = Kokkos::create_mirror_view(d_team3_cut);

  // Unused pair types keep outer = -1, so no distance is ever inside them.
  for (int p = 0; p < npairs; p++) {
    h_cut(p,0) = (outer[p] < 0.0) ? 0.0 : inner[p];
    h_cut(p,1) = outer[p];
  }

  Kokkos::deep_copy(d_team3_cut, h_cut);
  c_team3_cut = d_team3_cut;
  team3_ok = true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_dense2_table()
{
  dense2_ok = false;

  const int npairs = (int) chimes_2b_pows.size();
  if ((npairs == 0) || (poly_orders[0] + 1 > MAX_2B_POLY)) return;

  for (int p = 0; p < npairs; p++)
    for (size_t c = 0; c < chimes_2b_pows[p].size(); c++) {
      const int q = chimes_2b_pows[p][c] + 1;
      if ((q < 1) || (q >= MAX_2B_POLY) || (q > poly_orders[0])) return;
      if ((c > 0) && (chimes_2b_pows[p][c] <= chimes_2b_pows[p][c-1])) return;
    }

  LAMMPS_NS::MemKK::realloc_kokkos(d_dense2, "chimesFF:dense2", npairs, MAX_2B_POLY);
  auto h = Kokkos::create_mirror_view(d_dense2);
  for (int p = 0; p < npairs; p++)
    for (int q = 0; q < MAX_2B_POLY; q++) h(p,q) = 0.0;
  for (int p = 0; p < npairs; p++)
    for (size_t c = 0; c < chimes_2b_pows[p].size(); c++)
      h(p, chimes_2b_pows[p][c] + 1) = chimes_2b_params[p][c];

  Kokkos::deep_copy(d_dense2, h);
  c_dense2 = d_dense2;
  dense2_ok = true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_2B_dense(const KK_FLOAT dx, const KK_FLOAT* dr,
                                                  const int* typ_idxs, KK_FLOAT* force,
                                                  KK_FLOAT* stress, KK_FLOAT & energy) const
{
  constexpr int NP = MAX_2B_POLY;

  KK_FLOAT fcut;
  KK_FLOAT fcutderiv;

  KK_FLOAT Tn[NP];
  KK_FLOAT Tnd[NP];

  const int pair_idx = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);

  if (dx >= c_chimes_2b_cutoff(pair_idx,1)) return;

  // set_cheby_polys(Tn, Tnd, dx, morse, inner, outer, order), expression for
  // expression, with the loops at full length and the order as a guard.
  {
    const int order = d_poly_orders[0];
    const KK_FLOAT morse = c_morse_var[pair_idx];
    const KK_FLOAT inner_cutoff = c_chimes_2b_cutoff(pair_idx,0);
    const KK_FLOAT outer_cutoff = c_chimes_2b_cutoff(pair_idx,1);

    const KK_FLOAT inv_morse = static_cast<KK_FLOAT>(1.0) / morse;

    const KK_FLOAT x_min = exp(-inner_cutoff * inv_morse);
    const KK_FLOAT x_max = exp(-outer_cutoff * inv_morse);

    const KK_FLOAT x_avg   = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
    KK_FLOAT x_diff  = static_cast<KK_FLOAT>(0.5) * (x_max - x_min);

    x_diff *= -1.0; // Special for Morse style

    const KK_FLOAT inv_x_diff = static_cast<KK_FLOAT>(1.0) / x_diff;

    KK_FLOAT dxc = dx;
    const bool out_of_range = (dxc < inner_cutoff);
    if (out_of_range) dxc = inner_cutoff;

    const KK_FLOAT exprlen = exp(-dxc * inv_morse);
    const KK_FLOAT x = (exprlen - x_avg) * inv_x_diff;
    const KK_FLOAT dx_dr = (-exprlen * inv_morse) * inv_x_diff;

    Tn[0] = 1.0;
    Tn[1] = x;
    Tnd[0] = 1.0;
    Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;

#pragma unroll
    for (int i = 2; i < NP; i++) {
      if (i <= order) {
        Tn[i]  = static_cast<KK_FLOAT>(2.0) * x *  Tn[i-1] -  Tn[i-2];
        Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
      } else {
        Tn[i] = 0.0;
        Tnd[i] = 0.0;
      }
    }

#pragma unroll
    for (int i = NP - 1; i >= 1; i--)
      if (i <= order) Tnd[i] = i * dx_dr * Tnd[i-1];

    Tnd[0] = 0.0;

    if (out_of_range) {
      // set_polys_out_of_range's damping, dx being the undamped distance
      const KK_FLOAT damp_fac = exp((dx-inner_cutoff) / smooth_kk);

#pragma unroll
      for (int i = 0; i < NP; i++) {
        if (i <= order) {
          Tn[i] += smooth_kk * (damp_fac-static_cast<KK_FLOAT>(1.0))  * Tnd[i];
          Tnd[i] *= damp_fac;
        }
      }
    }
  }

  get_fcut(dx, c_chimes_2b_cutoff(pair_idx,1), fcut, fcutderiv);

  // poly_2B over the dense row: the same terms in the same order.
  KK_FLOAT poly = 0.0, dpoly_dx = 0.0;
#pragma unroll
  for (int q = 1; q < NP; q++) {
    const KK_FLOAT coeff_val = c_dense2(pair_idx,q);
    poly += coeff_val * Tn[q];
    dpoly_dx += coeff_val * Tnd[q];
  }

  // From here on, compute_2B verbatim.

  if (eflag)
    energy += poly * fcut;

  KK_FLOAT force_scalar = (fcut * dpoly_dx + fcutderiv * poly) / dx;

  force[0] += force_scalar * dr[0];
  force[1] += force_scalar * dr[1];
  force[2] += force_scalar * dr[2];

  force[CHDIM+0] -= force_scalar * dr[0];
  force[CHDIM+1] -= force_scalar * dr[1];
  force[CHDIM+2] -= force_scalar * dr[2];

  if (vflag) {
    stress[0] -= force_scalar * dr[0] * dr[0]; // xx tensor component
    stress[1] -= force_scalar * dr[0] * dr[1]; // xy tensor component
    stress[2] -= force_scalar * dr[0] * dr[2]; // xz tensor component
    stress[3] -= force_scalar * dr[1] * dr[1]; // yy tensor component
    stress[4] -= force_scalar * dr[1] * dr[2]; // yz tensor component
    stress[5] -= force_scalar * dr[2] * dr[2]; // zz tensor component
  }

  KK_FLOAT E_penalty = 0.0;
  get_penalty(dx, pair_idx, E_penalty, force_scalar);

  if (E_penalty > static_cast<KK_FLOAT>(0.0) )
  {
    if (eflag)
      energy += E_penalty;

    force_scalar /= dx;

    force[0] += force_scalar * dr[0];
    force[1] += force_scalar * dr[1];
    force[2] += force_scalar * dr[2];

    force[CHDIM+0] -= force_scalar * dr[0];
    force[CHDIM+1] -= force_scalar * dr[1];
    force[CHDIM+2] -= force_scalar * dr[2];

    if (vflag) {
      stress[0] -= force_scalar * dr[0] * dr[0]; // xx tensor component
      stress[1] -= force_scalar * dr[0] * dr[1]; // xy tensor component
      stress[2] -= force_scalar * dr[0] * dr[2]; // xz tensor component
      stress[3] -= force_scalar * dr[1] * dr[1]; // yy tensor component
      stress[4] -= force_scalar * dr[1] * dr[2]; // yz tensor component
      stress[5] -= force_scalar * dr[2] * dr[2]; // zz tensor component
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::fill_cheby_from_axis(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR],
                                                      const ChebyAxis &ax) const
// The body of set_cheby_polys<ORDER> after the Morse transform, reading x and
// dx_dr from the axis.  init_cheby_axis computes those two with the very
// expressions set_cheby_polys uses, so the arrays come out identical.  The
// damping is skipped when damp_fac is 1.0, which is what init_cheby_axis
// stores for an in-range distance (and where applying it would be exact anyway).
{
  static_assert(ORDER < NARR, "Chebyshev order exceeds array bound");

  const KK_FLOAT x = ax.x;
  const KK_FLOAT dx_dr = ax.dx_dr;

  Tn[0] = 1.0;
  Tnd[0] = 1.0;

  if constexpr (ORDER >= 1) {
    Tn[1] = x;
    Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;
  }

  if constexpr (ORDER >= 2) {
#pragma unroll
    for (int i = 2; i <= ORDER; i++) {
      Tn[i]  = static_cast<KK_FLOAT>(2.0) * x *  Tn[i-1] -  Tn[i-2];
      Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
    }
  }

#pragma unroll
  for (int i = ORDER; i >= 1; i--)
    Tnd[i] = i * dx_dr * Tnd[i-1];

  Tnd[0] = 0.0;

  if (ax.damp_fac != static_cast<KK_FLOAT>(1.0)) {
#pragma unroll
    for (int i = 0; i <= ORDER; i++) {
      Tn[i] += ax.damp_add * Tnd[i];
      Tnd[i] *= ax.damp_fac;
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_streamed_pf(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                   const ChebyAxis &ax_ij,
                                   const KK_FLOAT (&Tn_ik)[NARR], const KK_FLOAT (&Tnd_ik)[NARR],
                                   const KK_FLOAT (&Tn_jk)[NARR],
                                   const KK_FLOAT (&Tnd_jk)[NARR]) const
{
  constexpr int DIM = ORDER + 1;
  constexpr int NROW = DIM * DIM;
  static_assert(DIM <= NARR, "polynomial order exceeds basis array bound");

  auto coeffs = Kokkos::subview(c_dense3_params, type_idx, Kokkos::ALL);

  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0;

  KK_FLOAT cur[DIM], nxt[DIM];
#pragma unroll
  for (int c = 0; c < DIM; c++) cur[c] = coeffs(c);

  ChebyState st_ij;

#pragma unroll 1
  for (int a = 0; a < DIM; a++) {
    KK_FLOAT t0, d0;
    cheby_axis_step(ax_ij, a, st_ij, t0, d0);

#pragma unroll
    for (int b = 0; b < DIM; b++) {
      // Row (a,b+1), or the first row of a+1; the last row re-reads itself.
      const int row = a*DIM + b;
      const int nrow = (row + 1 < NROW) ? row + 1 : row;
#pragma unroll
      for (int c = 0; c < DIM; c++) nxt[c] = coeffs(nrow*DIM + c);

      const KK_FLOAT t1 = Tn_ik[b];
      const KK_FLOAT d1 = Tnd_ik[b];

      const KK_FLOAT t01 = t0 * t1;

      KK_FLOAT S = 0.0, Sd = 0.0;
#pragma unroll
      for (int c = 0; c < DIM; c++) {
        const KK_FLOAT coeff = cur[c];
        S  += coeff * Tn_jk[c];
        Sd += coeff * Tnd_jk[c];
      }

      E  += t01 * S;
      F0 += d0 * t1 * S;
      F1 += d1 * t0 * S;
      F2 += t01 * Sd;

#pragma unroll
      for (int c = 0; c < DIM; c++) cur[c] = nxt[c];
    }
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::team3_build_G2(const int type_idx, const int r, const bool mono,
                                                const ChebyAxis &ax_ij,
                                                KK_FLOAT (&G0)[MAX_3B_POLY],
                                                KK_FLOAT (&Gd0)[MAX_3B_POLY],
                                                KK_FLOAT (&G1)[MAX_3B_POLY],
                                                KK_FLOAT (&Gd1)[MAX_3B_POLY]) const
{
  constexpr int DIM = ORDER + 1;
  static_assert(DIM <= 8, "two rows per lane of a 4-lane group need DIM <= 8");

#pragma unroll
  for (int c = 0; c < DIM; c++) {
    G0[c] = 0.0;
    Gd0[c] = 0.0;
    G1[c] = 0.0;
    Gd1[c] = 0.0;
  }

  // Rows r and r+4; a row past the cube reads row r again and is not used.
  const bool has1 = (r + 4 < DIM);
  const int r1 = has1 ? r + 4 : r;
  if (r >= DIM) return;

  auto coeffs = Kokkos::subview(mono ? c_dense3_mono2 : c_dense3_params, type_idx, Kokkos::ALL);

  // One pointer walks row r of the planes a, and row r1 is at a fixed offset
  // from it (an immediate for DIM == 8).  The pointer stays live through the
  // loop, so no row load is given a register that is still the address of a
  // load in flight, which would have to wait for that load.
  const int d1 = ((DIM == 8) || has1) ? 4*DIM : 0;
  const KK_FLOAT *pr = &coeffs(r*DIM);

  KK_FLOAT cur0[DIM], cur1[DIM], nxt0[DIM], nxt1[DIM];
#pragma unroll
  for (int c = 0; c < DIM; c++) {
    cur0[c] = pr[c];
    cur1[c] = pr[d1 + c];
  }

  ChebyState st_ij;

#pragma unroll 1
  for (int a = 0; a < DIM; a++) {
    KK_FLOAT t0, d0;
    cheby_axis_step(ax_ij, a, st_ij, t0, d0);

    if (a + 1 < DIM) pr += DIM*DIM;
#pragma unroll
    for (int c = 0; c < DIM; c++) {
      nxt0[c] = pr[c];
      nxt1[c] = pr[d1 + c];
    }

#pragma unroll
    for (int c = 0; c < DIM; c++) {
      G0[c]  += t0 * cur0[c];
      Gd0[c] += d0 * cur0[c];
      G1[c]  += t0 * cur1[c];
      Gd1[c] += d0 * cur1[c];
    }

#pragma unroll
    for (int c = 0; c < DIM; c++) {
      cur0[c] = nxt0[c];
      cur1[c] = nxt1[c];
    }
  }

  if (!has1) {
#pragma unroll
    for (int c = 0; c < DIM; c++) {
      G1[c] = 0.0;
      Gd1[c] = 0.0;
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::team3_cheby_elem(const ChebyAxis &ax, const int r,
                                                  KK_FLOAT &tn, KK_FLOAT &tnd) const
{
  constexpr int DIM = ORDER + 1;

  if (r >= DIM) {
    tn = 0.0;
    tnd = 0.0;
    return;
  }

  const KK_FLOAT x = ax.x;

  // (tp, tc) = (Tn[i-1], Tn[i]) and (up, uc) = the second-kind values the
  // derivative array holds before its conversion, after step i.
  KK_FLOAT tp = 1.0, tc = x;
  KK_FLOAT up = static_cast<KK_FLOAT>(1.0), uc = static_cast<KK_FLOAT>(2.0) * x;

#pragma unroll
  for (int i = 2; i < DIM; i++) {
    if (i <= r) {
      const KK_FLOAT tn_new = static_cast<KK_FLOAT>(2.0) * x * tc - tp;
      const KK_FLOAT un_new = static_cast<KK_FLOAT>(2.0) * x * uc - up;
      tp = tc;  tc = tn_new;
      up = uc;  uc = un_new;
    }
  }

  tn = (r == 0) ? 1.0 : tc;
  tnd = (r == 0) ? 0.0 : r * ax.dx_dr * up;

  if (ax.damp_fac != static_cast<KK_FLOAT>(1.0)) {
    tn += ax.damp_add * tnd;
    tnd *= ax.damp_fac;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_3B_team_poly(const KK_FLOAT r_jk, const int type_idx,
                                                      const ChebyAxis &ax_ij, const ChebyAxis &ax_ik,
                                                      const KK_FLOAT morse_jk, const KK_FLOAT in_jk,
                                                      const KK_FLOAT out_jk, KK_FLOAT &poly,
                                                      KK_FLOAT *dpoly_dx) const
{
  KK_FLOAT Tn_ik[MAX_3B_POLY];
  KK_FLOAT Tnd_ik[MAX_3B_POLY];
  KK_FLOAT Tn_jk[MAX_3B_POLY];
  KK_FLOAT Tnd_jk[MAX_3B_POLY];

  // The same evaluator compute_3B selects on this backend (use_streamed_3B).
  fill_cheby_from_axis<ORDER>(Tn_ik, Tnd_ik, ax_ik);
  set_cheby_polys<ORDER>(Tn_jk, Tnd_jk, r_jk, morse_jk, in_jk, out_jk);

  if constexpr (use_streamed_3B) {
    poly_3B_dense_streamed_pf<ORDER>(poly, dpoly_dx, type_idx, ax_ij, Tn_ik, Tnd_ik, Tn_jk, Tnd_jk);
  } else {
    KK_FLOAT Tn_ij[MAX_3B_POLY];
    KK_FLOAT Tnd_ij[MAX_3B_POLY];
    fill_cheby_from_axis<ORDER>(Tn_ij, Tnd_ij, ax_ij);
    poly_3B_dense_permuted<ORDER>(poly, dpoly_dx, type_idx, Tn_ij, Tn_ik, Tn_jk,
                                  Tnd_ij, Tnd_ik, Tnd_jk);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_3B_team_force(const KK_FLOAT *dx, const KK_FLOAT *dr,
                                                       const KK_FLOAT fc_ij, const KK_FLOAT fcd_ij,
                                                       const KK_FLOAT fc_ik, const KK_FLOAT fcd_ik,
                                                       const KK_FLOAT fc_jk, const KK_FLOAT fcd_jk,
                                                       const KK_FLOAT poly,
                                                       const KK_FLOAT *dpoly_dx, KK_FLOAT *force,
                                                       KK_FLOAT *stress, KK_FLOAT &energy) const
{
  KK_FLOAT fcut[3], fcutderiv[3];

  fcut[0] = fc_ij;
  fcutderiv[0] = fcd_ij;
  fcut[1] = fc_ik;
  fcutderiv[1] = fcd_ik;
  fcut[2] = fc_jk;
  fcutderiv[2] = fcd_jk;

  // From here on, compute_3B verbatim.

  const KK_FLOAT fcut_all = fcut[0] * fcut[1] * fcut[2];

  if (eflag)
    energy += poly * fcut_all;

  KK_FLOAT force_scalar[3];

  force_scalar[0] = (fcut_all * dpoly_dx[0] + fcutderiv[0] * fcut[1] * fcut[2] * poly) / dx[0];
  force_scalar[1] = (fcut_all * dpoly_dx[1] + fcutderiv[1] * fcut[0] * fcut[2] * poly) / dx[1];
  force_scalar[2] = (fcut_all * dpoly_dx[2] + fcutderiv[2] * fcut[0] * fcut[1] * poly) / dx[2];

  const KK_FLOAT &fscalar_0 = force_scalar[0];
  const KK_FLOAT &fscalar_1 = force_scalar[1];
  const KK_FLOAT &fscalar_2 = force_scalar[2];

  force[0] += fscalar_0 * dr[0];
  force[1] += fscalar_0 * dr[1];
  force[2] += fscalar_0 * dr[2];

  force[CHDIM+0] -= fscalar_0 * dr[0];
  force[CHDIM+1] -= fscalar_0 * dr[1];
  force[CHDIM+2] -= fscalar_0 * dr[2];

  if (vflag) {
    stress[0] -= fscalar_0 * dr[0] * dr[0];
    stress[1] -= fscalar_0 * dr[0] * dr[1];
    stress[2] -= fscalar_0 * dr[0] * dr[2];
    stress[3] -= fscalar_0 * dr[1] * dr[1];
    stress[4] -= fscalar_0 * dr[1] * dr[2];
    stress[5] -= fscalar_0 * dr[2] * dr[2];
  }

  force[0] += fscalar_1 * dr[CHDIM+0];
  force[1] += fscalar_1 * dr[CHDIM+1];
  force[2] += fscalar_1 * dr[CHDIM+2];

  force[2*CHDIM+0] -= fscalar_1 * dr[CHDIM+0];
  force[2*CHDIM+1] -= fscalar_1 * dr[CHDIM+1];
  force[2*CHDIM+2] -= fscalar_1 * dr[CHDIM+2];

  if (vflag) {
    stress[0] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+0];
    stress[1] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+1];
    stress[2] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+2];
    stress[3] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+1];
    stress[4] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+2];
    stress[5] -= fscalar_1 * dr[CHDIM+2] * dr[CHDIM+2];
  }

  force[CHDIM+0] += fscalar_2 * dr[2*CHDIM+0];
  force[CHDIM+1] += fscalar_2 * dr[2*CHDIM+1];
  force[CHDIM+2] += fscalar_2 * dr[2*CHDIM+2];

  force[2*CHDIM+0] -= fscalar_2 * dr[2*CHDIM+0];
  force[2*CHDIM+1] -= fscalar_2 * dr[2*CHDIM+1];
  force[2*CHDIM+2] -= fscalar_2 * dr[2*CHDIM+2];

  if (vflag) {
    stress[0] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+0];
    stress[1] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+1];
    stress[2] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+2];
    stress[3] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+1];
    stress[4] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+2];
    stress[5] -= fscalar_2 * dr[2*CHDIM+2] * dr[2*CHDIM+2];
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_4B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const
{
  KK_FLOAT dummy_force_scalar[6];
  compute_4B(dx, dr, typ_idxs, force, stress, energy, dummy_force_scalar);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_FORCEINLINE_FUNCTION
void chimesFFKokkos<DeviceType>::compute_4B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT* force_scalar) const
{
  // Compute 3b (input: 3 atoms or distances, corresponding types... outputs (updates) force, acceleration, energy, stress
  //
  // Input parameters:
  //
  // dx_ij: Scalar (pair distance)
  // dr_ij: 1d-Array (pair distance: [x, y, and z-component])
  // Force: [natoms in interaction set][x,y, and z-component] *note
  // Stress [sxx, sxy, sxz, syy, syz, szz]
  // Energy: Scalar; energy for interaction set
  // Tmp: Structure containing temporary data.
  // Assumes atom indices start from zero
  // Assumes distances are atom_2 - atom_1
  //
  // *note: force and dr are packed vectors of coordinates.
  // Factored the Chebyshev polynomial and its derivatives from the cutoff function. (LEF 3/11/26)

  constexpr int natoms = 4;                     // Number of atoms in an interaction set
  constexpr int npairs = natoms*(natoms-1)/2;    // Number of pairs in an interaction set

  KK_FLOAT fcut[npairs];
  KK_FLOAT fcutderiv[npairs];
  KK_FLOAT deriv[npairs];

  KK_FLOAT Tn_ij[MAX_4B_POLY];
  KK_FLOAT Tn_ik[MAX_4B_POLY];
  KK_FLOAT Tn_il[MAX_4B_POLY];
  KK_FLOAT Tn_jk[MAX_4B_POLY];
  KK_FLOAT Tn_jl[MAX_4B_POLY];
  KK_FLOAT Tn_kl[MAX_4B_POLY];

  KK_FLOAT Tnd_ij[MAX_4B_POLY];
  KK_FLOAT Tnd_ik[MAX_4B_POLY];
  KK_FLOAT Tnd_il[MAX_4B_POLY];
  KK_FLOAT Tnd_jk[MAX_4B_POLY];
  KK_FLOAT Tnd_jl[MAX_4B_POLY];
  KK_FLOAT Tnd_kl[MAX_4B_POLY];

  const int idx = typ_idxs[0]*natmtyps*natmtyps*natmtyps
      + typ_idxs[1]*natmtyps*natmtyps + typ_idxs[2]*natmtyps + typ_idxs[3];

  const int quadidx = c_atom_int_quad_map[idx];
  // These speed up fcut calculations by a LOT

  // The many-body list is a skin-padded superset (rebuilt only at reneighbor),
  // so apply the exact cutoffs here.
  const KK_FLOAT cutoff_00 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,0),0);
  const KK_FLOAT cutoff_0 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,0),1);

  if (dx[0] >= cutoff_0) return; // ij

  const KK_FLOAT cutoff_01 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,1),0);
  const KK_FLOAT cutoff_1 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,1),1);

  if (dx[1] >= cutoff_1) return; // ik

  const KK_FLOAT cutoff_02 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,2),0);
  const KK_FLOAT cutoff_2 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,2),1);

  if (dx[2] >= cutoff_2) return; // il

  const KK_FLOAT cutoff_03 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,3),0);
  const KK_FLOAT cutoff_3 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,3),1);

  if (dx[3] >= cutoff_3) return; // jk

  const KK_FLOAT cutoff_04 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,4),0);
  const KK_FLOAT cutoff_4 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,4),1);

  if (dx[4] >= cutoff_4) return; // jl

  const KK_FLOAT cutoff_05 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,5),0);
  const KK_FLOAT cutoff_5 = c_chimes_4b_cutoff(quadidx,c_pair_int_quad_map(idx,5),1);

  if (dx[5] >= cutoff_5) return; // kl

  // At this point, all distances are within allowed ranges. We can now proceed to the force/stress/energy calculation

  const int pair_type_1 = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);
  const int pair_type_2 = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[2]);
  const int pair_type_3 = c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[3]);
  const int pair_type_4 = c_atom_int_pair_map(typ_idxs[1]*natmtyps + typ_idxs[2]);
  const int pair_type_5 = c_atom_int_pair_map(typ_idxs[1]*natmtyps + typ_idxs[3]);
  const int pair_type_6 = c_atom_int_pair_map(typ_idxs[2]*natmtyps + typ_idxs[3]);
  const int order = d_poly_orders[2];

  // Set up the polynomials

  set_cheby_polys(Tn_ij, Tnd_ij, dx[0], c_morse_var[pair_type_1], cutoff_00, cutoff_0, order);
  set_cheby_polys(Tn_ik, Tnd_ik, dx[1], c_morse_var[pair_type_2], cutoff_01, cutoff_1, order);
  set_cheby_polys(Tn_il, Tnd_il, dx[2], c_morse_var[pair_type_3], cutoff_02, cutoff_2, order);
  set_cheby_polys(Tn_jk, Tnd_jk, dx[3], c_morse_var[pair_type_4], cutoff_03, cutoff_3, order);
  set_cheby_polys(Tn_jl, Tnd_jl, dx[4], c_morse_var[pair_type_5], cutoff_04, cutoff_4, order);
  set_cheby_polys(Tn_kl, Tnd_kl, dx[5], c_morse_var[pair_type_6], cutoff_05, cutoff_5, order);

#if USE_DISTANCE_TENSOR
  // Tensor product of displacement vectors

  KK_FLOAT dr2[CHDIM*CHDIM*npairs*npairs];
  if (vflag)
    init_distance_tensor(dr2, dr, npairs);
#endif


  // Set up the smoothing functions
/*
  for (int i=0; i<npairs; i++)
      get_fcut(dx[i], c_chimes_4b_cutoff(quadidx,1,c_pair_int_quad_map(idx,i)], fcut[i], fcutderiv[i));
*/

  get_fcut(dx[0], cutoff_0, fcut[0], fcutderiv[0]);
  get_fcut(dx[1], cutoff_1, fcut[1], fcutderiv[1]);
  get_fcut(dx[2], cutoff_2, fcut[2], fcutderiv[2]);
  get_fcut(dx[3], cutoff_3, fcut[3], fcutderiv[3]);
  get_fcut(dx[4], cutoff_4, fcut[4], fcutderiv[4]);
  get_fcut(dx[5], cutoff_5, fcut[5], fcutderiv[5]);

  // Product of all 6 fcuts

  const KK_FLOAT fcut_all = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[4] * fcut[5];

  // Product of 5 fcuts

  KK_FLOAT fcut_5[npairs];
  fcut_5[0] = fcut[1] * fcut[2] * fcut[3] * fcut[4] * fcut[5];
  fcut_5[1] = fcut[0] * fcut[2] * fcut[3] * fcut[4] * fcut[5];
  fcut_5[2] = fcut[0] * fcut[1] * fcut[3] * fcut[4] * fcut[5];
  fcut_5[3] = fcut[0] * fcut[1] * fcut[2] * fcut[4] * fcut[5];
  fcut_5[4] = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[5];
  fcut_5[5] = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[4];

  // Start the force/stress/energy calculation

  KK_FLOAT poly, dpoly_dx[npairs];

  // The 4-body coefficient tree (poly_4B_grouped, built in build_grouped_tables)
  // is also available but measured slower than both paths below on TATB: with a
  // low 4-body order there are few coefficients per type, so the tree's node
  // bookkeeping and its six live accumulators cost more than they save.
  if (perm4_built) {
    // Permutation-baked sparse table: the six powers of each coefficient are
    // already in runtime pair order, so no per-coefficient gather is needed.
    poly_4B_permuted(poly, dpoly_dx, idx,
                     Tn_ij, Tn_ik, Tn_il, Tn_jk, Tn_jl, Tn_kl,
                     Tnd_ij, Tnd_ik, Tnd_il, Tnd_jk, Tnd_jl, Tnd_kl);
  } else {
    // Original evaluator, kept as the fallback for when the permuted table is
    // unavailable.  It gathers each coefficient's powers through
    // pair_int_quad_map, which is the cost the table above removes.
    poly_4B(poly, dpoly_dx, c_ncoeffs_4b[quadidx], quadidx, idx,
            Tn_ij, Tn_ik, Tn_il, Tn_jk, Tn_jl, Tn_kl, Tnd_ij, Tnd_ik,
            Tnd_il, Tnd_jk, Tnd_jl, Tnd_kl);
  }

  if (eflag)
    energy += poly * fcut_all;

  for (int j = 0; j < npairs; j++)
    force_scalar[j] = (fcut_all * dpoly_dx[j] + fcutderiv[j] * fcut_5[j] * poly) / dx[j];

  const KK_FLOAT &fscalar_0 = force_scalar[0];
  const KK_FLOAT &fscalar_1 = force_scalar[1];
  const KK_FLOAT &fscalar_2 = force_scalar[2];
  const KK_FLOAT &fscalar_3 = force_scalar[3];
  const KK_FLOAT &fscalar_4 = force_scalar[4];
  const KK_FLOAT &fscalar_5 = force_scalar[5];

  // Accumulate forces/stresses on/from the ij pair

  force[0] += fscalar_0 * dr[0];
  force[1] += fscalar_0 * dr[1];
  force[2] += fscalar_0 * dr[2];

  force[CHDIM+0] -= fscalar_0 * dr[0];
  force[CHDIM+1] -= fscalar_0 * dr[1];
  force[CHDIM+2] -= fscalar_0 * dr[2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_0 * dr2_4B(dr2,0,0,0,0); // xx tensor component
    stress[1] -= fscalar_0 * dr2_4B(dr2,0,0,0,1); // xy tensor component
    stress[2] -= fscalar_0 * dr2_4B(dr2,0,0,0,2); // xz tensor component
    stress[3] -= fscalar_0 * dr2_4B(dr2,0,1,0,1); // yy tensor component
    stress[4] -= fscalar_0 * dr2_4B(dr2,0,1,0,2); // yz tensor component
    stress[5] -= fscalar_0 * dr2_4B(dr2,0,2,0,2); // zz tensor component
#else
    stress[0] -= fscalar_0 * dr[0] * dr[0]; // xx tensor component
    stress[1] -= fscalar_0 * dr[0] * dr[1]; // xy tensor component
    stress[2] -= fscalar_0 * dr[0] * dr[2]; // xz tensor component
    stress[3] -= fscalar_0 * dr[1] * dr[1]; // yy tensor component
    stress[4] -= fscalar_0 * dr[1] * dr[2]; // yz tensor component
    stress[5] -= fscalar_0 * dr[2] * dr[2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the ik pair

  force[0] += fscalar_1 * dr[CHDIM+0];
  force[1] += fscalar_1 * dr[CHDIM+1];
  force[2] += fscalar_1 * dr[CHDIM+2];
  force[2*CHDIM+0] -= fscalar_1 * dr[CHDIM+0];
  force[2*CHDIM+1] -= fscalar_1 * dr[CHDIM+1];
  force[2*CHDIM+2] -= fscalar_1 * dr[CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_1 * dr2_4B(dr2,1,0,1,0); // xx tensor component
    stress[1] -= fscalar_1 * dr2_4B(dr2,1,0,1,1); // xy tensor component
    stress[2] -= fscalar_1 * dr2_4B(dr2,1,0,1,2); // xz tensor component
    stress[3] -= fscalar_1 * dr2_4B(dr2,1,1,1,1); // yy tensor component
    stress[4] -= fscalar_1 * dr2_4B(dr2,1,1,1,2); // yz tensor component
    stress[5] -= fscalar_1 * dr2_4B(dr2,1,2,1,2); // zz tensor component
#else
    stress[0] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_1 * dr[CHDIM+0] * dr[CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_1 * dr[CHDIM+1] * dr[CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_1 * dr[CHDIM+2] * dr[CHDIM+2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the il pair

  force[0] += fscalar_2 * dr[2*CHDIM+0];
  force[1] += fscalar_2 * dr[2*CHDIM+1];
  force[2] += fscalar_2 * dr[2*CHDIM+2];
  force[3*CHDIM+0] -= fscalar_2 * dr[2*CHDIM+0];
  force[3*CHDIM+1] -= fscalar_2 * dr[2*CHDIM+1];
  force[3*CHDIM+2] -= fscalar_2 * dr[2*CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_2 * dr2_4B(dr2,2,0,2,0); // xx tensor component
    stress[1] -= fscalar_2 * dr2_4B(dr2,2,0,2,1); // xy tensor component
    stress[2] -= fscalar_2 * dr2_4B(dr2,2,0,2,2); // xz tensor component
    stress[3] -= fscalar_2 * dr2_4B(dr2,2,1,2,1); // yy tensor component
    stress[4] -= fscalar_2 * dr2_4B(dr2,2,1,2,2); // yz tensor component
    stress[5] -= fscalar_2 * dr2_4B(dr2,2,2,2,2); // zz tensor component
#else
    stress[0] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_2 * dr[2*CHDIM+0] * dr[2*CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_2 * dr[2*CHDIM+1] * dr[2*CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_2 * dr[2*CHDIM+2] * dr[2*CHDIM+2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the jk pair

  force[CHDIM+0] += fscalar_3 * dr[3*CHDIM+0];
  force[CHDIM+1] += fscalar_3 * dr[3*CHDIM+1];
  force[CHDIM+2] += fscalar_3 * dr[3*CHDIM+2];

  force[2*CHDIM+0] -= fscalar_3 * dr[3*CHDIM+0];
  force[2*CHDIM+1] -= fscalar_3 * dr[3*CHDIM+1];
  force[2*CHDIM+2] -= fscalar_3 * dr[3*CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_3 * dr2_4B(dr2,3,0,3,0); // xx tensor component
    stress[1] -= fscalar_3 * dr2_4B(dr2,3,0,3,1); // xy tensor component
    stress[2] -= fscalar_3 * dr2_4B(dr2,3,0,3,2); // xz tensor component
    stress[3] -= fscalar_3 * dr2_4B(dr2,3,1,3,1); // yy tensor component
    stress[4] -= fscalar_3 * dr2_4B(dr2,3,1,3,2); // yz tensor component
    stress[5] -= fscalar_3 * dr2_4B(dr2,3,2,3,2); // zz tensor component
#else
    stress[0] -= fscalar_3 * dr[3*CHDIM+0] * dr[3*CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_3 * dr[3*CHDIM+0] * dr[3*CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_3 * dr[3*CHDIM+0] * dr[3*CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_3 * dr[3*CHDIM+1] * dr[3*CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_3 * dr[3*CHDIM+1] * dr[3*CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_3 * dr[3*CHDIM+2] * dr[3*CHDIM+2]; // zz tensor component
#endif
  }

  // Accumulate forces/stresses on/from the jl pair

  force[CHDIM+0] += fscalar_4 * dr[4*CHDIM+0];
  force[CHDIM+1] += fscalar_4 * dr[4*CHDIM+1];
  force[CHDIM+2] += fscalar_4 * dr[4*CHDIM+2];

  force[3*CHDIM+0] -= fscalar_4 * dr[4*CHDIM+0];
  force[3*CHDIM+1] -= fscalar_4 * dr[4*CHDIM+1];
  force[3*CHDIM+2] -= fscalar_4 * dr[4*CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_4 * dr2_4B(dr2,4,0,4,0); // xx tensor component
    stress[1] -= fscalar_4 * dr2_4B(dr2,4,0,4,1); // xy tensor component
    stress[2] -= fscalar_4 * dr2_4B(dr2,4,0,4,2); // xz tensor component
    stress[3] -= fscalar_4 * dr2_4B(dr2,4,1,4,1); // yy tensor component
    stress[4] -= fscalar_4 * dr2_4B(dr2,4,1,4,2); // yz tensor component
    stress[5] -= fscalar_4 * dr2_4B(dr2,4,2,4,2); // zz tensor component
#else
    stress[0] -= fscalar_4 * dr[4*CHDIM+0] * dr[4*CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_4 * dr[4*CHDIM+0] * dr[4*CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_4 * dr[4*CHDIM+0] * dr[4*CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_4 * dr[4*CHDIM+1] * dr[4*CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_4 * dr[4*CHDIM+1] * dr[4*CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_4 * dr[4*CHDIM+2] * dr[4*CHDIM+2]; // zz tensor component
#endif
  }
  // Accumulate forces/stresses on/from the kl pair

  force[2*CHDIM+0] += fscalar_5 * dr[5*CHDIM+0];
  force[2*CHDIM+1] += fscalar_5 * dr[5*CHDIM+1];
  force[2*CHDIM+2] += fscalar_5 * dr[5*CHDIM+2];
  force[3*CHDIM+0] -= fscalar_5 * dr[5*CHDIM+0];
  force[3*CHDIM+1] -= fscalar_5 * dr[5*CHDIM+1];
  force[3*CHDIM+2] -= fscalar_5 * dr[5*CHDIM+2];

  if (vflag) {
#if USE_DISTANCE_TENSOR
    stress[0] -= fscalar_5 * dr2_4B(dr2,5,0,5,0); // xx tensor component
    stress[1] -= fscalar_5 * dr2_4B(dr2,5,0,5,1); // xy tensor component
    stress[2] -= fscalar_5 * dr2_4B(dr2,5,0,5,2); // xz tensor component
    stress[3] -= fscalar_5 * dr2_4B(dr2,5,1,5,1); // yy tensor component
    stress[4] -= fscalar_5 * dr2_4B(dr2,5,1,5,2); // yz tensor component
    stress[5] -= fscalar_5 * dr2_4B(dr2,5,2,5,2); // zz tensor component
#else
    stress[0] -= fscalar_5 * dr[5*CHDIM+0] * dr[5*CHDIM+0]; // xx tensor component
    stress[1] -= fscalar_5 * dr[5*CHDIM+0] * dr[5*CHDIM+1]; // xy tensor component
    stress[2] -= fscalar_5 * dr[5*CHDIM+0] * dr[5*CHDIM+2]; // xz tensor component
    stress[3] -= fscalar_5 * dr[5*CHDIM+1] * dr[5*CHDIM+1]; // yy tensor component
    stress[4] -= fscalar_5 * dr[5*CHDIM+1] * dr[5*CHDIM+2]; // yz tensor component
    stress[5] -= fscalar_5 * dr[5*CHDIM+2] * dr[5*CHDIM+2]; // zz tensor component
#endif
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_pair_int_quad_map()
// Build the pair maps for all possible quads.  Moved build_atom_and_pair_mappers out of the compute_XX routines
// to support GPU environment without string operations.
// This must be called prior to force evaluation.
{
  chimesFF::build_pair_int_quad_map();

  // pair_int_quad_map

  int size = pair_int_quad_map.size();
  int max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,pair_int_quad_map[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_pair_int_quad_map,"chimesFF:pair_int_quad_map",size,max_j);

  auto h_pair_int_quad_map = Kokkos::create_mirror_view(d_pair_int_quad_map);

  for (int i = 0; i < size; i++) {
    int size_j = pair_int_quad_map[i].size();
    for (int j = 0; j < size_j; j++) {
      h_pair_int_quad_map(i,j) = pair_int_quad_map[i][j];
    }
  }

  Kokkos::deep_copy(d_pair_int_quad_map,h_pair_int_quad_map);
  c_pair_int_quad_map = d_pair_int_quad_map;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_pair_int_trip_map()
// Build the pair maps for all possible triplets.  Moved build_atom_and_pair_mappers out of the compute_XX routines
// to support GPU environment without string operations.
// This must be called prior to force evaluation.
{
  chimesFF::build_pair_int_trip_map();

  // pair_int_trip_map

  int size = pair_int_trip_map.size();
  int max_j = 0;
  for (int i = 0; i < size; i++)
    max_j = MAX(max_j,pair_int_trip_map[i].size());

  LAMMPS_NS::MemKK::realloc_kokkos(d_pair_int_trip_map,"chimesFF:pair_int_trip_map",size,max_j);

  auto h_pair_int_trip_map = Kokkos::create_mirror_view(d_pair_int_trip_map);

  for (int i = 0; i < size; i++) {
    int size_j = pair_int_trip_map[i].size();
    for (int j = 0; j < size_j; j++) {
      h_pair_int_trip_map(i,j) = pair_int_trip_map[i][j];
    }
  }

  Kokkos::deep_copy(d_pair_int_trip_map,h_pair_int_trip_map);
  c_pair_int_trip_map = d_pair_int_trip_map;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_2B(KK_FLOAT &e, KK_FLOAT &f0, const int ncoeffs_2b, const int pair_idx,
                                         KK_FLOAT* Tn, KK_FLOAT* Tnd) const
// Compute the 2 body polynomial (e) and derivatives with respect to the pair distance (f0)
// (LEF) 3/11/26
{
  e = 0.0;
  f0 = 0.0;

  auto c_chimes_2b_params_pairidx = Kokkos::subview(c_chimes_2b_params,pair_idx,Kokkos::ALL);
  auto c_chimes_2b_pows_pairidx = Kokkos::subview(c_chimes_2b_pows,pair_idx,Kokkos::ALL);

  #pragma unroll
  for (int coeffs = 0; coeffs < ncoeffs_2b; coeffs++) {
    const KK_FLOAT coeff_val = c_chimes_2b_params_pairidx(coeffs);
    const int powerp1 = c_chimes_2b_pows_pairidx(coeffs) + 1;

    e += coeff_val * Tn[powerp1];

    f0 += coeff_val * Tnd[powerp1];
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B(KK_FLOAT &e, KK_FLOAT *f, int ncoeffs_3b, int tripidx, int idx,
                                         KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk,
                                         KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const
// Compute the 3 body polynomial (e) and derivatives with respect to each pair distance (f)
// (LEF) 3/11/26
{

  e = 0.0;
  f[0] = 0.0;
  f[1] = 0.0;
  f[2] = 0.0;

  int trip_map_idx[3];
  trip_map_idx[0] = c_pair_int_trip_map(idx,0);
  trip_map_idx[1] = c_pair_int_trip_map(idx,1);
  trip_map_idx[2] = c_pair_int_trip_map(idx,2);

  auto c_chimes_3b_params_tripidx = Kokkos::subview(c_chimes_3b_params,tripidx,Kokkos::ALL);
  auto c_chimes_3b_powers_tripidx = Kokkos::subview(c_chimes_3b_powers,tripidx,Kokkos::ALL,Kokkos::ALL);

  #pragma unroll
  for (int coeffs = 0; coeffs < ncoeffs_3b; coeffs++) {
    const KK_FLOAT coeff = c_chimes_3b_params_tripidx(coeffs);

    const int powers[3] = { c_chimes_3b_powers_tripidx(coeffs,trip_map_idx[0]),
                      c_chimes_3b_powers_tripidx(coeffs,trip_map_idx[1]),
                      c_chimes_3b_powers_tripidx(coeffs,trip_map_idx[2]) };

    e += coeff * Tn_ij[powers[0]] * Tn_ik[powers[1]] * Tn_jk[powers[2]];

    f[0] += coeff * Tnd_ij[powers[0]] * Tn_ik[powers[1]] * Tn_jk[powers[2]];
    f[1] += coeff * Tnd_ik[powers[1]] * Tn_ij[powers[0]] * Tn_jk[powers[2]];
    f[2] += coeff * Tnd_jk[powers[2]] * Tn_ij[powers[0]] * Tn_ik[powers[1]];
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_grouped(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                                 KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk,
                                                 KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const
// Same sum as poly_3B, evaluated over the coefficient tree.  Coefficients that
// share p_ij and p_ik share the products of those two Chebyshev factors, so the
// leaf costs two multiply-adds instead of the twelve multiplies the flat loop
// needed.  The summation order changes, so this is not bit-for-bit poly_3B.
// Caller must have checked c_g3_l0_beg(type_idx) >= 0.
{
  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0;

  const int a0 = c_g3_l0_beg(type_idx);
  const int a1 = c_g3_l0_end(type_idx);

  for (int a = a0; a < a1; a++) {
    const int p0 = c_g3_l0_pow(a);
    const KK_FLOAT t0 = Tn_ij[p0];
    const KK_FLOAT d0 = Tnd_ij[p0];

    KK_FLOAT A = 0.0, A1 = 0.0, A2 = 0.0;

    const int b0 = c_g3_l0_cbeg(a);
    const int b1 = c_g3_l0_cend(a);

    for (int b = b0; b < b1; b++) {
      const int p1 = c_g3_l1_pow(b);
      const KK_FLOAT t1 = Tn_ik[p1];
      const KK_FLOAT d1 = Tnd_ik[p1];

      KK_FLOAT S = 0.0, S2 = 0.0;

      const int c0 = c_g3_l1_cbeg(b);
      const int c1 = c_g3_l1_cend(b);

      for (int c = c0; c < c1; c++) {
        const KK_FLOAT coeff = c_g3_leaf_c(c);
        const int p2 = c_g3_leaf_pow(c);

        S  += coeff * Tn_jk[p2];
        S2 += coeff * Tnd_jk[p2];
      }

      A  += t1 * S;
      A1 += d1 * S;
      A2 += t1 * S2;
    }

    E  += t0 * A;
    F0 += d0 * A;
    F1 += t0 * A1;
    F2 += t0 * A2;
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B_grouped(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                                 KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                                                 KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                                                 KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                                                 KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const
// Same sum as poly_4B, over the coefficient tree: five group levels
// (ij, ik, il, jk, jl) over a leaf (kl).  Each level multiplies the accumulators
// coming from below by its own Chebyshev value and adds one more for its own
// derivative.  Summation order changes, so this is not bit-for-bit poly_4B.
// Caller must have checked c_g4_l0_beg(type_idx) >= 0.
{
  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0, F3 = 0.0, F4 = 0.0, F5 = 0.0;

  const int a0 = c_g4_l0_beg(type_idx);
  const int a1 = c_g4_l0_end(type_idx);

  for (int a = a0; a < a1; a++) {
    const int p0 = c_g4_l0_pow(a);
    const KK_FLOAT t0 = Tn_ij[p0];
    const KK_FLOAT d0 = Tnd_ij[p0];

    KK_FLOAT D = 0.0, D1 = 0.0, D2 = 0.0, D3 = 0.0, D4 = 0.0, D5 = 0.0;

    for (int b = c_g4_l0_cbeg(a); b < c_g4_l0_cend(a); b++) {
      const int p1 = c_g4_l1_pow(b);
      const KK_FLOAT t1 = Tn_ik[p1];
      const KK_FLOAT d1 = Tnd_ik[p1];

      KK_FLOAT C = 0.0, C2 = 0.0, C3 = 0.0, C4 = 0.0, C5 = 0.0;

      for (int c = c_g4_l1_cbeg(b); c < c_g4_l1_cend(b); c++) {
        const int p2 = c_g4_l2_pow(c);
        const KK_FLOAT t2 = Tn_il[p2];
        const KK_FLOAT d2 = Tnd_il[p2];

        KK_FLOAT B = 0.0, B3 = 0.0, B4 = 0.0, B5 = 0.0;

        for (int m = c_g4_l2_cbeg(c); m < c_g4_l2_cend(c); m++) {
          const int p3 = c_g4_l3_pow(m);
          const KK_FLOAT t3 = Tn_jk[p3];
          const KK_FLOAT d3 = Tnd_jk[p3];

          KK_FLOAT A = 0.0, A4 = 0.0, A5 = 0.0;

          for (int nn = c_g4_l3_cbeg(m); nn < c_g4_l3_cend(m); nn++) {
            const int p4 = c_g4_l4_pow(nn);
            const KK_FLOAT t4 = Tn_jl[p4];
            const KK_FLOAT d4 = Tnd_jl[p4];

            KK_FLOAT S = 0.0, S5 = 0.0;

            for (int q = c_g4_l4_cbeg(nn); q < c_g4_l4_cend(nn); q++) {
              const KK_FLOAT coeff = c_g4_leaf_c(q);
              const int p5 = c_g4_leaf_pow(q);

              S  += coeff * Tn_kl[p5];
              S5 += coeff * Tnd_kl[p5];
            }

            A  += t4 * S;
            A4 += d4 * S;
            A5 += t4 * S5;
          }

          B  += t3 * A;
          B3 += d3 * A;
          B4 += t3 * A4;
          B5 += t3 * A5;
        }

        C  += t2 * B;
        C2 += d2 * B;
        C3 += t2 * B3;
        C4 += t2 * B4;
        C5 += t2 * B5;
      }

      D  += t1 * C;
      D1 += d1 * C;
      D2 += t1 * C2;
      D3 += t1 * C3;
      D4 += t1 * C4;
      D5 += t1 * C5;
    }

    E  += t0 * D;
    F0 += d0 * D;
    F1 += t0 * D1;
    F2 += t0 * D2;
    F3 += t0 * D3;
    F4 += t0 * D4;
    F5 += t0 * D5;
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
  f[3] = F3;
  f[4] = F4;
  f[5] = F5;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_permuted(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                   const KK_FLOAT (&Tn_ij)[NARR], const KK_FLOAT (&Tn_ik)[NARR],
                                   const KK_FLOAT (&Tn_jk)[NARR], const KK_FLOAT (&Tnd_ij)[NARR],
                                   const KK_FLOAT (&Tnd_ik)[NARR], const KK_FLOAT (&Tnd_jk)[NARR]) const
// Dense evaluation over the permutation-baked coefficient cube.  Every basis
// subscript is a loop counter and no address is taken, so with ORDER fixed at
// compile time the Tn/Tnd arrays can be held in registers instead of scratch.
//
// This is the CUDA path (use_streamed_3B == false): on H100 all six arrays fit
// without spilling, so it beats the streamed variant slightly.  On HIP the kernel
// is register-bound and poly_3B_dense_streamed wins instead.  The two produce
// bitwise-identical results.
{
  constexpr int DIM = ORDER + 1;
  static_assert(DIM <= NARR, "polynomial order exceeds basis array bound");

  auto coeffs = Kokkos::subview(c_dense3_params, type_idx, Kokkos::ALL);

  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0;

  int count = 0;
#pragma unroll
  for (int a = 0; a < DIM; a++) {
    const KK_FLOAT t0 = Tn_ij[a];
    const KK_FLOAT d0 = Tnd_ij[a];

#pragma unroll
    for (int b = 0; b < DIM; b++) {
      const KK_FLOAT t1 = Tn_ik[b];
      const KK_FLOAT d1 = Tnd_ik[b];
      const KK_FLOAT t01 = t0 * t1;

      // Accumulate the innermost (jk) sum, then fold in the outer factors once.
      KK_FLOAT S = 0.0, Sd = 0.0;
#pragma unroll
      for (int c = 0; c < DIM; c++) {
        const KK_FLOAT coeff = coeffs(count + c);
        S  += coeff * Tn_jk[c];
        Sd += coeff * Tnd_jk[c];
      }
      count += DIM;

      E  += t01 * S;
      F0 += d0 * t1 * S;
      F1 += d1 * t0 * S;
      F2 += t01 * Sd;
    }
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_streamed(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                   const ChebyAxis &ax_ij,
                                   const KK_FLOAT (&Tn_ik)[NARR], const KK_FLOAT (&Tnd_ik)[NARR],
                                   const KK_FLOAT (&Tn_jk)[NARR],
                                   const KK_FLOAT (&Tnd_jk)[NARR]) const
// Streams only the outermost pair axis (ij) from its Chebyshev recurrence; the ik
// and jk axes stay materialised.  Streaming ik as well was measured as neutral,
// because its recurrence has to restart once per outer iteration.
{
  constexpr int DIM = ORDER + 1;
  static_assert(DIM <= NARR, "polynomial order exceeds basis array bound");

  auto coeffs = Kokkos::subview(c_dense3_params, type_idx, Kokkos::ALL);

  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0;

  ChebyState st_ij;
  int count = 0;

#pragma unroll 1
  for (int a = 0; a < DIM; a++) {
    KK_FLOAT t0, d0;
    cheby_axis_step(ax_ij, a, st_ij, t0, d0);

#pragma unroll
    for (int b = 0; b < DIM; b++) {
      const KK_FLOAT t1 = Tn_ik[b];
      const KK_FLOAT d1 = Tnd_ik[b];

      const KK_FLOAT t01 = t0 * t1;

      // Accumulate the innermost (jk) sum, then fold in the outer factors once.
      KK_FLOAT S = 0.0, Sd = 0.0;
#pragma unroll
      for (int c = 0; c < DIM; c++) {
        const KK_FLOAT coeff = coeffs(count + c);
        S  += coeff * Tn_jk[c];
        Sd += coeff * Tnd_jk[c];
      }
      count += DIM;

      E  += t01 * S;
      F0 += d0 * t1 * S;
      F1 += d1 * t0 * S;
      F2 += t01 * Sd;
    }
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_horner(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                   const ChebyAxis &ax_ij, const ChebyAxis &ax_jk,
                                   const KK_FLOAT (&Tn_ik)[NARR],
                                   const KK_FLOAT (&Tnd_ik)[NARR]) const
// Streams the ij axis and takes the jk sum by Horner's rule, so only the ik axis
// is materialized.  See the declaration for the damping algebra and the
// registers-vs-ILP trade this is testing.
{
  constexpr int DIM = ORDER + 1;
  static_assert(DIM <= NARR, "polynomial order exceeds basis array bound");

  auto coeffs = Kokkos::subview(c_dense3_mono, type_idx, Kokkos::ALL);

  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0;

  ChebyState st_ij;
  int count = 0;

#pragma unroll 1
  for (int a = 0; a < DIM; a++) {
    KK_FLOAT t0, d0;
    cheby_axis_step(ax_ij, a, st_ij, t0, d0);

#pragma unroll
    for (int b = 0; b < DIM; b++) {
      const KK_FLOAT t1 = Tn_ik[b];
      const KK_FLOAT d1 = Tnd_ik[b];

      const KK_FLOAT t01 = t0 * t1;

      // Horner's descent over this row, highest power first, carrying the
      // derivative alongside the value.
      KK_FLOAT V = 0.0, D = 0.0;

#pragma unroll
      for (int c = DIM - 1; c >= 0; c--) {
        D = D * ax_jk.x + V;
        V = V * ax_jk.x + coeffs(count + c);
      }

      count += DIM;

      // Fold in the inner-cutoff damping; neutral (damp_fac 1, damp_add 0) in
      // range, so the common path costs one extra multiply-add.
      const KK_FLOAT Ddr = ax_jk.dx_dr * D;
      const KK_FLOAT S = V + ax_jk.damp_add * Ddr;
      const KK_FLOAT Sd = ax_jk.damp_fac * Ddr;

      E  += t01 * S;
      F0 += d0 * t1 * S;
      F1 += d1 * t0 * S;
      F2 += t01 * Sd;
    }
  }

  e = E;
  f[0] = F0;
  f[1] = F1;
  f[2] = F2;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int MAX_POLY>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_template(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                                   int tripidx,
                                   const KK_FLOAT *Tn_ij, const KK_FLOAT *Tn_ik,
                                   const KK_FLOAT *Tn_jk, const KK_FLOAT *Tnd_ij,
                                   const KK_FLOAT *Tnd_ik, const KK_FLOAT *Tnd_jk) const
// Same sum as poly_3B_dense_loop2, but with MAX_POLY known at compile time so the
// trip counts are constant.  Mirrors poly_3B_dense_template in
// src/MANYBODY/chimesFF.h.  Indices become constants after unrolling, which is
// what allows the Tn/Tnd arrays to live in registers instead of scratch.
{
  auto c_chimes_3b_params_tripidx = Kokkos::subview(c_chimes_3b_params,tripidx,Kokkos::ALL);

  int count = 0;
  for (int i = 0; i < MAX_POLY; i++) {
    const KK_FLOAT tn_ij = Tn_ij[i];
    const KK_FLOAT tnd_ij = Tnd_ij[i];

    for (int j = 0; j < MAX_POLY; j++) {
      const KK_FLOAT tn_ik = Tn_ik[j];
      const KK_FLOAT tnd_ik = Tnd_ik[j];
      const KK_FLOAT tn_ij_ik = tn_ij * tn_ik;

      for (int k = 0; k < MAX_POLY; k++) {
        const KK_FLOAT coeff = c_chimes_3b_params_tripidx[count];
        if (coeff != static_cast<KK_FLOAT>(0.0)) {
          const KK_FLOAT tn_jk = Tn_jk[k];
          const KK_FLOAT tnd_jk = Tnd_jk[k];

          e  += coeff * tn_ij_ik * tn_jk;
          f0 += coeff * tnd_ij * tn_ik * tn_jk;
          f1 += coeff * tnd_ik * tn_ij * tn_jk;
          f2 += coeff * tnd_jk * tn_ij_ik;
        }
        count++;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, int ncoeffs_3b, int tripidx,
                                               KK_FLOAT *Tn_ij, KK_FLOAT *Tn_ik, KK_FLOAT *Tn_jk,
                                               KK_FLOAT *Tnd_ij, KK_FLOAT *Tnd_ik, KK_FLOAT *Tnd_jk) const
// Compute the 3 body polynomial (e) and derivatives with respect to each pair distance (f0, f1, f2)
// (LEF) 4/02/26
{
  // loop_style 3 uses the templated evaluator: max_poly becomes a compile-time
  // constant so the triple loop unrolls and the Tn/Tnd arrays can be promoted
  // out of scratch memory into registers.
  const int loop_style = 3;

  e = 0.0;
  f0 = 0.0;
  f1 = 0.0;
  f2 = 0.0;

  if (ncoeffs_3b == 0) return;

  int max_poly = 0;
  const int loop_max = 1000;
  int i = 0;
  for (; i < loop_max; i++) {
    if (i * i * i == ncoeffs_3b) {
      max_poly = i;
      break;
    }
  }
  if (i == loop_max) {
    Kokkos::abort("Bad number of 3 body coefficients for dense evaluation");
  }

  if (loop_style == 1) {
    poly_3B_dense_loop1(max_poly, e, f0, f1, f2, ncoeffs_3b, tripidx, Tn_ij, Tn_ik, Tn_jk,
                        Tnd_ij, Tnd_ik, Tnd_jk);
  } else if (loop_style == 2) {
    poly_3B_dense_loop2(max_poly, e, f0, f1, f2, ncoeffs_3b, tripidx, Tn_ij, Tn_ik, Tn_jk,
                        Tnd_ij, Tnd_ik, Tnd_jk);
  } else if (loop_style == 3) {
    // Dispatch to a compile-time-sized instance.  Only orders that actually occur
    // are instantiated; anything larger falls back to the runtime-bound flavor.
    switch (max_poly) {
      case 1:  poly_3B_dense_template<1> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 2:  poly_3B_dense_template<2> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 3:  poly_3B_dense_template<3> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 4:  poly_3B_dense_template<4> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 5:  poly_3B_dense_template<5> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 6:  poly_3B_dense_template<6> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 7:  poly_3B_dense_template<7> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 8:  poly_3B_dense_template<8> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 9:  poly_3B_dense_template<9> (e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 10: poly_3B_dense_template<10>(e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 11: poly_3B_dense_template<11>(e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      case 12: poly_3B_dense_template<12>(e,f0,f1,f2,tripidx,Tn_ij,Tn_ik,Tn_jk,Tnd_ij,Tnd_ik,Tnd_jk); break;
      default:
        poly_3B_dense_loop2(max_poly, e, f0, f1, f2, ncoeffs_3b, tripidx, Tn_ij, Tn_ik, Tn_jk,
                            Tnd_ij, Tnd_ik, Tnd_jk);
    }
  } else {
    Kokkos::abort("Error: bad 3 body dense loop style");
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_loop1(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                                   int ncoeffs_3b, int tripidx,
                                   KK_FLOAT *Tn_ij, KK_FLOAT *Tn_ik,
                                   KK_FLOAT *Tn_jk, KK_FLOAT *Tnd_ij,
                                   KK_FLOAT *Tnd_ik, KK_FLOAT *Tnd_jk) const
{
  auto c_chimes_3b_params_tripidx = Kokkos::subview(c_chimes_3b_params,tripidx,Kokkos::ALL);

  #pragma unroll
  for (int count = 0; count < ncoeffs_3b; count++) {
    int l = count / (max_poly * max_poly);
    int m = (count / max_poly) % max_poly;
    int n = count % max_poly;

    const KK_FLOAT coeff = c_chimes_3b_params_tripidx[count];
    if (coeff != static_cast<KK_FLOAT>(0.0)) {
      const KK_FLOAT tn_ij = Tn_ij[l];
      const KK_FLOAT tnd_ij = Tnd_ij[l];
      const KK_FLOAT tn_ik = Tn_ik[m];
      const KK_FLOAT tnd_ik = Tnd_ik[m];
      const KK_FLOAT tn_jk = Tn_jk[n];
      const KK_FLOAT tnd_jk = Tnd_jk[n];

      e += coeff * tn_ij * tn_ik * tn_jk;
      f0 += coeff * tnd_ij * tn_ik * tn_jk;
      f1 += coeff * tnd_ik * tn_ij * tn_jk;
      f2 += coeff * tnd_jk * tn_ij * tn_ik;
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_3B_dense_loop2(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                                   int ncoeffs_3b, int tripidx,
                                   KK_FLOAT *Tn_ij, KK_FLOAT *Tn_ik,
                                   KK_FLOAT *Tn_jk, KK_FLOAT *Tnd_ij,
                                   KK_FLOAT *Tnd_ik, KK_FLOAT *Tnd_jk) const
{
  auto c_chimes_3b_params_tripidx = Kokkos::subview(c_chimes_3b_params,tripidx,Kokkos::ALL);

  int count = 0;
  for (int i = 0; i < max_poly; i++) {
    const KK_FLOAT tn_ij = Tn_ij[i];
    const KK_FLOAT tnd_ij = Tnd_ij[i];

    for (int j = 0; j < max_poly; j++) {
      const KK_FLOAT tn_ik = Tn_ik[j];
      const KK_FLOAT tnd_ik = Tnd_ik[j];
      const KK_FLOAT tn_ij_ik = tn_ij * tn_ik;

      for (int k = 0; k < max_poly; k++) {
        const KK_FLOAT coeff = c_chimes_3b_params_tripidx[count];
        if (coeff != static_cast<KK_FLOAT>(0.0)) {
          const KK_FLOAT tn_jk = Tn_jk[k];
          const KK_FLOAT tnd_jk = Tnd_jk[k];

          e += coeff * tn_ij_ik * tn_jk;
          f0 += coeff * tnd_ij * tn_ik * tn_jk;
          f1 += coeff * tnd_ik * tn_ij * tn_jk;
          f2 += coeff * tnd_jk * tn_ij_ik;
        }
        count++;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B_permuted(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                          const KK_FLOAT* Tn_ij, const KK_FLOAT* Tn_ik, const KK_FLOAT* Tn_il,
                          const KK_FLOAT* Tn_jk, const KK_FLOAT* Tn_jl, const KK_FLOAT* Tn_kl,
                          const KK_FLOAT* Tnd_ij, const KK_FLOAT* Tnd_ik, const KK_FLOAT* Tnd_il,
                          const KK_FLOAT* Tnd_jk, const KK_FLOAT* Tnd_jl, const KK_FLOAT* Tnd_kl) const
// Same sum as poly_4B, but over the permutation-baked sparse table: the six powers
// of each coefficient are already in runtime pair order, so this reads them
// directly instead of gathering them through pair_int_quad_map into a local array.
// Caller must have checked c_perm4_beg(type_idx) >= 0.
{
  KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0, F3 = 0.0, F4 = 0.0, F5 = 0.0;

  const int c0 = c_perm4_beg(type_idx);
  const int c1 = c_perm4_end(type_idx);

  for (int c = c0; c < c1; c++) {
    const KK_FLOAT coeff = c_perm4_c(c);

    const KK_FLOAT t0 = Tn_ij[c_perm4_pow(c,0)];
    const KK_FLOAT t1 = Tn_ik[c_perm4_pow(c,1)];
    const KK_FLOAT t2 = Tn_il[c_perm4_pow(c,2)];
    const KK_FLOAT t3 = Tn_jk[c_perm4_pow(c,3)];
    const KK_FLOAT t4 = Tn_jl[c_perm4_pow(c,4)];
    const KK_FLOAT t5 = Tn_kl[c_perm4_pow(c,5)];

    const KK_FLOAT d0 = Tnd_ij[c_perm4_pow(c,0)];
    const KK_FLOAT d1 = Tnd_ik[c_perm4_pow(c,1)];
    const KK_FLOAT d2 = Tnd_il[c_perm4_pow(c,2)];
    const KK_FLOAT d3 = Tnd_jk[c_perm4_pow(c,3)];
    const KK_FLOAT d4 = Tnd_jl[c_perm4_pow(c,4)];
    const KK_FLOAT d5 = Tnd_kl[c_perm4_pow(c,5)];

    // Share the partial products between the energy and the six derivatives.
    const KK_FLOAT t012 = t0 * t1 * t2;
    const KK_FLOAT t34 = t3 * t4;
    const KK_FLOAT t345 = t34 * t5;
    const KK_FLOAT ct345 = coeff * t345;

    E  += t012 * ct345;
    F0 += d0 * t1 * t2 * ct345;
    F1 += d1 * t0 * t2 * ct345;
    F2 += d2 * t0 * t1 * ct345;
    F3 += coeff * t012 * d3 * t4 * t5;
    F4 += coeff * t012 * t3 * d4 * t5;
    F5 += coeff * t012 * t34 * d5;
  }

  e = E;
  f[0] = F0; f[1] = F1; f[2] = F2;
  f[3] = F3; f[4] = F4; f[5] = F5;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B(KK_FLOAT &e, KK_FLOAT *f, int ncoeffs_4b, int quadidx, int idx,
                                         KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                                         KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                                         KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                                         KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const
// Compute the 4 body polynomial (e) and derivatives with respect to each pair distance (f)
// (LEF) 3/11/26
{
  constexpr int npairs = 6;
  int powers[npairs],quad_map_idx[npairs];

  e = 0;
  for (int i = 0; i < npairs; i++) f[i] = 0.0;

  for (int i = 0; i < npairs; i++) quad_map_idx[i] = c_pair_int_quad_map(idx,i);

  auto c_chimes_4b_params_quadidx = Kokkos::subview(c_chimes_4b_params,quadidx,Kokkos::ALL);
  auto c_chimes_4b_powers_quadidx = Kokkos::subview(c_chimes_4b_powers,quadidx,Kokkos::ALL,Kokkos::ALL);

  #pragma unroll
  for (int coeffs = 0; coeffs < ncoeffs_4b; coeffs++) {
    const KK_FLOAT coeff = c_chimes_4b_params_quadidx(coeffs);

    for (int i = 0; i < npairs; i++) powers[i] = c_chimes_4b_powers_quadidx(coeffs,quad_map_idx[i]);

    const KK_FLOAT Tn_ij_ik_il = Tn_ij[powers[0]] * Tn_ik[powers[1]] * Tn_il[powers[2]];
    const KK_FLOAT Tn_jk_jl = Tn_jk[powers[3]] * Tn_jl[powers[4]];
    const KK_FLOAT Tn_kl_5 = Tn_kl[powers[5]];

    e += coeff * Tn_ij_ik_il * Tn_jk_jl * Tn_kl_5;

    f[0] += coeff * Tnd_ij[powers[0]] * Tn_ik[powers[1]] * Tn_il[powers[2]] * Tn_jk_jl * Tn_kl_5;
    f[1] += coeff * Tnd_ik[powers[1]] * Tn_ij[powers[0]] * Tn_il[powers[2]] * Tn_jk_jl * Tn_kl_5;
    f[2] += coeff * Tnd_il[powers[2]] * Tn_ij[powers[0]] * Tn_ik[powers[1]] * Tn_jk_jl * Tn_kl_5;
    f[3] += coeff * Tnd_jk[powers[3]] * Tn_ij_ik_il * Tn_jl[powers[4]] * Tn_kl_5;
    f[4] += coeff * Tnd_jl[powers[4]] * Tn_ij_ik_il * Tn_jk[powers[3]] * Tn_kl_5;
    f[5] += coeff * Tnd_kl[powers[5]] * Tn_ij_ik_il * Tn_jk_jl;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B_dense(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3, KK_FLOAT &f4,
                             KK_FLOAT &f5, int ncoeffs_4b, int quadidx,
                             KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                             KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                             KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                             KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const
// Compute the 3 body polynomial (e) and derivatives with respect to each pair distance (f0, f1, f2)
// (LEF) 4/02/26
{
  const int loop_style = 2;

  e = 0.0;
  f0 = 0.0;
  f1 = 0.0;
  f2 = 0.0;
  f3 = 0.0;
  f4 = 0.0;
  f5 = 0.0;

  if (ncoeffs_4b == 0) return;

  int max_poly = 0;
  const int loop_max = 100;
  int i = 0;
  for (; i < loop_max; i++) {
    if (i * i * i * i * i * i == ncoeffs_4b) {
      max_poly = i;
      break;
    }
  }
  if (i == loop_max) {
    Kokkos::abort("Bad number of 4 body coefficients for dense evaluation");
  }

  if (loop_style == 1) {
    poly_4B_dense_loop1(max_poly, e, f0, f1, f2, f3, f4, f5, ncoeffs_4b, quadidx, Tn_ij, Tn_ik,
                        Tn_il, Tn_jk, Tn_jl, Tn_kl, Tnd_ij, Tnd_ik, Tnd_il, Tnd_jk, Tnd_jl, Tnd_kl);
  } else if (loop_style == 2) {
    poly_4B_dense_loop2(max_poly, e, f0, f1, f2, f3, f4, f5, ncoeffs_4b, quadidx, Tn_ij, Tn_ik,
                        Tn_il, Tn_jk, Tn_jl, Tn_kl, Tnd_ij, Tnd_ik, Tnd_il, Tnd_jk, Tnd_jl, Tnd_kl);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B_dense_loop1(
    int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3, KK_FLOAT &f4, KK_FLOAT &f5,
    int ncoeffs_4b, int quadidx, KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik,
    KK_FLOAT* Tn_il, KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
    KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il, KK_FLOAT* Tnd_jk,
    KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const
{
  auto c_chimes_4b_params_quadidx = Kokkos::subview(c_chimes_4b_params,quadidx,Kokkos::ALL);

  int max_poly_pow[6];
  max_poly_pow[5] = 1;

  for (int l = 4; l >= 0; l--) { max_poly_pow[l] = max_poly_pow[l + 1] * max_poly; }

  #pragma unroll
  for (int count = 0; count < ncoeffs_4b; count++) {
    if (c_chimes_4b_params_quadidx[count] != 0.0) {
      int index[6];
      for (int i = 0; i < 6; i++) { index[i] = (count / max_poly_pow[i]) % max_poly; }
      const KK_FLOAT tn_ij = Tn_ij[index[0]];
      const KK_FLOAT tnd_ij = Tnd_ij[index[0]];
      const KK_FLOAT tn_ik = Tn_ik[index[1]];
      const KK_FLOAT tnd_ik = Tnd_ik[index[1]];
      const KK_FLOAT tn_il = Tn_il[index[2]];
      const KK_FLOAT tnd_il = Tnd_il[index[2]];
      const KK_FLOAT tn_jk = Tn_jk[index[3]];
      const KK_FLOAT tnd_jk = Tnd_jk[index[3]];
      const KK_FLOAT tn_jl = Tn_jl[index[4]];
      const KK_FLOAT tnd_jl = Tnd_jl[index[4]];
      const KK_FLOAT tn_kl = Tn_kl[index[5]];
      const KK_FLOAT tnd_kl = Tnd_kl[index[5]];
      const KK_FLOAT coeff = c_chimes_4b_params_quadidx[count];

      const KK_FLOAT Tn_jk_jl = tn_jk * tn_jl;
      const KK_FLOAT Tn_ij_ik_il = tn_ij * tn_ik * tn_il;

      e += coeff * Tn_ij_ik_il * Tn_jk_jl * tn_kl;

      f0 += coeff * tnd_ij * tn_ik * tn_il * Tn_jk_jl * tn_kl;
      f1 += coeff * tnd_ik * tn_ij * tn_il * Tn_jk_jl * tn_kl;
      f2 += coeff * tnd_il * tn_ij * tn_ik * Tn_jk_jl * tn_kl;
      f3 += coeff * tnd_jk * Tn_ij_ik_il * tn_jl * tn_kl;
      f4 += coeff * tnd_jl * Tn_ij_ik_il * tn_jk * tn_kl;
      f5 += coeff * tnd_kl * Tn_ij_ik_il * Tn_jk_jl;
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::poly_4B_dense_loop2(
    int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3, KK_FLOAT &f4, KK_FLOAT &f5,
    int ncoeffs_4b, int quadidx, KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik,
    KK_FLOAT* Tn_il, KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
    KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il, KK_FLOAT* Tnd_jk,
    KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const
{
  auto c_chimes_4b_params_quadidx = Kokkos::subview(c_chimes_4b_params,quadidx,Kokkos::ALL);

  int count = 0;
  for (int i = 0; i < max_poly; i++) {
    const KK_FLOAT tn_ij = Tn_ij[i];
    const KK_FLOAT tnd_ij = Tnd_ij[i];
    for (int j = 0; j < max_poly; j++) {
      const KK_FLOAT tn_ik = Tn_ik[j];
      const KK_FLOAT tnd_ik = Tnd_ik[j];
      for (int l = 0; l < max_poly; l++) {
        const KK_FLOAT tn_il = Tn_il[l];
        const KK_FLOAT tnd_il = Tnd_il[l];
        const KK_FLOAT Tn_ij_ik_il = tn_ij * tn_ik * tn_il;
        for (int m = 0; m < max_poly; m++) {
          const KK_FLOAT tn_jk = Tn_jk[m];
          const KK_FLOAT tnd_jk = Tnd_jk[m];
          for (int n = 0; n < max_poly; n++) {
            const KK_FLOAT tn_jl = Tn_jl[n];
            const KK_FLOAT tnd_jl = Tnd_jl[n];
            const KK_FLOAT Tn_jk_jl = tn_jk * tn_jl;
            for (int o = 0; o < max_poly; o++) {
              const KK_FLOAT tn_kl = Tn_kl[o];
              const KK_FLOAT tnd_kl = Tnd_kl[o];

              if (c_chimes_4b_params_quadidx[count] != 0.0) {
                const KK_FLOAT coeff = c_chimes_4b_params_quadidx[count];

                e += coeff * Tn_ij_ik_il * Tn_jk_jl * tn_kl;

                f0 += coeff * tnd_ij * tn_ik * tn_il * Tn_jk_jl * tn_kl;
                f1 += coeff * tnd_ik * tn_ij * tn_il * Tn_jk_jl * tn_kl;
                f2 += coeff * tnd_il * tn_ij * tn_ik * Tn_jk_jl * tn_kl;
                f3 += coeff * tnd_jk * Tn_ij_ik_il * tn_jl * tn_kl;
                f4 += coeff * tnd_jl * Tn_ij_ik_il * tn_jk * tn_kl;
                f5 += coeff * tnd_kl * Tn_ij_ik_il * Tn_jk_jl;
              }
              count++;
            }
          }
        }
      }
    }
  }
}

/* ----------------------------------------------------------------------
   Tables for the owner-atom team kernel of the 4-body term.  See the
   declarations in chimesFF_kokkos.h; team4b_ok records whether the kernel can
   evaluate this parameter set exactly as compute_4B does.
------------------------------------------------------------------------- */

template<class DeviceType>
void chimesFFKokkos<DeviceType>::build_team4b_tables()
{
  team4b_ok = false;

  const int n = natmtyps;
  if ((poly_orders[2] <= 0) || !perm4_built || (n < 1) || (n > T4_NTYPE)) return;

  const int npt = (int) morse_var.size();

  // The kernel caches one basis per unordered pair of slots, so the pair type
  // must not depend on the order of its two atoms.
  for (int a = 0; a < n; a++)
    for (int b = 0; b < n; b++)
      if (atom_int_pair_map[a * n + b] != atom_int_pair_map[b * n + a]) return;

  // One (inner, outer) 4-body cutoff per pair type, collected exactly as
  // compute_4B looks them up: chimes_4b_cutoff(quadidx, pair_int_quad_map(idx,p), *).
  std::vector<double> inner(npt, -1.0), outer(npt, -1.0);

  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        for (int l = 0; l < n; l++) {
          const int idx = ((i * n + j) * n + k) * n + l;
          const int quadidx = atom_int_quad_map[idx];
          if (quadidx < 0) continue;

          const std::vector<int> &map = pair_int_quad_map[idx];
          const int pidx[6] = {atom_int_pair_map[i * n + j], atom_int_pair_map[i * n + k],
                               atom_int_pair_map[i * n + l], atom_int_pair_map[j * n + k],
                               atom_int_pair_map[j * n + l], atom_int_pair_map[k * n + l]};

          for (int p = 0; p < 6; p++) {
            const int pt = pidx[p];
            if ((pt < 0) || (pt >= npt)) return;
            const double in = chimes_4b_cutoff[quadidx][0][map[p]];
            const double out = chimes_4b_cutoff[quadidx][1][map[p]];
            if (inner[pt] < 0.0) {
              inner[pt] = in;
              outer[pt] = out;
            } else if ((inner[pt] != in) || (outer[pt] != out))
              return;
          }
        }

  // Coefficients: the permutation-baked table, with the powers packed.
  auto h_beg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_perm4_beg);
  auto h_end = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_perm4_end);
  auto h_pow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_perm4_pow);
  auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_perm4_c);

  const int nrec = (int) h_c.extent(0);
  LAMMPS_NS::MemKK::realloc_kokkos(d_t4_rec, "chimes:t4_rec", nrec);
  auto h_rec = Kokkos::create_mirror_view(d_t4_rec);

  const int ntypes4 = n * n * n * n;
  std::vector<int> used(nrec, 0);

  for (int t = 0; t < ntypes4; t++) {
    if (h_beg(t) < 0) continue;
    for (int c = h_beg(t); c < h_end(t); c++) used[c] = 1;
  }

  const unsigned int qbytes = 2 * sizeof(KK_FLOAT);     // one (T,T') pair

  for (int c = 0; c < nrec; c++) {
    unsigned int off[6] = {0, 0, 0, 0, 0, 0};
    if (used[c])
      for (int p = 0; p < 6; p++) {
        const int q = h_pow(c, p);
        if ((q < 0) || (q >= T4_NB)) return;
        off[p] = (unsigned int) q * qbytes;
      }
    h_rec(c).c = used[c] ? h_c(c) : 0.0;
    h_rec(c).off_a = off[0] | (off[1] << 8) | (off[2] << 16) | (off[3] << 24);
    h_rec(c).off_b = off[4] | (off[5] << 8);
  }

  // Per type pair: Morse lambda and cutoffs, the same doubles the flat path reads.
  std::vector<double> pair4((size_t) n * n * 4, 0.0);

  for (int a = 0; a < n; a++)
    for (int b = 0; b < n; b++) {
      const int pt = atom_int_pair_map[a * n + b];
      double *row = &pair4[(size_t) (a * n + b) * 4];
      if ((pt < 0) || (pt >= npt)) continue;
      row[0] = morse_var[pt];
      row[1] = (inner[pt] < 0.0) ? 0.0 : inner[pt];
      row[2] = (outer[pt] < 0.0) ? 0.0 : outer[pt];    // 0: never inside, no 4-body type uses it
      row[3] = chimes_2b_cutoff[pt][1];
    }

  // Valid fourth-atom types per leading triplet, and the ordering buckets: per
  // owner type, the n^3 trailing type triplets ranked by coefficient count.
  std::vector<int> vmask((size_t) n * n * n, 0), bkt(ntypes4, 0);

  for (int ti = 0; ti < n; ti++) {
    std::vector<std::pair<int,int>> rank;   // (-ncoeff, idx)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        for (int l = 0; l < n; l++) {
          const int idx = ((ti * n + j) * n + k) * n + l;
          if (atom_int_quad_map[idx] < 0) continue;
          vmask[(ti * n + j) * n + k] |= (1 << l);
          const int nc = (h_beg(idx) < 0) ? 0 : (h_end(idx) - h_beg(idx));
          rank.emplace_back(-nc, idx);
        }
    std::sort(rank.begin(), rank.end());
    const int nr = (int) rank.size();
    for (int r = 0; r < nr; r++)
      bkt[rank[r].second] = (int) (((long) r * T4_NBUCKET) / nr);
  }

  auto copy_int = [&](typename AT::t_int_1d &d, const std::vector<int> &h, const char *name) {
    LAMMPS_NS::MemKK::realloc_kokkos(d, name, std::max((int) h.size(), 1));
    auto hv = Kokkos::create_mirror_view(d);
    for (int m = 0; m < (int) h.size(); m++) hv[m] = h[m];
    Kokkos::deep_copy(d, hv);
  };

  copy_int(d_t4_vmask, vmask, "chimes:t4_vmask");
  copy_int(d_t4_bkt, bkt, "chimes:t4_bkt");

  // The transform constants are evaluated by the device, so they carry the
  // bits that set_cheby_polys computes inline in the kernels.
  LAMMPS_NS::MemKK::realloc_kokkos(d_t4_pair, "chimes:t4_pair", n * n * (int) T4P_N);
  auto h_pair = Kokkos::create_mirror_view(d_t4_pair);
  for (int m = 0; m < n * n; m++)
    for (int f = 0; f < (int) T4P_N; f++)
      h_pair[m * T4P_N + f] = (f < 4) ? pair4[(size_t) m * 4 + f] : 0.0;
  Kokkos::deep_copy(d_t4_pair, h_pair);
  auto d_pair = d_t4_pair;
  Kokkos::parallel_for("chimes:t4_axis", Kokkos::RangePolicy<DeviceType>(0, n * n),
    KOKKOS_LAMBDA(const int m) {
      const int o = m * T4P_N;
      const KK_FLOAT outer = d_pair(o + T4P_OUTER);
      d_pair(o + T4P_OUT2) = outer * outer;
      if (outer > 0.0) {
        KK_FLOAT inv_morse, x_avg, inv_x_diff;
        team4b_axis(d_pair(o + T4P_MORSE), d_pair(o + T4P_INNER), outer, inv_morse, x_avg,
                    inv_x_diff);
        d_pair(o + T4P_INVM) = inv_morse;
        d_pair(o + T4P_XAVG) = x_avg;
        d_pair(o + T4P_INVXD) = inv_x_diff;
      }
    });
  Kokkos::fence();

  Kokkos::deep_copy(d_t4_rec, h_rec);

  // The seed-hoisted layout: per type, the coefficients grouped by their l-part
  // powers (il, jl, kl), groups in order of first appearance, coefficients in
  // their original order within a group.
  {
    std::vector<Team4BRec> hr;
    std::vector<int> hbeg(ntypes4, 0), hend(ntypes4, 0);

    for (int t = 0; t < ntypes4; t++) {
      hbeg[t] = (int) hr.size();
      if (h_beg(t) >= 0) {
        std::vector<int> key, cnt;
        std::vector<std::vector<int>> mem;
        for (int c = h_beg(t); c < h_end(t); c++) {
          const int k = (h_pow(c, 2) * T4_NB + h_pow(c, 4)) * T4_NB + h_pow(c, 5);
          int g = 0;
          while ((g < (int) key.size()) && (key[g] != k)) g++;
          if (g == (int) key.size()) {
            key.push_back(k);
            mem.emplace_back();
          }
          mem[g].push_back(c);
        }
        // Fixed stride: every group is a header and exactly two inner records, so
        // the evaluator knows where the next group starts before it has read
        // this one.  Longer groups are split (the header repeats), a single
        // coefficient is padded with a zero one, which adds exact zeros.
        for (int g = 0; g < (int) key.size(); g++) {
          const int c0 = mem[g][0];
          for (int m = 0; m < (int) mem[g].size(); m += 2) {
            Team4BRec h;
            h.c = 0.0;
            h.off_a = (h_pow(c0, 2) * qbytes) | ((h_pow(c0, 4) * qbytes) << 8) |
                      ((h_pow(c0, 5) * qbytes) << 16);
            h.off_b = 0;
            hr.push_back(h);
            for (int k = m; k < m + 2; k++) {
              Team4BRec e;
              e.c = 0.0;
              e.off_a = 0;
              e.off_b = 0;
              if (k < (int) mem[g].size()) {
                const int c = mem[g][k];
                e.c = h_c(c);
                e.off_a = (h_pow(c, 0) * qbytes) | ((h_pow(c, 1) * qbytes) << 8) |
                          ((h_pow(c, 3) * qbytes) << 16);
              }
              hr.push_back(e);
            }
          }
        }
      }
      hend[t] = (int) hr.size();
    }

    LAMMPS_NS::MemKK::realloc_kokkos(d_t4_hrec, "chimes:t4_hrec", std::max((int) hr.size(), 1));
    auto h_hr = Kokkos::create_mirror_view(d_t4_hrec);
    for (int m = 0; m < (int) hr.size(); m++) h_hr(m) = hr[m];
    Kokkos::deep_copy(d_t4_hrec, h_hr);
    copy_int(d_t4_hbeg, hbeg, "chimes:t4_hbeg");
    copy_int(d_t4_hend, hend, "chimes:t4_hend");
  }

  team4b_ok = true;
}

/* ----------------------------------------------------------------------
   Do the device cluster builds find every cluster pair style chimesFF finds?

   chimesFF takes every triplet (quadruplet) whose pairs are all inside the
   largest 3-body (4-body) cutoff and lets compute_3B (compute_4B) apply the
   cutoffs of its type.  The device builds instead grow a triplet (i,j,k) from
   a 2-body pair (i,j) and a quadruplet (i,j,k,l) from a valid triplet
   (i,j,k), testing those with the 2-body and 3-body cutoffs of their types,
   so they find the same clusters only if, for every ordering of every
   cluster type's atoms,
     - the 3-body cutoff of the triplet's pair ij is no larger than the
       2-body cutoff of that pair, and
     - the quadruplet's triplet (i,j,k) has 3-body terms, and the
       quadruplet's cutoffs on ij, ik and jk are no larger than that
       triplet's.
   Each ordering can occur, since the atom with the lowest ordering key is i.
------------------------------------------------------------------------- */

template<class DeviceType>
std::string chimesFFKokkos<DeviceType>::cutoff_nesting_issue() const
{
  const int n = natmtyps;
  std::ostringstream os;

  if (poly_orders[1] > 0)
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++)
        for (int c = 0; c < n; c++) {
          const int idx = (a * n + b) * n + c;
          const int trip = atom_int_trip_map[idx];
          if (trip < 0) continue;

          const double c3 = chimes_3b_cutoff[trip][1][pair_int_trip_map[idx][0]];
          const double c2 = chimes_2b_cutoff[atom_int_pair_map[a * n + b]][1];
          if (c3 > c2) {
            os << "the 3-body cutoff " << c3 << " of the " << atmtyps[a] << "-" << atmtyps[b]
               << " pair in " << atmtyps[a] << " " << atmtyps[b] << " " << atmtyps[c]
               << " triplets is larger than its 2-body cutoff " << c2;
            return os.str();
          }
        }

  if (poly_orders[2] > 0)
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++)
        for (int c = 0; c < n; c++)
          for (int d = 0; d < n; d++) {
            const int idx4 = ((a * n + b) * n + c) * n + d;
            const int quad = atom_int_quad_map[idx4];
            if (quad < 0) continue;

            const int idx3 = (a * n + b) * n + c;
            const int trip = (poly_orders[1] > 0) ? atom_int_trip_map[idx3] : -1;
            if (trip < 0) {
              os << "the " << atmtyps[a] << " " << atmtyps[b] << " " << atmtyps[c] << " "
                 << atmtyps[d] << " quadruplets have 4-body terms but the " << atmtyps[a]
                 << " " << atmtyps[b] << " " << atmtyps[c] << " triplets have no 3-body terms";
              return os.str();
            }

            // quadruplet pairs ij, ik, jk are its pairs 0, 1, 3 and the triplet's 0, 1, 2
            const int q4[3] = {0, 1, 3};
            const int pa[3] = {a, a, b};
            const int pb[3] = {b, c, c};
            for (int s = 0; s < 3; s++) {
              const double c4 = chimes_4b_cutoff[quad][1][pair_int_quad_map[idx4][q4[s]]];
              const double c3 = chimes_3b_cutoff[trip][1][pair_int_trip_map[idx3][s]];
              if (c4 > c3) {
                os << "the 4-body cutoff " << c4 << " of the " << atmtyps[pa[s]] << "-"
                   << atmtyps[pb[s]] << " pair in " << atmtyps[a] << " " << atmtyps[b] << " "
                   << atmtyps[c] << " " << atmtyps[d]
                   << " quadruplets is larger than its 3-body cutoff " << c3 << " in "
                   << atmtyps[a] << " " << atmtyps[b] << " " << atmtyps[c] << " triplets";
                return os.str();
              }
            }
          }

  return "";
}

/* ----------------------------------------------------------------------
   Is the energy of every cluster independent of the order of its atoms?

   chimesFF orders a cluster's atoms by atom ID; the device kernels may order
   them by another key (PairCHIMESKokkos::order_keys).  That gives the same
   energy only if, for every cluster type and every reordering of its atoms,
   each pair of atoms gets the same pair type, the same inner and outer
   cutoffs, and the coefficients the same powers.  Cutoffs or coefficients
   that differ between two pairs of the same kind in one cluster type (two
   C-H pairs of a C C H triplet, say) make it depend on which C is first.
------------------------------------------------------------------------- */

template<class DeviceType>
std::string chimesFFKokkos<DeviceType>::order_dependence_issue() const
{
  const int n = natmtyps;

  for (int a = 0; a < n; a++)
    for (int b = 0; b < n; b++)
      if (atom_int_pair_map[a * n + b] != atom_int_pair_map[b * n + a])
        return "the " + atmtyps[a] + "-" + atmtyps[b] + " pair type depends on the order of its atoms";

  for (int nb = 3; nb <= 4; nb++) {
    if (poly_orders[nb - 2] <= 0) continue;

    const std::vector<int> &amap = (nb == 3) ? atom_int_trip_map : atom_int_quad_map;
    const std::vector<std::vector<int>> &pmap = (nb == 3) ? pair_int_trip_map : pair_int_quad_map;
    const std::vector<std::vector<std::vector<double>>> &cut = (nb == 3) ? chimes_3b_cutoff : chimes_4b_cutoff;
    const std::vector<std::vector<std::vector<int>>> &pows = (nb == 3) ? chimes_3b_powers : chimes_4b_powers;
    const std::vector<std::vector<double>> &pars = (nb == 3) ? chimes_3b_params : chimes_4b_params;
    const std::vector<int> &ncf = (nb == 3) ? ncoeffs_3b : ncoeffs_4b;
    const std::string what = (nb == 3) ? " triplets" : " quadruplets";

    // runtime pair p joins positions pa[p] < pb[p] (ij, ik, jk / ij, ik, il, jk, jl, kl)
    int np = 0, pa[6], pb[6], pos[4][4];
    for (int x = 0; x < nb; x++)
      for (int y = x + 1; y < nb; y++) {
        pa[np] = x;
        pb[np] = y;
        pos[x][y] = pos[y][x] = np;
        np++;
      }

    typedef std::pair<std::array<int,6>, double> Term;
    std::vector<Term> ref, cur;

    const int ntup = (nb == 3) ? n * n * n : n * n * n * n;
    for (int tup = 0; tup < ntup; tup++) {
      // one ordering per cluster type: the non-decreasing one
      int t[4], r = tup;
      for (int x = nb - 1; x >= 0; x--) {
        t[x] = r % n;
        r /= n;
      }
      bool sorted = true;
      for (int x = 1; x < nb; x++) sorted = sorted && (t[x - 1] <= t[x]);
      if (!sorted) continue;

      const int cl = amap[tup];
      std::string name;
      for (int x = 0; x < nb; x++) name += std::string(x ? " " : "") + atmtyps[t[x]];

      if (cl >= 0) {
        ref.clear();
        for (int c = 0; c < ncf[cl]; c++) {
          Term e;
          e.first.fill(0);
          for (int p = 0; p < np; p++) e.first[p] = pows[cl][c][pmap[tup][p]];
          e.second = pars[cl][c];
          ref.push_back(e);
        }
        std::sort(ref.begin(), ref.end());
      }

      // ordering s puts atom s[x] of the reference ordering at position x
      int s[4] = {0, 1, 2, 3};
      do {
        int idx = 0;
        for (int x = 0; x < nb; x++) idx = idx * n + t[s[x]];
        if (amap[idx] != cl)
          return "the " + name + what + " get different parameters depending on the order of their atoms";
        if (cl < 0) continue;

        // runtime pair p of this ordering is pair q[p] of the reference one
        int q[6];
        for (int p = 0; p < np; p++) {
          q[p] = pos[s[pa[p]]][s[pb[p]]];
          const int sl = pmap[idx][p], sl0 = pmap[tup][q[p]];
          if ((cut[cl][0][sl] != cut[cl][0][sl0]) || (cut[cl][1][sl] != cut[cl][1][sl0]))
            return "two pairs of the same kind in " + name + what + " have different cutoffs";
        }

        cur.clear();
        for (int c = 0; c < ncf[cl]; c++) {
          Term e;
          e.first.fill(0);
          for (int p = 0; p < np; p++) e.first[q[p]] = pows[cl][c][pmap[idx][p]];
          e.second = pars[cl][c];
          cur.push_back(e);
        }
        std::sort(cur.begin(), cur.end());
        if (cur != ref)
          return "the coefficients of " + name + what +
            " are not symmetric under exchanging atoms of the same kind";
      } while (std::next_permutation(s, s + nb));
    }
  }

  return "";
}

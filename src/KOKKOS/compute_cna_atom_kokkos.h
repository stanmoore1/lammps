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

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(cna/atom/kk,ComputeCNAAtomKokkos<LMPDeviceType>);
ComputeStyle(cna/atom/kk/device,ComputeCNAAtomKokkos<LMPDeviceType>);
ComputeStyle(cna/atom/kk/host,ComputeCNAAtomKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_COMPUTE_CNA_ATOM_KOKKOS_H
#define LMP_COMPUTE_CNA_ATOM_KOKKOS_H

#include "compute_cna_atom.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

struct TagComputeCNAAtomNearest{};
struct TagComputeCNAAtomPattern{};

template<class DeviceType>
class ComputeCNAAtomKokkos : public ComputeCNAAtom {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef int value_type;

  ComputeCNAAtomKokkos(class LAMMPS *, int, char **);
  ~ComputeCNAAtomKokkos() override;
  void init() override;
  void compute_peratom() override;

  // nearest neighbors of each owned atom; counts atoms with too many

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagComputeCNAAtomNearest, const int &, int &) const;

  // CNA pattern of each owned atom; counts too many common neighbors

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagComputeCNAAtomPattern, const int &, int &) const;

 protected:
  int nlocal;

  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_int_1d_randomread mask;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;

  DAT::ttransform_kkfloat_1d k_pattern;
  typename AT::t_kkfloat_1d d_pattern;

  // nearest neighbors within the cutoff for every owned atom: the
  // second kernel needs the lists of the neighbors of an atom, too

  typename AT::t_int_2d d_nearest;
  typename AT::t_int_1d d_nnearest;

  int groupbit_kk;
};

}    // namespace LAMMPS_NS

#endif
#endif

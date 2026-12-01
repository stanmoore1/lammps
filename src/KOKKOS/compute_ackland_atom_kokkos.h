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
ComputeStyle(ackland/atom/kk,ComputeAcklandAtomKokkos<LMPDeviceType>);
ComputeStyle(ackland/atom/kk/device,ComputeAcklandAtomKokkos<LMPDeviceType>);
ComputeStyle(ackland/atom/kk/host,ComputeAcklandAtomKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_COMPUTE_ACKLAND_ATOM_KOKKOS_H
#define LMP_COMPUTE_ACKLAND_ATOM_KOKKOS_H

#include "compute_ackland_atom.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

template<int LEGACY>
struct TagComputeAcklandAtom{};

template<class DeviceType>
class ComputeAcklandAtomKokkos : public ComputeAcklandAtom {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  ComputeAcklandAtomKokkos(class LAMMPS *, int, char **);
  ~ComputeAcklandAtomKokkos() override;
  void init() override;
  void compute_peratom() override;

  template<int LEGACY>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagComputeAcklandAtom<LEGACY>, const int&) const;

  // device version of the select2() helper of the CPU style

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void select2_kk(int k, int n, int ii) const;

 protected:
  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_int_1d_randomread mask;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;

  DAT::ttransform_kkfloat_1d k_structure;
  typename AT::t_kkfloat_1d d_structure;

  // per-atom scratch, so that the kernel needs no dynamic allocation.
  // the squared distances are kept in double precision, so that the
  // classification is the same as with the CPU style in all precision modes

  Kokkos::View<double**, DeviceType> d_distsq;
  typename AT::t_int_2d d_nearest;

  double cutsq;
  int groupbit_kk;
};

}    // namespace LAMMPS_NS

#endif
#endif

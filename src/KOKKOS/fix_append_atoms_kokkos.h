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

#ifdef FIX_CLASS
// clang-format off
FixStyle(append/atoms/kk,FixAppendAtomsKokkos<LMPDeviceType>);
FixStyle(append/atoms/kk/device,FixAppendAtomsKokkos<LMPDeviceType>);
FixStyle(append/atoms/kk/host,FixAppendAtomsKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_FIX_APPEND_ATOMS_KOKKOS_H
#define LMP_FIX_APPEND_ATOMS_KOKKOS_H

#include "fix_append_atoms.h"
#include "kokkos_type.h"
#include "rand_pool_wrap_kokkos.h"

#include <Kokkos_Random.hpp>

namespace LAMMPS_NS {

// TEMP enables the Langevin region below zhi; RMASS selects per-atom masses

template<int TEMP, int RMASS> struct TagFixAppendAtomsPostForce{};

template<class DeviceType>
class FixAppendAtomsKokkos : public FixAppendAtoms {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  FixAppendAtomsKokkos(class LAMMPS *, int, char **);
  ~FixAppendAtomsKokkos() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;

  template<int TEMP, int RMASS>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagFixAppendAtomsPostForce<TEMP,RMASS>, const int&) const;

 protected:
  void add_atoms() override;

 private:
  typename AT::t_kkfloat_1d_3_lr_randomread d_x;
  typename AT::t_kkfloat_1d_3 d_v;
  typename AT::t_kkacc_1d_3 d_f;
  typename AT::t_kkfloat_1d_randomread d_rmass;
  typename AT::t_int_1d_randomread d_type;

  DAT::tdual_kkfloat_1d k_gfactor1, k_gfactor2;
  typename AT::t_kkfloat_1d_randomread d_gfactor1, d_gfactor2;

  // scalar state evaluated on the host each step

  KK_FLOAT l_zfreeze, l_ztemp, l_tsqrt, l_gamma1_pref, l_gamma2_pref;

#ifndef LMP_KOKKOS_DEBUG_RNG
  Kokkos::Random_XorShift64_Pool<DeviceType> rand_pool;
  typedef typename Kokkos::Random_XorShift64_Pool<DeviceType>::generator_type rand_type;
#else
  RandPoolWrap rand_pool;
  typedef RandWrap rand_type;
#endif
};

}    // namespace LAMMPS_NS

#endif
#endif

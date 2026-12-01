// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_append_atoms_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "force.h"
#include "random_mars.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixAppendAtomsKokkos<DeviceType>::FixAppendAtomsKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixAppendAtoms(lmp, narg, arg),
#ifndef LMP_KOKKOS_DEBUG_RNG
  rand_pool(tseed + comm->me)
#else
  rand_pool(tseed + comm->me, lmp)
#endif
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | V_MASK | F_MASK | TYPE_MASK | RMASS_MASK;
  datamask_modify = V_MASK | F_MASK;

  // the random number generator only exists with the temp keyword

#ifdef LMP_KOKKOS_DEBUG_RNG
  if (tempflag) rand_pool.init(randomt,tseed + comm->me);
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixAppendAtomsKokkos<DeviceType>::~FixAppendAtomsKokkos()
{
  if (copymode) return;

#ifdef LMP_KOKKOS_DEBUG_RNG
  if (tempflag) rand_pool.destroy();
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixAppendAtomsKokkos<DeviceType>::init()
{
  FixAppendAtoms::init();

  if (tempflag) {
    const int ntypes = atom->ntypes;
    k_gfactor1 = DAT::tdual_kkfloat_1d("append/atoms:gfactor1",ntypes+1);
    k_gfactor2 = DAT::tdual_kkfloat_1d("append/atoms:gfactor2",ntypes+1);
    d_gfactor1 = k_gfactor1.template view<DeviceType>();
    d_gfactor2 = k_gfactor2.template view<DeviceType>();
  }
}

/* ----------------------------------------------------------------------
   the template atoms are stored from the host arrays
------------------------------------------------------------------------- */

template<class DeviceType>
void FixAppendAtomsKokkos<DeviceType>::setup(int vflag)
{
  if (templateflag && !template_stored) {
    atomKK->sync(Host, X_MASK | TYPE_MASK | MASK_MASK);
    store_template();
  }
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   adding atoms is rare host work: it uses the host code of the base
   class on up-to-date host arrays, and marks all of them modified
------------------------------------------------------------------------- */

template<class DeviceType>
void FixAppendAtomsKokkos<DeviceType>::add_atoms()
{
  atomKK->sync(Host, ALL_MASK);
  FixAppendAtoms::add_atoms();
  atomKK->modified(Host, ALL_MASK);
}

/* ----------------------------------------------------------------------
   Langevin thermostat below zhi and freezing of the top layer
------------------------------------------------------------------------- */

template<class DeviceType>
void FixAppendAtomsKokkos<DeviceType>::post_force(int /*vflag*/)
{
  atomKK->sync(execution_space,datamask_read);

  d_x = atomKK->k_x.view<DeviceType>();
  d_v = atomKK->k_v.view<DeviceType>();
  d_f = atomKK->k_f.view<DeviceType>();
  d_rmass = atomKK->k_rmass.view<DeviceType>();
  d_type = atomKK->k_type.view<DeviceType>();

  l_zfreeze = static_cast<KK_FLOAT>(domain->boxhi[2] - size);

  if (tempflag) {
    l_ztemp = static_cast<KK_FLOAT>(domain->boxhi[2] - t_extent);
    l_tsqrt = static_cast<KK_FLOAT>(sqrt(t_target));
    if (atom->mass) {
      for (int i = 1; i <= atom->ntypes; i++) {
        gfactor1[i] = -atom->mass[i] / t_period / force->ftm2v;
        gfactor2[i] = sqrt(atom->mass[i]) *
          sqrt(24.0*force->boltz/t_period/update->dt/force->mvv2e) / force->ftm2v;
        k_gfactor1.view_host()(i) = static_cast<KK_FLOAT>(gfactor1[i]);
        k_gfactor2.view_host()(i) = static_cast<KK_FLOAT>(gfactor2[i]);
      }
      k_gfactor1.template modify<LMPHostType>();
      k_gfactor2.template modify<LMPHostType>();
      k_gfactor1.template sync<DeviceType>();
      k_gfactor2.template sync<DeviceType>();
    } else {
      l_gamma1_pref = static_cast<KK_FLOAT>(-1.0 / t_period / force->ftm2v);
      l_gamma2_pref = static_cast<KK_FLOAT>(
        sqrt(24.0*force->boltz/t_period/update->dt/force->mvv2e) / force->ftm2v);
    }
  }

  const int nlocal = atom->nlocal;

  copymode = 1;
  if (tempflag) {
    if (atom->mass)
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagFixAppendAtomsPostForce<1,0>>(0,nlocal),*this);
    else
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagFixAppendAtomsPostForce<1,1>>(0,nlocal),*this);
  } else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagFixAppendAtomsPostForce<0,0>>(0,nlocal),*this);
  copymode = 0;

  atomKK->modified(execution_space,datamask_modify);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int TEMP, int RMASS>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixAppendAtomsKokkos<DeviceType>::operator()(TagFixAppendAtomsPostForce<TEMP,RMASS>,
                                                  const int &i) const
{
  // set the temperature ahead of the wave

  if (TEMP && (d_x(i,2) >= l_ztemp)) {
    KK_FLOAT gamma1, gamma2;
    if (RMASS) {
      gamma1 = l_gamma1_pref * d_rmass(i);
      gamma2 = l_gamma2_pref * Kokkos::sqrt(d_rmass(i)) * l_tsqrt;
    } else {
      gamma1 = d_gfactor1(d_type(i));
      gamma2 = d_gfactor2(d_type(i)) * l_tsqrt;
    }

    rand_type rand_gen = rand_pool.get_state();
    const KK_FLOAT r0 = static_cast<KK_FLOAT>(rand_gen.drand() - 0.5);
    const KK_FLOAT r1 = static_cast<KK_FLOAT>(rand_gen.drand() - 0.5);
    const KK_FLOAT r2 = static_cast<KK_FLOAT>(rand_gen.drand() - 0.5);
    rand_pool.free_state(rand_gen);

    d_f(i,0) += static_cast<KK_ACC_FLOAT>(gamma1*d_v(i,0) + gamma2*r0);
    d_f(i,1) += static_cast<KK_ACC_FLOAT>(gamma1*d_v(i,1) + gamma2*r1);
    d_f(i,2) += static_cast<KK_ACC_FLOAT>(gamma1*d_v(i,2) + gamma2*r2);
  }

  // freeze the atoms of the top layer

  if (d_x(i,2) >= l_zfreeze) {
    d_f(i,0) = d_f(i,1) = d_f(i,2) = static_cast<KK_ACC_FLOAT>(0.0);
    d_v(i,0) = d_v(i,1) = d_v(i,2) = static_cast<KK_FLOAT>(0.0);
  }
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class FixAppendAtomsKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class FixAppendAtomsKokkos<LMPHostType>;
#endif
}

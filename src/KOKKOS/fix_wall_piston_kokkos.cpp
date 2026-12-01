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

#include "fix_wall_piston_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "random_mars.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixWallPistonKokkos<DeviceType>::FixWallPistonKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixWallPiston(lmp, narg, arg),
#ifndef LMP_KOKKOS_DEBUG_RNG
  rand_pool(tseed + comm->me)
#else
  rand_pool(tseed + comm->me, lmp)
#endif
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | V_MASK | F_MASK | MASK_MASK | TYPE_MASK | RMASS_MASK;
  datamask_modify = X_MASK | V_MASK | F_MASK;

  // the random number generator only exists with the temp keyword

#ifdef LMP_KOKKOS_DEBUG_RNG
  if (tempflag) rand_pool.init(randomt,tseed + comm->me);
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixWallPistonKokkos<DeviceType>::~FixWallPistonKokkos()
{
  if (copymode) return;

#ifdef LMP_KOKKOS_DEBUG_RNG
  if (tempflag) rand_pool.destroy();
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixWallPistonKokkos<DeviceType>::init()
{
  FixWallPiston::init();

  // only the zlo piston has a device kernel; the base style already rejects
  // the other faces for the NL ramps, and the plain ramps only move zlo

  if (!zloflag)
    error->all(FLERR,"Fix wall/piston/kk is only implemented for the zlo wall");

  if (atom->mass) {
    atomKK->k_mass.modify_host();
    atomKK->k_mass.template sync<DeviceType>();
  }

  if (tempflag) {
    const int ntypes = atom->ntypes;
    k_gfactor1 = DAT::tdual_kkfloat_1d("wall/piston:gfactor1",ntypes+1);
    k_gfactor2 = DAT::tdual_kkfloat_1d("wall/piston:gfactor2",ntypes+1);
    d_gfactor1 = k_gfactor1.template view<DeviceType>();
    d_gfactor2 = k_gfactor2.template view<DeviceType>();
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixWallPistonKokkos<DeviceType>::post_integrate()
{
  // all of the piston trajectory is scalar host work

  const double t = (update->ntimestep - update->beginstep) * update->dt;
  zwall = wall_state(t, vwall);
  const double zlo = zwall;

  if ((update->ntimestep % 1000 == 0) && (comm->me == 0))
    utils::logmesg(lmp,"SHOCK: step {} t {} zpos {} vz {} az {} zlo {}\n",
                   update->ntimestep, t, zlo, vz, paccelz, domain->boxlo[2]);

  atomKK->sync(execution_space,datamask_read);

  d_x = atomKK->k_x.view<DeviceType>();
  d_v = atomKK->k_v.view<DeviceType>();
  d_rmass = atomKK->k_rmass.view<DeviceType>();
  d_mass = atomKK->k_mass.view<DeviceType>();
  d_type = atomKK->k_type.view<DeviceType>();
  d_mask = atomKK->k_mask.view<DeviceType>();

  l_zlo = static_cast<KK_FLOAT>(zlo);
  l_vz = static_cast<KK_FLOAT>(vz);
  l_roughdist = static_cast<KK_FLOAT>(roughdist);
  for (int k = 0; k < 3; k++) {
    l_boxlo[k] = static_cast<KK_FLOAT>(domain->boxlo[k]);
    l_boxhi[k] = static_cast<KK_FLOAT>(domain->boxhi[k]);
  }
  rmassflag = atom->rmass ? 1 : 0;

  const int nlocal = atom->nlocal;

  // reflect atoms behind the piston face; the reduction is the z momentum
  // transferred to the reflected atoms

  pzwall = 0.0;
  copymode = 1;
  if (roughflag)
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType,TagFixWallPistonReflect<1>>(0,nlocal),
                            *this,pzwall);
  else
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType,TagFixWallPistonReflect<0>>(0,nlocal),
                            *this,pzwall);
  copymode = 0;

  atomKK->modified(execution_space,X_MASK | V_MASK);
}

/* ----------------------------------------------------------------------
   Langevin thermostat for the region just ahead of the piston, in the
   reference frame of the piston.  applied in post_force(), since forces
   added in post_integrate() are cleared before the forces are computed.
------------------------------------------------------------------------- */

template<class DeviceType>
void FixWallPistonKokkos<DeviceType>::post_force(int /*vflag*/)
{
  atomKK->sync(execution_space,datamask_read);

  d_x = atomKK->k_x.view<DeviceType>();
  d_v = atomKK->k_v.view<DeviceType>();
  d_f = atomKK->k_f.view<DeviceType>();
  d_rmass = atomKK->k_rmass.view<DeviceType>();
  d_type = atomKK->k_type.view<DeviceType>();

  l_vz = static_cast<KK_FLOAT>(vz);
  l_tsqrt = static_cast<KK_FLOAT>(sqrt(t_target));
  l_zcut = static_cast<KK_FLOAT>(domain->boxlo[2] + t_extent);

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

  const int nlocal = atom->nlocal;

  copymode = 1;
  if (atom->mass)
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagFixWallPistonTemp<0>>(0,nlocal),*this);
  else
    Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,TagFixWallPistonTemp<1>>(0,nlocal),*this);
  copymode = 0;

  atomKK->modified(execution_space,F_MASK);
}

/* ----------------------------------------------------------------------
   reflect atoms that have fallen behind the moving piston face
------------------------------------------------------------------------- */

template<class DeviceType>
template<int ROUGH>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixWallPistonKokkos<DeviceType>::operator()(TagFixWallPistonReflect<ROUGH>,
                                                 const int &i, double &pz) const
{
  if (d_mask[i] & groupbit) {

    // roughoff is a local here: the base style keeps it in a member, which
    // would be a race between threads

    KK_FLOAT roughoff = 0.0;
    if (ROUGH) {
      roughoff += l_roughdist*Kokkos::fabs((d_x(i,0) - l_boxlo[0])/
                                           (l_boxhi[0]-l_boxlo[0])-static_cast<KK_FLOAT>(0.5));
      roughoff += l_roughdist*Kokkos::fabs((d_x(i,1) - l_boxlo[1])/
                                           (l_boxhi[1]-l_boxlo[1])-static_cast<KK_FLOAT>(0.5));
    }
    if (d_x(i,2) < l_zlo - roughoff) {
      const KK_FLOAT vnew = static_cast<KK_FLOAT>(2.0) * l_vz - d_v(i,2);
      const KK_FLOAT massone = rmassflag ? d_rmass(i) : d_mass(d_type(i));
      pz += static_cast<double>(massone * (vnew - d_v(i,2)));
      d_x(i,2) = static_cast<KK_FLOAT>(2.0) * (l_zlo - roughoff) - d_x(i,2);
      d_v(i,2) = vnew;
    }
  }
}

/* ----------------------------------------------------------------------
   Langevin thermostat applied to the slab just ahead of the piston
------------------------------------------------------------------------- */

template<class DeviceType>
template<int RMASS>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixWallPistonKokkos<DeviceType>::operator()(TagFixWallPistonTemp<RMASS>, const int &i) const
{
  if (d_x(i,2) > l_zcut) return;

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

  // v_z is damped relative to the piston

  d_f(i,0) += static_cast<KK_ACC_FLOAT>(gamma1*d_v(i,0) + gamma2*r0);
  d_f(i,1) += static_cast<KK_ACC_FLOAT>(gamma1*d_v(i,1) + gamma2*r1);
  d_f(i,2) += static_cast<KK_ACC_FLOAT>(gamma1*(d_v(i,2)-l_vz) + gamma2*r2);
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class FixWallPistonKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class FixWallPistonKokkos<LMPHostType>;
#endif
}

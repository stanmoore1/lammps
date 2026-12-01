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

#include "compute_ackland_atom_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "force.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair.h"
#include "update.h"

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
ComputeAcklandAtomKokkos<DeviceType>::ComputeAcklandAtomKokkos(LAMMPS *lmp, int narg, char **arg) :
  ComputeAcklandAtom(lmp, narg, arg)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | MASK_MASK;
  datamask_modify = EMPTY_MASK;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
ComputeAcklandAtomKokkos<DeviceType>::~ComputeAcklandAtomKokkos()
{
  if (copymode) return;

  memoryKK->destroy_kokkos(k_structure,structure);
  structure = nullptr;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void ComputeAcklandAtomKokkos<DeviceType>::init()
{
  ComputeAcklandAtom::init();

  // adjust neighbor list request for KOKKOS

  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void ComputeAcklandAtomKokkos<DeviceType>::compute_peratom()
{
  invoked_peratom = update->ntimestep;

  // grow structure array if necessary

  if (atom->nmax > nmax) {
    memoryKK->destroy_kokkos(k_structure,structure);
    nmax = atom->nmax;
    memoryKK->create_kokkos(k_structure,structure,nmax,"ackland/atom:structure");
    d_structure = k_structure.template view<DeviceType>();
    vector_atom = structure;
  }

  // invoke full neighbor list (will copy or build if necessary)

  neighbor->build_one(list);

  const int inum = list->inum;
  auto *k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  d_ilist = k_list->d_ilist;

  // one distsq/nearest scratch row per atom

  int maxneigh_kk = 0;
  auto h_numneigh = Kokkos::create_mirror_view(d_numneigh);
  Kokkos::deep_copy(h_numneigh,d_numneigh);
  auto h_ilist = Kokkos::create_mirror_view(d_ilist);
  Kokkos::deep_copy(h_ilist,d_ilist);
  for (int ii = 0; ii < inum; ii++)
    maxneigh_kk = MAX(maxneigh_kk,h_numneigh(h_ilist(ii)));
  maxneigh = maxneigh_kk;

  if ((int)d_distsq.extent(0) < inum || (int)d_distsq.extent(1) < maxneigh_kk) {
    d_distsq = Kokkos::View<double**, DeviceType>("ackland/atom:distsq",inum,maxneigh_kk);
    d_nearest = typename AT::t_int_2d("ackland/atom:nearest",inum,maxneigh_kk);
  }

  cutsq = force->pair->cutforce * force->pair->cutforce;
  groupbit_kk = groupbit;

  atomKK->sync(execution_space,datamask_read);
  x = atomKK->k_x.template view<DeviceType>();
  mask = atomKK->k_mask.template view<DeviceType>();

  copymode = 1;

  if (legacy)
    Kokkos::parallel_for("ComputeAcklandAtom",
      Kokkos::RangePolicy<DeviceType, TagComputeAcklandAtom<1> >(0,inum),*this);
  else
    Kokkos::parallel_for("ComputeAcklandAtom",
      Kokkos::RangePolicy<DeviceType, TagComputeAcklandAtom<0> >(0,inum),*this);

  copymode = 0;

  k_structure.template modify<DeviceType>();
  k_structure.sync_host();
}

/* ----------------------------------------------------------------------
   structure of one atom; same algorithm as ComputeAcklandAtom with the
   difference that the n0 and n1 neighbor sets are not stored in separate
   lists: the histogram of the bond angles of the n0 neighbors does not
   depend on their order, and only the size of the n1 set is used
------------------------------------------------------------------------- */

template<class DeviceType>
template<int LEGACY>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeAcklandAtomKokkos<DeviceType>::operator()(TagComputeAcklandAtom<LEGACY>,
                                                      const int &ii) const
{
  const int i = d_ilist[ii];

  if (!(mask[i] & groupbit_kk)) {
    d_structure[i] = static_cast<KK_FLOAT>(0.0);
    return;
  }

  const double xtmp = x(i,0);
  const double ytmp = x(i,1);
  const double ztmp = x(i,2);
  const int jnum = d_numneigh[i];

  // loop over list of all neighbors within force cutoff
  // distsq[] = distance sq to each
  // nearest[] = atom indices of neighbors

  int n = 0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors(i,jj);
    j &= NEIGHMASK;

    const double delx = xtmp - static_cast<double>(x(j,0));
    const double dely = ytmp - static_cast<double>(x(j,1));
    const double delz = ztmp - static_cast<double>(x(j,2));
    const double rsq = delx*delx + dely*dely + delz*delz;
    if (rsq < cutsq) {
      d_distsq(ii,n) = rsq;
      d_nearest(ii,n++) = j;
    }
  }

  // select up to 6 nearest neighbors
  // undercoordinated atoms (n < 6) use all their neighbors

  const int nsel = MIN(6,n);
  select2_kk(nsel,n,ii);

  // mean squared separation

  double r0_sq = 0.0;
  for (int j = 0; j < nsel; j++) r0_sq += d_distsq(ii,j);
  if (nsel > 0) r0_sq /= nsel;

  // n0 near neighbors with: distsq<1.45*r0_sq
  // n1 near neighbors with: distsq<1.55*r0_sq
  // move the n0 neighbors to the front of the list, keeping their order

  const double n0_dist_sq = 1.45*r0_sq;
  const double n1_dist_sq = 1.55*r0_sq;
  int n0 = 0, n1 = 0;
  for (int j = 0; j < n; j++) {
    if (d_distsq(ii,j) < n1_dist_sq) {
      n1++;
      if (d_distsq(ii,j) < n0_dist_sq) d_nearest(ii,n0++) = d_nearest(ii,j);
    }
  }

  // evaluate all angles <(r_ij,rik) forall n0 particles with:
  // distsq < 1.45*r0_sq

  int chi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int j = 0; j < n0; j++) {
    const int jn = d_nearest(ii,j);
    const double x_ij = xtmp - static_cast<double>(x(jn,0));
    const double y_ij = ytmp - static_cast<double>(x(jn,1));
    const double z_ij = ztmp - static_cast<double>(x(jn,2));
    const double norm_j = Kokkos::sqrt(x_ij*x_ij + y_ij*y_ij + z_ij*z_ij);
    if (norm_j <= 0.0) continue;
    for (int k = j+1; k < n0; k++) {
      const int kn = d_nearest(ii,k);
      const double x_ik = xtmp - static_cast<double>(x(kn,0));
      const double y_ik = ytmp - static_cast<double>(x(kn,1));
      const double z_ik = ztmp - static_cast<double>(x(kn,2));
      const double norm_k = Kokkos::sqrt(x_ik*x_ik + y_ik*y_ik + z_ik*z_ik);
      if (norm_k <= 0.0) continue;

      const double bond_angle = (x_ij*x_ik + y_ij*y_ik + z_ij*z_ik) / (norm_j*norm_k);

      // histogram for identifying the relevant peaks

      if (bond_angle < -0.945) chi[0]++;
      else if (bond_angle < -0.915) chi[1]++;
      else if (bond_angle < -0.755) chi[2]++;
      else if (bond_angle < -0.195) chi[3]++;
      else if (bond_angle < 0.195) chi[4]++;
      else if (bond_angle < 0.245) chi[5]++;
      else if (bond_angle < 0.795) chi[6]++;
      else chi[7]++;
    }
  }

  int structure_i;

  if (LEGACY) {

    // this is the original implementation by Gerolf Ziegenhain
    // deviations from the different lattice structures

    double delta_bcc = 0.35*chi[4]/(double)(chi[5]+chi[6]-chi[4]);
    const double delta_cp = Kokkos::fabs(1.0-(double)chi[6]/24.0);
    double delta_fcc = 0.61*(Kokkos::fabs((double)(chi[0]+chi[1]-6.0)) + (double)chi[2])/6.0;
    double delta_hcp = (Kokkos::fabs((double)chi[0]-3.0) +
                        Kokkos::fabs((double)chi[0]+(double)chi[1]+
                                     (double)chi[2]+(double)chi[3]-9.0))/12.0;

    // identification of the local structure according to the reference

    if (chi[0] == 7) delta_bcc = 0.0;
    else if (chi[0] == 6) delta_fcc = 0.0;
    else if (chi[0] <= 3) delta_hcp = 0.0;

    if (chi[7] > 0)
      structure_i = UNKNOWN;
    else if (chi[4] < 3) {
      if (n1 > 13 || n1 < 11) structure_i = UNKNOWN;
      else structure_i = ICO;
    } else if (delta_bcc <= delta_cp) {
      if (n1 < 11) structure_i = UNKNOWN;
      else structure_i = BCC;
    } else if (n1 > 12 || n1 < 11)
      structure_i = UNKNOWN;
    else if (delta_fcc < delta_hcp)
      structure_i = FCC;
    else
      structure_i = HCP;

  } else {

    // this is the updated implementation by Brian Barnes

    if (chi[7] > 0 || n0 < 11) structure_i = UNKNOWN;
    else if (chi[0] == 7) structure_i = BCC;
    else if (chi[0] == 6) structure_i = FCC;
    else if (chi[0] == 3) structure_i = HCP;
    else {

      // deviations from the different lattice structures

      const double delta_cp = Kokkos::fabs(1.0-(double)chi[6]/24.0);

      // ensure we do not get divide by zero
      // and if we will, make delta_bcc irrelevant

      double delta_bcc = delta_cp + 1.0;
      const int chi56m4 = chi[5]+chi[6]-chi[4];

      // note that chi[7] presumed zero

      if (chi56m4 != 0) delta_bcc = 0.35*chi[4]/(double)chi56m4;
      const double delta_fcc = 0.61*(Kokkos::fabs((double)(chi[0]+chi[1]-6)) +
                                     (double)chi[2])/6.0;
      const double delta_hcp = (Kokkos::fabs((double)chi[0]-3.0) +
                                Kokkos::fabs((double)chi[0]+(double)chi[1]+
                                             (double)chi[2]+(double)chi[3]-9.0))/12.0;

      // identification of the local structure according to the reference
      // (the UNKNOWN assignment of the CPU style for large deviations is always
      // overwritten by the following branches, so it is not repeated here)
      // ICO is not part of Ackland-Jones 2006; included for backward compatibility

      if (chi[4] < 3 && n1 == 12) structure_i = ICO;
      else if (delta_bcc <= delta_cp && n1 > 10 && n1 < 13) structure_i = BCC;
      else if (n0 > 12) structure_i = UNKNOWN;
      else if (delta_fcc < delta_hcp) structure_i = FCC;
      else structure_i = HCP;
    }
  }

  d_structure[i] = structure_i;
}

/* ----------------------------------------------------------------------
   select routine from Numerical Recipes (slightly modified), same as
   ComputeAcklandAtom::select2(), so that ties are resolved the same way:
   find k smallest values in the distsq row of atom ii, and sort the
   nearest row at the same time
------------------------------------------------------------------------- */

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeAcklandAtomKokkos<DeviceType>::select2_kk(int k, int n, int ii) const
{
  int i,ir,j,l,mid,ia,itmp;
  double a,tmp;

  // the CPU version uses 1-based indexing: arr[m] here is d_distsq(ii,m-1)

  auto arr = Kokkos::subview(d_distsq, ii, Kokkos::make_pair(0,n));
  auto iarr = Kokkos::subview(d_nearest, ii, Kokkos::make_pair(0,n));

#define ARR(m) arr((m)-1)
#define IARR(m) iarr((m)-1)
#define SWAP(m1,m2) { tmp = ARR(m1); ARR(m1) = ARR(m2); ARR(m2) = tmp; \
                      itmp = IARR(m1); IARR(m1) = IARR(m2); IARR(m2) = itmp; }

  l = 1;
  ir = n;
  while (true) {
    if (ir <= l+1) {
      if (ir == l+1 && ARR(ir) < ARR(l)) SWAP(l,ir);
      return;
    } else {
      mid = (l+ir) >> 1;
      SWAP(mid,l+1);
      if (ARR(l) > ARR(ir)) SWAP(l,ir);
      if (ARR(l+1) > ARR(ir)) SWAP(l+1,ir);
      if (ARR(l) > ARR(l+1)) SWAP(l,l+1);
      i = l+1;
      j = ir;
      a = ARR(l+1);
      ia = IARR(l+1);
      while (true) {
        do i++; while (ARR(i) < a);
        do j--; while (ARR(j) > a);
        if (j < i) break;
        SWAP(i,j);
      }
      ARR(l+1) = ARR(j);
      ARR(j) = a;
      IARR(l+1) = IARR(j);
      IARR(j) = ia;
      if (j >= k) ir = j-1;
      if (j <= k) l = i;
    }
  }

#undef ARR
#undef IARR
#undef SWAP
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class ComputeAcklandAtomKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class ComputeAcklandAtomKokkos<LMPHostType>;
#endif
}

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

#include "compute_cna_atom_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
ComputeCNAAtomKokkos<DeviceType>::ComputeCNAAtomKokkos(LAMMPS *lmp, int narg, char **arg) :
  ComputeCNAAtom(lmp, narg, arg)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | MASK_MASK;
  datamask_modify = EMPTY_MASK;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
ComputeCNAAtomKokkos<DeviceType>::~ComputeCNAAtomKokkos()
{
  if (copymode) return;

  memoryKK->destroy_kokkos(k_pattern,pattern);
  pattern = nullptr;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void ComputeCNAAtomKokkos<DeviceType>::init()
{
  ComputeCNAAtom::init();

  // adjust neighbor list request for KOKKOS

  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void ComputeCNAAtomKokkos<DeviceType>::compute_peratom()
{
  invoked_peratom = update->ntimestep;

  // grow per-atom arrays if necessary

  if (atom->nmax > nmax) {
    memoryKK->destroy_kokkos(k_pattern,pattern);
    nmax = atom->nmax;
    memoryKK->create_kokkos(k_pattern,pattern,nmax,"cna/atom:pattern");
    d_pattern = k_pattern.template view<DeviceType>();
    vector_atom = pattern;
    d_nearest = typename AT::t_int_2d("cna/atom:nearest",nmax,MAXNEAR);
    d_nnearest = typename AT::t_int_1d("cna/atom:nnearest",nmax);
  }

  // invoke full neighbor list (will copy or build if necessary)

  neighbor->build_one(list);

  const int inum = list->inum;
  auto *k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  d_ilist = k_list->d_ilist;

  nlocal = atom->nlocal;
  groupbit_kk = groupbit;

  atomKK->sync(execution_space,datamask_read);
  x = atomKK->k_x.template view<DeviceType>();
  mask = atomKK->k_mask.template view<DeviceType>();

  copymode = 1;

  // find the neighbors of each atom within cutoff using full neighbor list
  // do this for all atoms, not just compute group
  // since CNA calculation requires neighbors of neighbors

  int nerror = 0;
  Kokkos::parallel_reduce("ComputeCNAAtom::nearest",
    Kokkos::RangePolicy<DeviceType,TagComputeCNAAtomNearest>(0,inum),*this,nerror);

  int nerrorall;
  MPI_Allreduce(&nerror, &nerrorall, 1, MPI_INT, MPI_SUM, world);
  if (nerrorall && comm->me == 0)
    error->warning(FLERR, "Too many neighbors in CNA for {} atoms", nerrorall);

  // compute CNA for each atom in group

  nerror = 0;
  Kokkos::parallel_reduce("ComputeCNAAtom::pattern",
    Kokkos::RangePolicy<DeviceType,TagComputeCNAAtomPattern>(0,inum),*this,nerror);

  copymode = 0;

  MPI_Allreduce(&nerror, &nerrorall, 1, MPI_INT, MPI_SUM, world);
  if (nerrorall && comm->me == 0)
    error->warning(FLERR, "Too many common neighbors in CNA: {}x", nerrorall);

  k_pattern.template modify<DeviceType>();
  k_pattern.sync_host();
}

/* ----------------------------------------------------------------------
   nearest neighbors of atom I, up to MAXNEAR
   distances are computed in double precision, so that the assignment of
   neighbors is the same as with the CPU style in all precision modes
------------------------------------------------------------------------- */

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeCNAAtomKokkos<DeviceType>::operator()(TagComputeCNAAtomNearest, const int &ii,
                                                  int &nerror) const
{
  const int i = d_ilist[ii];
  const double xtmp = x(i,0);
  const double ytmp = x(i,1);
  const double ztmp = x(i,2);
  const int jnum = d_numneigh[i];

  int n = 0;
  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors(i,jj);
    j &= NEIGHMASK;

    const double delx = xtmp - static_cast<double>(x(j,0));
    const double dely = ytmp - static_cast<double>(x(j,1));
    const double delz = ztmp - static_cast<double>(x(j,2));
    const double rsq = delx * delx + dely * dely + delz * delz;
    if (rsq < cutsq) {
      if (n < MAXNEAR)
        d_nearest(i,n++) = j;
      else {
        nerror++;
        break;
      }
    }
  }
  d_nnearest[i] = n;
}

/* ----------------------------------------------------------------------
   CNA pattern of atom I, only performed if # of nearest neighbors is
   12 (fcc, hcp, icosahedral) or 14 (bcc)
------------------------------------------------------------------------- */

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeCNAAtomKokkos<DeviceType>::operator()(TagComputeCNAAtomPattern, const int &ii,
                                                  int &nerror) const
{
  int cna[MAXNEAR][4], onenearest[MAXNEAR];
  int common[MAXCOMMON], bonds[MAXCOMMON];

  const int i = d_ilist[ii];

  if (!(mask[i] & groupbit_kk)) {
    d_pattern[i] = UNKNOWN;
    return;
  }

  const int nnear = d_nnearest[i];
  if (nnear != 12 && nnear != 14) {
    d_pattern[i] = OTHER;
    return;
  }

  // loop over near neighbors of I to build cna data structure
  // cna[k][NCOMMON] = # of common neighbors of I with each of its neighs
  // cna[k][NBONDS] = # of bonds between those common neighbors
  // cna[k][MAXBOND] = max # of bonds of any common neighbor
  // cna[k][MINBOND] = min # of bonds of any common neighbor

  for (int m = 0; m < nnear; m++) {
    const int j = d_nearest(i,m);
    int ncommon = 0;
    int firstflag = 1;

    // common = list of neighbors common to atom I and atom J
    // if J is an owned atom, use its near neighbor list to find them
    // if J is a ghost atom, use full neighbor list of I to find them
    // in latter case, must exclude J from I's neighbor list

    if (j < nlocal) {
      const int jnnear = d_nnearest[j];
      for (int inear = 0; inear < nnear; inear++)
        for (int jnear = 0; jnear < jnnear; jnear++)
          if (d_nearest(i,inear) == d_nearest(j,jnear)) {
            if (ncommon < MAXCOMMON)
              common[ncommon++] = d_nearest(i,inear);
            else if (firstflag) {
              nerror++;
              firstflag = 0;
            }
          }

    } else {
      const double xtmp = x(j,0);
      const double ytmp = x(j,1);
      const double ztmp = x(j,2);
      const int jnum = d_numneigh[i];

      int n = 0;
      for (int kk = 0; kk < jnum; kk++) {
        int k = d_neighbors(i,kk);
        k &= NEIGHMASK;
        if (k == j) continue;

        const double delx = xtmp - static_cast<double>(x(k,0));
        const double dely = ytmp - static_cast<double>(x(k,1));
        const double delz = ztmp - static_cast<double>(x(k,2));
        const double rsq = delx * delx + dely * dely + delz * delz;
        if (rsq < cutsq) {
          if (n < MAXNEAR)
            onenearest[n++] = k;
          else
            break;
        }
      }

      for (int inear = 0; inear < nnear; inear++)
        for (int jnear = 0; (jnear < n) && (n < MAXNEAR); jnear++)
          if (d_nearest(i,inear) == onenearest[jnear]) {
            if (ncommon < MAXCOMMON)
              common[ncommon++] = d_nearest(i,inear);
            else if (firstflag) {
              nerror++;
              firstflag = 0;
            }
          }
    }

    cna[m][NCOMMON] = ncommon;

    // calculate total # of bonds between common neighbor atoms
    // also max and min # of common atoms any common atom is bonded to
    // bond = pair of atoms within cutoff

    for (int n = 0; n < ncommon; n++) bonds[n] = 0;

    int nbonds = 0;
    for (int jj = 0; jj < ncommon - 1; jj++) {
      const int jc = common[jj];
      const double xtmp = x(jc,0);
      const double ytmp = x(jc,1);
      const double ztmp = x(jc,2);
      for (int kk = jj + 1; kk < ncommon; kk++) {
        const int kc = common[kk];
        const double delx = xtmp - static_cast<double>(x(kc,0));
        const double dely = ytmp - static_cast<double>(x(kc,1));
        const double delz = ztmp - static_cast<double>(x(kc,2));
        const double rsq = delx * delx + dely * dely + delz * delz;
        if (rsq < cutsq) {
          nbonds++;
          bonds[jj]++;
          bonds[kk]++;
        }
      }
    }

    cna[m][NBOND] = nbonds;

    int maxbonds = 0;
    int minbonds = MAXCOMMON;
    for (int n = 0; n < ncommon; n++) {
      maxbonds = MAX(bonds[n], maxbonds);
      minbonds = MIN(bonds[n], minbonds);
    }
    cna[m][MAXBOND] = maxbonds;
    cna[m][MINBOND] = minbonds;
  }

  // detect CNA pattern of the atom

  int nfcc = 0, nhcp = 0, nbcc4 = 0, nbcc6 = 0, nico = 0;
  int pattern_i = OTHER;

  if (nnear == 12) {
    for (int inear = 0; inear < 12; inear++) {
      const int cj = cna[inear][NCOMMON];
      const int ck = cna[inear][NBOND];
      const int cl = cna[inear][MAXBOND];
      const int cm = cna[inear][MINBOND];
      if (cj == 4 && ck == 2 && cl == 1 && cm == 1)
        nfcc++;
      else if (cj == 4 && ck == 2 && cl == 2 && cm == 0)
        nhcp++;
      else if (cj == 5 && ck == 5 && cl == 2 && cm == 2)
        nico++;
    }
    if (nfcc == 12)
      pattern_i = FCC;
    else if (nfcc == 6 && nhcp == 6)
      pattern_i = HCP;
    else if (nico == 12)
      pattern_i = ICOS;

  } else {
    for (int inear = 0; inear < 14; inear++) {
      const int cj = cna[inear][NCOMMON];
      const int ck = cna[inear][NBOND];
      const int cl = cna[inear][MAXBOND];
      const int cm = cna[inear][MINBOND];
      if (cj == 4 && ck == 4 && cl == 2 && cm == 2)
        nbcc4++;
      else if (cj == 6 && ck == 6 && cl == 2 && cm == 2)
        nbcc6++;
    }
    if (nbcc4 == 6 && nbcc6 == 8) pattern_i = BCC;
  }

  d_pattern[i] = pattern_i;
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class ComputeCNAAtomKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class ComputeCNAAtomKokkos<LMPHostType>;
#endif
}

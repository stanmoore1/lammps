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

/* ----------------------------------------------------------------------
   Contributing author: Madan B K
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Kokkos implementation of the modular pair_style granular.

   Supports the non-cohesive hooke, hertz and hertz/material normal models,
   the velocity, mass_velocity, viscoelastic, tsuji and coeff_restitution
   damping models, and the linear_nohistory, linear_history,
   linear_history_classic, mindlin_classic, mindlin and mindlin/force
   tangential models.  Rolling, twisting, and heat models are not supported.
------------------------------------------------------------------------- */

#include "pair_granular_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "error.h"
#include "fix_neigh_history_kokkos.h"
#include "force.h"
#include "granular_model.h"
#include "gran_sub_mod.h"
#include "gran_sub_mod_damping.h"
#include "gran_sub_mod_normal.h"
#include "gran_sub_mod_tangential.h"
#include "kokkos.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

using namespace LAMMPS_NS;
using namespace LAMMPS_NS::Granular_NS;

static constexpr double EPSILON = 1.0e-10;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairGranularKokkos<DeviceType>::PairGranularKokkos(LAMMPS *lmp) : PairGranular(lmp)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | V_MASK | OMEGA_MASK | F_MASK | TORQUE_MASK |
    TYPE_MASK | MASK_MASK | ENERGY_MASK | VIRIAL_MASK | RMASS_MASK | RADIUS_MASK;
  datamask_modify = F_MASK | TORQUE_MASK | ENERGY_MASK | VIRIAL_MASK;
  fix_historyKK = nullptr;
  use_history_kk = size_history_kk = 0;
  models_packed = 0;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairGranularKokkos<DeviceType>::~PairGranularKokkos()
{
  if (copymode) return;
  if (allocated) {
    memoryKK->destroy_kokkos(k_eatom,eatom);
    memoryKK->destroy_kokkos(k_vatom,vatom);
    eatom = nullptr;
    vatom = nullptr;
  }
}

/* ----------------------------------------------------------------------
   the contact history must be stored by the KOKKOS version of the fix
------------------------------------------------------------------------- */

template<class DeviceType>
std::string PairGranularKokkos<DeviceType>::history_fix_style() const
{
  if (execution_space == Device) return "NEIGH_HISTORY/KK/DEVICE";
  return "NEIGH_HISTORY/KK/HOST";
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::init_style()
{
  // reject unsupported models before any history storage is set up

  pack_models();

  PairGranular::init_style();

  neighflag = lmp->kokkos->neighflag;
  auto request = neighbor->find_request(this);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
  if (neighflag == FULL)
    error->all(FLERR,"Pair granular/kk requires a half neighbor list");
  if (use_history && force->newton_pair)
    error->all(FLERR,"Pair granular/kk with contact history requires newton pair off");
  if (!fix_rigid.empty())
    error->all(FLERR,"Pair granular/kk does not support rigid body masses");

  fix_historyKK = nullptr;
  if (use_history) {
    if (!fix_history || !fix_history->kokkosable)
      error->all(FLERR,"Pair granular/kk requires a KOKKOS contact history fix");
    fix_historyKK = (FixNeighHistoryKokkos<DeviceType> *) fix_history;
  }

  use_history_kk = use_history;
  size_history_kk = size_history;

  // models for mixed pairs of atom types are added in init_one(),
  // so the device copy of the models is completed in compute()

  models_packed = 0;
}

/* ----------------------------------------------------------------------
   copy the settings of all models and the model index of each pair of
   atom types to the device, error out on models that are not supported
------------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::pack_models()
{
  d_model_i = decltype(d_model_i)("pair_granular:model_i",nmodels,MI_COUNT);
  d_model_f = decltype(d_model_f)("pair_granular:model_f",nmodels,MF_COUNT);
  d_type_model = decltype(d_type_model)("pair_granular:type_model",atom->ntypes+1,
                                        atom->ntypes+1);
  auto hmi = Kokkos::create_mirror_view(d_model_i);
  auto hmf = Kokkos::create_mirror_view(d_model_f);
  auto htm = Kokkos::create_mirror_view(d_type_model);

  for (int n = 0; n < nmodels; n++) {
    auto *gm = models_list[n];
    const std::string &normal = gm->normal_model->name;
    const std::string &damping = gm->damping_model->name;
    const std::string &tangential = gm->tangential_model->name;

    if (normal == "hooke") hmi(n,MI_NORMAL) = N_HOOKE;
    else if ((normal == "hertz") || (normal == "hertz/material"))
      hmi(n,MI_NORMAL) = N_HERTZ;
    else
      error->all(FLERR,"Pair granular/kk does not support normal model {}",normal);

    if (damping == "velocity") hmi(n,MI_DAMPING) = D_VELOCITY;
    else if (damping == "mass_velocity") hmi(n,MI_DAMPING) = D_MASS_VELOCITY;
    else if (damping == "viscoelastic") hmi(n,MI_DAMPING) = D_VISCOELASTIC;
    else if ((damping == "tsuji") || (damping == "coeff_restitution"))
      hmi(n,MI_DAMPING) = D_TSUJI;
    else
      error->all(FLERR,"Pair granular/kk does not support damping model {}",damping);

    if (tangential == "linear_nohistory")
      hmi(n,MI_TANGENTIAL) = T_LINEAR_NOHISTORY;
    else if (tangential == "linear_history")
      hmi(n,MI_TANGENTIAL) = T_LINEAR_HISTORY;
    else if (tangential == "linear_history_classic")
      hmi(n,MI_TANGENTIAL) = T_LINEAR_CLASSIC;
    else if (tangential == "mindlin_classic")
      hmi(n,MI_TANGENTIAL) = T_MINDLIN_CLASSIC;
    else if ((tangential == "mindlin") || (tangential == "mindlin/force"))
      hmi(n,MI_TANGENTIAL) = T_MINDLIN;
    else
      error->all(FLERR,"Pair granular/kk does not support tangential model {}",tangential);

    if ((gm->sub_models[ROLLING]->name != "none") || (gm->sub_models[TWISTING]->name != "none") ||
        (gm->sub_models[HEAT]->name != "none"))
      error->all(FLERR,"Pair granular/kk does not support rolling, twisting, or heat models");
    if (gm->synchronized_verlet)
      error->all(FLERR,"Pair granular/kk does not support synchronized_verlet");

    hmi(n,MI_HISTORY_INDEX) = gm->tangential_model->history_index;
    hmi(n,MI_LIMIT_DAMPING) = gm->limit_damping;
    hmi(n,MI_MINDLIN_FORCE) = gm->tangential_model->get_mindlin_force();
    hmf(n,MF_NORMAL_K) = gm->normal_model->get_k();
    hmf(n,MF_DAMP) = gm->damping_model->get_damp();
    hmf(n,MF_TANGENTIAL_K) = gm->tangential_model->get_k();
    hmf(n,MF_XT) = gm->tangential_model->get_xt();
    hmf(n,MF_MU) = gm->tangential_model->get_mu();
  }
  for (int i = 0; i <= atom->ntypes; i++)
    for (int j = 0; j <= atom->ntypes; j++)
      htm(i,j) = ((i > 0) && (j > 0)) ? types_indices[i][j] : -1;

  Kokkos::deep_copy(d_model_i,hmi);
  Kokkos::deep_copy(d_model_f,hmf);
  Kokkos::deep_copy(d_type_model,htm);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairGranularKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  if (!models_packed) {
    pack_models();
    models_packed = 1;
  }

  eflag = eflag_in;
  vflag = vflag_in;
  ev_init(eflag,vflag,0);
  const int history_update = update->setupflag == 0;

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

  atomKK->sync(execution_space,datamask_read);
  if (eflag || vflag) atomKK->modified(execution_space,datamask_modify);
  else atomKK->modified(execution_space,F_MASK | TORQUE_MASK);
  x = atomKK->k_x.view<DeviceType>();
  v = atomKK->k_v.view<DeviceType>();
  omega = atomKK->k_omega.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  torque = atomKK->k_torque.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  rmass = atomKK->k_rmass.view<DeviceType>();
  radius = atomKK->k_radius.view<DeviceType>();
  nlocal = atom->nlocal;
  nall = atom->nlocal + atom->nghost;
  newton_pair = force->newton_pair;
  for (int k = 0; k < 4; k++) special_lj[k] = force->special_lj[k];
  dt_kk = update->dt;

  const int inum = list->inum;
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  d_numneigh = k_list->d_numneigh;
  d_neighbors = k_list->d_neighbors;
  d_ilist = k_list->d_ilist;
  if (use_history_kk) {
    fix_historyKK->k_firstflag.template sync<DeviceType>();
    fix_historyKK->k_firstvalue.template sync<DeviceType>();
    d_firsttouch = fix_historyKK->k_firstflag.template view<DeviceType>();
    d_firsthistory = fix_historyKK->k_firstvalue.template view<DeviceType>();
    Kokkos::deep_copy(d_firsttouch,0);
  }

  copymode = 1;

  EV_FLOAT ev;
  if (neighflag == HALF) {
    if (newton_pair) launch<HALF,1>(inum,history_update,ev);
    else launch<HALF,0>(inum,history_update,ev);
  } else {
    if (newton_pair) launch<HALFTHREAD,1>(inum,history_update,ev);
    else launch<HALFTHREAD,0>(inum,history_update,ev);
  }

  if (use_history_kk) {
    fix_historyKK->k_firstflag.template modify<DeviceType>();
    fix_historyKK->k_firstvalue.template modify<DeviceType>();
  }
  if (eflag_atom) {
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }
  if (vflag_global)
    for (int k = 0; k < 6; k++) virial[k] += static_cast<double>(ev.v[k]);
  if (vflag_atom) {
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }

  copymode = 0;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR>
void PairGranularKokkos<DeviceType>::launch(int inum, int history_update, EV_FLOAT &ev)
{
  if (vflag_either) {
    if (history_update)
      Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType,
                              TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,1,1>>(0,inum),*this,ev);
    else
      Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType,
                              TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,1,0>>(0,inum),*this,ev);
  } else {
    if (history_update)
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,
                           TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,0,1>>(0,inum),*this);
    else
      Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType,
                           TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,0,0>>(0,inum),*this);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::operator()(
    TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>,
    const int ii, EV_FLOAT &ev) const
{
  using AtomicView = Kokkos::View<KK_ACC_FLOAT*[3],typename DAT::t_kkacc_1d_3::array_layout,
    typename KKDevice<DeviceType>::value,Kokkos::MemoryTraits<AtomicF<NEIGHFLAG>::value>>;
  AtomicView a_f = f;
  AtomicView a_torque = torque;

  constexpr KK_FLOAT ZERO = static_cast<KK_FLOAT>(0.0);
  constexpr KK_FLOAT ONE = static_cast<KK_FLOAT>(1.0);
  constexpr KK_FLOAT HALF_ = static_cast<KK_FLOAT>(0.5);
  constexpr KK_FLOAT EPS = static_cast<KK_FLOAT>(EPSILON);

  const int i = d_ilist[ii];
  const KK_FLOAT xi = x(i,0), yi = x(i,1), zi = x(i,2);
  const KK_FLOAT vxi = v(i,0), vyi = v(i,1), vzi = v(i,2);
  const KK_FLOAT wxi = omega(i,0), wyi = omega(i,1), wzi = omega(i,2);
  const KK_FLOAT ri = radius[i], mi = rmass[i];
  const int itype = type[i], maski = mask[i], jnum = d_numneigh[i];
  KK_ACC_FLOAT fxi = 0, fyi = 0, fzi = 0, txi = 0, tyi = 0, tzi = 0;

  for (int jj = 0; jj < jnum; jj++) {
    int j = d_neighbors(i,jj);
    const KK_FLOAT factor = static_cast<KK_FLOAT>(special_lj[sbmask(j)]);
    j &= NEIGHMASK;
    if (factor == ZERO) continue;

    const KK_FLOAT dx = xi - x(j,0), dy = yi - x(j,1), dz = zi - x(j,2);
    const KK_FLOAT rsq = dx*dx + dy*dy + dz*dz;
    const KK_FLOAT rj = radius[j], radsum = ri + rj;
    const int model = d_type_model(itype,type[j]);

    // unset non-touching neighbors

    if (rsq >= radsum*radsum) {
      if (use_history_kk)
        for (int k = 0; k < size_history_kk; k++)
          d_firsthistory(i,size_history_kk*jj+k) = ZERO;
      continue;
    }
    if (use_history_kk) d_firsttouch(i,jj) = 1;

    // geometry and relative velocities

    const KK_FLOAT r = Kokkos::sqrt(rsq), rinv = ONE/r;
    const KK_FLOAT nx = dx*rinv, ny = dy*rinv, nz = dz*rinv;
    const KK_FLOAT delta = radsum - r;
    const KK_FLOAT reff = ri*rj/radsum;
    const KK_FLOAT contact_radius = Kokkos::sqrt(delta*reff);
    const KK_FLOAT vrx = vxi - v(j,0), vry = vyi - v(j,1), vrz = vzi - v(j,2);
    const KK_FLOAT vnnr = vrx*nx + vry*ny + vrz*nz;
    const KK_FLOAT vtx = vrx - vnnr*nx, vty = vry - vnnr*ny, vtz = vrz - vnnr*nz;
    const KK_FLOAT wrx = ri*wxi + rj*omega(j,0);
    const KK_FLOAT wry = ri*wyi + rj*omega(j,1);
    const KK_FLOAT wrz = ri*wzi + rj*omega(j,2);
    const KK_FLOAT vtrx = vtx - (wry*nz - wrz*ny);
    const KK_FLOAT vtry = vty - (wrz*nx - wrx*nz);
    const KK_FLOAT vtrz = vtz - (wrx*ny - wry*nx);
    const KK_FLOAT vrel = Kokkos::sqrt(vtrx*vtrx + vtry*vtry + vtrz*vtrz);

    // effective mass, if I or J is frozen, meff is the other particle

    KK_FLOAT meff = mi*rmass[j]/(mi + rmass[j]);
    if (maski & freeze_group_bit) meff = rmass[j];
    if (mask[j] & freeze_group_bit) meff = mi;

    // normal force and damping

    KK_FLOAT fnormal;
    if (d_model_i(model,MI_NORMAL) == N_HOOKE)
      fnormal = d_model_f(model,MF_NORMAL_K)*delta;
    else
      fnormal = d_model_f(model,MF_NORMAL_K)*contact_radius*delta;

    KK_FLOAT damp_pref;
    const int damping = d_model_i(model,MI_DAMPING);
    if (damping == D_VELOCITY) damp_pref = d_model_f(model,MF_DAMP);
    else if (damping == D_MASS_VELOCITY) damp_pref = d_model_f(model,MF_DAMP)*meff;
    else if (damping == D_VISCOELASTIC)
      damp_pref = d_model_f(model,MF_DAMP)*meff*contact_radius;
    else {
      KK_FLOAT arg = (delta > ZERO) ? meff*fnormal/delta : ZERO;
      if (arg < ZERO) arg = ZERO;
      damp_pref = d_model_f(model,MF_DAMP)*Kokkos::sqrt(arg);
    }
    KK_FLOAT fntot = fnormal - damp_pref*vnnr;
    if (d_model_i(model,MI_LIMIT_DAMPING) && (fntot < ZERO)) fntot = ZERO;

    // tangential force

    const KK_FLOAT fscrit = d_model_f(model,MF_MU)*Kokkos::fabs(fntot);
    const int tangential = d_model_i(model,MI_TANGENTIAL);
    const KK_FLOAT tdamp = d_model_f(model,MF_XT)*damp_pref;
    KK_FLOAT fsx = ZERO, fsy = ZERO, fsz = ZERO;

    if (tangential == T_LINEAR_NOHISTORY) {
      const KK_FLOAT fsmag = tdamp*vrel;
      const KK_FLOAT ft = (vrel != ZERO) ? ((fscrit < fsmag) ? fscrit : fsmag)/vrel : ZERO;
      fsx = -ft*vtrx;
      fsy = -ft*vtry;
      fsz = -ft*vtrz;
    } else {
      const int hi = d_model_i(model,MI_HISTORY_INDEX) + size_history_kk*jj;
      const int mindlin_force = d_model_i(model,MI_MINDLIN_FORCE);
      const bool classic = (tangential == T_LINEAR_CLASSIC) || (tangential == T_MINDLIN_CLASSIC);
      KK_FLOAT hx = d_firsthistory(i,hi), hy = d_firsthistory(i,hi+1), hz = d_firsthistory(i,hi+2);
      KK_FLOAT kscaled = d_model_f(model,MF_TANGENTIAL_K);
      if ((tangential == T_MINDLIN) || (tangential == T_MINDLIN_CLASSIC))
        kscaled *= contact_radius;
      KK_FLOAT shrmag;

      if (classic) {

        // update history, then remove its normal component

        if (HISTORYUPDATE) {
          hx += dt_kk*vtrx;
          hy += dt_kk*vtry;
          hz += dt_kk*vtrz;
        }
        shrmag = Kokkos::sqrt(hx*hx + hy*hy + hz*hz);
        if (HISTORYUPDATE) {
          const KK_FLOAT rsht = hx*nx + hy*ny + hz*nz;
          hx -= rsht*nx;
          hy -= rsht*ny;
          hz -= rsht*nz;
        }
      } else {

        // rotate the history into the tangential plane, preserving its magnitude,
        // then update it.  see e.g. eq. 17 of Luding, Gran. Matter 2008, v10,p235

        if (HISTORYUPDATE) {
          const KK_FLOAT rsht = hx*nx + hy*ny + hz*nz;
          const KK_FLOAT rtest = mindlin_force ? Kokkos::fabs(rsht) : Kokkos::fabs(rsht)*kscaled;
          if (rtest > EPS*fscrit) {
            const KK_FLOAT hmag = Kokkos::sqrt(hx*hx + hy*hy + hz*hz);
            hx -= rsht*nx;
            hy -= rsht*ny;
            hz -= rsht*nz;
            const KK_FLOAT prjmag = Kokkos::sqrt(hx*hx + hy*hy + hz*hz);
            const KK_FLOAT scale = (prjmag > ZERO) ? hmag/prjmag : ZERO;
            hx *= scale;
            hy *= scale;
            hz *= scale;
          }
          if (mindlin_force) {
            hx -= kscaled*dt_kk*vtrx;
            hy -= kscaled*dt_kk*vtry;
            hz -= kscaled*dt_kk*vtrz;
          } else {
            hx += dt_kk*vtrx;
            hy += dt_kk*vtry;
            hz += dt_kk*vtrz;
          }
        }
        shrmag = Kokkos::sqrt(hx*hx + hy*hy + hz*hz);
      }

      // tangential forces = history + tangential velocity damping

      if (mindlin_force) {
        fsx = hx;
        fsy = hy;
        fsz = hz;
      } else {
        fsx = -kscaled*hx;
        fsy = -kscaled*hy;
        fsz = -kscaled*hz;
      }
      const KK_FLOAT fdx = -tdamp*vtrx, fdy = -tdamp*vtry, fdz = -tdamp*vtrz;
      fsx += fdx;
      fsy += fdy;
      fsz += fdz;

      // rescale frictional displacements and forces if needed

      bool rescaled = false;
      const KK_FLOAT fsmag = Kokkos::sqrt(fsx*fsx + fsy*fsy + fsz*fsz);
      if (fsmag > fscrit) {
        if (shrmag != ZERO) {
          const KK_FLOAT scale = fscrit/fsmag;
          fsx *= scale;
          fsy *= scale;
          fsz *= scale;
          hx = fsx - fdx;
          hy = fsy - fdy;
          hz = fsz - fdz;
          if (!mindlin_force) {
            hx /= -kscaled;
            hy /= -kscaled;
            hz /= -kscaled;
          }
          rescaled = true;
        } else fsx = fsy = fsz = ZERO;
      }

      // like the CPU version, keep a rescaled history also during setup

      if (HISTORYUPDATE || rescaled) {
        d_firsthistory(i,hi) = hx;
        d_firsthistory(i,hi+1) = hy;
        d_firsthistory(i,hi+2) = hz;
      }
    }

    // forces and torques

    const KK_FLOAT fx = (fntot*nx + fsx)*factor;
    const KK_FLOAT fy = (fntot*ny + fsy)*factor;
    const KK_FLOAT fz = (fntot*nz + fsz)*factor;
    fxi += fx;
    fyi += fy;
    fzi += fz;

    const KK_FLOAT cx = ny*fsz - nz*fsy;
    const KK_FLOAT cy = nz*fsx - nx*fsz;
    const KK_FLOAT cz = nx*fsy - ny*fsx;
    const KK_FLOAT disti = (ri - HALF_*delta)*factor;
    const KK_FLOAT distj = (rj - HALF_*delta)*factor;
    txi -= disti*cx;
    tyi -= disti*cy;
    tzi -= disti*cz;

    if (NEWTON_PAIR || (j < nlocal)) {
      a_f(j,0) -= fx;
      a_f(j,1) -= fy;
      a_f(j,2) -= fz;
      a_torque(j,0) -= distj*cx;
      a_torque(j,1) -= distj*cy;
      a_torque(j,2) -= distj*cz;
    }

    if (VFLAG) ev_tally_xyz<NEIGHFLAG,NEWTON_PAIR>(ev,i,j,fx,fy,fz,dx,dy,dz);
  }

  a_f(i,0) += fxi;
  a_f(i,1) += fyi;
  a_f(i,2) += fzi;
  a_torque(i,0) += txi;
  a_torque(i,1) += tyi;
  a_torque(i,2) += tzi;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR, int VFLAG, int HISTORYUPDATE>
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::operator()(
    TagPairGranularCompute<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE> tag,
    const int ii) const
{
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,NEWTON_PAIR,VFLAG,HISTORYUPDATE>(tag,ii,ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int NEWTON_PAIR>
KOKKOS_INLINE_FUNCTION
void PairGranularKokkos<DeviceType>::ev_tally_xyz(EV_FLOAT &ev, int i, int j,
    KK_FLOAT fx, KK_FLOAT fy, KK_FLOAT fz, KK_FLOAT dx, KK_FLOAT dy, KK_FLOAT dz) const
{
  using VView = Kokkos::View<KK_ACC_FLOAT*[6],typename DAT::t_kkacc_1d_6::array_layout,
    typename KKDevice<DeviceType>::value,Kokkos::MemoryTraits<AtomicF<NEIGHFLAG>::value>>;
  VView va = d_vatom;

  constexpr KK_ACC_FLOAT HALF_ = static_cast<KK_ACC_FLOAT>(0.5);
  const KK_ACC_FLOAT vv[6] = {static_cast<KK_ACC_FLOAT>(dx*fx), static_cast<KK_ACC_FLOAT>(dy*fy),
                              static_cast<KK_ACC_FLOAT>(dz*fz), static_cast<KK_ACC_FLOAT>(dx*fy),
                              static_cast<KK_ACC_FLOAT>(dx*fz), static_cast<KK_ACC_FLOAT>(dy*fz)};

  if (vflag_global) {
    if (NEWTON_PAIR) {
      for (int k = 0; k < 6; k++) ev.v[k] += vv[k];
    } else {
      if (i < nlocal) for (int k = 0; k < 6; k++) ev.v[k] += HALF_*vv[k];
      if (j < nlocal) for (int k = 0; k < 6; k++) ev.v[k] += HALF_*vv[k];
    }
  }

  if (vflag_atom) {
    if (NEWTON_PAIR || (i < nlocal)) for (int k = 0; k < 6; k++) va(i,k) += HALF_*vv[k];
    if (NEWTON_PAIR || (j < nlocal)) for (int k = 0; k < 6; k++) va(j,k) += HALF_*vv[k];
  }
}

namespace LAMMPS_NS {
template class PairGranularKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairGranularKokkos<LMPHostType>;
#endif
}

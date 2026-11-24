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
#include "domain.h"
#include "error.h"
#include "pair_chimes_kokkos.h"
#include "group.h"
#include "update.h" // Needed for mb neighlist updates and info printing for fitting
#include "output.h" // Needed for infor printing for fitting -- dump 1 must be the "main" dump file used for fitting
#include "utils.h"  // Needed for infor printing for fitting
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

using namespace LAMMPS_NS;

#if defined(KOKKOS_ENABLE_HIP)
// The HIP runtime grows the per-thread scratch (private segment) of the GPU
// the first time a kernel needs more than any kernel launched before, and
// that costs about 50 ms.  The ChIMES kernels differ by a few bytes, so which
// one grows it depends on the compiler.  Launch one trivial kernel that needs
// more private memory than any of them (about 1.3 kB) at setup, so no growth
// happens inside the first timed step.  The scratch belongs to the queue, so
// the kernel runs on the Kokkos stream, and it covers the whole device since
// the amount allocated scales with the size of the launch.

namespace {
constexpr int CHIMES_PRESIZE_SCRATCH = 4096;

template<int NB>
__global__ void chimes_presize_scratch_kernel(int n, int *out)
{
  volatile char buf[NB];
  for (int i = 0; i < NB; i += 64) buf[i] = (char) (n + i);
  int s = 0;
  for (int i = 0; i < NB; i += 64) s += buf[(i + n) % NB];
  if (n < 0) out[0] = s;
}

template<int NB = CHIMES_PRESIZE_SCRATCH>
void chimes_presize_hip_scratch(const Kokkos::HIP &space = Kokkos::HIP())
{
  static hipStream_t done[4] = {nullptr, nullptr, nullptr, nullptr};
  for (auto &d : done) {
    if (d == space.hip_stream()) return;
    if (!d) { d = space.hip_stream(); break; }
  }
  int ncu = 0;
  if (hipDeviceGetAttribute(&ncu,hipDeviceAttributeMultiprocessorCount,space.hip_device())
      != hipSuccess)
    ncu = 0;
  chimes_presize_scratch_kernel<NB><<<64*(ncu > 0 ? ncu : 1),1024,0,space.hip_stream()>>>(0,nullptr);
  space.fence();
}

// Launching the ChIMES kernels from images of the pair object in constant
// memory of their own.  Kokkos copies a functor of this size into one
// constant-memory buffer per device, so each launch waits on the host until
// the kernel launched from it before (on any instance) is done: the GPU is idle
// while the host wakes up and stages the next launch, and kernels on two
// instances can never overlap.  Here each launch takes the next of a ring of
// slots and waits only for the kernel that used that slot CHIMES_IMG_SLOTS
// launches ago; the kernel itself receives the slot index and reads the pair
// object from constant memory, as with Kokkos' own launch.
constexpr int CHIMES_IMG_SLOTS = 6;
constexpr int CHIMES_IMG_BYTES = 10240;
static_assert(CHIMES_IMG_SLOTS * CHIMES_IMG_BYTES <= 65536, "image slots: at most 64 KiB in all");
__constant__ unsigned long chimes_img[CHIMES_IMG_SLOTS][CHIMES_IMG_BYTES / sizeof(unsigned long)];

void chimes_hip_check(const hipError_t err, const char *what)
{
  if (err != hipSuccess) Kokkos::abort(what);
}

struct ChimesImageRing {
  void *staging[CHIMES_IMG_SLOTS] = {};
  hipEvent_t done[CHIMES_IMG_SLOTS] = {};
  bool used[CHIMES_IMG_SLOTS] = {};
  int next = 0;
  // the next slot, filled with the bytes of obj, copied on stream s
  int stage(const void *obj, size_t n, hipStream_t s) {
    const int k = next;
    next = (next + 1) % CHIMES_IMG_SLOTS;
    if (!staging[k]) {
      chimes_hip_check(hipHostMalloc(&staging[k], CHIMES_IMG_BYTES), "ChIMES: hipHostMalloc");
      chimes_hip_check(hipEventCreateWithFlags(&done[k], hipEventDisableTiming), "ChIMES: hipEventCreate");
    }
    // the kernel launched from this slot before, on whichever instance, is done
    if (used[k]) chimes_hip_check(hipEventSynchronize(done[k]), "ChIMES: hipEventSynchronize");
    std::memcpy(staging[k], obj, n);
    chimes_hip_check(hipMemcpyToSymbolAsync(HIP_SYMBOL(chimes_img), staging[k], n,
                                            (size_t) k * CHIMES_IMG_BYTES, hipMemcpyHostToDevice, s),
                     "ChIMES: hipMemcpyToSymbolAsync");
    return k;
  }
  void release(int k, hipStream_t s) {
    chimes_hip_check(hipEventRecord(done[k], s), "ChIMES: hipEventRecord");
    used[k] = true;
  }
};

ChimesImageRing &chimes_image_ring()
{
  static ChimesImageRing ring;
  return ring;
}

// Stream b waits (on the device) for what stream a has queued so far.
void chimes_stream_wait(hipStream_t a, hipStream_t b)
{
  static hipEvent_t ev[2] = {nullptr, nullptr};
  static int next = 0;
  if (!ev[0]) {
    chimes_hip_check(hipEventCreateWithFlags(&ev[0], hipEventDisableTiming), "ChIMES: hipEventCreate");
    chimes_hip_check(hipEventCreateWithFlags(&ev[1], hipEventDisableTiming), "ChIMES: hipEventCreate");
  }
  hipEvent_t e = ev[next];
  next ^= 1;
  chimes_hip_check(hipEventRecord(e, a), "ChIMES: hipEventRecord");
  chimes_hip_check(hipStreamWaitEvent(b, e, 0), "ChIMES: hipStreamWaitEvent");
}

template<class PairT, class Tag>
struct ChimesImageTeam {
  int slot;
  template<class Member>
  KOKKOS_INLINE_FUNCTION void operator()(const Tag &, const Member &team) const {
    KOKKOS_IF_ON_DEVICE((reinterpret_cast<const PairT *>(&chimes_img[slot][0])->operator()(Tag(), team);))
    KOKKOS_IF_ON_HOST(((void) team;))
  }
};

template<class PairT, class Tag>
struct ChimesImageRange {
  int slot;
  KOKKOS_INLINE_FUNCTION void operator()(const Tag &, const int &i) const {
    KOKKOS_IF_ON_DEVICE((reinterpret_cast<const PairT *>(&chimes_img[slot][0])->operator()(Tag(), i);))
    KOKKOS_IF_ON_HOST(((void) i;))
  }
};
}
#endif

/* ----------------------------------------------------------------------
   Internal debug switches, read from the environment.  They are meant for
   checking the fallback paths of the faster kernels against the cluster-list
   kernels, not for production runs, so the manual does not list them:

     CHIMES_TEAM3B=0        3-body term from the triplet list, not the
                            owner-atom team kernel
     CHIMES_TEAM4B=0        4-body term from the quadruplet list, not the
                            owner-atom team kernels
     CHIMES_OKEY=0          order the atoms of a cluster by their atom IDs,
                            not by the ownership keys (see order_keys())
     CHIMES_TEAM4B_DEBUG=1  count the quadruplets of the team 4-body kernels
                            on every step and print them with those of the
                            quadruplet list, which is then built as well
     CHIMES_IMAGES=0        launch the kernels as Kokkos does, from its
                            constant memory, all on the default execution
                            space instance (HIP; see chimes_for() and
                            compute_chunk())

   Each takes 0 or 1; any other value is ignored with a warning.
------------------------------------------------------------------------- */

static int chimes_debug_switch(LAMMPS *lmp, const char *name, const int def)
{
  const char *env = getenv(name);
  if (!env) return def;

  const std::string val = utils::trim(env);
  if ((val == "0") || (val == "1")) return (val == "1") ? 1 : 0;

  if (lmp->comm->me == 0)
    lmp->error->warning(FLERR, "Ignoring environment variable {} with value \"{}\": it must be "
                        "0 or 1", name, env);
  return def;
}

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

  chimes_calculatorKK.echo = false;     // see PairCHIMES::PairCHIMES()
  chimes_calculatorKK.init(comm->me);   // chimesFF instance

  delete chimes_calculator;
  chimes_calculator = &chimes_calculatorKK;

  d_mer_cnt = Kokkos::View<unsigned long long*,DeviceType>("pair:mer_cnt", MB_CNT_N);
  h_mer_cnt = Kokkos::create_mirror_view(d_mer_cnt);

  max_2mers = 1;
  max_3mers = 1;
  max_4mers = 1;

  // Owner-atom team 3-body path (see TagPairCHIMESTeam3B) and ownership keys
  // (see order_keys()), unless switched off for debugging.
  team3b_mode = chimes_debug_switch(lmp, "CHIMES_TEAM3B", 1);
  okey_mode = chimes_debug_switch(lmp, "CHIMES_OKEY", 1);

  d_t4_nquad = Kokkos::View<unsigned long long,DeviceType>("pair:t4_nquad");
  d_t3_cnt = Kokkos::View<int[2][2],DeviceType>("pair:t3_cnt");
  h_t3_maxns = Kokkos::View<int,Kokkos::SharedHostPinnedSpace>("pair:t3_maxns");
  t3_clean[0] = t3_clean[1] = true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairCHIMESKokkos<DeviceType>::~PairCHIMESKokkos()
{
  if (copymode) return;

  chimes_calculator = nullptr;
  delete t3_space;
  t3_space = nullptr;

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
  // The KOKKOS package defaults to a full neighbor list and newton off on
  // GPUs, and this style needs neither, so say what it does need before the
  // newton check of PairCHIMES::init_style() fires with less to go on.

  neighflag = lmp->kokkos->neighflag;

  if ((neighflag == FULL) || (force->newton_pair == 0))
    error->all(FLERR,"Pair style chimesFF/kk requires a half neighbor list and newton on for "
               "pair interactions; use the command-line switch \"-pk kokkos neigh half newton "
               "on\" or the equivalent package kokkos command");

  PairCHIMES::init_style();

#if defined(KOKKOS_ENABLE_HIP)
  if constexpr (std::is_same_v<DeviceType,LMPDeviceType>) {
    chimes_presize_hip_scratch();
    img_mode = chimes_debug_switch(lmp, "CHIMES_IMAGES", 1);
    conc_mode = img_mode;
    // The side instance has a queue, and so a scratch allocation, of its own;
    // it only runs the team 3-body kernel, which needs little.
    if (conc_mode && !t3_space) {
      typedef typename DeviceType::execution_space exec_space;
      t3_space = new exec_space(Kokkos::Experimental::partition_space(exec_space(), 1)[0]);
      chimes_presize_hip_scratch<512>(*t3_space);
    }
  }
#endif

  // adjust neighbor list request for KOKKOS

  auto request = neighbor->find_request(this);

  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::coeff(int narg, char **arg)
{
  PairCHIMES::coeff(narg,arg);

  // The device kernels hold the Chebyshev values in fixed-size registers, so
  // they cap the polynomial order.  The host path sizes its scratch from the
  // parameter file and has no such limit, so models that the device cannot
  // run are still usable there.

  if constexpr (!host_flag) {
    const std::vector<int> &order = chimes_calculatorKK.poly_orders;

    if ((order[0]+1 > MAX_2B_POLY) || (order[1]+1 > MAX_3B_POLY) || (order[2]+1 > MAX_4B_POLY))
      error->all(FLERR,"Pair style chimesFF/kk supports polynomial orders up to {} (2-body), "
                 "{} (3-body), and {} (4-body), but ChIMES parameter file {} has orders {}, {}, "
                 "and {}; use pair style chimesFF for this parameter file", MAX_2B_POLY-1,
                 MAX_3B_POLY-1, MAX_4B_POLY-1, arg[2], order[0], order[1], order[2]);
  }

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

  // Per-pair-type 3-body cutoffs for the owner-atom team path, and the dense
  // 2-body rows its 2-body pairs use.
  chimes_calculatorKK.build_team3_tables();
  chimes_calculatorKK.build_dense2_table();

  // Tables of the owner-team 4-body kernel; it is only used if they validate.
  if constexpr (!host_flag) chimes_calculatorKK.build_team4b_tables();

  if constexpr (!host_flag) check_cluster_rules();
}

/* ----------------------------------------------------------------------
   Which clusters the device kernels evaluate, and from which atom.

   Pair style chimesFF, for an owned atom i, takes every j with tag[j] >=
   tag[i] (an image of i included), k with tag[k] >= tag[j] and l with tag[l]
   >= tag[k] whose pairs are all inside the largest 3-body (4-body) cutoff,
   and leaves the cutoffs of the cluster's type to compute_3B (compute_4B).
   The 2-mer-seeded builds and the team kernels reach the same clusters only
   when
     - the cutoffs of every cluster type are nested inside those of the pair
       or triplet it is grown from (chimesFFKokkos::cutoff_nesting_issue), and
     - no cluster can hold two periodic images of one atom (they take j with
       tag[j] > tag[i] only), see mb_images_in_cutoff().
   Otherwise the step uses TagPairCHIMESComputeNeighExact and the flat
   kernels.  Separately, the ownership keys order a cluster's atoms
   differently from chimesFF's atom IDs, which changes the energy of models
   whose terms are not symmetric (chimesFFKokkos::order_dependence_issue);
   those use the atom IDs.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::check_cluster_rules()
{
  mb_exact_model = chimes_calculatorKK.cutoff_nesting_issue().empty() ? 0 : 1;
  okey_ok = chimes_calculatorKK.order_dependence_issue().empty() ? 1 : 0;
  mb_rules_logged = 0;
}

/* ----------------------------------------------------------------------
   Can a many-body cluster hold two periodic images of one atom?  They are a
   lattice vector apart, and no lattice vector is shorter than the smallest
   distance between opposite faces of the periodic box, so not if the largest
   many-body cutoff is below that distance.
------------------------------------------------------------------------- */

template<class DeviceType>
bool PairCHIMESKokkos<DeviceType>::mb_images_in_cutoff(double &cut, double &width) const
{
  cut = 0.0;
  if (chimes_calculatorKK.poly_orders[1] > 0) cut = MAX(cut, maxcut_3b);
  if (chimes_calculatorKK.poly_orders[2] > 0) cut = MAX(cut, maxcut_4b);

  width = min_periodic_width();

  // image distances are rounded, so a cutoff within rounding of the width counts
  return (cut > 0.0) && (cut * (1.0 + 1.0e-12) > width);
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

/* ----------------------------------------------------------------------
   Per-step setup of the cluster-list path: the cutoffs, which lists the step
   needs, and the neighbor masks.  The lists themselves are built a chunk of
   owned atoms at a time by mb_build_chunk().
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::mb_setup()
{
  // The neighbor list reaches the 2-body cutoffs (plus the skin) only.  A
  // larger 4-body than 3-body maximum is fine: those models fail the nesting
  // check and use chimesFF's selection (see check_cluster_rules).
  if (maxcut_3b > maxcut_2b)
    error->all(FLERR,"Pair style chimesFF/kk requires the largest 3-body cutoff {} of the ChIMES "
               "model to be no larger than its largest 2-body cutoff {}", maxcut_3b, maxcut_2b);

  if ((comm->me == 0) && !(mb_rules_logged & 1)) {
    if (mb_exact_model)
      utils::logmesg(lmp, "Pair style chimesFF/kk: {}; selecting clusters as pair style "
                     "chimesFF does, without the faster cluster kernels\n",
                     chimes_calculatorKK.cutoff_nesting_issue());
    if (okey_mode && !okey_ok)
      utils::logmesg(lmp, "Pair style chimesFF/kk: {}; ordering the atoms of each cluster by "
                     "atom ID, as pair style chimesFF does\n",
                     chimes_calculatorKK.order_dependence_issue());
  }
  mb_rules_logged |= 1;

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

  const int order3 = chimes_calculatorKK.poly_orders[1];
  const int order4 = chimes_calculatorKK.poly_orders[2];

  // The team 3-body kernel enumerates its own triplets and pairs, and the
  // 4-body seed list is then built per owner, so in that mode no 2-mer or
  // 3-mer list is built.  The seed list itself is only needed by
  // the 4-mer list build, which the 4-body team kernel does not use.  The team
  // kernel takes the 2-body pairs only with the dense 2-body rows; without
  // them Compute2Body runs and reads the 2-mer list.
  const bool team_mode = team3b_usable(true) && (order3 > 0);
  const bool seeds_only = team_mode;
  const bool need_seeds = (order4 > 0) && (!t4_on || team4b_debug);

  mb_2mers = (!seeds_only || !chimes_calculatorKK.dense2_ok) ? 1 : 0;
  mb_3b = MB_3B_NONE;
  if ((order3 > 0) || (order4 > 0)) {
    if (mb_exact) mb_3b = MB_3B_EXACT;
    else if (!seeds_only) mb_3b = MB_3B_FULL;
    else if (need_seeds) mb_3b = MB_3B_SEEDS;
  }
  mb_4mers = need_seeds ? 1 : 0;

  // Both cluster builds filter their inner loop on "is this neighbor inside my
  // cutoff", which depends only on the pair; precompute it once per (atom,
  // neighbor) so neither build repeats it per cluster.  The masks are built
  // for all owned atoms at once, since the team kernels read them too.
  if ((order3 > 0) || (order4 > 0)) build_neigh_masks();

  tot_3mers = tot_3mers_4b = tot_4mers = 0;

  // The list memory a chunk may take with chunksize auto: 8 GiB, or a
  // quarter of the device memory free at the first step if that is less.
  // Each chunk costs about
  // 2.3 ms more than its share of one pass over all atoms -- the 2-mer scan
  // and the sorts' prefix kernel take a fixed time, and the host waits for
  // the list sizes three times -- which is 1% of a TATB chunk of 200k atoms
  // (8 GiB), 2.6% at 100k (4 GiB): 663552 atoms take 4.99 s per 10 steps in
  // one chunk, 5.02 s in four, 5.12 s in seven.
  if (chunk_budget <= 0.0) {
    chunk_budget = 8.0 * 1024.0 * 1024.0 * 1024.0;
#if defined(KOKKOS_ENABLE_HIP)
    size_t mfree = 0, mtotal = 0;
    if (hipMemGetInfo(&mfree, &mtotal) == hipSuccess) chunk_budget = MIN(chunk_budget, 0.25 * mfree);
#elif defined(KOKKOS_ENABLE_CUDA)
    size_t mfree = 0, mtotal = 0;
    if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess) chunk_budget = MIN(chunk_budget, 0.25 * mfree);
#endif
  }
}

/* ----------------------------------------------------------------------
   Device memory of the cluster lists at the given numbers of entries: the
   2-mer list, the 3-mer list and the type sort's second copy of it, the
   4-body seeds, the 4-mer list and its copy, and the sort keys.
------------------------------------------------------------------------- */

static double chimes_list_bytes(const bigint n2, const bigint n3, const bigint ns, const bigint n4)
{
  return 8.0 * n2 + 24.0 * n3 + 12.0 * ns + 32.0 * n4 + 4.0 * MAX(n3, n4);
}

// Owned atoms in the first chunk with chunksize auto, before the lists of a
// chunk have been measured.
static constexpr int CHIMES_CHUNK_FIRST = 65536;

// Most entries of one cluster list.  They are indexed with 32-bit integers,
// and the builds, sorts and work splits add up to a few million to an index
// before comparing it with a list length, so this leaves 2^24 of headroom.
static constexpr bigint CHIMES_LIST_MAX = MAXSMALLINT - (1 << 24);

/* ----------------------------------------------------------------------
   Owned atoms for the next chunk of the cluster-list path.
------------------------------------------------------------------------- */

template<class DeviceType>
int PairCHIMESKokkos<DeviceType>::mb_chunk_atoms() const
{
  // no lists: the team kernels take all owned atoms in one pass
  if (!mb_2mers && (mb_3b == MB_3B_NONE) && !mb_4mers) return MAXSMALLINT;

  // The 2-mer build counts its entries, at most one per neighbor list entry,
  // in a 32-bit scan.
  int n = MAXSMALLINT / MAX(1, (int) d_neighbors.extent(1));

  if (chunksize > 0) n = MIN(n, chunksize);
  else n = MIN(n, (chunk_auto > 0) ? chunk_auto : CHIMES_CHUNK_FIRST);
  if (chunk_cap > 0) n = MIN(n, chunk_cap);

  return MAX(n, 1);
}

/* ----------------------------------------------------------------------
   Can the lists of a chunk of n owned atoms take c2, c3, cs and c4 entries
   (2-mers, 3-mers, 4-body seeds, 4-mers)?  They are indexed with 32-bit
   integers, and with chunksize auto they must also stay within chunk_budget
   bytes.  Returns 0 if so, else the smaller chunk to build instead, which
   the following chunks keep.
------------------------------------------------------------------------- */

template<class DeviceType>
int PairCHIMESKokkos<DeviceType>::mb_chunk_limit(const int n, const bigint c2, const bigint c3,
                                                 const bigint cs, const bigint c4)
{
  const bigint cmax = MAX(MAX(c2, c3), MAX(cs, c4));
  double scale = 1.0;

  if (cmax > CHIMES_LIST_MAX) scale = 0.75 * (double) CHIMES_LIST_MAX / (double) cmax;

  if (chunksize <= 0) {
    // (capacities grow by a tenth past the count that overflowed them)
    const double bytes = 1.1 * chimes_list_bytes(c2, c3, cs, c4);
    if (bytes > chunk_budget) scale = MIN(scale, 0.75 * chunk_budget / bytes);
  }

  if (scale >= 1.0) return 0;

  // One atom over the memory budget is built anyway.
  if (n <= 1) {
    if (cmax > CHIMES_LIST_MAX)
      error->one(FLERR, "Pair style chimesFF/kk: the clusters of a single atom exceed the size "
                 "limit of the cluster lists");
    return 0;
  }

  const int m = MAX(1, MIN(n - 1, (int) (scale * n)));

  if (chunksize > 0) {
    chunk_cap = m;
    if (!(chunk_logged & 2))
      error->warning(FLERR, "Pair style chimesFF/kk: the clusters of {} owned atoms exceed the "
                     "size limit of the cluster lists; using chunks of at most {} atoms "
                     "instead of chunksize {}", n, m, chunksize);
    chunk_logged |= 2;
  } else {
    chunk_auto = m;
  }

  return m;
}

/* ----------------------------------------------------------------------
   Build the cluster lists of the owned atoms at ilist positions ilo to
   ilo+n-1, for compute_chunk().  A list too small for this chunk is grown
   and its build repeated, so the capacities follow the largest chunk and are
   allocated once rather than per chunk.  Returns 0, or the smaller chunk to
   build instead if the lists of this one would exceed mb_chunk_limit().
------------------------------------------------------------------------- */

template<class DeviceType>
int PairCHIMESKokkos<DeviceType>::mb_build_chunk(const int ilo, const int n)
{
  typedef typename DeviceType::execution_space exec_space;

  chunk_offset = ilo;
  size_2mers = size_3mers = size_3mers_4b = size_4mers = 0;

  // A list too small for a build is grown by a tenth, or to 5% more than it
  // needs, within 32-bit indices.  Each reallocation is costly -- the new
  // memory is mapped on first touch, about 0.1 s per GB on MI300A -- so the
  // margin keeps a list from growing again for the next few steps.
  auto grow = [](const int cap, const bigint need) {
    return (int) MIN((bigint) CHIMES_LIST_MAX,
                     MAX((bigint) cap + MAX((bigint) 1, (bigint) cap / 10), need + need / 20));
  };

  // The lists are also grown ahead of a build, for the entries that the
  // largest chunk is expected to need from the clusters per atom of the last
  // one -- with chunksize auto, chunk_auto atoms, which may be more than
  // this chunk has -- if that is within the limits of mb_chunk_limit().
  // Otherwise a larger chunk would grow them only after a build overflowed,
  // and repeat the build.
  const int nexp = (chunksize > 0) ? n : MAX(n, MIN(chunk_auto, inum));
  auto expect = [&](const int which) { return (bigint) (mb_rate[which] * nexp) + 1; };
  auto fits = [&](const bigint c2, const bigint c3, const bigint cs, const bigint c4) {
    return (MAX(MAX(c2, c3), MAX(cs, c4)) <= CHIMES_LIST_MAX) &&
           ((chunksize > 0) || (1.1 * chimes_list_bytes(c2, c3, cs, c4) <= chunk_budget));
  };

  // 2-mers

  if (mb_2mers) {
    const bigint e2 = expect(0);
    if ((e2 > max_2mers) && fits(e2, max_3mers, max_3mers_4b, max_4mers))
      max_2mers = grow(max_2mers, e2);
    if ((int) d_neighborlist_2mers.extent(0) < max_2mers)
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_2mers,"chimes:neighborlist_2mers",max_2mers);

    while (true) {
      PairCHIMESComputeNeigh2BodyFunctor<DeviceType> neigh_2B_functor(this);
      Kokkos::parallel_scan("ComputeNeigh2Body", n, neigh_2B_functor, size_2mers);

      if (size_2mers <= max_2mers) break;
      if (const int m = mb_chunk_limit(n, size_2mers, max_3mers, max_3mers_4b, max_4mers)) return m;

      max_2mers = grow(max_2mers, size_2mers);
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_2mers,"chimes:neighborlist_2mers",max_2mers);
    }
  }

  // 3-mers and the 4-body seeds, in one pass.  Each list is sized by its own
  // count, since either may be the shorter one.

  if (mb_3b != MB_3B_NONE) {
    const bigint e3 = (mb_3b != MB_3B_SEEDS) ? expect(1) : 0;
    const bigint es = expect(2);
    if (((e3 > max_3mers) || (es > max_3mers_4b)) &&
        fits(max_2mers, MAX(e3, (bigint) max_3mers), MAX(es, (bigint) max_3mers_4b), max_4mers)) {
      if (e3 > max_3mers) max_3mers = grow(max_3mers, e3);
      if (es > max_3mers_4b) max_3mers_4b = grow(max_3mers_4b, es);
    }
    if ((mb_3b != MB_3B_SEEDS) && ((int) d_neighborlist_3mers.extent(0) < max_3mers))
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers,"chimes:neighborlist_3mers",max_3mers);

    while (true) {
      if ((int) d_neighborlist_3mers_4b.extent(0) < max_3mers_4b)
        LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers_4b,"chimes:neighborlist_3mers_4b",max_3mers_4b);
      seed4b_cap = max_3mers_4b;

      Kokkos::deep_copy(exec_space(), d_mer_cnt, 0ULL);

      if (mb_3b == MB_3B_EXACT) {
        // chimesFF's selection
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESComputeNeighExact> policy_exact(n, 64, 1);
        Kokkos::parallel_for("ComputeNeighExact",policy_exact,*this);
      } else if (mb_3b == MB_3B_SEEDS) {
        // Same 4-body candidates as the full build: a 3-mer whose three
        // distances are inside the 4-body maximum.  Since that maximum does
        // not exceed the 3-body one, ij and ik can be prefiltered against it
        // (the ik test through the 4-body mask) without changing the set.
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESComputeNeigh3Body4B> policy_seed(n, 64, 1);
        Kokkos::parallel_for("ComputeNeigh3Body4B",policy_seed,*this);
      } else {
        typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESComputeNeigh3Body> policy_neigh(0,size_2mers);
        Kokkos::parallel_for("ComputeNeigh3Body",policy_neigh,*this);
      }

      Kokkos::deep_copy(h_mer_cnt, d_mer_cnt);
      const bigint n3 = (mb_3b == MB_3B_SEEDS) ? 0 : (bigint) h_mer_cnt(MB_CNT_3);
      const bigint ns = (bigint) h_mer_cnt(MB_CNT_SEED);

      if ((n3 <= max_3mers) && (ns <= max_3mers_4b)) {
        size_3mers = (int) n3;
        size_3mers_4b = (int) ns;
        break;
      }

      if (const int m = mb_chunk_limit(n, max_2mers, MAX(n3, (bigint) max_3mers),
                                       MAX(ns, (bigint) max_3mers_4b), max_4mers)) return m;

      if (n3 > max_3mers) {
        max_3mers = grow(max_3mers, n3);
        LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_3mers,"chimes:neighborlist_3mers",max_3mers);
      }
      if (ns > max_3mers_4b) max_3mers_4b = grow(max_3mers_4b, ns);
    }

    // Same type grouping as the 4-mer list below; worth 20% of Compute3Body.
    if (mb_3b != MB_3B_SEEDS) sort_mers_by_type<3>(size_3mers);
  }

  // 4-mers, from the seeds.  The owner-team kernel builds its quadruplets
  // itself (the list is still built in debug mode, to compare the counts).

  if (mb_4mers) {
    const bigint e4 = expect(3);
    if ((e4 > max_4mers) && fits(max_2mers, max_3mers, max_3mers_4b, e4))
      max_4mers = grow(max_4mers, e4);
    if ((int) d_neighborlist_4mers.extent(0) < max_4mers)
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_4mers,"chimes:neighborlist_4mers",max_4mers);

    while (true) {
      Kokkos::deep_copy(exec_space(), d_mer_cnt, 0ULL);

      typename Kokkos::RangePolicy<DeviceType,TagPairCHIMESComputeNeigh4Body> policy_neigh(0,size_3mers_4b);
      Kokkos::parallel_for("ComputeNeigh4Body",policy_neigh,*this);

      Kokkos::deep_copy(h_mer_cnt, d_mer_cnt);
      const bigint n4 = (bigint) h_mer_cnt(MB_CNT_4);

      if (n4 <= max_4mers) {
        size_4mers = (int) n4;
        break;
      }

      if (const int m = mb_chunk_limit(n, max_2mers, max_3mers, max_3mers_4b, n4)) return m;

      max_4mers = grow(max_4mers, n4);
      LAMMPS_NS::MemKK::realloc_kokkos(d_neighborlist_4mers,"chimes:neighborlist_4mers",max_4mers);
    }

    // Group the finished list by cluster type before the compute kernel reads it.
    sort_mers_by_type<4>(size_4mers);
  }

  tot_3mers += size_3mers;
  tot_3mers_4b += size_3mers_4b;
  tot_4mers += size_4mers;

  if (n > 0) {
    mb_rate[0] = (double) size_2mers / n;
    mb_rate[1] = (double) size_3mers / n;
    mb_rate[2] = (double) size_3mers_4b / n;
    mb_rate[3] = (double) size_4mers / n;
  }

  // With chunksize auto, size the next chunk from the lists per atom of this
  // one, at three quarters of the budget, which leaves room for the capacity
  // margin and for chunks with more clusters per atom.
  if ((chunksize <= 0) && (n > 0)) {
    const double bytes = chimes_list_bytes(size_2mers, size_3mers, size_3mers_4b, size_4mers);
    const double fit = (bytes > 0.0) ? 0.75 * chunk_budget * n / bytes : (double) MAXSMALLINT;
    chunk_auto = (int) MAX(1.0, MIN((double) MAXSMALLINT, fit));
  }

  return 0;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::neigh_2B_item(const int& ii, int &offset, const bool &final) const
{
  const int i = d_ilist[ii + chunk_offset];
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

  // Walk only the neighbors inside atom i's 3-body cutoff.  86% of candidates fail
  // that test, and taking it from the mask skips their tag load as well as their
  // distance: one word test rejects 64 of them.
  const uint64_t *const mask_i = &d_mask3[(size_t) i * mask_words];
  const int nword = (knum + 63) >> 6;

  for (int w = 0; w < nword; w++) {
    uint64_t m = mask_i[w];

    if (w == nword - 1) {
      const int rem = knum - (w << 6);
      if (rem < 64) m &= ((uint64_t) 1 << rem) - 1;
    }

    while (m) {
      const int kk = (w << 6) + Kokkos::Experimental::countr_zero_builtin(m);
      m &= m - 1;

      int k = d_neighbors(i,kk);
      k &= NEIGHMASK;
      const tagint ktag = tag[k];

      if ((k == i) || (k == j)) continue;

      if ((ktag < itag) || (ktag < jtag)) continue;

      const KK_FLOAT distsq_ik = get_distsq(i,k);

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
    }   // while (m)
  }     // for (w)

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
  const bigint base = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_3),(unsigned long long) nbuf);
  for (int b = 0; b < nbuf; b++) {
    const bigint offset = base + b;
    if (offset < max_3mers) {
      d_neighborlist_3mers(offset,0) = i;
      d_neighborlist_3mers(offset,1) = j;
      d_neighborlist_3mers(offset,2) = kbuf[b];
    }
  }

  if (nbuf_4b > 0) {
    const bigint base_4b = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_SEED),(unsigned long long) nbuf_4b);
    for (int b = 0; b < nbuf_4b; b++) {
      const bigint offset = base_4b + b;
      if (offset < seed4b_cap) {
        d_neighborlist_3mers_4b(offset,0) = i;
        d_neighborlist_3mers_4b(offset,1) = j;
        d_neighborlist_3mers_4b(offset,2) = kbuf_4b[b];
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

/* ---------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   The 4-body seed sublist of ComputeNeigh3Body, built on its own: for each
   2-mer (i,j), every third atom k that ComputeNeigh3Body would accept as a
   3-mer AND whose three distances are inside the padded 4-body maximum.  The
   4-body maximum does not exceed the 3-body one, so r_ij is tested against it
   up front and k is drawn from the 4-body mask (r_ik inside it) instead of the
   3-body one; every remaining test is neigh_2B_item's or ComputeNeigh3Body's,
   so the set is the same.
------------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESComputeNeigh3Body4B,
                                               const team3b_member &team) const
{
  // One team per owned atom; its 2-mer partners j are found in its own
  // neighbor list rather than in the 2-mer list, which the team 3-body path
  // does not build.  The 4-body mask bit is the build's r_ij test.
  const int i = d_ilist[team.league_rank() + chunk_offset];
  const int jnum = d_numneigh[i];
  const uint64_t *const mask4_i = &d_mask4[(size_t) i * mask_words];

  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, jnum), [&](const int jj) {
    if (!((mask4_i[jj >> 6] >> (jj & 63)) & 1)) return;
    const int j = d_neighbors(i,jj) & NEIGHMASK;
    if ((j == i) || (tag[j] <= tag[i])) return;
    seed_4b_item(i, j);
  });
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::seed_4b_item(const int i, const int j) const
{
  const KK_FLOAT skin = mb_skin;

  // neigh_2B_item: (i,j) must be a 2-mer
  const KK_FLOAT distsq_ij = get_distsq(i,j);
  if (distsq_ij >= maxcut_2b_padded_sq) return;
  {
    const int pair_idx = chimes_calculatorKK.c_atom_int_pair_map(
        d_chimes_type[type[i]-1]*chimes_calculatorKK.natmtyps + d_chimes_type[type[j]-1]);
    const KK_FLOAT cutoff_ij = chimes_calculatorKK.c_chimes_2b_cutoff(pair_idx,1) + mb_skin;
    if (distsq_ij >= cutoff_ij*cutoff_ij) return;
  }

  if (distsq_ij >= maxcut_3b_padded_sq) return;
  if (distsq_ij >= maxcut_4b_padded_sq) return;

  const tagint itag = tag[i];
  const tagint jtag = tag[j];

  const int natmtyps = chimes_calculatorKK.natmtyps;
  const auto &d_atom_int_trip_map = chimes_calculatorKK.c_atom_int_trip_map;
  const auto &d_pair_int_trip_map = chimes_calculatorKK.c_pair_int_trip_map;
  const auto &d_chimes_3b_cutoff = chimes_calculatorKK.c_chimes_3b_cutoff;

  int typ_idxs[3];
  typ_idxs[0] = d_chimes_type[type[i]-1];
  typ_idxs[1] = d_chimes_type[type[j]-1];

  const int knum = d_numneigh[i];

  constexpr int BUF = 64;
  int kbuf[BUF];
  int nbuf = 0;

  const uint64_t *const mask_i = &d_mask4[(size_t) i * mask_words];
  const int nword = (knum + 63) >> 6;

  for (int w = 0; w < nword; w++) {
    uint64_t m = mask_i[w];

    if (w == nword - 1) {
      const int rem = knum - (w << 6);
      if (rem < 64) m &= ((uint64_t) 1 << rem) - 1;
    }

    while (m) {
      const int kk = (w << 6) + Kokkos::Experimental::countr_zero_builtin(m);
      m &= m - 1;

      int k = d_neighbors(i,kk);
      k &= NEIGHMASK;
      const tagint ktag = tag[k];

      if ((k == i) || (k == j)) continue;
      if ((ktag < itag) || (ktag < jtag)) continue;

      const KK_FLOAT distsq_ik = get_distsq(i,k);
      const KK_FLOAT distsq_jk = get_distsq(j,k);

      if ((distsq_ik >= maxcut_3b_padded_sq) || (distsq_jk >= maxcut_3b_padded_sq)) continue;
      if ((distsq_ik >= maxcut_4b_padded_sq) || (distsq_jk >= maxcut_4b_padded_sq)) continue;

      typ_idxs[2] = d_chimes_type[type[k]-1];

      const int type_idx = typ_idxs[0]*natmtyps*natmtyps + typ_idxs[1]*natmtyps + typ_idxs[2];
      const int tripidx = d_atom_int_trip_map[type_idx];
      if (tripidx < 0) continue;

      const KK_FLOAT cutoff_0 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,0),1) + skin;
      if (distsq_ij >= cutoff_0*cutoff_0) continue;
      const KK_FLOAT cutoff_1 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,1),1) + skin;
      if (distsq_ik >= cutoff_1*cutoff_1) continue;
      const KK_FLOAT cutoff_2 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,2),1) + skin;
      if (distsq_jk >= cutoff_2*cutoff_2) continue;

      kbuf[nbuf++] = k;

      if (nbuf == BUF) {
        const bigint base = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_SEED),(unsigned long long) nbuf);
        for (int b = 0; b < nbuf; b++) {
          const bigint offset = base + b;
          if (offset < seed4b_cap) {
            d_neighborlist_3mers_4b(offset,0) = i;
            d_neighborlist_3mers_4b(offset,1) = j;
            d_neighborlist_3mers_4b(offset,2) = kbuf[b];
          }
        }
        nbuf = 0;
      }
    }
  }

  if (nbuf > 0) {
    const bigint base = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_SEED),(unsigned long long) nbuf);
    for (int b = 0; b < nbuf; b++) {
      const bigint offset = base + b;
      if (offset < seed4b_cap) {
        d_neighborlist_3mers_4b(offset,0) = i;
        d_neighborlist_3mers_4b(offset,1) = j;
        d_neighborlist_3mers_4b(offset,2) = kbuf[b];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   Mark which of atom i's neighbors are inside the padded 3- and 4-body cutoffs.

   Both cluster builds open their inner loop with exactly this test, and it
   depends only on the pair (i,l), so every 2-mer or 3-mer of atom i repeats it.
   Measured on TATB per step: the 3-body build visits 300M candidates of which
   only 14% pass, the 4-body build 362M of which 19% pass, against 4.5M distinct
   (i,l) pairs.  One bit each, built once, from one squared distance shared by the
   two comparisons.
------------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESBuildMasks, const int& ii) const
{
  const int i = d_ilist[ii];
  const int jnum = d_numneigh[i];

  uint64_t *const row3 = masks_3b ? &d_mask3[(size_t) i * mask_words] : nullptr;
  uint64_t *const row4 = masks_4b ? &d_mask4[(size_t) i * mask_words] : nullptr;

  for (int w = 0; w < mask_words; w++) {
    if (masks_3b) row3[w] = 0;
    if (masks_4b) row4[w] = 0;
  }

  for (int jj = 0; jj < jnum; jj++) {
    const int j = d_neighbors(i,jj) & NEIGHMASK;

    const KK_FLOAT rsq = get_distsq(i,j);
    const uint64_t bit = (uint64_t) 1 << (jj & 63);
    const int w = jj >> 6;

    if (masks_3b && (rsq < maxcut_3b_padded_sq)) row3[w] |= bit;
    if (masks_4b && (rsq < maxcut_4b_padded_sq)) row4[w] |= bit;
  }
}

/* ----------------------------------------------------------------------
   The same masks, one 64-lane wave per atom on AMD GPUs: lane l of the wave
   tests neighbor 64*w + l, and one ballot per word gives the whole word, so a
   row is written with one store per word instead of a serial walk.
------------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESBuildMasksWave,
    const typename Kokkos::TeamPolicy<DeviceType>::member_type &team) const
{
#if defined(LMP_CHIMES_AMD_WAVE64)
  const int ii = team.league_rank() * (team.team_size() >> 6) + (team.team_rank() >> 6);
  if (ii >= inum) return;     // whole waves only, so the ballots stay full-wave
  const int lane = team.team_rank() & 63;

  const int i = d_ilist[ii];
  const int jnum = d_numneigh[i];
  const KK_FLOAT xi0 = x(i,0);
  const KK_FLOAT xi1 = x(i,1);
  const KK_FLOAT xi2 = x(i,2);

  uint64_t *const row3 = masks_3b ? &d_mask3[(size_t) i * mask_words] : nullptr;
  uint64_t *const row4 = masks_4b ? &d_mask4[(size_t) i * mask_words] : nullptr;

  for (int w = 0; w < mask_words; w++) {
    const int jj = (w << 6) + lane;
    bool in3 = false, in4 = false;
    if (jj < jnum) {
      const int j = d_neighbors(i,jj) & NEIGHMASK;
      // get_distsq(i,j)'s expression
      const KK_FLOAT dx = x(j,0) - xi0;
      const KK_FLOAT dy = x(j,1) - xi1;
      const KK_FLOAT dz = x(j,2) - xi2;
      const KK_FLOAT rsq = dx*dx + dy*dy + dz*dz;
      in3 = (rsq < maxcut_3b_padded_sq);
      in4 = (rsq < maxcut_4b_padded_sq);
    }
    const uint64_t m3 = __ballot(in3);
    const uint64_t m4 = __ballot(in4);
    if (lane == 0) {
      if (masks_3b) row3[w] = m3;
      if (masks_4b) row4[w] = m4;
    }
  }
#else
  (void) team;
#endif
}

/* ----------------------------------------------------------------------
   Allocate and fill the per-atom neighbor masks.  Must run after the padded
   squared cutoffs are set and before either cluster build.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::build_neigh_masks()
{
  masks_3b = (chimes_calculatorKK.poly_orders[1] > 0) || (chimes_calculatorKK.poly_orders[2] > 0);
  masks_4b = (chimes_calculatorKK.poly_orders[2] > 0);

  if (!masks_3b && !masks_4b) return;

  mask_words = (d_neighbors.extent(1) + 63) / 64;

  const size_t need = (size_t) (atom->nlocal + atom->nghost) * mask_words;

  if (masks_3b && d_mask3.extent(0) < need)
    d_mask3 = Kokkos::View<uint64_t*,DeviceType>(
        Kokkos::view_alloc("chimes:mask3", Kokkos::WithoutInitializing), need);

  if (masks_4b && d_mask4.extent(0) < need)
    d_mask4 = Kokkos::View<uint64_t*,DeviceType>(
        Kokkos::view_alloc("chimes:mask4", Kokkos::WithoutInitializing), need);

#if defined(LMP_CHIMES_AMD_WAVE64_ARCH)
  if constexpr (!host_flag) {
    constexpr int WPT = 4;      // atoms (waves) per team
    chimes_for("BuildNeighMasks",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESBuildMasksWave>((inum + WPT - 1) / WPT, 64 * WPT));
    return;
  }
#endif
  Kokkos::parallel_for("BuildNeighMasks",
      Kokkos::RangePolicy<DeviceType,TagPairCHIMESBuildMasks>(0,inum), *this);
}

/* ----------------------------------------------------------------------
   The 3-mers and 4-body seeds of one owned atom i with chimesFF's selection
   (PairCHIMES::mb_clusters_for_atom): every j with tag[j] >= tag[i] (j may be
   an image of i) and k with tag[k] >= tag[j], all three pairs inside the
   3-body maximum.  (i,j,k) is a 3-mer if ComputeNeigh3Body's per-type tests,
   which are compute_3B's, accept it, and a 4-body seed if its three pairs are
   inside the 4-body maximum, whatever its type: ComputeNeigh4Body then tests
   the quadruplet's own cutoffs, as compute_4B does.  j and k come from both
   masks, since either maximum may be the larger.
------------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESComputeNeighExact,
    const typename Kokkos::TeamPolicy<DeviceType>::member_type &team) const
{
  const int i = d_ilist[team.league_rank() + chunk_offset];
  const int jnum = d_numneigh[i];
  const uint64_t *const mask3_i = &d_mask3[(size_t) i * mask_words];
  const uint64_t *const mask4_i = masks_4b ? &d_mask4[(size_t) i * mask_words] : mask3_i;
  const int nword = (jnum + 63) >> 6;
  const bool do3 = (chimes_calculatorKK.d_poly_orders[1] > 0);
  const KK_FLOAT mbsq = MAX(maxcut_3b_padded_sq, maxcut_4b_padded_sq);

  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, jnum), [&](const int jj) {
    if (!(((mask3_i[jj >> 6] | mask4_i[jj >> 6]) >> (jj & 63)) & 1)) return;
    const int j = d_neighbors(i,jj) & NEIGHMASK;
    if (j == i) return;
    const tagint itag = tag[i];
    const tagint jtag = tag[j];
    if (jtag < itag) return;

    const KK_FLOAT skin = mb_skin;
    const int natmtyps = chimes_calculatorKK.natmtyps;
    const auto &d_atom_int_trip_map = chimes_calculatorKK.c_atom_int_trip_map;
    const auto &d_pair_int_trip_map = chimes_calculatorKK.c_pair_int_trip_map;
    const auto &d_chimes_3b_cutoff = chimes_calculatorKK.c_chimes_3b_cutoff;
    const int tij = (d_chimes_type[type[i]-1]*natmtyps + d_chimes_type[type[j]-1])*natmtyps;

    const KK_FLOAT distsq_ij = get_distsq(i,j);
    const bool ij4 = masks_4b && (distsq_ij < maxcut_4b_padded_sq);

    constexpr int BUF = 64;
    int kbuf[BUF], kbuf_4b[BUF];
    int nbuf = 0, nbuf_4b = 0;

    for (int w = 0; w < nword; w++) {
      uint64_t m = mask3_i[w] | mask4_i[w];

      if (w == nword - 1) {
        const int rem = jnum - (w << 6);
        if (rem < 64) m &= ((uint64_t) 1 << rem) - 1;
      }

      while (m) {
        const int kk = (w << 6) + Kokkos::Experimental::countr_zero_builtin(m);
        m &= m - 1;

        const int k = d_neighbors(i,kk) & NEIGHMASK;
        if ((k == i) || (k == j)) continue;
        if (tag[k] < jtag) continue;

        const KK_FLOAT distsq_jk = get_distsq(j,k);
        if (distsq_jk >= mbsq) continue;
        const KK_FLOAT distsq_ik = get_distsq(i,k);

        if (ij4 && (distsq_ik < maxcut_4b_padded_sq) && (distsq_jk < maxcut_4b_padded_sq))
          kbuf_4b[nbuf_4b++] = k;

        // (the per-type cutoffs imply the 3-body maximum)
        const int type_idx = tij + d_chimes_type[type[k]-1];
        const int tripidx = do3 ? d_atom_int_trip_map[type_idx] : -1;
        if (tripidx >= 0) {
          const KK_FLOAT cutoff_0 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,0),1) + skin;
          const KK_FLOAT cutoff_1 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,1),1) + skin;
          const KK_FLOAT cutoff_2 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,2),1) + skin;
          if ((distsq_ij < cutoff_0*cutoff_0) && (distsq_ik < cutoff_1*cutoff_1) &&
              (distsq_jk < cutoff_2*cutoff_2))
            kbuf[nbuf++] = k;
        }

        if ((nbuf == BUF) || (nbuf_4b == BUF)) {
          flush_3mers(i,j,kbuf,nbuf,kbuf_4b,nbuf_4b);
          nbuf = 0;
          nbuf_4b = 0;
        }
      }
    }

    if ((nbuf > 0) || (nbuf_4b > 0)) flush_3mers(i,j,kbuf,nbuf,kbuf_4b,nbuf_4b);
  });
}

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

  const uint64_t *const mask_i = &d_mask4[(size_t) i * mask_words];

  // Walk only the set bits.  81% of this atom's neighbors fail the il cutoff, and
  // the mask lets whole 64-candidate words of them be skipped with one test
  // instead of loading each neighbor and its tag to reject it.
  const int nword = (lnum + 63) >> 6;

  for (int w = 0; w < nword; w++) {
    uint64_t m = mask_i[w];

    // The last word may cover positions past the end of the list.
    if (w == nword - 1) {
      const int rem = lnum - (w << 6);
      if (rem < 64) m &= ((uint64_t) 1 << rem) - 1;
    }

    while (m) {
      const int ll = (w << 6) + Kokkos::Experimental::countr_zero_builtin(m);
      m &= m - 1;

      int l = d_neighbors(i,ll);
    const tagint ltag = tag[l];
    l &= NEIGHMASK;

    if ((l == i) || (l == j) || (l == k)) continue;

    if ((ltag < itag) || (ltag < jtag) || (ltag < ktag))
      continue;

    const KK_FLOAT distsq_il = get_distsq(i,l);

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
      const bigint base = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_4),(unsigned long long) BUF);
      for (int b = 0; b < BUF; b++) {
        const bigint offset = base + b;
        if (offset < max_4mers) {
          d_neighborlist_4mers(offset,0) = i;
          d_neighborlist_4mers(offset,1) = j;
          d_neighborlist_4mers(offset,2) = k;
          d_neighborlist_4mers(offset,3) = lbuf[b];
        }
      }
      nbuf = 0;
    }

    }   // while (m)
  }     // for (w)

  // flush the partial run

  if (nbuf > 0) {
    const bigint base = (bigint) Kokkos::atomic_fetch_add(&d_mer_cnt(MB_CNT_4),(unsigned long long) nbuf);
    for (int b = 0; b < nbuf; b++) {
      const bigint offset = base + b;
      if (offset < max_4mers) {
        d_neighborlist_4mers(offset,0) = i;
        d_neighborlist_4mers(offset,1) = j;
        d_neighborlist_4mers(offset,2) = k;
        d_neighborlist_4mers(offset,3) = lbuf[b];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   Group the 4-mer list by cluster type, so that the lanes of a wave mostly
   share one coefficient range.

   The 4-body polynomial reads its coefficients through c_perm4_beg(type_idx).
   In build order a 64-lane wave spans 12.6 distinct types on average (measured
   on TATB), so those reads scatter over as many ranges of d_perm4_*; grouped,
   a wave is almost always a single type and the range it needs stays in cache.

   A counting sort, because the key space is tiny (natmtyps^4 = 256 for a
   4-element model) and the key is cheap to compute -- unlike the 3-mer and
   4-mer BUILDS, where counting costs as much as producing and a coarse atomic
   reservation wins instead.  Here the histogram is one pass of atomic
   increments over a 256-entry array, the prefix sum is one small serial scan,
   and the scatter is one pass.

   Worth 36% of Compute4Body (1074 -> 684 ms per 100 steps on one GPU).  Bitwise
   identical: the 4-body kernel already sums a cluster's forces per atom before
   touching f, so the order clusters are visited in changes no summation order.
------------------------------------------------------------------------- */

// Accessors letting the templated sort address either cluster list.

template<class DeviceType>
template<int WIDTH>
KOKKOS_INLINE_FUNCTION
int PairCHIMESKokkos<DeviceType>::type_key(const int q) const
{
  const int nt = chimes_calculatorKK.natmtyps;

  int k = 0;

  if constexpr (WIDTH == 3)
    for (int a = 0; a < 3; a++) k = k * nt + d_chimes_type[type[d_neighborlist_3mers(q,a)] - 1];
  else
    for (int a = 0; a < 4; a++) k = k * nt + d_chimes_type[type[d_neighborlist_4mers(q,a)] - 1];

  return k;
}

/* ----------------------------------------------------------------------
   Pass 1: count, with the histogram privatised per team.

   Each team histograms its own slice of the list into shared memory, then adds
   its per-key totals to the global counts with one atomic per (team, key).  The
   flat version -- one global atomic per cluster -- put 10M increments on a
   256-entry key space and cost 1183 ms, more than the grouping saves; 39k
   contending operations per address.  Same lesson, and same fix, as the 4-mer
   build's run reservation.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESSortHist<WIDTH>,
    const typename sort_hist_policy<WIDTH>::member_type& team) const
{
  const int nkey = dsort_nkey;
  const int t = team.league_rank();

  Kokkos::View<int*,typename DeviceType::scratch_memory_space,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>> h(team.team_scratch(0), nkey);

  Kokkos::parallel_for(Kokkos::TeamVectorRange(team,nkey), [&](const int k) { h(k) = 0; });
  team.team_barrier();

  const int lo = t * dsort_chunk;
  const int hi = MIN(lo + dsort_chunk, dsort_nmers);

  Kokkos::parallel_for(Kokkos::TeamVectorRange(team,hi-lo), [&](const int off) {
    const int q = lo + off;
    const int k = type_key<WIDTH>(q);
    d_sort_key(q) = k;
    Kokkos::atomic_inc(&h(k));
  });
  team.team_barrier();

  // One global atomic per (team, key), and record this team's own count so the
  // scatter knows where its slice of each key begins.
  Kokkos::parallel_for(Kokkos::TeamVectorRange(team,nkey), [&](const int k) {
    const int c = h(k);
    d_sort_base((size_t) t * nkey + k) = c;
    if (c) Kokkos::atomic_add(&d_sort_hist(k+1), c);
  });
}

/* ----------------------------------------------------------------------
   Pass 2: scatter, each team into its own reserved run of each key.

   The cursors live in shared memory and are bumped with an LDS atomic, so the
   contention never reaches the global counters.  Serialising this within a team
   instead (Kokkos::single) was measured at 392 ms against 34 ms here: 2048 teams
   with one active lane each is far short of what the device wants.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESSortScatter<WIDTH>,
    const typename sort_scat_policy<WIDTH>::member_type& team) const
{
  const int nkey = dsort_nkey;
  const int t = team.league_rank();

  Kokkos::View<int*,typename DeviceType::scratch_memory_space,
               Kokkos::MemoryTraits<Kokkos::Unmanaged>> cur(team.team_scratch(0), nkey);

  Kokkos::parallel_for(Kokkos::TeamVectorRange(team,nkey), [&](const int k) {
    cur(k) = d_sort_base((size_t) t * nkey + k);
  });
  team.team_barrier();

  const int lo = t * dsort_chunk;
  const int hi = MIN(lo + dsort_chunk, dsort_nmers);

  Kokkos::parallel_for(Kokkos::TeamVectorRange(team,hi-lo), [&](const int off) {
    const int q = lo + off;
    const int dst = Kokkos::atomic_fetch_add(&cur(d_sort_key(q)), 1);

    if constexpr (WIDTH == 3)
      for (int a = 0; a < 3; a++) d_sort3_dst(dst,a) = d_neighborlist_3mers(q,a);
    else
      for (int a = 0; a < 4; a++) d_sort4_dst(dst,a) = d_neighborlist_4mers(q,a);
  });
}

/* ----------------------------------------------------------------------
   Group a cluster list by type, so the lanes of a wave mostly share one
   coefficient range.

   Both polynomials index their coefficients by the cluster's packed type: the
   3-body one reads a dense cube at c_dense3_params(type_idx, ...), the 4-body
   one a sparse range at c_perm4_beg(type_idx).  In build order a 64-lane wave
   spans 7.6 distinct types for triplets and 12.6 for quadruplets (measured on
   TATB), so those reads scatter over as many places.  Grouped, a wave is almost
   always one type.

   Compute4Body 1074 -> 676 ms and Compute3Body 1033 -> 826 ms per 100 steps.
   Bitwise identical: both kernels sum a cluster's forces per atom before
   touching f, so visiting clusters in a different order changes no summation
   order.  Within a type the order is arbitrary -- a stable variant that keeps
   build order inside each bucket was measured and is neutral.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
void PairCHIMESKokkos<DeviceType>::sort_mers_by_type(int nmers)
{
  if (nmers == 0) return;

  const int nt = chimes_calculatorKK.natmtyps;
  int nkey = 1;
  for (int a = 0; a < WIDTH; a++) nkey *= nt;

  dsort_nkey = nkey;
  dsort_nmers = nmers;

  // Team count matters in both directions, so this is a measured optimum, not a
  // guess.  Each team zeroes and combines a whole histogram and contributes one
  // global atomic per key it touches, and the per-team base table the prefix pass
  // walks is nteam*nkey -- so too many teams makes that bookkeeping dominate.
  // Too few underfills the device.  Targeting 2048/1024/512/256/128 teams
  // measured 2.592/2.538/2.536/2.553/2.588 s; 512-1024 is the flat part, and
  // 1024 keeps more parallelism for problems smaller than this benchmark.
  dsort_chunk = MAX(4096, (int) (((bigint) nmers + 1023) / 1024));
  const int nteam = (nmers + dsort_chunk - 1) / dsort_chunk;

  // The reordered copy gets the capacity of the list, not just its length, so
  // that swapping the two leaves the list as long as its build expects (and
  // neither is reallocated by a later chunk or step with a few more clusters).
  // The keys are shared by both lists.
  const size_t cap = (WIDTH == 3) ? d_neighborlist_3mers.extent(0) : d_neighborlist_4mers.extent(0);

  if (d_sort_key.extent(0) < cap)
    LAMMPS_NS::MemKK::realloc_kokkos(d_sort_key, "chimes:sort_key", cap);

  if constexpr (WIDTH == 3) {
    if (d_sort3_dst.extent(0) < cap)
      LAMMPS_NS::MemKK::realloc_kokkos(d_sort3_dst, "chimes:sort3_dst", cap);
  } else {
    if (d_sort4_dst.extent(0) < cap)
      LAMMPS_NS::MemKK::realloc_kokkos(d_sort4_dst, "chimes:sort4_dst", cap);
  }

  if ((int) d_sort_hist.extent(0) < nkey + 1)
    LAMMPS_NS::MemKK::realloc_kokkos(d_sort_hist, "chimes:sort_hist", nkey + 1);

  if ((size_t) d_sort_base.extent(0) < (size_t) nteam * nkey)
    LAMMPS_NS::MemKK::realloc_kokkos(d_sort_base, "chimes:sort_base", (size_t) nteam * nkey);

  Kokkos::deep_copy(typename DeviceType::execution_space(), d_sort_hist, 0);

  const size_t shmem = Kokkos::View<int*,typename DeviceType::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>::shmem_size(nkey);

  Kokkos::parallel_for("CHIMESSortHist",
      sort_hist_policy<WIDTH>(nteam, Kokkos::AUTO).set_scratch_size(0, Kokkos::PerTeam(shmem)),
      *this);

  // The two prefix sums, over the key space rather than over the clusters: the
  // running total across keys, then each team's start within its key, so the
  // scatter needs no global atomics at all.
  //
  // One team, so the two can share a barrier instead of two kernel launches.
  // As two RangePolicy kernels this cost 100 ms per 100 steps -- one of them was
  // a single thread scanning 256 entries and the other had 256 threads each
  // striding over 2048 teams -- against 6 ms like this.  Small serial work still
  // wants to be launched once, not twice.
  auto d_hist = d_sort_hist;
  auto d_base = d_sort_base;

  Kokkos::parallel_for("CHIMESSortPrefix",
      Kokkos::TeamPolicy<DeviceType>(1, Kokkos::AUTO),
      KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<DeviceType>::member_type& team) {
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
          for (int k = 0; k < nkey; k++) d_hist(k+1) += d_hist(k);
        });

        team.team_barrier();

        // Thread per key, walking that key's teams.  The stride is nkey, which is
        // what keeps consecutive threads on consecutive addresses within a t.
        Kokkos::parallel_for(Kokkos::TeamVectorRange(team,nkey), [&](const int k) {
          int run = d_hist(k);

          for (int t = 0; t < nteam; t++) {
            const size_t idx = (size_t) t * nkey + k;
            const int c = d_base(idx);
            d_base(idx) = run;
            run += c;
          }
        });
      });

  Kokkos::parallel_for("CHIMESSortScatter",
      sort_scat_policy<WIDTH>(nteam, Kokkos::AUTO).set_scratch_size(0, Kokkos::PerTeam(shmem)),
      *this);

  // The reordered list becomes the live one and the old buffer becomes the next
  // step's destination, so neither is reallocated per step.
  if constexpr (WIDTH == 3) {
    auto tmp = d_neighborlist_3mers;
    d_neighborlist_3mers = d_sort3_dst;
    d_sort3_dst = tmp;
  } else {
    auto tmp = d_neighborlist_4mers;
    d_neighborlist_4mers = d_sort4_dst;
    d_sort4_dst = tmp;
  }
}

/* ----------------------------------------------------------------------
   Host execution path.

   On the host the batched chimesFF evaluators are available: clusters of one
   type are handed to the polynomial a lane group at a time, the Morse
   transform runs through a vectorized exponential, and the coefficient tree
   is walked once per group rather than once per cluster.  That machinery is
   plain C++ operating on flat double arrays, so the /kk variant runs it
   directly instead of the one-cluster-at-a-time device kernels below, and
   threads it by handing each work item a contiguous chunk of the type-sorted
   cluster list.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::setup_neighlist_ptrs()
{
  if (!host_flag) {
    PairCHIMES::setup_neighlist_ptrs();
    return;
  }

  NeighListKokkos<DeviceType> *k_list = static_cast<NeighListKokkos<DeviceType>*>(list);

  nl_inum = list->inum;
  nl_ilist = k_list->d_ilist.data();
  nl_numneigh = k_list->d_numneigh.data();

  const int nrows = k_list->d_neighbors.extent(0);
  const int ncols = k_list->d_neighbors.extent(1);

  host_firstneigh.resize(nrows);

  // A neighbor row is contiguous when the inner stride is one, which is the
  // layout every host-only build produces; then the rows are handed out as
  // they lie.  A device-ordered list reaching the host variant is strided
  // instead, so those rows are compacted once per rebuild.

  const bool contiguous = (ncols < 2) ||
      ((&k_list->d_neighbors(0,1) - &k_list->d_neighbors(0,0)) == 1);

  if (contiguous) {
    for (int i = 0; i < nrows; i++) host_firstneigh[i] = &k_list->d_neighbors(i,0);
  } else {
    host_neigh_buf.resize((size_t) nrows * ncols);

    for (int i = 0; i < nrows; i++) {
      int *const row = &host_neigh_buf[(size_t) i * ncols];
      const int n = k_list->d_numneigh(i);

      for (int jj = 0; jj < n; jj++) row[jj] = k_list->d_neighbors(i,jj);

      host_firstneigh[i] = row;
    }
  }

  nl_firstneigh = host_firstneigh.data();
}

/* ----------------------------------------------------------------------
   Cluster enumeration for one block of owned atoms.  Each block writes to its
   own output buffers, so the blocks are independent; they are concatenated in
   block order afterwards, which reproduces the order a single pass would have
   produced.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::host_build_chunk(const int chunk) const
{
  const int sz = (host_n + host_nchunk_build - 1) / host_nchunk_build;
  const int lo = host_ilo + chunk * sz;
  const int hi = MIN(lo + sz, host_ilo + host_n);

  auto &out3 = const_cast<std::vector<int> &>(host_out3[chunk]);
  auto &out4 = const_cast<std::vector<int> &>(host_out4[chunk]);
  auto &scr = const_cast<MBScratch &>(host_mb_scratch[chunk]);

  out3.resize(0);
  out4.resize(0);

  for (int ii = lo; ii < hi; ii++)
    mb_clusters_for_atom(nl_ilist[ii], mb_ctx, scr, out3, out4);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::host_concat_chunk(const int chunk) const
{
  auto &nl3 = const_cast<std::vector<int> &>(neighborlist_3mers);
  auto &nl4 = const_cast<std::vector<int> &>(neighborlist_4mers);

  if (!host_out3[chunk].empty())
    memcpy(&nl3[host_out3_off[chunk]], host_out3[chunk].data(),
           host_out3[chunk].size() * sizeof(int));

  if (!host_out4[chunk].empty())
    memcpy(&nl4[host_out4_off[chunk]], host_out4[chunk].data(),
           host_out4[chunk].size() * sizeof(int));
}

/* ----------------------------------------------------------------------
   Counting sort of a cluster list by packed atom-type index, threaded.  Each
   block histograms its own clusters, the per-block starting offsets are formed
   by one pass over the (key, block) table, and the blocks then scatter in
   parallel.  Walking the table key-major and block-minor is what makes the
   result identical to the serial stable sort: within a key the clusters keep
   their build order.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
void PairCHIMESKokkos<DeviceType>::host_sort_count(const int chunk) const
{
  const int sz = (sort_nmers + host_nchunk_sort - 1) / host_nchunk_sort;
  const int lo = chunk * sz;
  const int hi = MIN(lo + sz, sort_nmers);

  const int nt = chimes_calculator->natmtyps;
  const int *atype = atom->type;
  const int *mers = sort_mers->data();

  int *const hist = const_cast<int *>(&host_sort_hist[(size_t) chunk * sort_nkey]);
  int *const key_of = const_cast<int *>(host_sort_key.data());

  for (int k = 0; k < sort_nkey; k++) hist[k] = 0;

  for (int c = lo; c < hi; c++) {
    const int *m = &mers[(size_t) WIDTH * c];
    int key = 0;

    for (int w = 0; w < WIDTH; w++) key = key * nt + chimes_type[atype[m[w]] - 1];

    key_of[c] = key;
    hist[key]++;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
void PairCHIMESKokkos<DeviceType>::host_sort_scatter(const int chunk) const
{
  const int sz = (sort_nmers + host_nchunk_sort - 1) / host_nchunk_sort;
  const int lo = chunk * sz;
  const int hi = MIN(lo + sz, sort_nmers);

  const int *mers = sort_mers->data();
  int *const dst = const_cast<int *>(host_sort_scratch.data());
  int *const type_out = const_cast<int *>(sort_type->data());
  const int *key_of = host_sort_key.data();

  int *const off = const_cast<int *>(&host_sort_hist[(size_t) chunk * sort_nkey]);

  for (int c = lo; c < hi; c++) {
    const int key = key_of[c];
    const int d = off[key]++;

    type_out[d] = key;

    for (int w = 0; w < WIDTH; w++) dst[(size_t) WIDTH * d + w] = mers[(size_t) WIDTH * c + w];
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int WIDTH>
void PairCHIMESKokkos<DeviceType>::host_sort_mers(std::vector<int> &mers, int nmers,
                                                  std::vector<int> &mer_type)
{
  // Host-only; see host_launch for why `if constexpr` is needed here and not
  // only at the call site.
  if constexpr (!host_flag) {
    (void) mers; (void) nmers; (void) mer_type;
    return;
  } else {

  if (nmers == 0) {
    mer_type.resize(0);
    return;
  }

  const int nt = chimes_calculator->natmtyps;

  sort_nkey = 1;

  for (int w = 0; w < WIDTH; w++) sort_nkey *= nt;

  const int nthreads = lmp->kokkos->nthreads;

  host_nchunk_sort = MAX(MIN(nthreads * 8, (nmers + 4095) / 4096), 1);

  // The offset table is one int per (block, key).  A model with many atom types
  // makes it the larger of the two allocations, so past a few megabytes the
  // block count is cut back rather than the table grown.

  while ((host_nchunk_sort > 1) && ((double) host_nchunk_sort * sort_nkey > 4.0e6))
    host_nchunk_sort /= 2;

  sort_mers = &mers;
  sort_type = &mer_type;
  sort_nmers = nmers;

  host_sort_hist.resize((size_t) host_nchunk_sort * sort_nkey);
  host_sort_key.resize(nmers);
  host_sort_scratch.resize((size_t) nmers * WIDTH);
  mer_type.resize(nmers);

  using policy_t = Kokkos::RangePolicy<DeviceType, Kokkos::Schedule<Kokkos::Dynamic>>;

  PairCHIMESHostBuildFunctor<DeviceType,1,WIDTH> fcount(this);
  Kokkos::parallel_for("CHIMESHostSortCount", policy_t(0,host_nchunk_sort), fcount);

  // Key-major, block-minor running total: block b's clusters of key k land
  // after every cluster of key k from the blocks before it.

  int running = 0;

  for (int k = 0; k < sort_nkey; k++)
    for (int b = 0; b < host_nchunk_sort; b++) {
      const int n = host_sort_hist[(size_t) b * sort_nkey + k];

      host_sort_hist[(size_t) b * sort_nkey + k] = running;
      running += n;
    }

  PairCHIMESHostBuildFunctor<DeviceType,2,WIDTH> fscat(this);
  Kokkos::parallel_for("CHIMESHostSortScatter", policy_t(0,host_nchunk_sort), fscat);

  mers.swap(host_sort_scratch);
  }   // if constexpr (host_flag)
}

/* ----------------------------------------------------------------------
   Threaded replacement for PairCHIMES::build_mb_neighlists on the host, for
   the owned atoms at ilist positions ilo to ilo+n-1.  Returns 0, or a
   smaller number of atoms to build instead if the lists would exceed 32-bit
   indices.  Expects setup_neighlist_ptrs() to have been called.
------------------------------------------------------------------------- */

template<class DeviceType>
int PairCHIMESKokkos<DeviceType>::host_build_mb_neighlists(const int ilo, const int n)
{
  // Host-only; see host_launch.
  if constexpr (!host_flag) {
    (void) ilo; (void) n;
    return 0;
  } else {

  if ((chimes_calculator->poly_orders[1] == 0) && (chimes_calculator->poly_orders[2] == 0)) return 0;

  mb_ctx = mb_context();

  const int nthreads = lmp->kokkos->nthreads;

  host_ilo = ilo;
  host_n = n;
  host_nchunk_build = MAX(MIN(nthreads * 16, (n + 7) / 8), 1);

  if ((int) host_out3.size() < host_nchunk_build) {
    host_out3.resize(host_nchunk_build);
    host_out4.resize(host_nchunk_build);
    host_mb_scratch.resize(host_nchunk_build);
  }

  using policy_t = Kokkos::RangePolicy<DeviceType, Kokkos::Schedule<Kokkos::Dynamic>>;

  PairCHIMESHostBuildFunctor<DeviceType,0,0> fbuild(this);
  Kokkos::parallel_for("CHIMESHostBuild", policy_t(0,host_nchunk_build), fbuild);

  // Concatenate the per-chunk buffers in chunk order.  The offsets are a
  // prefix sum over the chunk sizes; the copies themselves are independent
  // once the offsets are known, and at tens of megabytes per rebuild the
  // serial memcpy pass was measurable, so they run as a second parallel loop.

  host_out3_off.resize(host_nchunk_build + 1);
  host_out4_off.resize(host_nchunk_build + 1);
  host_out3_off[0] = host_out4_off[0] = 0;

  for (int c = 0; c < host_nchunk_build; c++) {
    host_out3_off[c + 1] = host_out3_off[c] + host_out3[c].size();
    host_out4_off[c + 1] = host_out4_off[c] + host_out4[c].size();
  }

  const size_t n3 = host_out3_off[host_nchunk_build];
  const size_t n4 = host_out4_off[host_nchunk_build];

  // The clusters are counted and indexed with 32-bit integers.
  const size_t nmax = MAX(n3 / 3, n4 / 4);
  if (nmax > (size_t) CHIMES_LIST_MAX) {
    if (n <= 1)
      error->one(FLERR, "Pair style chimesFF/kk: the clusters of a single atom exceed the size "
                 "limit of the cluster lists");
    const int m = MAX(1, MIN(n - 1, (int) (0.75 * (double) CHIMES_LIST_MAX / (double) nmax * n)));
    if (chunksize > 0) {
      chunk_cap = m;
      if (!(chunk_logged & 2))
        error->warning(FLERR, "Pair style chimesFF/kk: the clusters of {} owned atoms exceed the "
                       "size limit of the cluster lists; using chunks of at most {} atoms", n, m);
      chunk_logged |= 2;
    } else {
      chunk_cap = m;
    }
    return m;
  }

  neighborlist_3mers.resize(n3);
  neighborlist_4mers.resize(n4);

  PairCHIMESHostBuildFunctor<DeviceType,3,0> fconcat(this);
  Kokkos::parallel_for("CHIMESHostConcat", policy_t(0,host_nchunk_build), fconcat);

  n_3mers = n3 / 3;
  n_4mers = n4 / 4;

  if (mb_ctx.do_3b) host_sort_mers<3>(neighborlist_3mers, n_3mers, mer_type_3b);

  if (mb_ctx.do_4b) host_sort_mers<4>(neighborlist_4mers, n_4mers, mer_type_4b);

  // Memory per atom: the list, the per-block build buffers, the sort's copy
  // and keys, and the cluster types.
  host_rate = (44.0 * n_3mers + 56.0 * n_4mers) / MAX(n, 1);

  return 0;
  }   // if constexpr (host_flag)
}

/* ----------------------------------------------------------------------
   Owned atoms per chunk of the host cluster lists.  Past this the lists are
   built and evaluated a chunk at a time, on every step, instead of once per
   reneighboring for all owned atoms.  With chunksize auto, the chunk keeps
   the lists within chunk_budget bytes, from the list memory per atom of the
   last build.
------------------------------------------------------------------------- */

template<class DeviceType>
int PairCHIMESKokkos<DeviceType>::host_chunk_atoms() const
{
  if ((chimes_calculator->poly_orders[1] == 0) && (chimes_calculator->poly_orders[2] == 0))
    return MAXSMALLINT;

  int n;
  if (chunksize > 0) n = chunksize;
  else if (host_rate > 0.0) n = (int) MAX(1.0, MIN((double) MAXSMALLINT, 0.75 * chunk_budget / host_rate));
  else n = CHIMES_CHUNK_FIRST;
  if (chunk_cap > 0) n = MIN(n, chunk_cap);

  return MAX(n, 1);
}

/* ----------------------------------------------------------------------
   Split the cluster lists into work items.  Clusters cost the same to
   evaluate, so equal-sized chunks balance; several per thread absorb the
   fraction of clusters that fall outside the cutoffs and are skipped.  The
   floor keeps a chunk long enough to fill lane groups -- a chunk shorter than
   a lane group would evaluate partly empty batches.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::host_setup_chunks()
{
  const int nthreads = lmp->kokkos->nthreads;
  const int per_thread = 32;
  const int min_chunk = 64;

  // Several chunks per thread rather than one: the list is grouped by cluster
  // type, and the cost of a cluster is set by how many coefficients its type
  // carries, which varies by more than an order of magnitude across types.  An
  // equal split by cluster count is therefore not an equal split of work, so
  // the chunks are made small enough for dynamic scheduling to even out.

  auto nchunk = [&](const int nitem) {
    if (nitem <= 0) return 0;

    int n = nthreads * per_thread;

    if (n > (nitem + min_chunk - 1) / min_chunk) n = (nitem + min_chunk - 1) / min_chunk;

    return MAX(n,1);
  };

  host_nchunk_2b = nchunk(nl_inum);
  host_nchunk_3b = nchunk(n_3mers);
  host_nchunk_4b = nchunk(n_4mers);

  // Per-chunk scratch.  The batch objects hold the Chebyshev arrays for one
  // lane group, sized from the polynomial order, so they are built once and
  // reused for every batch a chunk evaluates.

  const int order3 = chimes_calculator->poly_orders[1];
  const int order4 = chimes_calculator->poly_orders[2];

  while ((int) host_batch3.size() < host_nchunk_3b) host_batch3.emplace_back(order3);
  while ((int) host_batch4.size() < host_nchunk_4b) host_batch4.emplace_back(order4);

  const int nchem = chimes_calculator->natmtyps;
  const size_t nkey = (size_t) nchem * nchem;

  // Each chunk's staging is padded out to whole cache lines.  With one
  // chemical species nkey is 1, and unpadded the per-chunk lane counters are
  // four bytes apart: every thread then writes the same line once per pair,
  // and the two-body kernel ran slower on four threads than on one.

  host_b2_cnt_stride = ((nkey + 15) / 16) * 16;

  const size_t data_stride = ((nkey * CHIMES_VLEN + 15) / 16) * 16;

  host_b2_stride = data_stride;

  host_b2_cnt.assign((size_t) host_nchunk_2b * host_b2_cnt_stride, 0);
  host_b2_i.resize((size_t) host_nchunk_2b * data_stride);
  host_b2_j.resize((size_t) host_nchunk_2b * data_stride);
  host_b2_dist.resize((size_t) host_nchunk_2b * data_stride);
  host_b2_dr.resize((size_t) host_nchunk_2b * data_stride * CHDIM);
}

/* ----------------------------------------------------------------------
   Energy and virial tally for one cluster.  Mirrors PairCHIMES::ev_tally_mb,
   but accumulates the globals into the reduction value and the per-atom
   arrays through the scatter views, so it is safe to call from several
   threads at once.
------------------------------------------------------------------------- */

template<class DeviceType>
template<class EAtomAccess, class VAtomAccess>
void PairCHIMESKokkos<DeviceType>::host_tally(int ninteractionatoms, const int *atmlist,
                                              double evdwl, const double *stress,
                                              EV_FLOAT &ev, const EAtomAccess &a_eatom,
                                              const VAtomAccess &a_vatom) const
{
  if (eflag_global) ev.evdwl += evdwl;

  if (eflag_atom) {
    const double share = evdwl/ninteractionatoms;

    for (int a = 0; a < ninteractionatoms; a++) a_eatom[atmlist[a]] += share;
  }

  if (ninteractionatoms < 2) return;

  if (!vflag_either) return;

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
      const int ga = atmlist[a];

      a_vatom(ga,0) += stress[0]/ninteractionatoms;
      a_vatom(ga,1) += stress[3]/ninteractionatoms;
      a_vatom(ga,2) += stress[5]/ninteractionatoms;
      a_vatom(ga,3) += stress[1]/ninteractionatoms;
      a_vatom(ga,4) += stress[2]/ninteractionatoms;
      a_vatom(ga,5) += stress[4]/ninteractionatoms;
    }
  }
}

/* ----------------------------------------------------------------------
   1- and 2-body interactions for one block of owned atoms.  Pairs that sit in
   the plain middle of the potential are staged per chemical-pair key and
   evaluated CHIMES_VLEN at a time; everything else takes the scalar path.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
void PairCHIMESKokkos<DeviceType>::host_2body_chunk(const int chunk, EV_FLOAT &ev) const
{
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  // Built once per chunk, not once per cluster: a duplicated scatter view's
  // accessor takes a unique token, and acquiring one is an atomic on a pool
  // shared by every thread.  Per cluster that atomic dominated the tally.

  auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_eatom),decltype(ndup_eatom)>::get(dup_eatom,ndup_eatom);
  auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_vatom),decltype(ndup_vatom)>::get(dup_vatom,ndup_vatom);
  auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  double **xx = atom->x;
  int *atype = atom->type;
  tagint *atag = atom->tag;

  const int nchem = chimes_calculator->natmtyps;
  const int nkey = nchem * nchem;

  const int sz = (nl_inum + host_nchunk_2b - 1) / host_nchunk_2b;
  const int lo = chunk * sz;
  const int hi = MIN(lo + sz, nl_inum);

  // Staging for this chunk only, so no two threads share a key's lanes.

  int *const cnt = const_cast<int *>(&host_b2_cnt[(size_t) chunk * host_b2_cnt_stride]);
  int *const b_i = const_cast<int *>(&host_b2_i[(size_t) chunk * host_b2_stride]);
  int *const b_j = const_cast<int *>(&host_b2_j[(size_t) chunk * host_b2_stride]);
  double *const b_d = const_cast<double *>(&host_b2_dist[(size_t) chunk * host_b2_stride]);
  double *const b_dr = const_cast<double *>(&host_b2_dr[(size_t) chunk * host_b2_stride * CHDIM]);

  chimes2BTmp tmp(chimes_calculator->poly_orders[0]);

  std::vector<double> lforce(2*CHDIM), lstress(6), ldr(CHDIM);
  std::vector<int> ltyp(2);

  auto flush = [&](const int key) {
    const int nb = cnt[key];
    double bd[CHIMES_VLEN], be[CHIMES_VLEN], bfs[CHIMES_VLEN];

    for (int l = 0; l < nb; l++) bd[l] = b_d[key*CHIMES_VLEN + l];

    for (int l = nb; l < CHIMES_VLEN; l++) bd[l] = bd[0];

    chimes_calculator->compute_2B_batch(key, bd, be, bfs);

    for (int l = 0; l < nb; l++) {
      const int ai = b_i[key*CHIMES_VLEN + l], aj = b_j[key*CHIMES_VLEN + l];
      const double *const pdr = &b_dr[(key*CHIMES_VLEN + l)*CHDIM];

      for (int idx = 0; idx < CHDIM; idx++) {
        const double fc = bfs[l] * pdr[idx];

        a_f(ai,idx) += fc;
        a_f(aj,idx) -= fc;
      }

      if (evflag) {
        const int alist[2] = {ai, aj};
        double st[6];

        st[0] = -bfs[l] * pdr[0] * pdr[0];
        st[1] = -bfs[l] * pdr[0] * pdr[1];
        st[2] = -bfs[l] * pdr[0] * pdr[2];
        st[3] = -bfs[l] * pdr[1] * pdr[1];
        st[4] = -bfs[l] * pdr[1] * pdr[2];
        st[5] = -bfs[l] * pdr[2] * pdr[2];

        host_tally(2, alist, be[l], st, ev, a_eatom, a_vatom);
      }
    }

    cnt[key] = 0;
  };

  for (int ii = lo; ii < hi; ii++) {
    const int i = nl_ilist[ii];
    const tagint itag = atag[i];
    const int *const jlist = nl_firstneigh[i];
    const int jnum = nl_numneigh[i];

    const int ichem = chimes_type[atype[i] - 1];

    double energy = 0.0;

    chimes_calculator->compute_1B(ichem, energy);

    if (evflag) {
      const int alist[1] = {i};

      host_tally(1, alist, energy, nullptr, ev, a_eatom, a_vatom);
    }

    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;

      if (atag[j] <= itag) continue;

      const double dxv = xx[j][0] - xx[i][0];
      const double dyv = xx[j][1] - xx[i][1];
      const double dzv = xx[j][2] - xx[i][2];
      const double dist = sqrt(dxv*dxv + dyv*dyv + dzv*dzv);

      const int jchem = chimes_type[atype[j] - 1];
      const int key = ichem * nchem + jchem;

      if (chimes_calculator->fast_2b(key, dist)) {
        const int nb = cnt[key];

        b_i[key*CHIMES_VLEN + nb] = i;
        b_j[key*CHIMES_VLEN + nb] = j;
        b_d[key*CHIMES_VLEN + nb] = dist;

        double *const pdr = &b_dr[(key*CHIMES_VLEN + nb)*CHDIM];

        pdr[0] = dxv;
        pdr[1] = dyv;
        pdr[2] = dzv;

        if (++cnt[key] == CHIMES_VLEN) flush(key);

        continue;
      }

      ldr[0] = dxv;
      ldr[1] = dyv;
      ldr[2] = dzv;

      ltyp[0] = ichem;
      ltyp[1] = jchem;

      std::fill(lforce.begin(), lforce.end(), 0.0);

      if (vflag_either) std::fill(lstress.begin(), lstress.end(), 0.0);

      energy = 0.0;

      chimes_calculator->compute_2B(dist, ldr, ltyp, lforce, lstress, energy, tmp, vflag_either);

      for (int idx = 0; idx < CHDIM; idx++) {
        a_f(i,idx) += lforce[idx];
        a_f(j,idx) += lforce[CHDIM + idx];
      }

      if (evflag) {
        const int alist[2] = {i, j};

        host_tally(2, alist, energy, lstress.data(), ev, a_eatom, a_vatom);
      }
    }
  }

  for (int key = 0; key < nkey; key++)
    if (cnt[key]) flush(key);
}

/* ----------------------------------------------------------------------
   3-body interactions for one block of the type-sorted triplet list.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
void PairCHIMESKokkos<DeviceType>::host_3body_chunk(const int chunk, EV_FLOAT &ev) const
{
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  // Built once per chunk, not once per cluster: a duplicated scatter view's
  // accessor takes a unique token, and acquiring one is an atomic on a pool
  // shared by every thread.  Per cluster that atomic dominated the tally.

  auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_eatom),decltype(ndup_eatom)>::get(dup_eatom,ndup_eatom);
  auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_vatom),decltype(ndup_vatom)>::get(dup_vatom,ndup_vatom);
  auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  double **xx = atom->x;

  const int sz = (n_3mers + host_nchunk_3b - 1) / host_nchunk_3b;
  const int lo = chunk * sz;
  const int hi = MIN(lo + sz, n_3mers);

  chimes3BBatch &b = const_cast<chimes3BBatch &>(host_batch3[chunk]);

  double bdx[3][CHIMES_VLEN];
  double bdr[3][CHDIM][CHIMES_VLEN];
  int batom[3][CHIMES_VLEN];
  double dist_l[3], dr_l[3*CHDIM];
  double stensor[6];

  int nb = 0;
  int batch_type = -1;

  static const int pa[3] = {0, 0, 1}, pb[3] = {1, 2, 2};

  for (int ii = lo; ii <= hi; ii++) {
    int this_type = -1;
    int i = 0, j = 0, k = 0;

    if (ii < hi) {
      const int *mer = &neighborlist_3mers[(size_t) 3 * ii];

      i = mer[0];
      j = mer[1];
      k = mer[2];

      const int cand_type = mer_type_3b[ii];
      const chimesSlotConst *sc3 = chimes_calculator->slots_3B_idx(cand_type);

      if (sc3) {
        if (within(xx, i, j, sc3[0].outer_sq, &dr_l[0*CHDIM], dist_l[0]) &&
            within(xx, i, k, sc3[1].outer_sq, &dr_l[1*CHDIM], dist_l[1]) &&
            within(xx, j, k, sc3[2].outer_sq, &dr_l[2*CHDIM], dist_l[2]))
          this_type = cand_type;
      }
    }

    const bool at_end = (ii == hi);

    if (!at_end && (this_type < 0)) continue;

    if ((nb > 0) && (at_end || (this_type != batch_type) || (nb == CHIMES_VLEN))) {
      for (int p = 0; p < 3; p++)
        for (int l = nb; l < CHIMES_VLEN; l++) bdx[p][l] = bdx[p][0];

      chimes_calculator->compute_3B_batch(nb, batch_type, bdx, b);

      for (int l = 0; l < nb; l++) {
        const double fc0 = b.fcut[0][l];
        const double fc1 = b.fcut[1][l];
        const double fc2 = b.fcut[2][l];
        const double fcut_all = fc0 * fc1 * fc2;
        const double poly = b.poly[l];

        double fs[3];

        fs[0] = (fcut_all * b.dpoly[0][l] + b.fcutderiv[0][l] * fc1 * fc2 * poly) * b.inv_dx[0][l];
        fs[1] = (fcut_all * b.dpoly[1][l] + b.fcutderiv[1][l] * fc0 * fc2 * poly) * b.inv_dx[1][l];
        fs[2] = (fcut_all * b.dpoly[2][l] + b.fcutderiv[2][l] * fc0 * fc1 * poly) * b.inv_dx[2][l];

        if (vflag_either)
          for (int n = 0; n < 6; n++) stensor[n] = 0.0;

        double fatom[3][CHDIM] = {{0.0}};

        for (int p = 0; p < 3; p++) {
          for (int idx = 0; idx < CHDIM; idx++) {
            const double fpair = fs[p] * bdr[p][idx][l];

            fatom[pa[p]][idx] += fpair;
            fatom[pb[p]][idx] -= fpair;
          }

          if (vflag_either) {
            stensor[0] -= fs[p] * bdr[p][0][l] * bdr[p][0][l];
            stensor[1] -= fs[p] * bdr[p][0][l] * bdr[p][1][l];
            stensor[2] -= fs[p] * bdr[p][0][l] * bdr[p][2][l];
            stensor[3] -= fs[p] * bdr[p][1][l] * bdr[p][1][l];
            stensor[4] -= fs[p] * bdr[p][1][l] * bdr[p][2][l];
            stensor[5] -= fs[p] * bdr[p][2][l] * bdr[p][2][l];
          }
        }

        for (int a = 0; a < 3; a++) {
          const int ga = batom[a][l];

          for (int idx = 0; idx < CHDIM; idx++) a_f(ga,idx) += fatom[a][idx];
        }

        if (evflag) {
          const int alist[3] = {batom[0][l], batom[1][l], batom[2][l]};

          host_tally(3, alist, poly * fcut_all, stensor, ev, a_eatom, a_vatom);
        }
      }

      nb = 0;
    }

    if (at_end) break;

    batch_type = this_type;
    batom[0][nb] = i;
    batom[1][nb] = j;
    batom[2][nb] = k;

    for (int p = 0; p < 3; p++) {
      bdx[p][nb] = dist_l[p];

      for (int idx = 0; idx < CHDIM; idx++) bdr[p][idx][nb] = dr_l[p*CHDIM + idx];
    }

    nb++;
  }
}

/* ----------------------------------------------------------------------
   4-body interactions for one block of the type-sorted quadruplet list.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
void PairCHIMESKokkos<DeviceType>::host_4body_chunk(const int chunk, EV_FLOAT &ev) const
{
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  // Built once per chunk, not once per cluster: a duplicated scatter view's
  // accessor takes a unique token, and acquiring one is an atomic on a pool
  // shared by every thread.  Per cluster that atomic dominated the tally.

  auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_eatom),decltype(ndup_eatom)>::get(dup_eatom,ndup_eatom);
  auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_vatom),decltype(ndup_vatom)>::get(dup_vatom,ndup_vatom);
  auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  double **xx = atom->x;

  const int sz = (n_4mers + host_nchunk_4b - 1) / host_nchunk_4b;
  const int lo = chunk * sz;
  const int hi = MIN(lo + sz, n_4mers);

  chimes4BBatch &b = const_cast<chimes4BBatch &>(host_batch4[chunk]);

  double bdx[6][CHIMES_VLEN];
  double bdr[6][CHDIM][CHIMES_VLEN];
  int batom[4][CHIMES_VLEN];
  double dist_l[6], dr_l[6*CHDIM];
  double stensor[6];

  int nb = 0;
  int batch_type = -1;

  static const int pa[6] = {0, 0, 0, 1, 1, 2}, pb[6] = {1, 2, 3, 2, 3, 3};

  for (int ii = lo; ii <= hi; ii++) {
    int this_type = -1;
    int i = 0, j = 0, k = 0, l = 0;

    if (ii < hi) {
      const int *mer = &neighborlist_4mers[(size_t) 4 * ii];

      i = mer[0];
      j = mer[1];
      k = mer[2];
      l = mer[3];

      const int cand_type = mer_type_4b[ii];
      const chimesSlotConst *sc4 = chimes_calculator->slots_4B_idx(cand_type);

      if (sc4) {
        if (within(xx, i, j, sc4[0].outer_sq, &dr_l[0*CHDIM], dist_l[0]) &&
            within(xx, i, k, sc4[1].outer_sq, &dr_l[1*CHDIM], dist_l[1]) &&
            within(xx, i, l, sc4[2].outer_sq, &dr_l[2*CHDIM], dist_l[2]) &&
            within(xx, j, k, sc4[3].outer_sq, &dr_l[3*CHDIM], dist_l[3]) &&
            within(xx, j, l, sc4[4].outer_sq, &dr_l[4*CHDIM], dist_l[4]) &&
            within(xx, k, l, sc4[5].outer_sq, &dr_l[5*CHDIM], dist_l[5]))
          this_type = cand_type;
      }
    }

    const bool at_end = (ii == hi);

    if (!at_end && (this_type < 0)) continue;

    if ((nb > 0) && (at_end || (this_type != batch_type) || (nb == CHIMES_VLEN))) {
      for (int p = 0; p < 6; p++)
        for (int lane = nb; lane < CHIMES_VLEN; lane++) bdx[p][lane] = bdx[p][0];

      chimes_calculator->compute_4B_batch(nb, batch_type, bdx, b);

      for (int lane = 0; lane < nb; lane++) {
        double fc[6], fcut_5[6];

        for (int p = 0; p < 6; p++) fc[p] = b.fcut[p][lane];

        const double fcut_all = fc[0] * fc[1] * fc[2] * fc[3] * fc[4] * fc[5];
        const double poly = b.poly[lane];

        double pre[6], suf[6];

        pre[0] = 1.0;
        suf[5] = 1.0;

        for (int p = 1; p < 6; p++) pre[p] = pre[p-1] * fc[p-1];

        for (int p = 4; p >= 0; p--) suf[p] = suf[p+1] * fc[p+1];

        for (int p = 0; p < 6; p++) fcut_5[p] = pre[p] * suf[p];

        if (vflag_either)
          for (int n = 0; n < 6; n++) stensor[n] = 0.0;

        double fatom[4][CHDIM] = {{0.0}};

        for (int p = 0; p < 6; p++) {
          const double fs = (fcut_all * b.dpoly[p][lane] +
                             b.fcutderiv[p][lane] * fcut_5[p] * poly) * b.inv_dx[p][lane];

          for (int idx = 0; idx < CHDIM; idx++) {
            const double fpair = fs * bdr[p][idx][lane];

            fatom[pa[p]][idx] += fpair;
            fatom[pb[p]][idx] -= fpair;
          }

          if (vflag_either) {
            stensor[0] -= fs * bdr[p][0][lane] * bdr[p][0][lane];
            stensor[1] -= fs * bdr[p][0][lane] * bdr[p][1][lane];
            stensor[2] -= fs * bdr[p][0][lane] * bdr[p][2][lane];
            stensor[3] -= fs * bdr[p][1][lane] * bdr[p][1][lane];
            stensor[4] -= fs * bdr[p][1][lane] * bdr[p][2][lane];
            stensor[5] -= fs * bdr[p][2][lane] * bdr[p][2][lane];
          }
        }

        for (int a = 0; a < 4; a++) {
          const int ga = batom[a][lane];

          for (int idx = 0; idx < CHDIM; idx++) a_f(ga,idx) += fatom[a][idx];
        }

        if (evflag) {
          const int alist[4] = {batom[0][lane], batom[1][lane], batom[2][lane], batom[3][lane]};

          host_tally(4, alist, poly * fcut_all, stensor, ev, a_eatom, a_vatom);
        }
      }

      nb = 0;
    }

    if (at_end) break;

    batch_type = this_type;
    batom[0][nb] = i;
    batom[1][nb] = j;
    batom[2][nb] = k;
    batom[3][nb] = l;

    for (int p = 0; p < 6; p++) {
      bdx[p][nb] = dist_l[p];

      for (int idx = 0; idx < CHDIM; idx++) bdr[p][idx][nb] = dr_l[p*CHDIM + idx];
    }

    nb++;
  }
}

/* ----------------------------------------------------------------------
   Launch the three host cluster kernels and sum their reductions.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
void PairCHIMESKokkos<DeviceType>::host_launch(EV_FLOAT &ev, const bool do2b, const bool domb)
{
  // The cluster functors below call the batched chimesFF evaluators, which are
  // host code: they are not marked KOKKOS_INLINE_FUNCTION and could not be, as
  // they use std::vector.  `if constexpr (host_flag)` in compute() keeps them
  // unreachable on a device instantiation, but unreachable is not uninstantiated
  // -- the explicit `template class PairCHIMESKokkos<LMPDeviceType>` at the end
  // of this file instantiates every member regardless, and Kokkos then fails to
  // find a device operator() for the functor.  So the guard has to be here too,
  // where it stops the functor templates being instantiated at all.
  if constexpr (!host_flag) {
    (void) ev; (void) do2b; (void) domb;
    return;
  } else {

  EV_FLOAT ev_tmp;

  using policy_t = Kokkos::RangePolicy<DeviceType, Kokkos::Schedule<Kokkos::Dynamic>>;

  if (do2b) {
    PairCHIMESHostClusterFunctor<DeviceType,2,NEIGHFLAG> fn2(this);
    Kokkos::parallel_reduce("CHIMESHost2Body",
        policy_t(0,host_nchunk_2b), fn2, ev_tmp);
    ev += ev_tmp;
  }

  if (!domb) return;

  if (chimes_calculator->poly_orders[1] > 0) {
    PairCHIMESHostClusterFunctor<DeviceType,3,NEIGHFLAG> fn3(this);
    Kokkos::parallel_reduce("CHIMESHost3Body",
        policy_t(0,host_nchunk_3b), fn3, ev_tmp);
    ev += ev_tmp;
  }

  if (chimes_calculator->poly_orders[2] > 0) {
    PairCHIMESHostClusterFunctor<DeviceType,4,NEIGHFLAG> fn4(this);
    Kokkos::parallel_reduce("CHIMESHost4Body",
        policy_t(0,host_nchunk_4b), fn4, ev_tmp);
    ev += ev_tmp;
  }

  }   // if constexpr (host_flag)
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::compute_host(int eflag_in, int vflag_in)
{
  copymode = 1;

  eflag = eflag_in;
  vflag = vflag_in;

  ev_init(eflag,vflag,0);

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

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);

  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  tag = atomKK->k_tag.view<DeviceType>();

  inum = list->inum;

  setup_neighlist_ptrs();

  // The cluster lists of all owned atoms are built at reneighboring and kept;
  // past the chunk size (see host_chunk_atoms()) they are built and evaluated
  // a chunk at a time instead, on every step.  The memory a chunk may take
  // with chunksize auto: 16 GiB.
  if (chunk_budget <= 0.0) chunk_budget = 16.0 * 1024.0 * 1024.0 * 1024.0;

  bool whole = (host_chunk_atoms() >= nl_inum);

  if (whole && ((neighbor->ago == 0) || !host_lists_all)) {
    host_lists_all = 0;
    if (host_build_mb_neighlists(0, nl_inum)) whole = false;
    else host_lists_all = 1;
  }
  if (!whole) host_lists_all = 0;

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

  host_setup_chunks();



  // Kokkos overwrites the reduction target on each launch rather than adding
  // to it, so each kernel reduces into its own value and the three are summed.

  EV_FLOAT ev;

  if (whole) {
    if (neighflag == HALF)
      host_launch<HALF>(ev, true, true);
    else
      host_launch<HALFTHREAD>(ev, true, true);
  } else {
    // The 1- and 2-body terms for all owned atoms, then the clusters chunk by
    // chunk, in equal chunks of at most host_chunk_atoms().
    if (neighflag == HALF)
      host_launch<HALF>(ev, true, false);
    else
      host_launch<HALFTHREAD>(ev, true, false);

    int nchunk = 0, nmax = 0;

    for (int lo = 0; lo < nl_inum;) {
      const int left = nl_inum - lo;
      int n = MIN(host_chunk_atoms(), left);
      if (n < left) {
        const bigint k = ((bigint) left + n - 1) / n;
        n = (int) (((bigint) left + k - 1) / k);
      }
      while (const int m = host_build_mb_neighlists(lo, n)) n = m;

      host_setup_chunks();

      if (neighflag == HALF)
        host_launch<HALF>(ev, false, true);
      else
        host_launch<HALFTHREAD>(ev, false, true);

      lo += n;
      nchunk++;
      nmax = MAX(nmax, n);
    }

    if ((nchunk > 1) && !(chunk_logged & 1)) {
      if (comm->me == 0)
        utils::logmesg(lmp, "Pair style chimesFF/kk: evaluating the cluster lists in {} chunks "
                       "of up to {} owned atoms\n", nchunk, nmax);
      chunk_logged |= 1;
    }
  }

  if (need_dup) Kokkos::Experimental::contribute(f, dup_f);

  if (eflag_global) eng_vdwl += ev.evdwl;

  if (vflag_global) {
    virial[0] += ev.v[0];
    virial[1] += ev.v[1];
    virial[2] += ev.v[2];
    virial[3] += ev.v[3];
    virial[4] += ev.v[4];
    virial[5] += ev.v[5];
  }

  atomKK->modified(execution_space,F_MASK);

  if (eflag_atom) {
    if (need_dup) Kokkos::Experimental::contribute(d_eatom, dup_eatom);
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }

  if (vflag_atom) {
    if (need_dup) Kokkos::Experimental::contribute(d_vatom, dup_vatom);
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }

  if (vflag_fdotr) pair_virial_fdotr_compute(this);


  copymode = 0;

  if (need_dup) {
    dup_f     = {};
    dup_eatom = {};
    dup_vatom = {};
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  if constexpr (host_flag) {
    compute_host(eflag_in, vflag_in);
    return;
  }

  copymode = 1;

  // Vars for access to chimesFF compute_XB functions

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK|TAG_MASK);

  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  tag = atomKK->k_tag.view<DeviceType>();
  if (okey_mode && okey_ok) order_keys();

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

  team4b_select();

  // chimesFF's cluster selection where the faster builds would differ from it
  // (see check_cluster_rules); the team kernels stand aside for it.
  {
    double cut, width;
    const bool images = mb_images_in_cutoff(cut, width);
    mb_exact = (mb_exact_model || images) ? 1 : 0;
    if (mb_exact) t4_on = false;
    if (images && !(mb_rules_logged & 2)) {
      if (comm->me == 0)
        utils::logmesg(lmp, "Pair style chimesFF/kk: the many-body cutoff {} is not smaller than "
                       "the box width {}, so a cluster can contain two periodic images of one "
                       "atom; selecting clusters as pair style chimesFF does\n", cut, width);
      mb_rules_logged |= 2;
    }
  }

  mb_setup();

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
  ev_tmp = EV_FLOAT();

  //Compute2Body, unless the team 3-body kernel evaluates it alongside
  t3_do2b = 0;
  t3_team = 0;
  if constexpr (!host_flag) {
    t3_team = ((chimes_calculatorKK.poly_orders[1] > 0) && team3b_usable()) ? 1 : 0;
    t3_mono = chimes_calculatorKK.dense3_mono2_ok ? 1 : 0;
    t3_do2b = (t3_team && chimes_calculatorKK.dense2_ok) ? 1 : 0;
  }

  // The cluster lists are built and evaluated a chunk of owned atoms at a
  // time, so their memory follows the chunk size rather than the system size
  // (see mb_chunk_atoms()).  The team kernels take all owned atoms at once,
  // with the last chunk.  Without lists to build there is one pass.
  {
    int nchunk = 0, nmax = 0;
    chunk_offset = 0;

    do {
      // the remaining atoms in equal chunks of at most mb_chunk_atoms()
      const int left = inum - chunk_offset;
      int n = MIN(mb_chunk_atoms(), left);
      if (n < left) {
        const bigint k = ((bigint) left + n - 1) / n;
        n = (int) (((bigint) left + k - 1) / k);
      }
      while (const int m = mb_build_chunk(chunk_offset, n)) n = m;

      compute_chunk(ev, chunk_offset + n >= inum);

      chunk_offset += n;
      nchunk++;
      nmax = MAX(nmax, n);
    } while (chunk_offset < inum);

    chunk_offset = 0;

    if ((nchunk > 1) && !(chunk_logged & 1)) {
      if (comm->me == 0)
        utils::logmesg(lmp, "Pair style chimesFF/kk: evaluating the cluster lists in {} chunks "
                       "of up to {} owned atoms\n", nchunk, nmax);
      chunk_logged |= 1;
    }
  }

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
    if (need_dup)
      Kokkos::Experimental::contribute(d_eatom, dup_eatom);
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
    dup_eatom = {};
    dup_vatom = {};
  }
}

/* ----------------------------------------------------------------------
   The 2-, 3- and 4-body terms of one chunk of owned atoms, from the lists
   mb_build_chunk() built for it, accumulated into ev.  With the last chunk
   the team kernels evaluate their terms for all owned atoms.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::compute_chunk(EV_FLOAT &ev, const bool last)
{
  EV_FLOAT ev_tmp;

  //Compute2Body, unless the team 3-body kernel evaluates it alongside
  if (t3_do2b) {
    ev_tmp = EV_FLOAT();
  } else {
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
  ev_tmp = EV_FLOAT();

  // On a plain step with the team 4-body kernels to follow, the team 3-body
  // kernel goes to an execution space instance of its own, so the two run at
  // the same time.  Their teams cannot share a CU (each fills its registers or
  // shared memory), so the second to start waits for the first to hand out all
  // its teams; what is gained is the CUs each leaves idle in its last teams.
  // On TATB that is 1.2% of Loop time at 24,576 atoms and 1.2% at 10,368 (one
  // MI300A GCD).  Both kernels only add to the forces, with atomics.  It needs
  // the launches from images: from Kokkos' constant memory the second kernel
  // would wait for the first to finish.
  t3_side = false;
#if defined(KOKKOS_ENABLE_HIP)
  typedef typename DeviceType::execution_space exec_space;
  if constexpr (!host_flag) {
    t3_side = conc_mode && t3_space && t3_team && last && !evflag && t4_on &&
      (chimes_calculatorKK.poly_orders[2] > 0);
    // the masks, keys and lists the kernel reads come from the default instance
    if (t3_side) chimes_stream_wait(exec_space().hip_stream(), t3_space->hip_stream());
  }
#endif

  //Compute3Body; the team kernel takes all owned atoms, with the last chunk
  if constexpr (!host_flag) {
    if (t3_team && last) {
      if (evflag) {
        if (neighflag == HALF) team3b_launch<HALF,1>(ev_tmp);
        else if (neighflag == HALFTHREAD) team3b_launch<HALFTHREAD,1>(ev_tmp);
      } else {
        if (neighflag == HALF) team3b_launch<HALF,0>(ev_tmp);
        else if (neighflag == HALFTHREAD) team3b_launch<HALFTHREAD,0>(ev_tmp);
      }
    }
  }

  if ((chimes_calculatorKK.poly_orders[1] > 0) && !t3_team)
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
  ev_tmp = EV_FLOAT();

  //Compute4Body; the team kernel takes all owned atoms, with the last chunk
  if ((chimes_calculatorKK.poly_orders[2] > 0) && t4_on) {
    if (last) {
      if (neighflag == HALF) team4b_compute<HALF>(ev_tmp);
      else if (neighflag == HALFTHREAD) team4b_compute<HALFTHREAD>(ev_tmp);
    }
  } else if (chimes_calculatorKK.poly_orders[2] > 0)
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
  ev_tmp = EV_FLOAT();

  // The overflow pass of the team 3-body kernel, on the default instance once
  // the kernel on its own is done.
  if constexpr (!host_flag) {
    if (t3_side) {
#if defined(KOKKOS_ENABLE_HIP)
      chimes_stream_wait(t3_space->hip_stream(), exec_space().hip_stream());
#endif
      if (neighflag == HALF) team3b_finish<HALF,0>(ev_tmp);
      else if (neighflag == HALFTHREAD) team3b_finish<HALFTHREAD,0>(ev_tmp);
      t3_side = false;
    }
  }
  ev += ev_tmp;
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

  const int i = d_ilist[ii];

  KK_FLOAT energy = 0.0;
  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_1B(d_chimes_type[type[i]-1], energy);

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
  atmidxlst[0][0] = i;
  atmidxlst[0][1] = j;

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


/* ----------------------------------------------------------------------
   Wave-level segmented reduction of a force contribution onto an atom.

   Adjacent lanes of a wave usually add into the same atom: the 3-mer list is
   built atom by atom and then grouped by cluster type with a stable sort, so 95%
   of consecutive triplets share their first atom and 78% their second (measured
   on TATB).  Summing each run of equal keys with cross-lane shuffles first, and
   issuing one atomic per run, replaces up to 64 same-address atomics with one.
   A standalone proxy on the real triplet list measured the scatter itself 2.7x
   faster this way.

   HIP only, behind a compile-time switch, because it relies on wave64 intrinsics.
   Must be called by every lane of the wave (no early return before it); lanes
   with nothing to add pass key = -1.
------------------------------------------------------------------------- */

#if defined(LMP_CHIMES_AMD_WAVE64)
template<class AF>
__device__ __forceinline__ void chimes_wave_seg_add(const AF &a_f, const int key,
                                                    double v0, double v1, double v2)
{
  const int lane = __lane_id();
  const int k0 = __shfl(key, 0);

  // Only the last wave of a launch can be partial, and its inactive lanes are the
  // high ones (Kokkos skips the functor past the end of the range).  The scan
  // below only reads lower lanes, so it never sees them; the fast path's tree
  // reduction reads higher lanes, so it is taken only when the wave is full.
  const unsigned long long active = __ballot(1);

  // Fast path: a full wave adding into one atom.
  if ((active == ~0ull) && __all(key == k0)) {
    for (int o = 32; o > 0; o >>= 1) {
      v0 += __shfl_down(v0, o); v1 += __shfl_down(v1, o); v2 += __shfl_down(v2, o);
    }
    if ((lane == 0) && (k0 >= 0)) { a_f(k0,0) += v0; a_f(k0,1) += v1; a_f(k0,2) += v2; }
    return;
  }

  // General path: inclusive segmented scan over runs of equal keys.
  const int kp = __shfl_up(key, 1);
  const bool head = (lane == 0) || (kp != key);
  const unsigned long long fm = __ballot(head);
  const unsigned long long upto = (lane == 63) ? ~0ull : ((1ull << (lane + 1)) - 1ull);
  const int start = 63 - __clzll(fm & upto);
  for (int o = 1; o < 64; o <<= 1) {
    const double t0 = __shfl_up(v0, o), t1 = __shfl_up(v1, o), t2 = __shfl_up(v2, o);
    if (lane - o >= start) { v0 += t0; v1 += t1; v2 += t2; }
  }
  // A run also ends at the last active lane.
  const bool tail = (lane == 63) || ((fm >> (lane + 1)) & 1ull) || !((active >> (lane + 1)) & 1ull);
  if (tail && (key >= 0)) { a_f(key,0) += v0; a_f(key,1) += v1; a_f(key,2) += v2; }
}
#endif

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

#if defined(LMP_CHIMES_AMD_WAVE64)
  if constexpr (NEIGHFLAG == HALFTHREAD) {
    // i and j repeat across adjacent lanes; k rarely does (1.8%), so it stays a
    // plain atomic -- reducing it as well measured no faster in the proxy.
    chimes_wave_seg_add(a_f, i, force_3b[0], force_3b[1], force_3b[2]);
    chimes_wave_seg_add(a_f, j, force_3b[CHDIM+0], force_3b[CHDIM+1], force_3b[CHDIM+2]);
    for (int idx = 0; idx < 3; idx++) a_f(k,idx) += force_3b[2*CHDIM+idx];
  } else
#endif
  for (int idx = 0; idx < 3; idx++)
  {
    a_f(i,idx) += force_3b[idx];
    a_f(j,idx) += force_3b[CHDIM+idx];
    a_f(k,idx) += force_3b[2*CHDIM+idx];
  }

  int atmidxlst[6][2];
  atmidxlst[0][0] = i;
  atmidxlst[0][1] = j;
  atmidxlst[1][0] = i;
  atmidxlst[1][1] = k;
  atmidxlst[2][0] = j;
  atmidxlst[2][1] = k;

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
   Owner-atom team 3-body path.

   One team per owned atom i evaluates all of i's triplets.  The triplet list
   path gathers three positions and three types, walks a five-deep chain of
   type/map/cutoff lookups and issues nine global force atomics for every one
   of TATB's 13.6M triplets; most of Compute3Body's time is that memory
   traffic, not the polynomial.  Here a triplet's two neighbors of i are
   "slots" of i's neighbor set held in team scratch, so per triplet there is
   no global load except the coefficient cube, and the j/k forces go to
   scratch with LDS atomics.  Each slot's force is written to f once per
   owner, i's once.

   The triplet set is exactly the one ComputeNeigh3Body builds:
     j: a 2-mer partner of i (tag_j > tag_i, inside the 2-body cutoff) with
        r_ij inside the padded 3-body maximum,
     k: any neighbor of i in its mask3 with tag_k >= tag_i and tag_k >= tag_j,
        k != i, k != j,
   plus r_jk inside the padded maximum, a valid triplet type and the three
   per-type 3-body cutoffs.  All candidates are slots, since tag_k >= tag_j >
   tag_i makes tag_k > tag_i, and each ordered slot pair (a,b) is tested as
   (j,k) = (a,b), which reproduces the tag order and its periodic-image ties.

   Per triplet the arithmetic is compute_3B's (stage 2 re-associates the
   polynomial sum and by default rewrites it in the monomial basis, see
   there; nothing else): the ij and ik Chebyshev axes
   and cutoff functions depend only on the pair (i,slot) once the 3-body
   cutoffs are per pair type (chimesFFKokkos::team3_ok), so they are formed
   once per slot by the same functions; the jk setup, the evaluator and the
   force formation are compute_3B's code (compute_3B_team_poly/_force).  Only
   the order in which per-triplet forces are summed differs.

   Phases, per owner:
     1. gather the slots (one ballot scan over the neighbor list);
     2. build the slot records, sorted by type, and the (type_j, type_k)
        table of packed type index and jk cutoffs;
     3. test all ns x ns ordered slot pairs into one candidate bit mask per
        j slot -- no scan, no barrier;
     4. one prefix sum over the row segments (type_j, type_k, j), which puts
        the triplets in (type_j, type_k) block order;
     5. evaluate.  For a cube of up to 8 powers per pair on a wave64 AMD GPU
        (stage 2), 4-lane groups contract the cube over the ij axis once per
        row segment and then evaluate the segment's k against that; see the
        comment there.  Otherwise (stage 1) each wave takes runs of 64
        consecutive triplets, each lane locating its triplet by binary search
        in the prefix and evaluating it alone; consecutive triplets mostly
        share a cube, so a wave's coefficient loads mostly coincide.
        No barrier until the force flush.
   The kernel is register bound (two waves per SIMD), so the geometry is
   re-read from scratch after the polynomial rather than kept live, and the
   coefficient rows are loaded one row ahead.

   An owner with more slots than the scratch holds is appended to d_t3_over
   and evaluated by TagPairCHIMESTeam3BOverflow instead.  The capacity follows
   the previous step's largest slot count (see team3b_launch_order).
------------------------------------------------------------------------- */

#if defined(LMP_CHIMES_AMD_WAVE64)
// DPP move of a double within quads (dpp_ctrl CTRL, a quad_perm pattern).
template<int CTRL>
__device__ __forceinline__ double team3b_dpp(const double v)
{
  const long long b = __double_as_longlong(v);
  const int lo = __builtin_amdgcn_update_dpp((int) b, (int) b, CTRL, 0xf, 0xf, false);
  const int hi = __builtin_amdgcn_update_dpp((int) (b >> 32), (int) (b >> 32), CTRL, 0xf, 0xf, false);
  return __longlong_as_double(((long long) hi << 32) | (unsigned int) lo);
}

template<int CTRL>
__device__ __forceinline__ float team3b_dpp(const float v)
{
  return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), CTRL,
                                                    0xf, 0xf, false));
}

// DPP move into the rows in ROWS only (row_mask); the other rows get 0.
template<int CTRL, int ROWS>
__device__ __forceinline__ double team3b_dpp_rows(const double v)
{
  const long long b = __double_as_longlong(v);
  const int lo = __builtin_amdgcn_update_dpp(0, (int) b, CTRL, ROWS, 0xf, false);
  const int hi = __builtin_amdgcn_update_dpp(0, (int) (b >> 32), CTRL, ROWS, 0xf, false);
  return __longlong_as_double(((long long) hi << 32) | (unsigned int) lo);
}

template<int CTRL, int ROWS>
__device__ __forceinline__ float team3b_dpp_rows(const float v)
{
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, ROWS, 0xf, false));
}

// Sum of v over the 64 lanes of a wave, which must all be active; lane 63
// gets it.  The sums within each 16-lane row (quads, then half rows, then
// rows) and across the rows (row_bcast:15 and :31) are DPP moves, so the
// order of the additions is fixed, and the wave needs no LDS atomic loop.
template<class T>
__device__ __forceinline__ T team3b_wave_sum(T v)
{
  v += team3b_dpp<0xB1>(v);                // quad_perm [1,0,3,2]
  v += team3b_dpp<0x4E>(v);                // quad_perm [2,3,0,1]
  v += team3b_dpp<0x141>(v);               // row_half_mirror
  v += team3b_dpp<0x140>(v);               // row_mirror
  v += team3b_dpp_rows<0x142,0xa>(v);      // row_bcast:15 into rows 1 and 3
  v += team3b_dpp_rows<0x143,0xc>(v);      // row_bcast:31 into rows 2 and 3
  return v;
}

// Broadcast within a wave: v of the lane whose ds_bpermute byte address is src.
__device__ __forceinline__ double team3b_bperm(const int src, const double v)
{
  const long long b = __double_as_longlong(v);
  const int lo = __builtin_amdgcn_ds_bpermute(src, (int) b);
  const int hi = __builtin_amdgcn_ds_bpermute(src, (int) (b >> 32));
  return __longlong_as_double(((long long) hi << 32) | (unsigned int) lo);
}

__device__ __forceinline__ float team3b_bperm(const int src, const float v)
{
  return __int_as_float(__builtin_amdgcn_ds_bpermute(src, __float_as_int(v)));
}

#elif defined(LMP_CHIMES_S2)
// CUDA versions of the stage-2 shuffles.  CTRL names the AMD quad_perm
// pattern: 0xB1 swaps neighbouring lanes (xor 1), 0x4E swaps lane pairs
// (xor 2).  team3b_bperm takes the AMD ds_bpermute byte address (4 * lane).
// Only the four lanes of the calling lane's group take part: the groups of a
// warp run different numbers of segments and k, so a full-warp mask would
// wait for lanes that never arrive.
__device__ __forceinline__ unsigned team3b_quad_mask()
{
  // the hardware lane: a Kokkos team with vector length 1 keeps its rank in
  // threadIdx.y, so threadIdx.x is not the lane
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return 0xfu << (lane & 0x1c);
}

template<int CTRL>
__device__ __forceinline__ double team3b_dpp(const double v)
{
  static_assert((CTRL == 0xB1) || (CTRL == 0x4E), "team3b_dpp: quad xor 1 or 2 only");
  return __shfl_xor_sync(team3b_quad_mask(), v, (CTRL == 0xB1) ? 1 : 2);
}

template<int CTRL>
__device__ __forceinline__ float team3b_dpp(const float v)
{
  static_assert((CTRL == 0xB1) || (CTRL == 0x4E), "team3b_dpp: quad xor 1 or 2 only");
  return __shfl_xor_sync(team3b_quad_mask(), v, (CTRL == 0xB1) ? 1 : 2);
}

__device__ __forceinline__ double team3b_bperm(const int src, const double v)
{
  return __shfl_sync(team3b_quad_mask(), v, (src >> 2) & 31);
}

__device__ __forceinline__ float team3b_bperm(const int src, const float v)
{
  return __shfl_sync(team3b_quad_mask(), v, (src >> 2) & 31);
}

__device__ __forceinline__ int team3b_bperm(const int src, const int v)
{
  return __shfl_sync(team3b_quad_mask(), v, (src >> 2) & 31);
}
#endif

#if defined(LMP_CHIMES_S2)
// One k of a stage-2 batch (see the team 3-body kernel), for a 4-lane group
// whose lane r holds rows r and r+4 of G/Gd.  The group takes the k slot and
// the jk Chebyshev axis from its lane kk (src = that lane's ds_bpermute
// address), rebuilds the jk arrays from the axis, and each lane contracts its
// rows with them and its own ik elements; the quad sums of the four terms
// (DPP) land in lane kk's poly/dpoly_dx.  The arrays are passed by reference
// so they stay in registers.
template<int ORDER, class FF>
__device__ __forceinline__ void team3b_s2_step(const FF &ff, const typename FF::ChebyAxis &ax,
                                               const int kk, const int src, const int r,
                                               const typename FF::ChebyAxis &axjk,
                                               const KK_FLOAT (&G0)[MAX_3B_POLY],
                                               const KK_FLOAT (&Gd0)[MAX_3B_POLY],
                                               const KK_FLOAT (&G1)[MAX_3B_POLY],
                                               const KK_FLOAT (&Gd1)[MAX_3B_POLY],
                                               KK_FLOAT &poly, KK_FLOAT (&dpoly_dx)[3])
{
  constexpr int DIM = ORDER + 1;
  constexpr int X1 = 0xB1;                 // quad_perm [1,0,3,2]
  constexpr int X2 = 0x4E;                 // quad_perm [2,3,0,1]

  {
    typename FF::ChebyAxis jk;
    jk.x = team3b_bperm(src, axjk.x);
    jk.x2 = static_cast<KK_FLOAT>(2.0) * jk.x;
    jk.dx_dr = team3b_bperm(src, axjk.dx_dr);
    jk.damp_fac = team3b_bperm(src, axjk.damp_fac);
    jk.damp_add = team3b_bperm(src, axjk.damp_add);

    KK_FLOAT u0, ud0, u1, ud1;
    ff.template team3_cheby_elem<ORDER>(ax, r, u0, ud0);
    ff.template team3_cheby_elem<ORDER>(ax, r + 4, u1, ud1);

    // The jk values are generated by the recurrence as they are used rather
    // than stored (cheby_axis_step gives the same values as the arrays).
    KK_FLOAT w0 = 0.0, wd0 = 0.0, sg0 = 0.0, w1 = 0.0, wd1 = 0.0, sg1 = 0.0;
    typename FF::ChebyState st;
#pragma unroll
    for (int c = 0; c < DIM; c++) {
      KK_FLOAT tj, tdj;
      ff.team3_axis_step(jk, c, st, tj, tdj);
      w0  += G0[c] * tj;
      wd0 += G0[c] * tdj;
      sg0 += Gd0[c] * tj;
      w1  += G1[c] * tj;
      wd1 += G1[c] * tdj;
      sg1 += Gd1[c] * tj;
    }

    KK_FLOAT e = u0 * w0 + u1 * w1;
    KK_FLOAT f0 = u0 * sg0 + u1 * sg1;
    KK_FLOAT f1 = ud0 * w0 + ud1 * w1;
    KK_FLOAT f2 = u0 * wd0 + u1 * wd1;

    e  += team3b_dpp<X1>(e);
    f0 += team3b_dpp<X1>(f0);
    f1 += team3b_dpp<X1>(f1);
    f2 += team3b_dpp<X1>(f2);
    e  += team3b_dpp<X2>(e);
    f0 += team3b_dpp<X2>(f0);
    f1 += team3b_dpp<X2>(f1);
    f2 += team3b_dpp<X2>(f2);

    if (r == kk) {
      poly = e;
      dpoly_dx[0] = f0;
      dpoly_dx[1] = f1;
      dpoly_dx[2] = f2;
    }
  }
}

// team3b_s2_step with the cube rewritten as plain polynomials in both the ik
// and the jk coordinate (chimesFFKokkos::d_dense3_mono2), so that
//   E = sum_b y^b sum_c G_bc z^c,  y = x_ik, z = x_jk.
// The group takes y, z and the two inner-cutoff damping slopes
// a = damp_add*dx_dr of lane kk's triplet; lane r forms the powers of y for
// its rows r and r+4 and takes each row by Horner's rule in z, the value and
// its z derivative as two chains.  The damping is affine in the raw basis
// (T~ = T + a dT/dx), so it folds in exactly: per row S = V + a_z D, and the
// ik powers get y^b + a_y b y^(b-1).  The remaining slopes damp_fac*dx_dr
// multiply the ik and jk derivatives only, and lane kk applies them after
// the quad sum.
template<int ORDER>
__device__ __forceinline__ void team3b_s2_step_mono(const KK_FLOAT y, const KK_FLOAT ay,
                                                    const KK_FLOAT z, const KK_FLOAT az,
                                                    const int kk, const int r,
                                                    const KK_FLOAT (&G0)[MAX_3B_POLY],
                                                    const KK_FLOAT (&Gd0)[MAX_3B_POLY],
                                                    const KK_FLOAT (&G1)[MAX_3B_POLY],
                                                    const KK_FLOAT (&Gd1)[MAX_3B_POLY],
                                                    KK_FLOAT &poly, KK_FLOAT (&dpoly_dx)[3])
{
  constexpr int DIM = ORDER + 1;
  constexpr int X1 = 0xB1;                 // quad_perm [1,0,3,2]
  constexpr int X2 = 0x4E;                 // quad_perm [2,3,0,1]

  // powers of y for rows r and r+4, and their y derivatives
  const KK_FLOAT y2 = y * y;
  const KK_FLOAT y3 = y2 * y;
  const KK_FLOAT y4 = y2 * y2;
  const KK_FLOAT p0 = (r == 0) ? static_cast<KK_FLOAT>(1.0) : (r == 1) ? y : (r == 2) ? y2 : y3;
  const KK_FLOAT q0 = (r == 0) ? static_cast<KK_FLOAT>(0.0) : (r == 1) ? static_cast<KK_FLOAT>(1.0) : (r == 2) ? static_cast<KK_FLOAT>(2.0) * y : static_cast<KK_FLOAT>(3.0) * y2;
  const KK_FLOAT p1 = p0 * y4;
  const KK_FLOAT q1 = (KK_FLOAT) (r + 4) * (p0 * y3);
  const KK_FLOAT u0 = p0 + ay * q0;
  const KK_FLOAT u1 = p1 + ay * q1;

  // Horner in z: values (w, sg) and the z derivative of w (wd), whose chain
  // trails the value's by one step
  KK_FLOAT wd0 = G0[DIM-1], wd1 = G1[DIM-1];
  KK_FLOAT w0 = wd0 * z + G0[DIM-2], w1 = wd1 * z + G1[DIM-2];
  KK_FLOAT sg0 = Gd0[DIM-1] * z + Gd0[DIM-2], sg1 = Gd1[DIM-1] * z + Gd1[DIM-2];
#pragma unroll
  for (int c = DIM - 3; c >= 0; c--) {
    wd0 = wd0 * z + w0;
    wd1 = wd1 * z + w1;
    w0  = w0 * z + G0[c];
    w1  = w1 * z + G1[c];
    sg0 = sg0 * z + Gd0[c];
    sg1 = sg1 * z + Gd1[c];
  }

  // inner-cutoff damping of the jk axis (rare): sg needs its z derivative too
  if (az != static_cast<KK_FLOAT>(0.0)) {
    KK_FLOAT sd0 = Gd0[DIM-1], sd1 = Gd1[DIM-1];
    KK_FLOAT v0 = sd0 * z + Gd0[DIM-2], v1 = sd1 * z + Gd1[DIM-2];
#pragma unroll
    for (int c = DIM - 3; c >= 0; c--) {
      sd0 = sd0 * z + v0;
      sd1 = sd1 * z + v1;
      v0 = v0 * z + Gd0[c];
      v1 = v1 * z + Gd1[c];
    }
    sg0 += az * sd0;
    sg1 += az * sd1;
  }
  const KK_FLOAT s0 = w0 + az * wd0;
  const KK_FLOAT s1 = w1 + az * wd1;

  KK_FLOAT e = u0 * s0 + u1 * s1;
  KK_FLOAT f0 = u0 * sg0 + u1 * sg1;
  KK_FLOAT f1 = q0 * s0 + q1 * s1;
  KK_FLOAT f2 = u0 * wd0 + u1 * wd1;

  e  += team3b_dpp<X1>(e);
  f0 += team3b_dpp<X1>(f0);
  f1 += team3b_dpp<X1>(f1);
  f2 += team3b_dpp<X1>(f2);
  e  += team3b_dpp<X2>(e);
  f0 += team3b_dpp<X2>(f0);
  f1 += team3b_dpp<X2>(f1);
  f2 += team3b_dpp<X2>(f2);

  if (r == kk) {
    poly = e;
    dpoly_dx[0] = f0;
    dpoly_dx[1] = f1;
    dpoly_dx[2] = f2;
  }
}
#endif

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
int PairCHIMESKokkos<DeviceType>::team3b_flag_scan(const team3b_member &team, int *s_wsum,
                                                   const int flag, int &total)
{
#if defined(LMP_CHIMES_AMD_WAVE64)
  // Wave ballots: the HIP team is one block with one thread per team rank, so
  // rank r is lane r%64 of wave r/64.  One barrier.  The caller alternates
  // between two s_wsum buffers so consecutive scans need no second barrier.
  const int r = team.team_rank();
  const int lane = r & 63;
  const int wid = r >> 6;
  const int nw = (team.team_size() + 63) >> 6;

  const unsigned long long m = __ballot(flag);
  const int pre = __popcll(m & ((1ull << lane) - 1ull));

  if (lane == 0) s_wsum[wid] = __popcll(m);
  team.team_barrier();

  int base = 0, tot = 0;
  for (int w = 0; w < nw; w++) {
    const int c = s_wsum[w];
    if (w < wid) base += c;
    tot += c;
  }

  total = tot;
  return base + pre;
#else
  (void) s_wsum;
  const int off = team.team_scan(flag);
  int last = off + flag;
  team.team_broadcast(last, team.team_size() - 1);
  total = last;
  return off;
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>,
                                               const team3b_member &team, EV_FLOAT &ev) const
{
  using ChebyAxis = typename chimesFFKokkos<DeviceType>::ChebyAxis;

  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  constexpr int QJ = 1 << 8;     // slot is a 2-mer partner of i: may be j
  constexpr int V3 = 1 << 9;     // (i,slot) inside the padded 3-body cutoff (build test)
  constexpr int E3 = 1 << 10;    // (i,slot) inside the exact 3-body cutoff (compute_3B test)
  constexpr int DMP = 1 << 11;   // (i,slot) inside the inner cutoff: its axis is damped

  const int nt = chimes_calculatorKK.natmtyps;
  const int cap = t3_cap;
  const int T = team.team_size();
  const int rank = team.team_rank();

  const int par = t3_parity;
  const Team3BLayout L(cap, nt, t3_nwave, t3_eatom, t3_vatom);
  char *const base = (char *) team.team_scratch(0).get_shmem_aligned(L.total, 16);

  KK_FLOAT *const s_geo = (KK_FLOAT *) (base + L.geo);
  KK_FLOAT *const s_ax = (KK_FLOAT *) (base + L.ax);
  KK_FLOAT *const s_fc = (KK_FLOAT *) (base + L.fc);
  KK_FLOAT *const s_F = (KK_FLOAT *) (base + L.F);
  KK_FLOAT *const s_E = (KK_FLOAT *) (base + L.E);
  KK_FLOAT *const s_V = (KK_FLOAT *) (base + L.V);
  KK_FLOAT *const s_tab = (KK_FLOAT *) (base + L.tab);
  constexpr int TW = team3b_tabw;
  KK_FLOAT *const s_Fi = (KK_FLOAT *) (base + L.Fi);
  int *const s_idx = (int *) (base + L.idx);
  int *const s_info = (int *) (base + L.info);
  tagint *const s_tag = (tagint *) (base + L.tg);
  int *const s_tmpj = (int *) (base + L.tmp);
  int *const s_tmpt = s_tmpj + cap;
  uint32_t *const s_rmask = (uint32_t *) (base + L.rmask);
  int *const s_pre = (int *) (base + L.pre);
  int *const s_tabi = (int *) (base + L.tabi);
  int *const s_cnt = (int *) (base + L.cnt);
  int *const s_start = s_cnt + nt;
  int *const s_wsum = (int *) (base + L.wsum);

  const int ii = team.league_rank();
  const int i = d_ilist[ii];
  const tagint itag = tag[i];
  const int ti = d_chimes_type[type[i]-1];
  const KK_FLOAT xi0 = x(i,0);
  const KK_FLOAT xi1 = x(i,1);
  const KK_FLOAT xi2 = x(i,2);
  const int jnum = d_numneigh[i];
  const uint64_t *const mask_i = &d_mask3[(size_t) i * mask_words];

  int scan_buf = 0;

  // ---- 1. slots: neighbors in the 3-body mask with a larger tag ----

  // The same pass evaluates i's 2-body pairs when this kernel owns the
  // 2-body term (t3_do2b): the pairs neigh_2B_item would list for i, each
  // through Compute2Body's code.  j's share goes to f directly, i's to s_Fi.
  // The reducing launch (EVFLAG == 1, a Kokkos parallel_reduce) may run
  // several owners in turn on one team, with no barrier between them: a wave
  // that has finished the previous owner must not clear s_Fi (rank 0, below)
  // while another wave still flushes that owner's force, energy and virial
  // from it.
  if constexpr (EVFLAG == 1) team.team_barrier();

  if (rank == 0)
    for (int n = 0; n < 10; n++) s_Fi[n] = 0.0;

  KK_FLOAT fi0 = 0.0, fi1 = 0.0, fi2 = 0.0, ei = 0.0;
  KK_FLOAT vi[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  // One 2-body pair (i, neighbor jj) through the Compute2Body kernel body.
  auto pair_2b = [&](const int jj2, const int tj2) {
    const int j = d_neighbors(i,jj2) & NEIGHMASK;

    KK_FLOAT dr[3];
    const KK_FLOAT dist = get_dist(i,j,&dr[0]);

    int typ_idxs_2b[2];
    typ_idxs_2b[0] = ti;
    typ_idxs_2b[1] = tj2;

    KK_FLOAT energy = 0.0;
    KK_FLOAT force_2b[2*CHDIM];
    for (int idx = 0; idx < 3; idx++) {
      force_2b[idx] = 0.0;
      force_2b[CHDIM+idx] = 0.0;
    }
    KK_FLOAT stensor[6];
    for (int n = 0; n < 6; n++) stensor[n] = 0.0;

    chimes_calculatorKK.compute_2B_dense(dist, dr, typ_idxs_2b, force_2b, stensor, energy);

    fi0 += force_2b[0];
    fi1 += force_2b[1];
    fi2 += force_2b[2];
    a_f(j,0) += force_2b[CHDIM+0];
    a_f(j,1) += force_2b[CHDIM+1];
    a_f(j,2) += force_2b[CHDIM+2];

    if (EVFLAG == 2) {
      ev.evdwl += energy;
    } else if (EVFLAG) {
      int atmidxlst[6][2];
      atmidxlst[0][0] = i;
      atmidxlst[0][1] = j;
      ev_tally_mb<NEIGHFLAG>(2, 1, atmidxlst, energy, stensor, ev);
    }
  };

  // Global-energy-only steps (EVFLAG == 2, the usual thermo step: the virial
  // comes from fdotr, no per-atom tallies) do not use a Kokkos reduction,
  // whose EV_FLOAT accumulators and the per-atom tally code spill this
  // kernel.  Each wave sums its threads' energy into s_Fi[3+wave] (unused
  // without per-atom tallies) before a barrier; after it, rank 0 stores the
  // team's sum in d_t3_epart, which the host side sums in a fixed order.
  auto wave_energy = [&]() {
#if defined(LMP_CHIMES_AMD_WAVE64)
    KK_FLOAT e = ev.evdwl;
    for (int d = 32; d >= 1; d >>= 1) e += __shfl_down(e, d, 64);
    if ((rank & 63) == 0) s_Fi[3 + (rank >> 6)] = e;
#else
    Kokkos::atomic_add(&s_Fi[3], ev.evdwl);
#endif
  };
  // Adds every thread's v[n] into the team sums dst[n].  On wave64 AMD GPUs
  // each wave adds its sums (in KK_ACC_FLOAT) once, from one lane: one LDS
  // atomic at the same address from all the lanes of a wave is compiled to a
  // loop over the lanes.  The wave sums are DPP moves (team3b_wave_sum) when
  // dpp is set, as on the force flush of the variants without per-atom
  // tallies; elsewhere they are a rolled loop of shuffles, slower but much
  // less code.  (The kernel body has to stay small enough for the compiler
  // to inline it into its Kokkos launch wrapper; as a called function it
  // would get only half of the registers.)
  auto team_add = [&]<int N>(KK_FLOAT *const dst, const KK_FLOAT (&v)[N], const bool dpp) {
#if defined(LMP_CHIMES_AMD_WAVE64)
    KK_ACC_FLOAT sw[N];
    for (int n = 0; n < N; n++) sw[n] = static_cast<KK_ACC_FLOAT>(v[n]);
    if (dpp) {
      for (int n = 0; n < N; n++) sw[n] = team3b_wave_sum(sw[n]);
    } else {
#pragma unroll 1
      for (int d = 32; d >= 1; d >>= 1)
        for (int n = 0; n < N; n++) sw[n] += __shfl_xor(sw[n], d, 64);
    }
    if ((rank & 63) == 63)
      for (int n = 0; n < N; n++) Kokkos::atomic_add(&dst[n], static_cast<KK_FLOAT>(sw[n]));
#elif defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
    // the same per warp: a butterfly of shuffles, then one shared atomic per
    // warp (the whole warp is here: every thread of the team calls this)
    (void) dpp;
    KK_ACC_FLOAT sw[N];
    for (int n = 0; n < N; n++) sw[n] = static_cast<KK_ACC_FLOAT>(v[n]);
#pragma unroll 1
    for (int d = 16; d >= 1; d >>= 1)
      for (int n = 0; n < N; n++) sw[n] += __shfl_xor_sync(0xffffffffu, sw[n], d);
    if ((rank & 31) == 31)
      for (int n = 0; n < N; n++) Kokkos::atomic_add(&dst[n], static_cast<KK_FLOAT>(sw[n]));
#else
    (void) dpp;
    for (int n = 0; n < N; n++) Kokkos::atomic_add(&dst[n], v[n]);
#endif
  };
  auto store_energy = [&]() {
#if defined(LMP_CHIMES_AMD_WAVE64)
    KK_FLOAT e = 0.0;
    for (int w = 0; w < t3_nwave; w++) e += s_Fi[3+w];
    d_t3_epart(ii) = e;
#else
    d_t3_epart(ii) = s_Fi[3];
#endif
  };

#if defined(LMP_CHIMES_AMD_WAVE64)
  // About 40% of a chunk's neighbors are 2-body pairs of i, so each wave
  // queues its pairs (jj | type << 24) and evaluates them 64 at a time.  The
  // queue (128 per wave) shares the candidate-mask space with the gather.
  int *const q2 = s_tmpj + 2*cap + (rank >> 6) * 128;
  const int lane2 = rank & 63;
  int n2 = 0;
#endif

  int ns = 0;
  for (int jbase = 0; jbase < jnum; jbase += T) {
    const int jj = jbase + rank;
    int ok = 0, tj = 0;
    bool is2 = false;

    if (jj < jnum) {
      const int j = d_neighbors(i,jj) & NEIGHMASK;
      const bool in3 = (mask_i[jj >> 6] >> (jj & 63)) & 1;

      if ((in3 || t3_do2b) && (j != i) && (tag[j] > itag)) {
        tj = d_chimes_type[type[j]-1];
        ok = in3;

        if (t3_do2b) {
          // neigh_2B_item's tests
          const KK_FLOAT distsq_ij = get_distsq(i,j);
          const int pair_idx = chimes_calculatorKK.c_atom_int_pair_map(ti*nt + tj);
          const KK_FLOAT cutoff_ij = chimes_calculatorKK.c_chimes_2b_cutoff(pair_idx,1) + mb_skin;
          is2 = (distsq_ij < maxcut_2b_padded_sq) && (distsq_ij < cutoff_ij*cutoff_ij);
        }
      }
    }

#if defined(LMP_CHIMES_AMD_WAVE64)
    if (t3_do2b) {
      const unsigned long long m2 = __ballot(is2);
      if (is2) q2[n2 + __popcll(m2 & ((1ull << lane2) - 1ull))] = jj | (tj << 24);
      n2 += __popcll(m2);

      const bool last = (jbase + T >= jnum);
      while ((n2 >= 64) || (last && (n2 > 0))) {
        const int cnt = (n2 < 64) ? n2 : 64;
        if (lane2 < cnt) {
          const int e2 = q2[lane2];
          pair_2b(e2 & 0xffffff, (int) ((unsigned int) e2 >> 24));
        }
        const int rem = n2 - cnt;
        const int mv = (lane2 < rem) ? q2[cnt + lane2] : 0;
        if (lane2 < rem) q2[lane2] = mv;
        n2 = rem;
      }
    }
#else
    if (is2) pair_2b(jj, tj);
#endif

    int nadd;
    const int off = team3b_flag_scan(team, s_wsum + scan_buf * t3_nwave, ok, nadd);
    scan_buf ^= 1;

    if (ok && (ns + off < cap)) {
      s_tmpj[ns + off] = jj;
      s_tmpt[ns + off] = tj;
    }
    ns += nadd;
  }

  if (ns > 0) {
    if (rank == 0) Kokkos::atomic_max(&d_t3_cnt(par,1), ns);
    if ((ns > cap) && (rank == 0)) d_t3_over(Kokkos::atomic_fetch_add(&d_t3_cnt(par,0), 1)) = i;
  }

  if ((ns == 0) || (ns > cap)) {
    // No 3-body work here (or it is the overflow pass's): only i's 2-body
    // force remains.
    if (t3_do2b) {
      const KK_FLOAT fi[3] = {fi0, fi1, fi2};
      team_add(s_Fi, fi, false);
      if (EVFLAG == 2) wave_energy();
      team.team_barrier();
      if (rank == 0) {
        a_f(i,0) += s_Fi[0];
        a_f(i,1) += s_Fi[1];
        a_f(i,2) += s_Fi[2];
        if (EVFLAG == 2) store_energy();
      }
    } else if ((EVFLAG == 2) && (rank == 0)) {
      d_t3_epart(ii) = 0.0;
    }
    return;
  }

  team.team_barrier();

  // ---- 2. slot records in type order, per-type ranges, type table ----

  const KK_FLOAT skin = mb_skin;

  // Slot u's record, at its position pos in type order (tu = its type).
  auto slot_record = [&](const int u, const int tu, const int pos) {
    const int j = d_neighbors(i,s_tmpj[u]) & NEIGHMASK;

    // The same expressions as get_distsq(i,j) / get_dist(i,j).
    const KK_FLOAT xj0 = x(j,0);
    const KK_FLOAT xj1 = x(j,1);
    const KK_FLOAT xj2 = x(j,2);
    const KK_FLOAT d0 = xj0 - xi0;
    const KK_FLOAT d1 = xj1 - xi1;
    const KK_FLOAT d2 = xj2 - xi2;
    const KK_FLOAT rsq = d0*d0 + d1*d1 + d2*d2;
    const KK_FLOAT r = sqrt(rsq);

    const int pt = chimes_calculatorKK.c_atom_int_pair_map(ti*nt + tu);

    // 2-mer test of neigh_2B_item; the 3-body maximum is the mask itself.
    const KK_FLOAT cut2b = chimes_calculatorKK.c_chimes_2b_cutoff(pt,1) + skin;
    const bool q = (rsq < maxcut_2b_padded_sq) && (rsq < cut2b*cut2b);

    // Per-pair-type 3-body outer cutoff, the cutoff_0/cutoff_1 of the build
    // (padded, squared) and of compute_3B (exact).
    const KK_FLOAT out3 = chimes_calculatorKK.c_team3_cut(pt,1);
    const KK_FLOAT out3p = out3 + skin;
    const bool v = (out3 >= static_cast<KK_FLOAT>(0.0)) && (rsq < out3p*out3p);
    const bool e = (out3 >= static_cast<KK_FLOAT>(0.0)) && (r < out3);

    ChebyAxis ax;
    KK_FLOAT fc = 0.0, fcd = 0.0;
    if (e) {
      chimes_calculatorKK.team3_pair_setup(r, pt, ax, fc, fcd);
    } else {
      ax.x = ax.x2 = ax.dx_dr = 0.0;
      ax.damp_fac = 1.0;
      ax.damp_add = 0.0;
    }

    s_geo[4*pos+0] = xj0;
    s_geo[4*pos+1] = xj1;
    s_geo[4*pos+2] = xj2;
    s_geo[4*pos+3] = r;
    s_ax[2*pos+0] = ax.x;
    s_ax[2*pos+1] = ax.dx_dr;
    s_fc[2*pos+0] = fc;
    s_fc[2*pos+1] = fcd;
    s_F[3*pos+0] = 0.0;
    s_F[3*pos+1] = 0.0;
    s_F[3*pos+2] = 0.0;
    if ((EVFLAG == 1) && t3_eatom) s_E[pos] = 0.0;
    if ((EVFLAG == 1) && t3_vatom)
      for (int n = 0; n < 6; n++) s_V[6*pos+n] = 0.0;
    s_idx[pos] = j;
    s_tag[pos] = tag[j];
    s_info[pos] = tu | (q ? QJ : 0) | (v ? V3 : 0) | (e ? E3 : 0) |
                  ((ax.damp_fac != static_cast<KK_FLOAT>(1.0)) ? DMP : 0);
  };

  // Per (type_j, type_k): the packed type index, and the jk cutoffs and Morse
  // parameter exactly as ComputeNeigh3Body and compute_3B look them up.
  auto type_entry = [&](const int et) {
    const int tj = et / nt;
    const int tk = et - tj*nt;
    const int type_idx = ti*nt*nt + tj*nt + tk;
    const int tripidx = chimes_calculatorKK.c_atom_int_trip_map[type_idx];

    KK_FLOAT c2sq = -1.0, cut2 = 0.0, cut2in = 0.0, morse = 0.0;
    if (tripidx >= 0) {
      const int p2 = chimes_calculatorKK.c_pair_int_trip_map(type_idx,2);
      cut2 = chimes_calculatorKK.c_chimes_3b_cutoff(tripidx,p2,1);
      cut2in = chimes_calculatorKK.c_chimes_3b_cutoff(tripidx,p2,0);
      const KK_FLOAT c2 = cut2 + skin;
      c2sq = c2*c2;
      morse = chimes_calculatorKK.morse_of_pair(chimes_calculatorKK.c_atom_int_pair_map(tj*nt + tk));
    }

    s_tab[TW*et+0] = c2sq;
    s_tab[TW*et+1] = cut2;
    s_tab[TW*et+2] = cut2in;
    s_tab[TW*et+3] = morse;
    KK_FLOAT jc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    if (tripidx >= 0) chimes_calculatorKK.team3_jk_consts(morse, cut2in, cut2, jc);
    for (int n = 0; n < 5; n++) s_tab[TW*et+4+n] = jc[n];
    s_tabi[et] = (tripidx >= 0) ? type_idx : -1;
  };

  // Slot u's position in type order is
  //   pos(u) = #{w : t_w < t_u} + #{w < u : t_w == t_u}.
  // With one slot per thread on wave64 AMD GPUs the positions and the
  // per-type ranges come from one ballot per type and 64 slots (each wave
  // forms all of them), not from a pass over all the slots per thread.
  bool fast = false;
  int pos_fast = 0;
#if defined(LMP_CHIMES_AMD_WAVE64)
  if (ns <= T) {
    fast = true;
    constexpr int MAXW = team3b_tsize / 64;   // waves of the largest team
    const int lane = rank & 63;
    const int wid = rank >> 6;
    const int nwd = (ns + 63) >> 6;
    const unsigned long long lt = (1ull << lane) - 1ull;
    int tw[MAXW];
#pragma unroll
    for (int wd = 0; wd < MAXW; wd++) {
      const int w = (wd << 6) + lane;
      tw[wd] = ((wd < nwd) && (w < ns)) ? s_tmpt[w] : -1;
    }
    int tu = -1;
#pragma unroll
    for (int wd = 0; wd < MAXW; wd++)
      if (wd == wid) tu = tw[wd];

    int st = 0;
    for (int t = 0; t < nt; t++) {
      int c = 0, below = 0;
#pragma unroll
      for (int wd = 0; wd < MAXW; wd++) {
        if (wd < nwd) {
          const unsigned long long m = __ballot(tw[wd] == t);
          if (wd < wid) below += __popcll(m);
          else if (wd == wid) below += __popcll(m & lt);
          c += __popcll(m);
        }
      }
      if (tu == t) pos_fast = st + below;
      if (rank == 0) {
        s_cnt[t] = c;
        s_start[t] = st;
      }
      st += c;
    }
  }
#endif

  for (int u = rank; u < ns; u += T) {
    const int tu = s_tmpt[u];
    int pos = pos_fast;
    if (!fast) {
      pos = 0;
      for (int w = 0; w < ns; w++) {
        const int tw = s_tmpt[w];
        pos += (tw < tu) || ((tw == tu) && (w < u));
      }
    }
    slot_record(u, tu, pos);
  }

  if (!fast) {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nt), [&](const int t) {
      int c = 0, st = 0;
      for (int w = 0; w < ns; w++) {
        const int tw = s_tmpt[w];
        c += (tw == t);
        st += (tw < t);
      }
      s_cnt[t] = c;
      s_start[t] = st;
    });
  }

  // the type table from the last threads, which hold no slot when ns < T
  for (int et = T - 1 - rank; et < nt*nt; et += T) type_entry(et);

  team.team_barrier();

  // ---- 3. candidate (j,k) pairs as one bit mask per j slot ----

  // Bit b of row a is set iff (j,k) = (slot a, slot b) is a 3-mer of
  // ComputeNeigh3Body.  One thread per 32-slot word of a row, so the whole
  // ns x ns candidate set is tested without a scan or a barrier.
  const int nwc = (cap + 31) >> 5;      // row stride in words
  const int nwr = (ns + 31) >> 5;       // words actually in use

#if defined(LMP_CHIMES_AMD_WAVE64)
  // On wave64 AMD GPUs lane l of every wave holds candidate k = slot b0 + l in
  // registers, with its (type_j, type_k) cutoff for one row type at a time
  // (the slots are in type order, so the rows of one type are contiguous);
  // the waves take the rows j = a of that type in turn, and one ballot per row
  // gives 64 bits of its mask.  Per row then only a's values are read, a few
  // rows' reads at once, where one thread per 32-bit word walks its k one
  // dependent read chain after another.  The same tests on the same values.
  {
    const int lane = rank & 63;
    const int wid = rank >> 6;
    const int nwv = (T + 63) >> 6;
    for (int b0 = 0; b0 < ns; b0 += 64) {
      const int b = b0 + lane;
      const bool bok = (b < ns);
      const int ib = bok ? s_info[b] : 0;
      const int q = ib & 0xff;
      const int idx_b = bok ? s_idx[b] : -1;
      const tagint tag_b = bok ? s_tag[b] : 0;
      const KK_FLOAT xb0 = bok ? s_geo[4*b+0] : static_cast<KK_FLOAT>(0.0);
      const KK_FLOAT xb1 = bok ? s_geo[4*b+1] : static_cast<KK_FLOAT>(0.0);
      const KK_FLOAT xb2 = bok ? s_geo[4*b+2] : static_cast<KK_FLOAT>(0.0);
      const int w0 = b0 >> 5;
      for (int p = 0; p < nt; p++) {
        const int et = p*nt + q;
        const bool kok = bok && (ib & V3) && (s_tabi[et] >= 0);
        const KK_FLOAT c2sq = s_tab[TW*et+0];
        const int a1 = s_start[p] + s_cnt[p];
        // RB rows per pass, all their reads ahead of the mask stores (one
        // with the larger stage-1 evaluator, ORDER 8, whose per-atom kernel
        // is otherwise too large to be inlined into its launch wrapper)
        constexpr int RB = (ORDER <= 7) ? 4 : 1;
        for (int a = s_start[p] + wid; a < a1; a += RB * nwv) {
          // no branch per row: a missing last row reads row a again and is
          // dropped by its ballot condition
          unsigned long long m[RB];
#pragma unroll
          for (int r = 0; r < RB; r++) {
            const int ar = a + r * nwv;
            const bool live = (ar < a1);
            const int rc = live ? ar : a;
            const int ia = s_info[rc];
            const int idx_a = s_idx[rc];
            const tagint tag_a = s_tag[rc];
            // get_distsq(j,k)
            const KK_FLOAT dx = xb0 - s_geo[4*rc+0];
            const KK_FLOAT dy = xb1 - s_geo[4*rc+1];
            const KK_FLOAT dz = xb2 - s_geo[4*rc+2];
            const KK_FLOAT rsq_jk = dx*dx + dy*dy + dz*dz;
            m[r] = __ballot(live && kok && (ia & QJ) && (ia & V3) && (idx_b != idx_a) &&
                            (tag_b >= tag_a) && (rsq_jk < maxcut_3b_padded_sq) && (rsq_jk < c2sq));
          }
#pragma unroll
          for (int r = 0; r < RB; r++) {
            const int ar = a + r * nwv;
            // lanes 0 and 1 store the low and the high word
            if ((lane < 2) && (ar < a1) && (w0 + lane < nwr))
              s_rmask[ar*nwc + w0 + lane] = (uint32_t) (lane ? (m[r] >> 32) : m[r]);
          }
        }
      }
    }
  }
#else
  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ns*nwr), [&](const int item) {
    const int a = item / nwr;
    const int w = item - a*nwr;
    const int ia = s_info[a];
    uint32_t m = 0;

    if ((ia & QJ) && (ia & V3)) {
      const int p = ia & 0xff;
      const int idx_a = s_idx[a];
      const tagint tag_a = s_tag[a];
      const KK_FLOAT xa0 = s_geo[4*a+0], xa1 = s_geo[4*a+1], xa2 = s_geo[4*a+2];
      const int b0 = w << 5;
      const int b1 = (b0 + 32 < ns) ? b0 + 32 : ns;

      for (int b = b0; b < b1; b++) {
        const int ib = s_info[b];
        const int et = p*nt + (ib & 0xff);
        if ((ib & V3) && (s_idx[b] != idx_a) && (s_tag[b] >= tag_a) && (s_tabi[et] >= 0)) {
          // get_distsq(j,k)
          const KK_FLOAT dx = s_geo[4*b+0] - xa0;
          const KK_FLOAT dy = s_geo[4*b+1] - xa1;
          const KK_FLOAT dz = s_geo[4*b+2] - xa2;
          const KK_FLOAT rsq_jk = dx*dx + dy*dy + dz*dz;
          if ((rsq_jk < maxcut_3b_padded_sq) && (rsq_jk < s_tab[TW*et+0]))
            m |= (uint32_t) 1 << (b - b0);
        }
      }
    }

    s_rmask[a*nwc + w] = m;
  });
#endif

  team.team_barrier();

  // ---- 4. triplet order: prefix over (type_j, type_k, j) rows ----

  // Row segment L = (p, q, a) holds the k of type q in row a, a of type p.
  // L runs over p, then q, then a, so consecutive triplets share a cube type:
  //   L = s_start[p]*nt + q*s_cnt[p] + (a - s_start[p]).
  // s_pre[L] is the number of triplets before segment L, s_pre[nL] the total.
  const int nL = ns*nt;

  auto decode_L = [&](const int L, int &p, int &q, int &a) {
    p = s_info[L / nt] & 0xff;
    const int st = s_start[p];
    const int cp = s_cnt[p];
    const int off = L - st*nt;
    q = off / cp;
    a = st + (off - q*cp);
  };

  auto row_bits = [&](const int a, const int w, const int lo, const int hi) {
    // bits [lo, hi] of row a that fall in word w
    uint32_t m = s_rmask[a*nwc + w];
    const int l = lo - (w << 5);
    const int h = hi - (w << 5);
    if (l > 0) m &= 0xffffffffu << l;
    if (h < 31) m &= 0xffffffffu >> (31 - h);
    return m;
  };

#if defined(LMP_CHIMES_S2)
  // Stage 2 (below) deals the non-empty segments out largest first, by a
  // counting sort over 32 buckets of segment length.  The bucket counts are
  // taken here, with the prefix: cleared before its barrier, counted after.
  constexpr bool S2 = (ORDER <= 7);
  int *const s_hist = (int *) (base + L.seg);
  auto bucket = [](const int K) { return (K >= 32) ? 0 : 32 - K; };
  if (S2 && (rank < 32)) s_hist[rank] = 0;
#endif

  {
    // Each thread counts a contiguous run of segments, then one team scan of
    // the run totals.
    const int per = (nL + T - 1) / T;
    const int L0 = rank * per;
    const int L1 = (L0 + per < nL) ? L0 + per : nL;
    int run = 0;

    for (int L = L0; L < L1; L++) {
      int p, q, a;
      decode_L(L, p, q, a);
      const int lo = s_start[q];
      const int hi = lo + s_cnt[q] - 1;
      int c = 0;
      if (hi >= lo)
        for (int w = lo >> 5; w <= (hi >> 5); w++) c += Kokkos::popcount(row_bits(a, w, lo, hi));
      s_pre[L] = c;
      run += c;
    }

#if defined(LMP_CHIMES_AMD_WAVE64)
    // wave-shuffle scan of the run totals, one barrier (as team3b_flag_scan)
    int base;
    {
      const int lane = rank & 63;
      const int wid = rank >> 6;
      int xs = run;
      for (int d = 1; d < 64; d <<= 1) {
        const int y = __shfl_up(xs, d, 64);
        if (lane >= d) xs += y;
      }
      int *const ws = s_wsum + scan_buf * t3_nwave;
      scan_buf ^= 1;
      if ((lane == 63) || (rank == T - 1)) ws[wid] = xs;
      team.team_barrier();
      int off = 0;
      for (int w = 0; w < wid; w++) off += ws[w];
      base = off + xs - run;
    }
#else
    int base = team.team_scan(run);
#endif

    for (int L = L0; L < L1; L++) {
      const int c = s_pre[L];
      s_pre[L] = base;
      base += c;
#if defined(LMP_CHIMES_S2)
      if (S2 && (c > 0)) Kokkos::atomic_add(&s_hist[bucket(c)], 1);
#endif
    }
    if (rank == T - 1) s_pre[nL] = base;
  }

  team.team_barrier();

  const int ntrip = s_pre[nL];

  // ---- 5. evaluate ----

  // compute_3B's force formation for the triplet (i, slot sa, slot sb) from
  // its polynomial value and derivatives, and its share of the per-slot,
  // per-owner and EV accumulators.  The geometry is read again here rather
  // than kept in registers across the polynomial, which is register bound;
  // the barrier stops the compiler from reusing earlier loads.
  auto finish_triplet = [&](const int sa, const int sb, const int et, const KK_FLOAT r_jk,
                            const KK_FLOAT poly, const KK_FLOAT *dpoly_dx) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" ::: "memory");
#endif
    KK_FLOAT dist_3b[3], dr_3b[3*CHDIM];
    const KK_FLOAT xa0 = s_geo[4*sa+0], xa1 = s_geo[4*sa+1], xa2 = s_geo[4*sa+2];
    const KK_FLOAT xb0 = s_geo[4*sb+0], xb1 = s_geo[4*sb+1], xb2 = s_geo[4*sb+2];
    dr_3b[0] = xa0 - xi0;
    dr_3b[1] = xa1 - xi1;
    dr_3b[2] = xa2 - xi2;
    dr_3b[3] = xb0 - xi0;
    dr_3b[4] = xb1 - xi1;
    dr_3b[5] = xb2 - xi2;
    dr_3b[6] = xb0 - xa0;
    dr_3b[7] = xb1 - xa1;
    dr_3b[8] = xb2 - xa2;
    dist_3b[0] = s_geo[4*sa+3];
    dist_3b[1] = s_geo[4*sb+3];
    dist_3b[2] = r_jk;

    KK_FLOAT energy = 0.0;
    KK_FLOAT force_3b[3*CHDIM];
    for (int idx = 0; idx < 3*CHDIM; idx++) force_3b[idx] = 0.0;
    KK_FLOAT stensor[6];
    for (int n = 0; n < 6; n++) stensor[n] = 0.0;

    KK_FLOAT fc_jk, fcd_jk;
    chimes_calculatorKK.team3_jk_fcut(r_jk, s_tab[TW*et+1], s_tab[TW*et+7], s_tab[TW*et+8],
                                      fc_jk, fcd_jk);
    chimes_calculatorKK.compute_3B_team_force(
        dist_3b, dr_3b, s_fc[2*sa+0], s_fc[2*sa+1], s_fc[2*sb+0], s_fc[2*sb+1],
        fc_jk, fcd_jk, poly, dpoly_dx, force_3b, stensor, energy);

    fi0 += force_3b[0];
    fi1 += force_3b[1];
    fi2 += force_3b[2];
    Kokkos::atomic_add(&s_F[3*sa+0], force_3b[CHDIM+0]);
    Kokkos::atomic_add(&s_F[3*sa+1], force_3b[CHDIM+1]);
    Kokkos::atomic_add(&s_F[3*sa+2], force_3b[CHDIM+2]);
    Kokkos::atomic_add(&s_F[3*sb+0], force_3b[2*CHDIM+0]);
    Kokkos::atomic_add(&s_F[3*sb+1], force_3b[2*CHDIM+1]);
    Kokkos::atomic_add(&s_F[3*sb+2], force_3b[2*CHDIM+2]);

    if (EVFLAG == 2) {
      ev.evdwl += energy;
    } else if (EVFLAG) {
      // ev_tally_mb(3, 3, ...), with the per-atom shares of j and k
      // gathered per slot and i's per thread.
      if (eflag_global) ev.evdwl += energy;
      if (eflag_atom) {
        const KK_FLOAT e3 = energy/3;
        ei += e3;
        Kokkos::atomic_add(&s_E[sa], e3);
        Kokkos::atomic_add(&s_E[sb], e3);
      }
      if (vflag_either) {
        if (vflag_global) {
          ev.v[0] += stensor[0];
          ev.v[1] += stensor[3];
          ev.v[2] += stensor[5];
          ev.v[3] += stensor[1];
          ev.v[4] += stensor[2];
          ev.v[5] += stensor[4];
        }
        if (vflag_atom) {
          const KK_FLOAT v3[6] = {stensor[0]/3, stensor[3]/3, stensor[5]/3,
                                  stensor[1]/3, stensor[2]/3, stensor[4]/3};
          for (int n = 0; n < 6; n++) {
            vi[n] += v3[n];
            Kokkos::atomic_add(&s_V[6*sa+n], v3[n]);
            Kokkos::atomic_add(&s_V[6*sb+n], v3[n]);
          }
        }
      }
    }
  };

  // The rr-th k of type q in row sa.
  auto select_k = [&](const int sa, const int q, int rr) {
    const int blo = s_start[q];
    const int bhi = blo + s_cnt[q] - 1;
    int sb = blo;
    for (int w = blo >> 5; w <= (bhi >> 5); w++) {
      uint32_t m = row_bits(sa, w, blo, bhi);
      const int pc = Kokkos::popcount(m);
      if (rr < pc) {
        // the rr-th set bit of m, by halving the window that holds it
        int bit = 0;
#pragma unroll
        for (int h = 16; h >= 1; h >>= 1) {
          const int c = Kokkos::popcount(m & ((1u << h) - 1u));
          if (rr >= c) {
            rr -= c;
            m >>= h;
            bit += h;
          }
        }
        sb = (w << 5) + bit;
        break;
      }
      rr -= pc;
    }
    return sb;
  };

  // A slot's axis.  Only x and dx_dr are stored; the damping terms are
  // neutral except for the (rare) slots inside the inner cutoff, where they
  // are recomputed by the expressions team3_pair_setup used.
  auto load_axis = [&](const int s) {
    ChebyAxis ax;
    ax.x = s_ax[2*s+0];
    ax.x2 = static_cast<KK_FLOAT>(2.0) * ax.x;
    ax.dx_dr = s_ax[2*s+1];
    ax.damp_fac = 1.0;
    ax.damp_add = 0.0;
    const int is = s_info[s];
    if (is & DMP)
      chimes_calculatorKK.team3_damp(s_geo[4*s+3],
          chimes_calculatorKK.c_atom_int_pair_map(ti*nt + (is & 0xff)), ax);
    return ax;
  };

#if defined(LMP_CHIMES_S2)
  if constexpr (ORDER <= 7) {
    constexpr bool mono = MONO;

    // Stage 2: the cube contracted over the ij axis once per row segment
    // (j slot, k type), by a 4-lane group whose lane r holds rows r and r+4
    // of G_bc and Gd_bc (chimesFFKokkos::team3_build_G2).  The segment's k are
    // taken four at a time: lane r finds the r-th one and sets up its jk
    // Chebyshev axis, then for each k the group receives the slot and the
    // axis from that lane (ds_bpermute), every lane regenerates the jk values
    // from the axis, forms its own ik elements, contracts its rows, and the
    // quad sums them (DPP):
    //   E      = sum_b Tn_ik[b]  sum_c G_bc  Tn_jk[c]
    //   dE/dij = sum_b Tn_ik[b]  sum_c Gd_bc Tn_jk[c]
    //   dE/dik = sum_b Tnd_ik[b] sum_c G_bc  Tn_jk[c]
    //   dE/djk = sum_b Tn_ik[b]  sum_c G_bc  Tnd_jk[c]
    // -- compute_3B's polynomial and derivatives, re-associated; every
    // Chebyshev value, cutoff and force expression is unchanged.  The lane
    // that set up a k then does that triplet's force formation.  Segments run
    // largest first, so the groups of a wave have similar lengths.
    //
    // Unless "pair_style chimesFF exact yes" or the coefficient growth refuses
    // it (t3_mono, chimesFFKokkos::dense3_mono2_ok), the cube is instead read
    // with its ik and jk axes in the monomial basis (team3b_s2_step_mono).
    // Then a k needs only its two transformed distances and their damping
    // slopes, which each lane forms for its own k once per batch and the
    // group receives in one round of ds_bpermute -- no Chebyshev recurrence
    // per k, and no LDS read of the k slot that waits on a ds_bpermute.

    int *const s_cur = s_hist + 32;
    uint16_t *const s_seg = (uint16_t *) (s_hist + 64);

    const int per = (nL + T - 1) / T;
    const int L0 = rank * per;
    const int L1 = (L0 + per < nL) ? L0 + per : nL;

    // bucket starts: an exclusive scan of the 32 counts by wave 0
#if defined(LMP_CHIMES_AMD_WAVE64)
    if (rank < 64) {
      const int c = (rank < 32) ? s_hist[rank] : 0;
      int xs = c;
      for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up(xs, d, 64);
        if (rank >= d) xs += y;
      }
#else
    if (rank < 32) {
      const int c = s_hist[rank];
      int xs = c;
      for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, xs, d);
        if (rank >= d) xs += y;
      }
#endif
      if (rank < 32) s_cur[rank] = xs - c;
      if (rank == 31) s_hist[0] = xs;
    }
    team.team_barrier();
    const int nseg = s_hist[0];
    for (int Ls = L0; Ls < L1; Ls++) {
      const int K = s_pre[Ls+1] - s_pre[Ls];
      if (K > 0) s_seg[Kokkos::atomic_fetch_add(&s_cur[bucket(K)], 1)] = Ls;
    }
    team.team_barrier();

    const int r = rank & 3;
    const int ngrp = T >> 2;

    for (int nsg = rank >> 2; nsg < nseg; nsg += ngrp) {
      const int Ls = s_seg[nsg];
      int p, q, sa;
      decode_L(Ls, p, q, sa);
      const int K = s_pre[Ls+1] - s_pre[Ls];
      const int et = p*nt + q;
      const int ia = s_info[sa];

      KK_FLOAT G0[MAX_3B_POLY], Gd0[MAX_3B_POLY], G1[MAX_3B_POLY], Gd1[MAX_3B_POLY];
      chimes_calculatorKK.template team3_build_G2<ORDER>(s_tabi[et], r, mono, load_axis(sa),
                                                         G0, Gd0, G1, Gd1);

      for (int bt = 0; bt < K; bt += 4) {
        const int kidx = bt + r;
        int sb = 0;
        bool valid = false;
        KK_FLOAT r_jk = 1.0;
        ChebyAxis axjk;
        axjk.x = axjk.x2 = axjk.dx_dr = 0.0;
        axjk.damp_fac = 1.0;
        axjk.damp_add = 0.0;

        if (kidx < K) {
          sb = select_k(sa, q, kidx);
          // get_dist(j,k)
          const KK_FLOAT djk0 = s_geo[4*sb+0] - s_geo[4*sa+0];
          const KK_FLOAT djk1 = s_geo[4*sb+1] - s_geo[4*sa+1];
          const KK_FLOAT djk2 = s_geo[4*sb+2] - s_geo[4*sa+2];
          r_jk = sqrt(djk0*djk0 + djk1*djk1 + djk2*djk2);
          // compute_3B's exact cutoff tests
          valid = (ia & E3) && (s_info[sb] & E3) && (r_jk < s_tab[TW*et+1]);
          if (valid)
            axjk = chimes_calculatorKK.team3_jk_axis_tab(r_jk, s_tab[TW*et+4], s_tab[TW*et+5],
                                                         s_tab[TW*et+6], s_tab[TW*et+2]);
        }

        const int nk = (K - bt < 4) ? K - bt : 4;
        KK_FLOAT dpoly_dx[3] = {0.0, 0.0, 0.0};
        KK_FLOAT poly = 0.0;

        // ds_bpermute addresses of the group's lanes
        const int gbase = (rank & 0x3c) << 2;
        if constexpr (mono) {
          // this lane's triplet: ik and jk coordinates and damping slopes
          const ChebyAxis axik = load_axis(sb);
          const KK_FLOAT own_y = axik.x, own_ay = axik.damp_add * axik.dx_dr;
          const KK_FLOAT own_z = axjk.x, own_az = axjk.damp_add * axjk.dx_dr;
#pragma unroll 1
          for (int kk = 0; kk < nk; kk++) {
            const int src = gbase + (kk << 2);
            team3b_s2_step_mono<ORDER>(team3b_bperm(src, own_y), team3b_bperm(src, own_ay),
                                       team3b_bperm(src, own_z), team3b_bperm(src, own_az),
                                       kk, r, G0, Gd0, G1, Gd1, poly, dpoly_dx);
          }
          dpoly_dx[1] *= axik.damp_fac * axik.dx_dr;
          dpoly_dx[2] *= axjk.damp_fac * axjk.dx_dr;
        } else {
#pragma unroll 1
          for (int kk = 0; kk < nk; kk++) {
            const int src = gbase + (kk << 2);
#if defined(LMP_CHIMES_AMD_WAVE64)
            const int sbk = __builtin_amdgcn_ds_bpermute(src, sb);
#else
            const int sbk = team3b_bperm(src, sb);
#endif
            team3b_s2_step<ORDER>(chimes_calculatorKK, load_axis(sbk), kk, src, r, axjk,
                                  G0, Gd0, G1, Gd1, poly, dpoly_dx);
          }
        }

        if ((kidx < K) && valid) finish_triplet(sa, sb, et, r_jk, poly, dpoly_dx);
      }
    }

  } else
#endif
  {
    // Stage 1: one triplet per lane.  Each wave takes runs of 64 consecutive
    // triplets; consecutive triplets mostly share a (type_j, type_k) block,
    // so a wave's lanes mostly read the same cube.  No barrier until the
    // force flush.
    const int wave = rank >> 6;
    const int lane = rank & 63;
    const int nwave_team = (T + 63) >> 6;

    for (int g0 = wave << 6; g0 < ntrip; g0 += nwave_team << 6) {
      const int g = g0 + lane;
      if (g >= ntrip) continue;

      // Segment holding triplet g: the last L with s_pre[L] <= g, which is
      // never an empty one.
      int lo = 0, hi = nL;
      while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (s_pre[mid] <= g) lo = mid;
        else hi = mid;
      }

      int p, q, sa;
      decode_L(lo, p, q, sa);
      const int sb = select_k(sa, q, g - s_pre[lo]);

      const int ia = s_info[sa];
      const int ib = s_info[sb];
      const int et = p*nt + q;

      // get_dist(j,k), the only geometry the polynomial needs.
      const KK_FLOAT djk0 = s_geo[4*sb+0] - s_geo[4*sa+0];
      const KK_FLOAT djk1 = s_geo[4*sb+1] - s_geo[4*sa+1];
      const KK_FLOAT djk2 = s_geo[4*sb+2] - s_geo[4*sa+2];
      const KK_FLOAT r_jk = sqrt(djk0*djk0 + djk1*djk1 + djk2*djk2);

      // compute_3B's exact cutoff tests: outside any of them the triplet
      // contributes nothing.
      if ((ia & E3) && (ib & E3) && (r_jk < s_tab[TW*et+1])) {
        KK_FLOAT poly, dpoly_dx[3];
        chimes_calculatorKK.template compute_3B_team_poly<ORDER>(
            r_jk, s_tabi[et], load_axis(sa), load_axis(sb), s_tab[TW*et+3], s_tab[TW*et+2],
            s_tab[TW*et+1], poly, dpoly_dx);
        finish_triplet(sa, sb, et, r_jk, poly, dpoly_dx);
      }
    }
  }

  // ---- 4. write each slot's force once, and i's ----

  if (EVFLAG == 1) {
    // i's energy and virial tallies too (zero, and not read, unless tallied)
    const KK_FLOAT fe[10] = {fi0, fi1, fi2, ei, vi[0], vi[1], vi[2], vi[3], vi[4], vi[5]};
    team_add(s_Fi, fe, false);
  } else {
    const KK_FLOAT fi[3] = {fi0, fi1, fi2};
    team_add(s_Fi, fi, true);
    if (EVFLAG == 2) wave_energy();
  }

  team.team_barrier();

  if ((EVFLAG == 2) && (rank == 0)) store_energy();

  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, ns + 1), [&](const int s) {
    const KK_FLOAT *const F = (s < ns) ? &s_F[3*s] : s_Fi;
    const int j = (s < ns) ? s_idx[s] : i;

    if ((F[0] != static_cast<KK_FLOAT>(0.0)) || (F[1] != static_cast<KK_FLOAT>(0.0)) || (F[2] != static_cast<KK_FLOAT>(0.0))) {
      a_f(j,0) += F[0];
      a_f(j,1) += F[1];
      a_f(j,2) += F[2];
    }

    if (EVFLAG == 1) {
      if (eflag_atom || vflag_atom) {
        auto v_eatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_eatom),decltype(ndup_eatom)>::get(dup_eatom,ndup_eatom);
        auto a_eatom = v_eatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();
        auto v_vatom = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_vatom),decltype(ndup_vatom)>::get(dup_vatom,ndup_vatom);
        auto a_vatom = v_vatom.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

        if (eflag_atom) a_eatom[j] += (s < ns) ? s_E[s] : s_Fi[3];
        if (vflag_atom) {
          const KK_FLOAT *const V = (s < ns) ? &s_V[6*s] : &s_Fi[4];
          for (int n = 0; n < 6; n++) a_vatom(j,n) += V[n];
        }
      }
    }
  });
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>,
                                               const team3b_member &team) const
{
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG,ORDER,MONO>(
      TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>(), team, ev);
}

/* ----------------------------------------------------------------------
   Owners the team kernel could not hold: for each 2-mer partner j (one per
   thread), walk the third atoms exactly as ComputeNeigh3Body does and
   evaluate each triplet as Compute3Body does.  Grid-stride over the list the
   team kernel filled, so it can be launched without knowing its length.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>,
                                               const team3b_member &team, EV_FLOAT &ev) const
{
  const int par = t3_parity;
  const int nover = d_t3_cnt(par,0);
  const int natmtyps = chimes_calculatorKK.natmtyps;

  // Clear the other parity's counters for the next step.
  if ((team.league_rank() == 0) && (team.team_rank() == 0)) {
    d_t3_cnt(par^1,0) = 0;
    d_t3_cnt(par^1,1) = 0;
  }
  const auto &d_atom_int_trip_map = chimes_calculatorKK.c_atom_int_trip_map;
  const auto &d_pair_int_trip_map = chimes_calculatorKK.c_pair_int_trip_map;
  const auto &d_chimes_3b_cutoff = chimes_calculatorKK.c_chimes_3b_cutoff;
  const KK_FLOAT skin = mb_skin;

  for (int r = team.league_rank(); r < nover; r += team.league_size()) {
    const int i = d_t3_over(r);
    const tagint itag = tag[i];
    const int jnum = d_numneigh[i];
    const uint64_t *const mask_i = &d_mask3[(size_t) i * mask_words];
    const int nword = (jnum + 63) >> 6;

    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, jnum), [&](const int jj) {
      // neigh_2B_item
      const int j = d_neighbors(i,jj) & NEIGHMASK;
      const tagint jtag = tag[j];
      if (j == i) return;
      if (jtag <= itag) return;

      const KK_FLOAT distsq_ij = get_distsq(i,j);
      if (distsq_ij >= maxcut_2b_padded_sq) return;

      int typ_idxs[3];
      typ_idxs[0] = d_chimes_type[type[i]-1];
      typ_idxs[1] = d_chimes_type[type[j]-1];

      const int pair_idx = chimes_calculatorKK.c_atom_int_pair_map(typ_idxs[0]*natmtyps + typ_idxs[1]);
      const KK_FLOAT cutoff_ij = chimes_calculatorKK.c_chimes_2b_cutoff(pair_idx,1) + mb_skin;
      if (distsq_ij >= cutoff_ij*cutoff_ij) return;

      // ComputeNeigh3Body
      if (distsq_ij >= maxcut_3b_padded_sq) return;

      for (int w = 0; w < nword; w++) {
        uint64_t m = mask_i[w];

        if (w == nword - 1) {
          const int rem = jnum - (w << 6);
          if (rem < 64) m &= ((uint64_t) 1 << rem) - 1;
        }

        while (m) {
          const int kk = (w << 6) + Kokkos::Experimental::countr_zero_builtin(m);
          m &= m - 1;

          int k = d_neighbors(i,kk);
          k &= NEIGHMASK;
          const tagint ktag = tag[k];

          if ((k == i) || (k == j)) continue;
          if ((ktag < itag) || (ktag < jtag)) continue;

          const KK_FLOAT distsq_ik = get_distsq(i,k);
          const KK_FLOAT distsq_jk = get_distsq(j,k);

          if ((distsq_ij < maxcut_3b_padded_sq) && (distsq_ik < maxcut_3b_padded_sq) &&
              (distsq_jk < maxcut_3b_padded_sq)) {
            typ_idxs[2] = d_chimes_type[type[k]-1];

            const int type_idx = typ_idxs[0]*natmtyps*natmtyps + typ_idxs[1]*natmtyps + typ_idxs[2];
            const int tripidx = d_atom_int_trip_map[type_idx];
            if (tripidx < 0) continue;

            const KK_FLOAT cutoff_0 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,0),1) + skin;
            if (distsq_ij >= cutoff_0*cutoff_0) continue;
            const KK_FLOAT cutoff_1 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,1),1) + skin;
            if (distsq_ik >= cutoff_1*cutoff_1) continue;
            const KK_FLOAT cutoff_2 = d_chimes_3b_cutoff(tripidx,d_pair_int_trip_map(type_idx,2),1) + skin;
            if (distsq_jk >= cutoff_2*cutoff_2) continue;

            this->template eval_3body_global<NEIGHFLAG,EVFLAG>(i,j,k,ev);
          }
        }
      }
    });
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>,
                                               const team3b_member &team) const
{
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG>(TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>(), team, ev);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::eval_3body_global(const int i, const int j, const int k,
                                                     EV_FLOAT &ev) const
{
  // The Compute3Body kernel body, for one given triplet.
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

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
  for (int idx = 0; idx < 3; idx++) {
    force_3b[idx] = 0.0;
    force_3b[CHDIM+idx] = 0.0;
    force_3b[2*CHDIM+idx] = 0.0;
  }

  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_3B(dist_3b, dr_3b, typ_idxs_3b, force_3b, stensor, energy);

  for (int idx = 0; idx < 3; idx++) {
    a_f(i,idx) += force_3b[idx];
    a_f(j,idx) += force_3b[CHDIM+idx];
    a_f(k,idx) += force_3b[2*CHDIM+idx];
  }

  int atmidxlst[6][2];
  atmidxlst[0][0] = i;
  atmidxlst[0][1] = j;
  atmidxlst[1][0] = i;
  atmidxlst[1][1] = k;
  atmidxlst[2][0] = j;
  atmidxlst[2][1] = k;

  if (EVFLAG)
    ev_tally_mb<NEIGHFLAG>(3, 3, atmidxlst, energy, stensor, ev);
}

/* ---------------------------------------------------------------------- */

#ifndef CHIMES_T3B_LB_T
#define CHIMES_T3B_LB_T 256
#endif
#ifndef CHIMES_T3B_LB_B
#define CHIMES_T3B_LB_B 2
#endif

template<class DeviceType>
bool PairCHIMESKokkos<DeviceType>::team3b_usable(const bool before_masks) const
{
  if (host_flag || !team3b_mode || mb_exact) return false;

  const auto &ff = chimes_calculatorKK;

  // Per-pair 3-body cutoffs (so the ij/ik axes can be cached per neighbor),
  // the default evaluator configuration, and a cube width compute_3B handles.
  if (!ff.team3_ok) return false;
  if (ff.use_horner_3B || ff.use_slot_tables_3B) return false;
  if ((ff.dense3_dim < 2) || (ff.dense3_dim > ff.poly_orders[1] + 1) || (ff.dense3_dim > 9))
    return false;
  if (ff.natmtyps > 255) return false;

  // The masks are built for any model with a 3-body term, before the cluster
  // builds; the list build asks before building them.
  if (!before_masks && (!masks_3b || (mask_words <= 0))) return false;

  // The per-team scratch must hold the pair-type tables and at least one slot
  // (team3b_launch_order lowers the slot capacity to what fits).
  if (team3b_shmem(1, 1, 1) > (size_t) Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0))
    return false;

  return true;
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
size_t PairCHIMESKokkos<DeviceType>::team3b_shmem(const int cap, const int eatom,
                                                  const int vatom) const
{
  const int tsize = MIN(team3b_tsize, CHIMES_T3B_LB_T);
  const Team3BLayout L(cap, chimes_calculatorKK.natmtyps, (tsize + 63) / 64, eatom, vatom);
  return L.total + 16;
}

/* ----------------------------------------------------------------------
   parallel_for over this pair object.  With HIP the kernel reads the object
   from a slot of chimes_img, staged for this launch (see ChimesImageRing),
   and is launched with a functor holding the slot index only, so neither the
   host nor the other instance waits for the kernel launched before it.
   Measured on TATB, one MI300A GCD: the GPU idled 20-45 us before each
   kernel of a step with Kokkos' launches, 0-6 us with these; Loop time
   -2.3% at 24,576 atoms, -2.5% at 10,368.
------------------------------------------------------------------------- */

template<class DeviceType>
template<class Policy>
void PairCHIMESKokkos<DeviceType>::chimes_for(const char *name, const Policy &policy)
{
#if defined(KOKKOS_ENABLE_HIP)
  if constexpr (std::is_same_v<typename Policy::execution_space, Kokkos::HIP>) {
    if (img_mode) {
      static_assert(sizeof(PairCHIMESKokkos) <= CHIMES_IMG_BYTES,
                    "PairCHIMESKokkos is larger than an image slot");
      using Tag = typename Policy::work_tag;
      auto &ring = chimes_image_ring();
      const hipStream_t s = policy.space().hip_stream();
      int slot;
      {
        // the functor as Kokkos would copy it
        const PairCHIMESKokkos copy(*this);
        slot = ring.stage(&copy, sizeof(PairCHIMESKokkos), s);
      }
      if constexpr (Kokkos::is_team_handle_v<typename Policy::member_type>)
        Kokkos::parallel_for(name, policy, ChimesImageTeam<PairCHIMESKokkos,Tag>{slot});
      else
        Kokkos::parallel_for(name, policy, ChimesImageRange<PairCHIMESKokkos,Tag>{slot});
      ring.release(slot, s);
      return;
    }
  }
#endif
  Kokkos::parallel_for(name, policy, *this);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
void PairCHIMESKokkos<DeviceType>::team3b_launch(EV_FLOAT &ev_out)
{
  switch (chimes_calculatorKK.dense3_dim - 1) {
    case 1: team3b_launch_order<NEIGHFLAG,EVFLAG,1>(ev_out); break;
    case 2: team3b_launch_order<NEIGHFLAG,EVFLAG,2>(ev_out); break;
    case 3: team3b_launch_order<NEIGHFLAG,EVFLAG,3>(ev_out); break;
    case 4: team3b_launch_order<NEIGHFLAG,EVFLAG,4>(ev_out); break;
    case 5: team3b_launch_order<NEIGHFLAG,EVFLAG,5>(ev_out); break;
    case 6: team3b_launch_order<NEIGHFLAG,EVFLAG,6>(ev_out); break;
    case 7: team3b_launch_order<NEIGHFLAG,EVFLAG,7>(ev_out); break;
    case 8: team3b_launch_order<NEIGHFLAG,EVFLAG,8>(ev_out); break;
    default: error->all(FLERR,"Pair style chimesFF/kk: unsupported 3-body polynomial order");
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int ORDER>
void PairCHIMESKokkos<DeviceType>::team3b_launch_order(EV_FLOAT &ev_out)
{
  typedef typename DeviceType::execution_space exec_space;
  if constexpr (host_flag) {
    (void) ev_out;
  } else {
    const int nt = chimes_calculatorKK.natmtyps;
    const int tsize = MIN(team3b_tsize, CHIMES_T3B_LB_T);

    // Slot capacity: the largest slot count of the previous step plus 4, rounded up to a multiple of 4 -- team scratch,
    // and so how many teams fit on a CU, scales with it (on TATB the capacity
    // of 100 is what lets four teams share a CU's 64 KB).  An owner above the capacity is still
    // evaluated exactly, by the overflow pass, and raises the next step's.
    // No owner can have more slots than its neighbor list has entries, so
    // the overflow pass is only needed when the capacity is below that.
    const int maxrow = (int) d_neighbors.extent(1);
    // With single-precision arithmetic (KOKKOS_PREC mixed or single) a slot is
    // half the size, and a margin of one slot is what lets six teams share a
    // CU on TATB (four with the double-precision layout and its margin).
    const int seen = h_t3_maxns();
    const int margin = (sizeof(KK_FLOAT) == 4) ? 1 : 4;
    int cap = 128;
    if (seen > 0) cap = (sizeof(KK_FLOAT) == 4) ? seen + margin : ((seen + margin + 3) & ~3);
    t3_cap = MIN(MIN(cap, 1024), MAX(maxrow, 1));
    // (stage 2 keeps row segment indices, up to cap * natmtyps, in 16 bits)
    t3_cap = MIN(t3_cap, MAX(1, 65535 / MAX(nt, 1)));
    t3_nwave = (tsize + 63) / 64;
    t3_eatom = (EVFLAG && eflag_atom) ? 1 : 0;
    t3_vatom = (EVFLAG && vflag_atom) ? 1 : 0;

    // Stay within the scratch a team may request; owners with more slots than
    // the lowered capacity go through the overflow pass.
    const size_t shmem_max = Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0);
    while ((t3_cap > 1) && (team3b_shmem(t3_cap, t3_eatom, t3_vatom) > shmem_max)) t3_cap /= 2;

    const bool may_overflow = (t3_cap < maxrow);
    const int par = t3_parity;

    if (may_overflow && ((int) d_t3_over.extent(0) < inum))
      LAMMPS_NS::MemKK::realloc_kokkos(d_t3_over, "pair:t3_over", inum);

    // This parity's counters are cleared by the previous overflow pass; only
    // when there was none (or it ran for the other parity) clear them here.
    if (!t3_clean[par])
      Kokkos::deep_copy(t3_side ? *t3_space : exec_space(),
                        Kokkos::subview(d_t3_cnt, par, Kokkos::ALL), 0);

    const size_t shmem = team3b_shmem(t3_cap, t3_eatom, t3_vatom);

    // Stage 2 in the monomial basis and in the Chebyshev basis are separate
    // kernels: as one, every kernel would carry both evaluators, and the
    // larger body can exceed what the compiler inlines into the Kokkos launch
    // wrapper (it then becomes a called function with half the VGPRs).
    // The monomial kernel only on AMD GPUs: on an H100 it was slower than the
    // Chebyshev stage 2 (TATB, 1.340 vs 1.318 s), so CUDA keeps Chebyshev.
#if defined(LMP_CHIMES_AMD_WAVE64_ARCH)
    if ((ORDER <= 7) && t3_mono)
      team3b_launch_kernel<NEIGHFLAG,EVFLAG,ORDER,(ORDER <= 7)>(ev_out, tsize, shmem);
    else
#endif
      team3b_launch_kernel<NEIGHFLAG,EVFLAG,ORDER,false>(ev_out, tsize, shmem);

    t3_overflow = may_overflow;
    if (!t3_side) team3b_finish<NEIGHFLAG,EVFLAG>(ev_out);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
void PairCHIMESKokkos<DeviceType>::team3b_launch_kernel(EV_FLOAT &ev_out, const int tsize,
                                                        const size_t shmem)
{
  typedef typename DeviceType::execution_space exec_space;
  if constexpr (host_flag) {
    (void) ev_out; (void) tsize; (void) shmem;
  } else {
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    using Team3BBounds = Kokkos::LaunchBounds<CHIMES_T3B_LB_T,CHIMES_T3B_LB_B>;
#else
    using Team3BBounds = Kokkos::LaunchBounds<>;
#endif
    // Global energy only (the virial from fdotr, no per-atom tallies): the
    // EVFLAG == 2 kernel, one partial energy per owner, summed here.
    const bool eonly = EVFLAG && !eflag_atom && !vflag_either && (t3_nwave <= 7);

    if (eonly) {
      if ((int) d_t3_epart.extent(0) < inum)
        LAMMPS_NS::MemKK::realloc_kokkos(d_t3_epart, "pair:t3_epart", inum);
      Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam3B<NEIGHFLAG,2,ORDER,MONO>,Team3BBounds>
          policy(inum, tsize, 1);
      policy.set_scratch_size(0, Kokkos::PerTeam(shmem));
      chimes_for("Team3Body", policy);
      const auto l_epart = d_t3_epart;
      double esum = 0.0;
      Kokkos::parallel_reduce("Team3BodyEnergy", Kokkos::RangePolicy<DeviceType>(0, inum),
                              KOKKOS_LAMBDA(const int n, double &e) { e += l_epart(n); }, esum);
      ev_out.evdwl += esum;
    } else {
      if constexpr (EVFLAG) {
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>,Team3BBounds>
            policy(inum, tsize, 1);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem));
        Kokkos::parallel_reduce("Team3Body", policy, *this, ev_out);
      } else {
        // on the side instance when there is one (see compute_chunk())
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>,Team3BBounds>
            policy(t3_side ? *t3_space : exec_space(), inum, tsize, 1);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmem));
        chimes_for("Team3Body", policy);
      }
    }
  }
}

/* ----------------------------------------------------------------------
   After the team 3-body kernel: the overflow pass for the owners it could
   not hold, and the next step's slot capacity.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
void PairCHIMESKokkos<DeviceType>::team3b_finish(EV_FLOAT &ev_out)
{
  if constexpr (host_flag) {
    (void) ev_out;
  } else {
    const bool may_overflow = t3_overflow;
    const int par = t3_parity;

    if (may_overflow) {
      Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>>
          opolicy(MIN(inum, 1024), 64, 1);
      if constexpr (EVFLAG) {
        EV_FLOAT ev_over;
        Kokkos::parallel_reduce("Team3BodyOverflow", opolicy, *this, ev_over);
        ev_out += ev_over;
      } else {
        chimes_for("Team3BodyOverflow", opolicy);
      }
    }

    // The overflow pass clears the other parity's counters; without it this
    // parity's stay dirty and the other one's are untouched.
    t3_clean[par] = false;
    if (may_overflow) t3_clean[par^1] = true;

    // Largest slot count of this step, for the next step's capacity: copied
    // without waiting, and read only after the next step's list build, which
    // synchronizes with the device anyway.
    Kokkos::deep_copy(typename DeviceType::execution_space(), h_t3_maxns,
                      Kokkos::subview(d_t3_cnt, par, 1));

    t3_parity ^= 1;
  }
}

/* ----------------------------------------------------------------------
   Cluster ownership keys.  Each kernel evaluates a cluster from the atom of it
   that compares lowest by `tag`, and compares tags for nothing else, so any
   one-to-one key per atom ID selects the same clusters, each exactly once.
   The key here orders atoms first by ChIMES type, then by a scrambled ID:

   - The raw IDs of a replicated or lattice-built system grow with position,
     so across a subdomain face the side with the lower IDs owned every
     crossing cluster.  On TATB with a 1x2x2 grid that left rank 0 with 24%
     more pair-kernel time than rank 3 (2236 vs 1807 us/step), and every rank
     waited for it.  The scramble splits the crossing clusters evenly.
   - Letting the lowest type own its clusters makes the team kernels' owners
     more uniform: TATB pair kernels take 6% less time on one GPU (ChIMES type
     order C, H, N, O; reversed order gains 4%, a full scramble loses 7%).
   - The scramble permutes blocks of 512 consecutive IDs and keeps the order
     inside a block, so short-range ID order (molecules, lattice rows) is kept
     for systems where it is what makes the raw-ID owners efficient; a full
     scramble of the IDs gains another 0.8% on TATB but could lose that.

   IDs and ghost atoms change only on reneighboring, so the keys are rebuilt
   then.  They need the type bits free at the top of a tagint; with larger IDs
   every rank falls back to the raw IDs.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::order_keys()
{
  if (okey_built && (neighbor->ago != 0)) {
    if (okey_valid) tag = d_okey;
    return;
  }

  const int nall = atom->nlocal + atom->nghost;
  if ((int) d_okey.extent(0) < nall)
    d_okey = typename AT::t_tagint_1d(Kokkos::view_alloc("chimes:okey", Kokkos::WithoutInitializing), nall);

  using U = typename std::make_unsigned<tagint>::type;
  constexpr int B = 8 * (int) sizeof(tagint) - 1;      // value bits of a tagint
  constexpr int SH = 9;                                // 512 IDs per block
  int tb = 0;
  while ((1 << tb) < chimes_calculatorKK.natmtyps) tb++;
  const int w = B - tb;                                // bits left for the ID

  auto d_tag = atomKK->k_tag.view<DeviceType>();
  auto d_type = type;
  auto d_ctype = d_chimes_type;
  auto d_key = d_okey;
  tagint maxtag = 0;
  Kokkos::parallel_reduce("CHIMESOrderKeys", Kokkos::RangePolicy<typename DeviceType::execution_space>(0, nall),
    KOKKOS_LAMBDA(const int i, tagint &m) {
      // multiply / xor-shift / multiply / xor-shift: each a bijection on [0, 2^n)
      const int n = w - SH;
      const U mask = (((U) 1) << n) - 1;
      const U t = (U) d_tag(i);
      U b = t >> SH;
      b = (b * (U) 0x9E3779B97F4A7C15ULL) & mask;
      b ^= b >> (n / 2);
      b = (b * (U) 0xBF58476D1CE4E5B9ULL) & mask;
      b ^= b >> (n / 2 + 1);
      const int ct = d_ctype[d_type[i]-1];
      const U k = (((U) (ct > 0 ? ct : 0)) << w) | (b << SH) | (t & ((((U) 1) << SH) - 1));
      d_key(i) = (tagint) k;
      if (d_tag(i) > m) m = d_tag(i);
    }, Kokkos::Max<tagint>(maxtag));

  MPI_Allreduce(MPI_IN_PLACE, &maxtag, 1, MPI_LMP_TAGINT, MPI_MAX, world);
  okey_valid = ((w >= B) || (maxtag < (((tagint) 1) << w))) ? 1 : 0;
  okey_built = 1;
  if (okey_valid) tag = d_okey;
}

/* ----------------------------------------------------------------------
   general ev tally function for many-body models where per-atom assignments
   do not make sense. Expects newton_pair = 1.
 ------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::ev_tally_mb(int ninteractionatoms, int /*npairs*/,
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

#include "pair_chimes_team4b_kokkos_impl.h"

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class PairCHIMESKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairCHIMESKokkos<LMPHostType>;
#endif
}

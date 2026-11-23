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

#ifdef PAIR_CLASS
// clang-format off
PairStyle(chimesFF/kk,PairCHIMESKokkos<LMPDeviceType>);
PairStyle(chimesFF/kk/device,PairCHIMESKokkos<LMPDeviceType>);
PairStyle(chimesFF/kk/host,PairCHIMESKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_PAIR_CHIMES_KOKKOS_H
#define LMP_PAIR_CHIMES_KOKKOS_H

#include "chimesFF_kokkos.h"
#include "pair_chimes.h"

#include <cstdint>
#include <vector>

// The AMD GPU fast paths (wave ballots and shuffles in the cluster reductions
// and the team-kernel prefix sums) assume 64-lane waves.  Enable them only in
// device code for a wave64 architecture; RDNA GPUs (wave32) and all other
// backends take the portable Kokkos team-scan code.
// LMP_CHIMES_AMD_WAVE64_ARCH is also visible to host code, for choosing a path.
#if defined(KOKKOS_ENABLE_HIP) &&                                                \
    (defined(KOKKOS_ARCH_AMD_GFX906) || defined(KOKKOS_ARCH_AMD_GFX908) ||       \
     defined(KOKKOS_ARCH_AMD_GFX90A) || defined(KOKKOS_ARCH_AMD_GFX940) ||       \
     defined(KOKKOS_ARCH_AMD_GFX942) || defined(KOKKOS_ARCH_AMD_GFX942_APU) ||   \
     defined(KOKKOS_ARCH_AMD_GFX950))
#define LMP_CHIMES_AMD_WAVE64_ARCH 1
#if defined(__HIP_DEVICE_COMPILE__)
#define LMP_CHIMES_AMD_WAVE64 1
#endif
#endif

// Stage 2 of the team 3-body kernel needs only shuffles inside a 4-lane group
// (quad xor and broadcast) and a scan of 32 bucket counts, which both the
// wave64 AMD fast paths and CUDA warp shuffles provide.
#if defined(LMP_CHIMES_AMD_WAVE64) || (defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__))
#define LMP_CHIMES_S2 1
#endif

namespace LAMMPS_NS {

struct PairCHIMEST4Layout;    // shared-memory layout of the 4-body owner-team kernel

template<class DeviceType>
class PairCHIMESKokkos : public PairCHIMES
{
 public:
  // Counters of the cluster-list builds (d_mer_cnt), and the 3-mer builds:
  // the 3-mers with the 4-body seeds among them, the seeds alone, and both
  // with pair style chimesFF's selection.
  enum { MB_CNT_3 = 0, MB_CNT_SEED, MB_CNT_4, MB_CNT_N };
  enum { MB_3B_NONE = 0, MB_3B_FULL, MB_3B_SEEDS, MB_3B_EXACT };

  struct TagPairCHIMESZero{};

  struct TagPairCHIMESComputeNeigh3Body{};

  // The 4-body seed list alone: the 3-mers of ComputeNeigh3Body whose three
  // distances are all inside the 4-body cutoff.  Used when the team 3-body
  // kernel, which needs no triplet list, is active.
  struct TagPairCHIMESComputeNeigh3Body4B{};

  struct TagPairCHIMESComputeNeigh4Body{};

  // The 3-mers and the 4-body seed list with pair style chimesFF's cluster
  // selection, for the models and boxes where the builds above would select
  // other clusters (see check_cluster_rules()).
  struct TagPairCHIMESComputeNeighExact{};

  // Mark, for each owned atom, which entries of its neighbor list are inside the
  // 4-body cutoff.  The fourth-atom loop in ComputeNeigh4Body tests exactly that
  // before anything else, and the test depends only on the pair (i,l) -- so every
  // 3-mer of atom i repeats it.  Measured on TATB: 362M such tests per step of
  // which only 4.5M are distinct, a 80x redundancy, and they reject 81% of all
  // candidates.  Precomputing them into one bit each turns the inner loop's first
  // filter into a word load.
  struct TagPairCHIMESBuildMasks{};
  struct TagPairCHIMESBuildMasksWave{};

  // Group the 4-mer list by cluster type before evaluating it, so the lanes of a
  // wave mostly share one coefficient range.
  //
  // The 4-body polynomial reads the permutation-baked coefficients through
  // c_perm4_beg(type_idx); in build order a 64-lane wave spans 12.6 distinct
  // types on average (measured on TATB), so those reads scatter across as many
  // ranges.  A counting sort over the packed type index is cheap -- natmtyps^4
  // keys, 256 for a 4-element model -- and makes a wave almost always one type.
  //
  // Worth 36% of Compute4Body, measured by reordering the list on the host before
  // writing the device version.  Bitwise identical: the 4-body force scatter
  // already sums per atom before it touches f, so the order clusters are visited
  // in does not change any summation order.

  // Both passes are team kernels with a per-team histogram in shared memory, so
  // the natmtyps^4 global counters see one atomic per (team, key) instead of one
  // per cluster.  A flat version of this was measured first and was catastrophic:
  // 10M atomics over 256 addresses cost 2343 ms against the 502 ms of Compute4Body
  // time the grouping saves.  Same lesson as the 4-mer build's run reservation.

  template<int WIDTH> struct TagPairCHIMESSortHist{};    // per-team histogram
  template<int WIDTH> struct TagPairCHIMESSortScatter{};  // place each cluster

  template<int NEIGHFLAG>
  struct TagPairCHIMESCompute1Body{};

  template<int NEIGHFLAG, int EVFLAG>
  struct TagPairCHIMESCompute2Body{};

  template<int NEIGHFLAG, int EVFLAG>
  struct TagPairCHIMESCompute3Body{};

  template<int NEIGHFLAG, int EVFLAG>
  struct TagPairCHIMESCompute4Body{};

  // Owner-atom team kernel for the 4-body term: one team per owned atom builds
  // that atom's quadruplets itself from the neighbor masks, keeps every pair
  // basis it needs in shared memory, accumulates forces there and flushes once.
  // Replaces ComputeNeigh4Body, the 4-mer sort and Compute4Body.  Owners that do
  // not fit the shared-memory layout are flagged and evaluated by the Direct
  // kernel, which walks the same predicates as the flat build and calls
  // compute_4B.  CHIMES_TEAM4B=0 selects the flat path.
  template<int NEIGHFLAG, int EVFLAG, int TIER>
  struct TagPairCHIMESTeam4B{};

  template<int NEIGHFLAG, int EVFLAG>
  struct TagPairCHIMESTeam4BDirect{};

  // Owner-atom team 3-body kernel: one team per owned atom i enumerates i's
  // triplets from its own neighbor list, keeps the neighbors' geometry, their
  // ij/ik Chebyshev axes and their force accumulators in team scratch, and
  // writes each neighbor's force once.  ORDER is the polynomial order of the
  // dense cube (dense3_dim-1), fixed per kernel so one evaluator is compiled in;
  // MONO selects the monomial-basis stage 2 (t3_mono) the same way.
  template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
  struct TagPairCHIMESTeam3B{};

  // The owners whose neighbor set does not fit the team kernel's slot capacity,
  // evaluated with the per-triplet code and global atomics.
  template<int NEIGHFLAG, int EVFLAG>
  struct TagPairCHIMESTeam3BOverflow{};

  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef EV_FLOAT value_type;

  // True when this instantiation executes on the host.  The host has the
  // batched, type-grouped chimesFF evaluators, a cluster build that works in
  // squared distances, and no limit on the polynomial order, so it takes an
  // entirely different code path from the device kernels below.

  static constexpr int host_flag = (ExecutionSpaceFromDevice<DeviceType>::space == LAMMPS_NS::HostKK);

  PairCHIMESKokkos(class LAMMPS *);
  ~PairCHIMESKokkos() override;
  void init_style() override;
  void coeff(int narg, char **arg) override;
  void allocate() override;
  void compute(int eflag, int vflag) override;
  void setup_neighlist_ptrs() override;

  // Device cluster-list path, chunked over the owned atoms (see compute()):
  // mb_setup() decides once per step which lists are needed and builds the
  // neighbor masks, mb_build_chunk() builds the lists of one chunk of owned
  // atoms, and compute_chunk() evaluates them.

  void mb_setup();
  int mb_build_chunk(int ilo, int n);
  int mb_chunk_atoms() const;
  int mb_chunk_limit(int n, bigint n2, bigint n3, bigint ns, bigint n4);
  void compute_chunk(EV_FLOAT &ev, bool last);

  // Host path: the batched chimesFF evaluators, driven over chunks of the
  // type-sorted cluster lists so the work threads.

  void compute_host(int eflag, int vflag);
  void host_setup_chunks();

  // Threaded cluster build and the threaded counting sort that groups the
  // result by cluster type.

  int host_build_mb_neighlists(int ilo, int n);
  int host_chunk_atoms() const;
  void host_build_chunk(const int chunk) const;
  void host_concat_chunk(const int chunk) const;

  template<int WIDTH>
  void host_sort_mers(std::vector<int> &mers, int nmers, std::vector<int> &mer_type);

  template<int WIDTH>
  void host_sort_count(const int chunk) const;

  template<int WIDTH>
  void host_sort_scatter(const int chunk) const;

  template<int NEIGHFLAG>
  void host_launch(EV_FLOAT &ev, bool do2b, bool domb);

  template<int NEIGHFLAG>
  void host_2body_chunk(const int chunk, EV_FLOAT &ev) const;

  template<int NEIGHFLAG>
  void host_3body_chunk(const int chunk, EV_FLOAT &ev) const;

  template<int NEIGHFLAG>
  void host_4body_chunk(const int chunk, EV_FLOAT &ev) const;

  template<class EAtomAccess, class VAtomAccess>
  void host_tally(int ninteractionatoms, const int *atmlist, double evdwl,
                  const double *stress, EV_FLOAT &ev, const EAtomAccess &a_eatom,
                  const VAtomAccess &a_vatom) const;

  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairCHIMESZero, const int&) const;

  KOKKOS_INLINE_FUNCTION
  void neigh_2B_item(const int& ii, int& offset, const bool& final) const;

  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairCHIMESComputeNeigh3Body, const int&) const;

  KOKKOS_INLINE_FUNCTION
  void operator()(TagPairCHIMESComputeNeigh3Body4B,
                  const typename Kokkos::TeamPolicy<DeviceType>::member_type &team) const;

  // The 3-mers seeded by the 2-mer candidate (i,j) that are 4-body seeds.
  KOKKOS_INLINE_FUNCTION
  void seed_4b_item(const int i, const int j) const;

  KOKKOS_INLINE_FUNCTION
  void flush_3mers(const int i, const int j, const int *kbuf, const int nbuf,
                   const int *kbuf_4b, const int nbuf_4b) const;

  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESComputeNeigh4Body,const int& ii) const;

  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESComputeNeighExact,
                   const typename Kokkos::TeamPolicy<DeviceType>::member_type &team) const;

  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESBuildMasks,const int& ii) const;

  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESBuildMasksWave,
                   const typename Kokkos::TeamPolicy<DeviceType>::member_type &team) const;

  void build_neigh_masks();

  template<int WIDTH>
  using sort_hist_policy = Kokkos::TeamPolicy<DeviceType,TagPairCHIMESSortHist<WIDTH>>;
  template<int WIDTH>
  using sort_scat_policy = Kokkos::TeamPolicy<DeviceType,TagPairCHIMESSortScatter<WIDTH>>;

  template<int WIDTH>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESSortHist<WIDTH>,
                   const typename sort_hist_policy<WIDTH>::member_type& team) const;

  template<int WIDTH>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESSortScatter<WIDTH>,
                   const typename sort_scat_policy<WIDTH>::member_type& team) const;

  // Packed atom-type index of one cluster, the key both the sort and the
  // polynomial use.  WIDTH is 3 for a triplet, 4 for a quadruplet.
  template<int WIDTH>
  KOKKOS_INLINE_FUNCTION
  int type_key(const int q) const;

  // Group a cluster list by type.  Called for the 3-mer and 4-mer lists.
  template<int WIDTH>
  void sort_mers_by_type(int nmers);

  template<int NEIGHFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute1Body<NEIGHFLAG>,const int& ii, EV_FLOAT&) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute2Body<NEIGHFLAG,EVFLAG>,const int& ii) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute2Body<NEIGHFLAG,EVFLAG>,const int& ii, EV_FLOAT&) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute3Body<NEIGHFLAG,EVFLAG>,const int& ii) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute3Body<NEIGHFLAG,EVFLAG>,const int& ii, EV_FLOAT&) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute4Body<NEIGHFLAG,EVFLAG>,const int& ii) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESCompute4Body<NEIGHFLAG,EVFLAG>,const int& ii, EV_FLOAT&) const;

  typedef typename Kokkos::TeamPolicy<DeviceType>::member_type t4_member_type;

  template<int NEIGHFLAG, int EVFLAG, int TIER>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam4B<NEIGHFLAG,EVFLAG,TIER>, const t4_member_type &team) const;

  template<int NEIGHFLAG, int EVFLAG, int TIER>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam4B<NEIGHFLAG,EVFLAG,TIER>, const t4_member_type &team,
                   EV_FLOAT &ev) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam4BDirect<NEIGHFLAG,EVFLAG>, const int &ii) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam4BDirect<NEIGHFLAG,EVFLAG>, const int &ii,
                   EV_FLOAT &ev) const;

  template<int NEIGHFLAG, int EVFLAG, int TIER>
  KOKKOS_INLINE_FUNCTION
  void team4b_run(const t4_member_type &team, EV_FLOAT &ev) const;

  template<int NEIGHFLAG, int EVFLAG, int TIER>
  KOKKOS_INLINE_FUNCTION
  void team4b_owner(const t4_member_type &team, EV_FLOAT &ev, const int i, char *const shm,
                    const PairCHIMEST4Layout &lay) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void team4b_quad(const int i, const int j, const int k, const int l, EV_FLOAT &ev) const;

  // Host side of the team path: per-step switch, layout and launches.
  void team4b_select();
  template<int NEIGHFLAG>
  void team4b_compute(EV_FLOAT &ev);

  // ---- owner-atom team 3-body path ----

  using team3b_member = typename Kokkos::TeamPolicy<DeviceType>::member_type;

  template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>, const team3b_member &team,
                   EV_FLOAT &ev) const;

  template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam3B<NEIGHFLAG,EVFLAG,ORDER,MONO>, const team3b_member &team) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>, const team3b_member &team,
                   EV_FLOAT &ev) const;

  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void operator() (TagPairCHIMESTeam3BOverflow<NEIGHFLAG,EVFLAG>, const team3b_member &team) const;

  // One triplet through compute_3B with global force atomics: the body of the
  // Compute3Body kernel, for the overflow owners.
  template<int NEIGHFLAG, int EVFLAG>
  KOKKOS_INLINE_FUNCTION
  void eval_3body_global(const int i, const int j, const int k, EV_FLOAT &ev) const;

  // Exclusive prefix sum of a 0/1 flag over the team, with the team total.
  KOKKOS_INLINE_FUNCTION
  static int team3b_flag_scan(const team3b_member &team, int *s_wsum, const int flag, int &total);

  bool team3b_usable(bool before_masks = false) const;
  size_t team3b_shmem(int cap, int eatom, int vatom) const;
  template<int NEIGHFLAG, int EVFLAG> void team3b_launch(EV_FLOAT &ev);
  template<int NEIGHFLAG, int EVFLAG, int ORDER> void team3b_launch_order(EV_FLOAT &ev);
  template<int NEIGHFLAG, int EVFLAG, int ORDER, bool MONO>
  void team3b_launch_kernel(EV_FLOAT &ev, int tsize, size_t shmem);
  template<int NEIGHFLAG, int EVFLAG> void team3b_finish(EV_FLOAT &ev);
  template<class Policy> void chimes_for(const char *name, const Policy &policy);   // see .cpp
  // Public because it launches a KOKKOS_LAMBDA: CUDA does not allow an extended
  // __host__ __device__ lambda inside a private or protected member function.
  void order_keys();

  // Team scratch layout, shared by the host (sizing) and the kernel (carving).
  // Byte offsets, each array 16-byte aligned.
  struct Team3BLayout {
    size_t geo, ax, fc, F, E, V, tab, Fi, idx, info, tg, tmp, rmask, pre, seg, tabi, cnt, wsum,
      total;

    KOKKOS_INLINE_FUNCTION
    static size_t pad(size_t b) { return (b + 15) & ~((size_t) 15); }

    KOKKOS_INLINE_FUNCTION
    Team3BLayout(const int cap, const int nt, const int nwave, const int eatom, const int vatom)
    {
      size_t o = 0;
      geo  = o; o += pad(sizeof(KK_FLOAT) * 4 * cap);   // x, y, z, r
      ax   = o; o += pad(sizeof(KK_FLOAT) * 2 * cap);   // axis x, dx_dr (damping recomputed)
      fc   = o; o += pad(sizeof(KK_FLOAT) * 2 * cap);   // fcut, fcutderiv
      F    = o; o += pad(sizeof(KK_FLOAT) * 3 * cap);   // force
      E    = o; o += pad(sizeof(KK_FLOAT) * (eatom ? cap : 0));
      V    = o; o += pad(sizeof(KK_FLOAT) * 6 * (vatom ? cap : 0));
      tab  = o; o += pad(sizeof(KK_FLOAT) * team3b_tabw * nt * nt);   // per type pair, see the kernel
      Fi   = o; o += pad(sizeof(KK_FLOAT) * 10);
      idx  = o; o += pad(sizeof(int) * cap);
      info = o; o += pad(sizeof(int) * cap);
      // The tags are dead after the candidate masks, before stage 2 sorts the
      // row segments (64 bucket counters, then 16-bit segment indices), so
      // the two share their space.
      tg   = o;
      seg  = o; o += pad(MAX(sizeof(tagint) * cap, sizeof(int) * 64 + sizeof(uint16_t) * cap * nt));
      // The neighbor-order gather (2 ints per slot) and the per-wave 2-body
      // pair queues (128 ints per wave) are dead once the slot records are
      // built, before the candidate masks and prefix are, so they share
      // that space.
      tmp  = o;
      const size_t nmask = (size_t) cap * ((cap + 31) / 32);
      size_t npre = (size_t) cap * nt + 1;
      const size_t ngather = 2 * (size_t) cap + 128 * (size_t) nwave;
      if (nmask + npre < ngather) npre = ngather - nmask;
      rmask = o; o += pad(sizeof(uint32_t) * nmask);                      // candidate k bits per j
      pre  = o; o += pad(sizeof(int) * npre);                             // triplet prefix per row segment
      tabi = o; o += pad(sizeof(int) * nt * nt);
      cnt  = o; o += pad(sizeof(int) * 2 * nt);
      wsum = o; o += pad(sizeof(int) * 2 * nwave);
      total = o;
    }
  };

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT get_dist(int i, int j, KK_FLOAT* dr) const;

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT get_dist(int i, int j) const;

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT get_distsq(int i, int j) const;

 private:
  int neighflag;
  int inum;
  int max_2mers, max_3mers, max_4mers;
  int size_2mers, size_3mers, size_4mers;
  int size_3mers_4b;          // 3-mers that are also within the 4-body cutoffs
  int max_3mers_4b = 1;       // capacity of that list when it is built alone
  int seed4b_cap = 0;         // capacity the 4-body seed build is bounded by

  KK_FLOAT maxcut_3b_padded, maxcut_4b_padded, mb_skin;
  KK_FLOAT maxcut_2b_padded_sq, maxcut_3b_padded_sq, maxcut_4b_padded_sq;

  // Host path state.  The cluster lists are the base class's type-sorted flat
  // arrays; each work item takes one contiguous chunk of them and runs the
  // batched evaluator over it, so a batch only ever breaks at a chunk edge.

  int host_nchunk_2b, host_nchunk_3b, host_nchunk_4b;

  // Per-chunk scratch, allocated once per run rather than per launch: the
  // batch objects own heap buffers, and the 2-body path stages one partial
  // lane group per chemical-pair key.

  std::vector<chimes3BBatch> host_batch3;
  std::vector<chimes4BBatch> host_batch4;

  std::vector<int> host_b2_cnt;
  std::vector<int> host_b2_i, host_b2_j;
  std::vector<double> host_b2_dist, host_b2_dr;

  // Cache-line-padded per-chunk strides for the staging above (see
  // host_setup_chunks).

  size_t host_b2_cnt_stride, host_b2_stride;

  // Neighbor list in the form the shared CPU loops expect.  d_neighbors is one
  // padded 2d block, so a row is already contiguous whenever its inner stride
  // is one; when it is not, the rows are compacted into host_neigh_buf.

  std::vector<int *> host_firstneigh;
  std::vector<int> host_neigh_buf;

  // Threaded build state: one scratch and one output buffer per work item,
  // plus the (block, key) offset table the threaded counting sort walks.

  int host_nchunk_build, host_nchunk_sort;

  // The owned atoms (ilist positions host_ilo on) the cluster lists hold.
  // Lists of all owned atoms are kept between reneighborings (host_lists_all);
  // past the chunk size, the lists are built and evaluated a chunk at a time
  // on every step.  host_rate is the list memory per atom of the last build.
  int host_ilo = 0, host_n = 0, host_lists_all = 0;
  double host_rate = 0.0;

  MBContext mb_ctx;

  std::vector<MBScratch> host_mb_scratch;
  std::vector<std::vector<int>> host_out3, host_out4;
  std::vector<size_t> host_out3_off, host_out4_off;

  std::vector<int> host_sort_hist, host_sort_key, host_sort_scratch;
  std::vector<int> *sort_mers, *sort_type;
  int sort_nmers, sort_nkey;

  int eflag, vflag;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d_randomread d_ilist;
  typename AT::t_int_1d_randomread d_numneigh;

  DAT::ttransform_kkacc_1d k_eatom;
  DAT::ttransform_kkacc_1d_6 k_vatom;
  typename AT::t_kkacc_1d d_eatom;
  typename AT::t_kkacc_1d_6 d_vatom;

  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_kkacc_1d_3 f;
  typename AT::t_tagint_1d tag;
  typename AT::t_int_1d_randomread type;

  // Cluster ownership keys (see order_keys()).  The kernels use `tag` only to
  // order atoms, so on the device it points at d_okey unless okey_mode is 0.
  typename AT::t_tagint_1d d_okey;
  int okey_mode = 1;            // CHIMES_OKEY: 0 = order atoms by their raw IDs
  int okey_valid = 0, okey_built = 0;

  // Cluster selection (see check_cluster_rules()).  okey_ok: the model's
  // energies do not depend on the order of a cluster's atoms, so the ownership
  // keys may reorder them.  mb_exact_model: the cutoffs of the model are not
  // nested as the 2-mer-seeded builds need.  mb_exact: this step builds the
  // clusters with chimesFF's selection (the model, or a box small enough for a
  // cluster to hold two images of one atom), and the team kernels stand aside.
  int okey_ok = 1;
  int mb_exact_model = 0, mb_exact = 0, mb_rules_logged = 0;
  void check_cluster_rules();
  bool mb_images_in_cutoff(double &cut, double &width) const;

  typename AT::t_int_1d d_chimes_type;

  typename AT::t_int_1d_2 d_neighborlist_2mers;
  typename AT::t_int_1d_3 d_neighborlist_3mers;

  // Subset of d_neighborlist_3mers whose three pair distances are all inside the
  // 4-body cutoff.  The 4-body cutoff is smaller than the 3-body one, so most
  // 3-mers cannot seed a 4-mer; selecting them while building the 3-mer list
  // (where those distances are already in hand) saves launching a thread per
  // 3-mer in ComputeNeigh4Body only to reject it.
  typename AT::t_int_1d_3 d_neighborlist_3mers_4b;
  typename AT::t_int_1d_4 d_neighborlist_4mers;

  // Scratch for the type-grouping counting sort (see TagPairCHIMESSort4Key).
  // d_sort4_hist is the running histogram / prefix sum over the natmtyps^4 keys,
  // d_sort4_key the per-4-mer key, and d_sort4_dst the reordered list the sort
  // writes before it is swapped in.

  // Per-atom bitmaps over that atom's neighbor list: bit p set iff neighbor p is
  // within the padded 3- or 4-body cutoff of that atom.  mask_words 64-bit words
  // per atom each.  Both are filled from one pass over the neighbor list, since
  // the two tests share the squared distance.
  Kokkos::View<uint64_t*,DeviceType> d_mask3;
  Kokkos::View<uint64_t*,DeviceType> d_mask4;
  int mask_words = 0;
  bool masks_3b = false, masks_4b = false;

  typename AT::t_int_1d d_sort_key;
  typename AT::t_int_1d d_sort_hist;
  typename AT::t_int_1d d_sort_base;     // [team][key] start offsets
  typename AT::t_int_1d_3 d_sort3_dst;
  typename AT::t_int_1d_4 d_sort4_dst;
  int dsort_nkey = 0;
  int dsort_chunk = 0;
  int dsort_nmers = 0;

  // Cluster counters of the list builds (MB_CNT_*), 64-bit so that a chunk
  // whose lists would exceed 32-bit indices is caught instead of wrapping, and
  // their host copy.
  Kokkos::View<unsigned long long*,DeviceType> d_mer_cnt;
  typename Kokkos::View<unsigned long long*,DeviceType>::host_mirror_type h_mer_cnt;

  // Chunking of the cluster-list path (see compute()).  The 2/3/4-mer lists
  // are built and evaluated for one chunk of owned atoms at a time, from
  // ilist position chunk_offset on.  With chunksize 0 (auto) the chunk is sized to
  // keep the lists within chunk_budget bytes, from the cluster counts per atom
  // of the chunk before (chunk_auto); chunk_cap lowers a chunk that the
  // 32-bit list indices cannot hold.  mb_rate lets a list grow ahead of a
  // larger chunk rather than after a build that overflowed it.  The tot_*
  // counts sum the chunks of a step, for the debug output of the team
  // kernels.
  int chunk_offset = 0;
  int chunk_auto = 0, chunk_cap = 0, chunk_logged = 0;
  double chunk_budget = 0.0;
  double mb_rate[4] = {0.0, 0.0, 0.0, 0.0};   // 2-mers, 3-mers, seeds, 4-mers per atom, last chunk
  bigint tot_3mers = 0, tot_3mers_4b = 0, tot_4mers = 0;

  // Which lists the step builds (mb_setup()): the 2-mer list, which 3-mer
  // build (MB_3B_*), and the 4-mer list.
  int mb_2mers = 0, mb_3b = 0, mb_4mers = 0;

  // Team path state (see TagPairCHIMESTeam4B).  t4_on is decided once per step
  // by team4b_select, before the cluster build.  Per tier: t4_ecap slot+pair
  // entries and t4_tsize threads per team; t4_qcap queued quadruplets.
  // d_t4_list holds four lists of t4_nlist owners (tier 1, tier 2, Direct, the
  // middle tier, which is tier index 3),
  // d_t4_stat their counters, d_t4_gent tier 2's tables in global memory,
  // d_t4_epart each owner's energy on energy-only steps (index: atom),
  // d_t4_bng the coefficient groups per queued unit (index: owner type, bucket).
  int team4b_mode = -1;                         // CHIMES_TEAM4B, -1 until read
  int team4b_debug = 0;                         // CHIMES_TEAM4B_DEBUG
  bool t4_on = false;
  int t4_ecap[4] = {0, 0, 0, 0};                // t4_ecap[3] 0: no middle tier
  int t4_tsize[4] = {0, 0, 0, 0};
  int t4_qcap = 0, t4_split = 0, t4_nlist = 0, t4_nsdirect = 64;
  int t4_ecap0_ev = 0;                          // tier 0 entries, energy/virial variant
  int t4_hoist = 1, t4_unit = 3;                // seed-hoisted evaluation, quads per unit
  int t4_lanes = 4;                             // most lanes sharing one unit
  Kokkos::View<int*,DeviceType> d_t4_list;
  Kokkos::View<int*,DeviceType> d_t4_stat;
  Kokkos::View<unsigned long long,DeviceType> d_t4_nquad;    // debug: quadruplets evaluated
  Kokkos::View<KK_FLOAT*,DeviceType> d_t4_gent;
  Kokkos::View<KK_ACC_FLOAT*,DeviceType> d_t4_epart;
  Kokkos::View<int*,DeviceType> d_t4_bng;
  const int *t4_bng_of = nullptr;               // the d_t4_hbeg table d_t4_bng was made from

  // Owner-atom team 3-body path.  team3b_mode is CHIMES_TEAM3B (default 1; 0 = the
  // triplet-list path); the rest is per-launch state the kernel reads.
  int team3b_mode = 1;
  static constexpr int team3b_tsize = 128;      // team size, a multiple of 64
  // per (type_j, type_k) of the Team3B type table: the build cutoff squared, the
  // jk outer and inner cutoffs, the Morse parameter, then team3_jk_consts
  static constexpr int team3b_tabw = 9;
  int t3_cap = 0, t3_nwave = 0, t3_eatom = 0, t3_vatom = 0, t3_parity = 0;
  int t3_mono = 0;                              // stage 2 in the monomial basis (dense3_mono2)
  int t3_do2b = 0;              // the team kernel also evaluates the 2-body term
  int t3_team = 0;              // this step evaluates the 3-body term with the team kernel
  bool t3_clean[2];
  bool t3_overflow = false;     // this step's team kernel may leave owners to the overflow pass

  // Kernel launches (see chimes_for()).  img_mode is CHIMES_IMAGES (default 1):
  // launch from the pair style's own constant-memory images.  With them
  // (conc_mode) the team 3-body kernel of a plain step runs on t3_space, an
  // execution space instance of its own, beside the team 4-body kernels on the
  // default one (see compute_chunk()); t3_side says whether this step's does.
  int img_mode = 0;
  int conc_mode = 0;
  bool t3_side = false;
  typename DeviceType::execution_space *t3_space = nullptr;
  typename AT::t_int_1d d_t3_over;              // owners that did not fit
  Kokkos::View<double*,DeviceType> d_t3_epart;  // per-owner energy, energy-only steps

  // Per-step counters, double buffered by step parity so that no launch is
  // needed to clear them: [parity][0] owners that did not fit, [parity][1]
  // largest slot count seen.  The overflow pass of one step clears the other
  // parity's pair for the next step.  The largest slot count is copied to
  // pinned host memory without a sync and sizes the next step's capacity.
  Kokkos::View<int[2][2],DeviceType> d_t3_cnt;
  Kokkos::View<int,Kokkos::SharedHostPinnedSpace> h_t3_maxns;

  chimesFFKokkos<DeviceType> chimes_calculatorKK; // chimesFF instance

  int need_dup;

  using KKDeviceType = typename KKDevice<DeviceType>::value;

  template<typename DataType, typename Layout>
  using DupScatterView = KKScatterView<DataType, Layout, KKDeviceType, KKScatterSum, KKScatterDuplicated>;

  template<typename DataType, typename Layout>
  using NonDupScatterView = KKScatterView<DataType, Layout, KKDeviceType, KKScatterSum, KKScatterNonDuplicated>;

  DupScatterView<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout> dup_f;
  DupScatterView<KK_ACC_FLOAT*, typename DAT::t_kkacc_1d::array_layout> dup_eatom;
  DupScatterView<KK_ACC_FLOAT*[6], typename DAT::t_kkacc_1d_6::array_layout> dup_vatom;

  NonDupScatterView<KK_ACC_FLOAT*[3], typename DAT::t_kkacc_1d_3::array_layout> ndup_f;
  NonDupScatterView<KK_ACC_FLOAT*, typename DAT::t_kkacc_1d::array_layout> ndup_eatom;
  NonDupScatterView<KK_ACC_FLOAT*[6], typename DAT::t_kkacc_1d_6::array_layout> ndup_vatom;

  friend void pair_virial_fdotr_compute<PairCHIMESKokkos>(PairCHIMESKokkos*);

  template<int NEIGHFLAG>
  KOKKOS_INLINE_FUNCTION
  void ev_tally_mb(int ninteractionatoms, int npairs,
                   int atmpairidxlst[6][2],
                   KK_FLOAT, KK_FLOAT[6],
                   EV_FLOAT &ev) const;

};

// Host cluster kernels.  These hold a pointer rather than a copy of the pair
// style: Kokkos copies the functor into every launch, and the style owns the
// coefficient tables and the cluster lists, which run to tens of megabytes.
// They are host-only, so the pointer is always dereferenceable.

// Host build kernels.  WHICH selects the stage, WIDTH the cluster size for the
// two sort stages; both are compile-time so the per-cluster copy unrolls.

template <class DeviceType, int WHICH, int WIDTH>
struct PairCHIMESHostBuildFunctor {
  typedef DeviceType execution_space;

  PairCHIMESKokkos<DeviceType> *p;

  PairCHIMESHostBuildFunctor(PairCHIMESKokkos<DeviceType> *p_in) : p(p_in) {}

  void operator()(const int &chunk) const
  {
    if (WHICH == 0)
      p->host_build_chunk(chunk);
    else if (WHICH == 1)
      p->template host_sort_count<WIDTH>(chunk);
    else if (WHICH == 2)
      p->template host_sort_scatter<WIDTH>(chunk);
    else
      p->host_concat_chunk(chunk);
  }
};

template <class DeviceType, int NBODY, int NEIGHFLAG>
struct PairCHIMESHostClusterFunctor {
  typedef DeviceType execution_space;
  typedef EV_FLOAT value_type;

  PairCHIMESKokkos<DeviceType> *p;

  PairCHIMESHostClusterFunctor(PairCHIMESKokkos<DeviceType> *p_in) : p(p_in) {}

  void operator()(const int &chunk, EV_FLOAT &ev) const
  {
    if (NBODY == 2)
      p->template host_2body_chunk<NEIGHFLAG>(chunk, ev);
    else if (NBODY == 3)
      p->template host_3body_chunk<NEIGHFLAG>(chunk, ev);
    else
      p->template host_4body_chunk<NEIGHFLAG>(chunk, ev);
  }
};

template <class DeviceType>
struct PairCHIMESComputeNeigh2BodyFunctor  {
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef int value_type;
  PairCHIMESKokkos<DeviceType> c;
  PairCHIMESComputeNeigh2BodyFunctor(PairCHIMESKokkos<DeviceType>* c_ptr):c(*c_ptr) {};

  KOKKOS_INLINE_FUNCTION
  void operator()(const int &ii, int &offset, const bool &final) const {
    c.neigh_2B_item(ii,offset,final);
  }
};

}    // namespace LAMMPS_NS

#endif
#endif

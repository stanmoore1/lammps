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
   Owner-atom team kernel for the ChIMES 4-body term (KOKKOS device path).
   Included by pair_chimes_kokkos.cpp; not a stand-alone header.

   The flat path builds every quadruplet into a global list (ComputeNeigh4Body),
   sorts it by type and evaluates one quadruplet per thread (Compute4Body).  Per
   quadruplet that thread re-derives six Chebyshev bases, gathers ~50 dependent
   values and issues 12 global double atomics, against ~414 quadruplets per
   owned atom that share only ~23 distinct neighbors and ~136 distinct
   neighbor-neighbor pairs (TATB).

   Here one team owns one atom i and does all of i's quadruplets:
     A  slots: i's neighbors inside the 4-body cutoff with tag >= tag[i], each
        with the basis of the pair (i,slot) and the j-candidate test
     C  adjacency: one 64-bit word per slot, slot pairs inside the cutoff
     D  prefix sums giving each adjacent slot pair an index
     E  per slot pair: its basis
     F  seeds (j,k) and fourth atoms l from the adjacency words, queued by
        type bucket, evaluated with every basis read from shared memory and the
        six force scalars added to shared-memory accumulators
     G  flush: one global atomic per component per slot, plus the owner
   The quadruplet set is the flat build's exactly: every predicate of
   neigh_2B_item, ComputeNeigh3Body and ComputeNeigh4Body is applied to the
   same squared distances.  Per quadruplet the arithmetic is compute_4B's,
   expression for expression, except that each pair's 1/r is formed once, in
   its entry, and the force scalars multiply by it where compute_4B divides by
   r; otherwise only the order forces are summed in changes.

   Shared memory per team bounds the slots and pairs an owner may have, and
   owners vary ~5x, so there are three tiers, each correct for any owner it
   accepts:
     tier 0  persistent teams, each taking every league_size-th owner, sized
             for the typical owner; owners that do not fit are listed for
             tier 1 (heaviest first).  On AMD GPUs three
             teams share a CU (at most 168 VGPRs and ~21 KB of shared memory
             per team): the kernel is latency-bound, and a third wave per SIMD
             takes 30% off it.  The owners it hands on that fit the two-teams-
             per-CU layout go to the middle tier, the rest to tier 1
     middle  (TIER 3) persistent teams, two per CU, with that layout, taking
             listed owners one at a time; it exists where tier 0 runs three
             teams per CU
     tier 1  persistent teams with the largest shared-memory layout, taking
             listed owners one at a time
     tier 2  persistent teams with the slot and pair table in global memory,
             for whatever tier 1 cannot hold (any owner with <= 64 slots)
   and owners with more than 64 slots (one adjacency word) go to the Direct
   kernel, which walks the flat build's loops and calls compute_4B.  No owner
   is truncated, and no host synchronization is needed: the tier kernels read
   their work counts on the device.
------------------------------------------------------------------------- */

namespace LAMMPS_NS {

static constexpr int T4_SCAP = 64;    // slots per owner: one 64-bit adjacency word each
static constexpr int T4_TMID = 3;     // the middle tier's TIER (see the overview above)
static constexpr int T4_UMAXM = 2;    // its quadruplets per queued unit
static constexpr int T4_MIDMIN = 48;  // owners per CU below which it is skipped
static constexpr int T4_UMAX = 3;     // most quadruplets per queued unit (2-bit count)
static constexpr int T4_LLOG = 3;     // most lanes per unit: 2^T4_LLOG
// Tier 0: quadruplets per unit (see team4b_owner) and teams per CU.  Three
// teams need the kernel at <= 168 VGPRs, which leaves room for one quadruplet
// per unit only.
#if defined(LMP_CHIMES_AMD_WAVE64_ARCH)
static constexpr int T4_UMAX0 = 1;
// With single-precision arithmetic the kernel fits four teams per CU in
// registers (about 120 VGPRs) and its entries take half the shared memory.
static constexpr int T4_TEAMS0 = (sizeof(KK_FLOAT) == 4) ? 4 : 3;
#else
static constexpr int T4_UMAX0 = 2;
static constexpr int T4_TEAMS0 = 2;
#endif
// Shared memory the tiers' budgets are shares of: an AMD CU's 64 KiB of LDS.
// An H100 SM has 228 KiB; with twice the AMD budget, tier 0 holds every owner
// of TATB at two teams per SM and tier 1, at one team per SM, is not needed
// (larger budgets measured no faster).
#if defined(KOKKOS_ENABLE_CUDA)
static constexpr int T4_SMEM = 131072;
#else
static constexpr int T4_SMEM = 65536;
#endif
// Doubles per entry: (T,T') x 3, fc, fcd, 1/r, and the entry's force scalar
// accumulator A.  Tiers other than 0 keep the accumulators in an array of
// their own after the table: at a 72-byte stride the entries of 16 lanes
// start in 16 different pairs of the 32 shared-memory banks (at 80 bytes, in
// 8), and the coefficient loop's reads of different entries conflict less.
// Tier 0, whose coefficient loop is short and which is at its register limit,
// keeps A in the entry, where its address costs no register.
static constexpr int T4_ESTR = 9;
static constexpr int T4_EDBL = T4_ESTR + 1;
static constexpr int T4_NMI = 16;     // shared integer counters
static constexpr int T4_NDIRECT = 240 * 256;    // Direct kernel threads
static constexpr int T4_GCAP = T4_SCAP + T4_SCAP * (T4_SCAP - 1) / 2;   // tier 2 entries
static constexpr int T4_VV_E = 3 * T4_SCAP + 4;    // flush region: energy partials after the slot vectors

// T4_MI_UL + k - 1: queued units with at least 2^k lanes, k = 1..T4_LLOG
enum { T4_MI_NS = 0, T4_MI_NP, T4_MI_NC, T4_MI_M, T4_MI_QN, T4_MI_NB, T4_MI_FETCH, T4_MI_UL,
       T4_MI_END = T4_MI_UL + T4_LLOG };
static_assert(T4_MI_END <= T4_NMI, "team 4-body shared counters");
enum { T4_MU_LIVE = 0, T4_MU_J };
enum { T4_ST_N1F = 0, T4_ST_N1B, T4_ST_N2, T4_ST_N3, T4_ST_F1, T4_ST_F2, T4_ST_NM, T4_ST_FM,
       T4_ST_MAXNS, T4_ST_MAXNP, T4_ST_NT0, T4_ST_NU = T4_ST_NT0 + 4,
       T4_ST_N = T4_ST_NU + 4 * T4_UMAX };

// Shared-memory layout of one team, byte offsets.  Every region starts on a
// 16-byte boundary.
struct PairCHIMEST4Layout {
  int ent, sx, sr2, adjl, ge, cbase, vv, adjb, sidx, styp, pbase, tmask, c3sq, vm3, hist, wsum,
      work, mi, mu, total;
};

KOKKOS_INLINE_FUNCTION
PairCHIMEST4Layout pair_chimes_t4_layout(const int ecap, const int qcap, const int ts,
                                          const int nt, const int nbkt)
{
  PairCHIMEST4Layout L;
  int o = 0;
  auto take = [&](const int bytes) { const int at = o; o += (bytes + 15) & ~15; return at; };
  const int nt2 = nt * nt;
  const int nd = (int) sizeof(KK_FLOAT);
  // The per-type-pair table, the queue buckets and coefficient ranges, and the
  // slots' keys are read from global memory (cached; ~2.3 KB less per team).
  L.ent = take(ecap * T4_EDBL * nd);    // ecap 0: the table is in global memory
  L.sx = take(T4_SCAP * 3 * nd);
  // sr2, adjl, ge and cbase are only read while seeds are formed; the flush
  // reuses them, contiguous, for the slot force vectors
  L.sr2 = take(T4_SCAP * nd);
  L.adjl = take(T4_SCAP * 8);
  L.ge = take(T4_SCAP * 8);
  L.cbase = take((T4_SCAP + 1) * 4);
  L.vv = L.sr2;
  L.adjb = take(T4_SCAP * 8);
  L.sidx = take(T4_SCAP * 4);
  L.styp = take(T4_SCAP * 4);
  L.pbase = take((T4_SCAP + 1) * 4);
  L.tmask = take(nt * 8);
  L.c3sq = take(nt2 * 3 * nd);
  L.vm3 = take(nt2 * 4);
  L.hist = take((nbkt + 1) * 4);
  L.wsum = take(16 * 4);
  // the queue, one 32-bit entry per queued unit
  (void) ts;
  L.work = take(qcap * 4);
  L.mi = take(T4_NMI * 4);
  L.mu = take(4 * 8);
  L.total = o;
  return L;
}

// The flush region (sr2, adjl, ge and cbase, see above) also holds one energy
// partial per wave, for teams of up to 512 threads, after the slot vectors.
static_assert(T4_VV_E * sizeof(KK_FLOAT) + 8 * sizeof(KK_ACC_FLOAT) <=
              ((T4_SCAP * sizeof(KK_FLOAT) + 15) & ~15) + 2 * T4_SCAP * 8 +
              (((T4_SCAP + 1) * 4 + 15) & ~15), "team 4-body flush region too small");

// Position of the k-th (0-based) set bit of m; m must have more than k bits set.
KOKKOS_INLINE_FUNCTION
int pair_chimes_t4_select(uint64_t m, int k)
{
  int pos = 0;
  int c = Kokkos::Experimental::popcount_builtin(m & 0xffffffffull);
  if (k >= c) { k -= c; m >>= 32; pos += 32; }
  c = Kokkos::Experimental::popcount_builtin(m & 0xffffull);
  if (k >= c) { k -= c; m >>= 16; pos += 16; }
  c = Kokkos::Experimental::popcount_builtin(m & 0xffull);
  if (k >= c) { k -= c; m >>= 8; pos += 8; }
  c = Kokkos::Experimental::popcount_builtin(m & 0xfull);
  if (k >= c) { k -= c; m >>= 4; pos += 4; }
  c = Kokkos::Experimental::popcount_builtin(m & 0x3ull);
  if (k >= c) { k -= c; m >>= 2; pos += 2; }
  c = (int) (m & 1ull);
  if (k >= c) pos += 1;
  return pos;
}

// Keeps the compiler's scheduler from moving instructions across this point
// (AMD GPUs only); the seed-hoisted loop uses it to hold its loads ahead of the
// arithmetic they feed.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#define T4_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define T4_SCHED_BARRIER() do {} while (0)
#endif

// Bits strictly above position u.
KOKKOS_INLINE_FUNCTION
uint64_t pair_chimes_t4_above(const int u)
{
  return ~((2ull << u) - 1ull);    // u = 63: 2ull<<63 wraps to 0, giving 0
}

// Largest u in [0,n) with base[u] <= p (base non-decreasing, base[0] = 0).
KOKKOS_INLINE_FUNCTION
int pair_chimes_t4_row(const int *base, const int n, const int p)
{
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (base[mid] <= p) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// The queued unit q, its sub-lane sub and lane count nl at virtual lane w,
// and the number of virtual lanes (see the lanes per unit in team4b_owner);
// ul[k-1] are the units with at least 2^k lanes (k = 1..T4_LLOG), the first
// in the queue, qn all units.  w past the last lane leaves q, sub, nl unset.
KOKKOS_INLINE_FUNCTION
int pair_chimes_t4_lane(const int *ul, const int qn, const int w, int &q, int &sub, int &nl)
{
  int l0 = 0, u0 = 0;    // first virtual lane and first unit with 2^k lanes
  bool found = false;
  for (int k = T4_LLOG; k >= 0; k--) {
    const int uk = (k > 0) ? ul[k - 1] : qn;
    const int l1 = l0 + ((uk - u0) << k);
    if (!found && (w < l1)) {
      const int d = w - l0;
      q = u0 + (d >> k);
      sub = d & ((1 << k) - 1);
      nl = 1 << k;
      found = true;
    }
    l0 = l1;
    u0 = uk;
  }
  return l0;
}

// Exclusive prefix sum of one int per thread in team-rank order, plus the
// total.  On AMD GPUs a wave-shuffle scan and one barrier; wsum needs one int
// per wave and must not be reused before the next barrier.
template<class Member>
KOKKOS_INLINE_FUNCTION
int pair_chimes_t4_scan(const Member &team, const int v, int *wsum, int &total)
{
#if defined(LMP_CHIMES_AMD_WAVE64)
  const int tr = team.team_rank();
  const int lane = tr & 63, wv = tr >> 6, nw = (team.team_size() + 63) >> 6;
  int x = v;
  for (int d = 1; d < 64; d <<= 1) {
    const int y = __shfl_up(x, d, 64);
    if (lane >= d) x += y;
  }
  if (lane == 63) wsum[wv] = x;
  team.team_barrier();
  int base = 0, all = 0;
  for (int w = 0; w < nw; w++) {
    const int s = wsum[w];
    if (w < wv) base += s;
    all += s;
  }
  total = all;
  return base + x - v;
#elif defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
  // a warp-shuffle scan and one barrier (a Kokkos team with vector length 1
  // numbers its threads in threadIdx.y, so tr & 31 is the lane)
  const int tr = team.team_rank();
  const int lane = tr & 31, wv = tr >> 5, nw = (team.team_size() + 31) >> 5;
  int x = v;
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  if (lane == 31) wsum[wv] = x;
  team.team_barrier();
  int base = 0, all = 0;
  for (int w = 0; w < nw; w++) {
    const int s = wsum[w];
    if (w < wv) base += s;
    all += s;
  }
  total = all;
  return base + x - v;
#else
  (void) wsum;
  const int ex = team.team_scan(v);
  int t = v;
  team.team_reduce(Kokkos::Sum<int>(t));
  total = t;
  return ex;
#endif
}

// Exclusive prefix sums of two ints held by threads 0..63 (the others hold 0);
// returns the inclusive totals in *ta, *tb on thread 63.  Wave 0 only on AMD
// GPUs, no barrier; elsewhere a team scan.
template<class Member>
KOKKOS_INLINE_FUNCTION
void pair_chimes_t4_scan64(const Member &team, int &a, int &b)
{
#if defined(LMP_CHIMES_AMD_WAVE64)
  // a and b become inclusive prefixes within wave 0
  if (team.team_rank() < 64) {
    const int lane = team.team_rank();
    for (int d = 1; d < 64; d <<= 1) {
      const int ya = __shfl_up(a, d, 64);
      const int yb = __shfl_up(b, d, 64);
      if (lane >= d) {
        a += ya;
        b += yb;
      }
    }
  }
#else
  const int va = a, vb = b;
  a = team.team_scan(va) + va;
  b = team.team_scan(vb) + vb;
#endif
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int TIER>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam4B<NEIGHFLAG,EVFLAG,TIER>,
                                               const t4_member_type &team) const
{
  EV_FLOAT ev;
  team4b_run<NEIGHFLAG,EVFLAG,TIER>(team, ev);
}

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int TIER>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam4B<NEIGHFLAG,EVFLAG,TIER>,
                                               const t4_member_type &team, EV_FLOAT &ev) const
{
  team4b_run<NEIGHFLAG,EVFLAG,TIER>(team, ev);
}

/* ----------------------------------------------------------------------
   All tiers run persistent teams.  Tier 0 takes owners league_rank,
   league_rank + league_size, ...; the middle tier and tiers 1 and 2 fetch
   listed owners until their list is exhausted.  An owner's last phase reads
   shared memory that the next one's first phase writes, so a barrier
   separates them.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int TIER>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::team4b_run(const t4_member_type &team, EV_FLOAT &ev) const
{
  const int nt = chimes_calculatorKK.natmtyps;
  const PairCHIMEST4Layout lay = pair_chimes_t4_layout((TIER == 2) ? 0 : t4_ecap[TIER], t4_qcap,
      team.team_size(), nt, chimesFFKokkos<DeviceType>::T4_NBUCKET);
  char *const shm = (char *) team.team_shmem().get_shmem_aligned(lay.total, 16);

  if (TIER == 0) {
    for (int ii = team.league_rank(); ii < inum; ii += team.league_size()) {
      const int i = d_ilist[ii];
      // energy-only steps: every owner's partial is written, 0 until a tier evaluates it
      if constexpr (EVFLAG == 2)
        if (team.team_rank() == 0) d_t4_epart(i) = 0.0;
      team4b_owner<NEIGHFLAG,EVFLAG,TIER>(team, ev, i, shm, lay);
      team.team_barrier();
    }
    return;
  }

  int *const mi = (int *) (shm + lay.mi);

  while (true) {
    if (team.team_rank() == 0) {
      int i = -1;
      if (TIER == 1) {
        const int k = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_F1), 1);
        const int nf = d_t4_stat(T4_ST_N1F);
        const int nb = d_t4_stat(T4_ST_N1B);
        if (k < nf) i = d_t4_list(k);
        else if (k - nf < nb) i = d_t4_list(t4_nlist - 1 - (k - nf));
      } else if (TIER == T4_TMID) {
        const int k = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_FM), 1);
        if (k < d_t4_stat(T4_ST_NM)) i = d_t4_list(3 * t4_nlist + k);
      } else {
        const int k = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_F2), 1);
        if (k < d_t4_stat(T4_ST_N2)) i = d_t4_list(t4_nlist + k);
      }
      mi[T4_MI_FETCH] = i;
    }
    team.team_barrier();
    const int i = mi[T4_MI_FETCH];
    if (i < 0) return;
    team4b_owner<NEIGHFLAG,EVFLAG,TIER>(team, ev, i, shm, lay);
    team.team_barrier();
  }
}

/* ----------------------------------------------------------------------
   One owner atom, one team.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG, int TIER>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::team4b_owner(const t4_member_type &team, EV_FLOAT &ev,
                                                const int i, char *const shm,
                                                const PairCHIMEST4Layout &lay) const
{
  using CF = chimesFFKokkos<DeviceType>;
  constexpr int NB = CF::T4_NB;
  constexpr int NBKT = CF::T4_NBUCKET;
  // Tier 0 keeps the accumulator in the entry on AMD GPUs (see T4_ESTR); with
  // CUDA, where tier 0 takes nearly every owner (see T4_SMEM), it uses the
  // 72-byte stride of the other tiers.
#if defined(KOKKOS_ENABLE_CUDA)
  constexpr bool AIN = false;
#else
  constexpr bool AIN = (TIER == 0);
#endif
  constexpr int ES = AIN ? T4_EDBL : T4_ESTR;    // entry stride
  constexpr int FS = AIN ? T4_EDBL : 1;          // accumulator stride
  constexpr int EO_FC = 2 * NB;       // fc, fcd
  constexpr int EO_R = 2 * NB + 2;    // 1/r
  static_assert(EO_R + 1 == T4_ESTR, "team 4-body entry layout");

  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

  const auto &cf = chimes_calculatorKK;
  const int nt = cf.natmtyps;
  const int nt2 = nt * nt;
  const int nt3 = nt2 * nt;
  const int ts = team.team_size();
  const int tr = team.team_rank();
  const int ecap = (TIER == 2) ? T4_GCAP : t4_ecap[TIER];

  KK_FLOAT *const ent = (TIER == 2) ? (d_t4_gent.data() + (size_t) team.league_rank() * T4_GCAP * T4_EDBL)
                                    : (KK_FLOAT *) (shm + lay.ent);
  // the force scalar accumulator of entry e is fsa[e * FS]
  KK_FLOAT *const fsa = ent + (AIN ? T4_ESTR : ecap * T4_ESTR);
  KK_FLOAT *const sx = (KK_FLOAT *) (shm + lay.sx);
  KK_FLOAT *const sr2 = (KK_FLOAT *) (shm + lay.sr2);
  uint64_t *const adjb = (uint64_t *) (shm + lay.adjb);
  uint64_t *const adjl = (uint64_t *) (shm + lay.adjl);
  uint64_t *const ge = (uint64_t *) (shm + lay.ge);
  int *const sidx = (int *) (shm + lay.sidx);
  int *const styp = (int *) (shm + lay.styp);
  int *const pbase = (int *) (shm + lay.pbase);
  int *const cbase = (int *) (shm + lay.cbase);
  uint64_t *const tmask = (uint64_t *) (shm + lay.tmask);
  const KK_FLOAT *const tpair = cf.d_t4_pair.data();
  KK_FLOAT *const c3sq = (KK_FLOAT *) (shm + lay.c3sq);
  int *const vm3 = (int *) (shm + lay.vm3);
  int *const hist = (int *) (shm + lay.hist);
  int *const wsum = (int *) (shm + lay.wsum);
  unsigned int *const queue = (unsigned int *) (shm + lay.work);
  KK_FLOAT *const vv = (KK_FLOAT *) (shm + lay.vv);      // flush only
  int *const mi = (int *) (shm + lay.mi);
  uint64_t *const mu = (uint64_t *) (shm + lay.mu);

  const tagint itag = tag[i];
  const int ti = d_chimes_type[type[i]-1];
  const KK_FLOAT xi0 = x(i,0);
  const KK_FLOAT xi1 = x(i,1);
  const KK_FLOAT xi2 = x(i,2);
  const int jnum = d_numneigh[i];
  const KK_FLOAT skin = mb_skin;

  // this owner type's queue buckets and coefficient ranges, by (t_a, t_b, t_l)
  const int *const qbkt = cf.d_t4_bkt.data() + ti * nt3;
  const int *const qbeg = (t4_hoist ? cf.d_t4_hbeg.data() : cf.c_perm4_beg.data()) + ti * nt3;
  const int *const qend = (t4_hoist ? cf.d_t4_hend.data() : cf.c_perm4_end.data()) + ti * nt3;

  for (int m = tr; m < T4_NMI; m += ts)
    if (m != T4_MI_FETCH) mi[m] = 0;
  for (int m = tr; m < 4; m += ts) mu[m] = 0;
  for (int m = tr; m < nt; m += ts) tmask[m] = 0;
  for (int m = tr; m <= NBKT; m += ts) hist[m] = 0;
  for (int m = tr; m < T4_SCAP; m += ts) {
    adjb[m] = 0;
    adjl[m] = 0;
    ge[m] = 0;
  }

  team.team_barrier();

  // A: slots.  The mask bit is ComputeNeigh4Body's first filter on l and the
  // 4-body seed test on j and k; the tag and per-type cutoff tests are the
  // remaining ones that depend on the pair (i,slot) alone.  Each accepted
  // neighbor's lane also fills its slot, so the dependent loads are one chain.
  // Alongside, the 3-body cutoffs and type exclusions this owner needs are
  // staged in shared memory; tpair (per type pair, the cutoffs and
  // set_cheby_polys's transform constants, tabulated by build_team4b_tables) is
  // read from global memory.

  for (int m = tr; m < nt2; m += ts) {
    // m = t_a*nt + t_b; ComputeNeigh3Body's type exclusion and 3-body cutoffs for (t_i, t_a, t_b)
    const int tidx3 = ti * nt2 + m;
    const int tripidx = cf.c_atom_int_trip_map[tidx3];
    if (tripidx >= 0) {
      for (int p = 0; p < 3; p++) {
        const KK_FLOAT c = cf.c_chimes_3b_cutoff(tripidx,cf.c_pair_int_trip_map(tidx3,p),1) + skin;
        c3sq[3*m+p] = c * c;
      }
      vm3[m] = cf.d_t4_vmask(tidx3);
    } else {
      c3sq[3*m+0] = c3sq[3*m+1] = c3sq[3*m+2] = 0.0;
      vm3[m] = 0;
    }
  }

  {
    const uint64_t *const mrow = &d_mask4[(size_t) i * mask_words];

    for (int jj = tr; jj < jnum; jj += ts) {
      if (!((mrow[jj >> 6] >> (jj & 63)) & 1ull)) continue;

      const int n = d_neighbors(i,jj) & NEIGHMASK;
      if (n == i) continue;
      const tagint tg = tag[n];
      if (tg < itag) continue;

      // get_distsq / get_dist's expressions
      KK_FLOAT dr[3];
      const KK_FLOAT xn0 = x(n,0);
      const KK_FLOAT xn1 = x(n,1);
      const KK_FLOAT xn2 = x(n,2);
      dr[0] = xn0 - xi0;
      dr[1] = xn1 - xi1;
      dr[2] = xn2 - xi2;
      const KK_FLOAT r2 = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2];

      const int tn = d_chimes_type[type[n]-1];
      const KK_FLOAT *const tp = tpair + (ti * nt + tn) * CF::T4P_N;
      if (r2 >= tp[CF::T4P_OUT2]) continue;

      const int s = Kokkos::atomic_fetch_add(&mi[T4_MI_NS], 1);
      if (s >= T4_SCAP) continue;

      sidx[s] = n;
      styp[s] = tn;
      sx[3*s+0] = xn0;
      sx[3*s+1] = xn1;
      sx[3*s+2] = xn2;
      sr2[s] = r2;

      const KK_FLOAT r = sqrt(r2);
      const KK_FLOAT out = tp[CF::T4P_OUTER];
      KK_FLOAT Tn[NB], Tnd[NB], fc, fcd;
      cf.template team4b_basis_axis<NB>(r, tp[CF::T4P_INVM], tp[CF::T4P_XAVG], tp[CF::T4P_INVXD],
                                        tp[CF::T4P_INNER], out, Tn, Tnd, fc, fcd);

      KK_FLOAT *const e = ent + s * ES;
      for (int q = 0; q < NB; q++) {
        e[2*q] = Tn[q];
        e[2*q+1] = Tnd[q];
      }
      e[EO_FC] = fc;
      e[EO_FC+1] = fcd;
      e[EO_R] = static_cast<KK_FLOAT>(1.0) / r;
      fsa[s * FS] = 0.0;

      const uint64_t bit = 1ull << s;
      if (r < out) Kokkos::atomic_or(&mu[T4_MU_LIVE], bit);

      // neigh_2B_item's tests on (i,j)
      const KK_FLOAT cut2 = tp[CF::T4P_CUT2] + skin;
      if ((tg > itag) && (r2 < maxcut_2b_padded_sq) && (r2 < cut2 * cut2))
        Kokkos::atomic_or(&mu[T4_MU_J], bit);

      Kokkos::atomic_or(&tmask[tn], bit);
    }
  }

  team.team_barrier();

  const int ns = mi[T4_MI_NS];

  if (ns > t4_nsdirect) {
    // more slots than an adjacency word: the Direct kernel
    if (tr == 0) {
      const int w = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_N3), 1);
      d_t4_list(2 * t4_nlist + w) = i;
    }
    return;
  }
  if (ns < 3) return;     // a quadruplet needs three slots

  // C: adjacency, and tag order on adjacent pairs (the only bits it is used
  // on).  adjb is the build predicate (padded maximum and per-type 4-body
  // cutoff on the squared distance); adjl additionally requires compute_4B's
  // exact test r < cutoff, which a quadruplet must pass on all six pairs to
  // contribute.

  {
    const int npp = ns * (ns - 1) / 2;
    const int w = 2 * ns - 1;
    for (int f = tr; f < npp; f += ts) {
      // row u holds pairs (u,v>u); it starts at u*(2ns-u-1)/2
      int u = (int) (0.5f * ((float) w - sqrtf((float) (w * w - 8 * f))));
      if (u < 0) u = 0;
      if (u > ns - 2) u = ns - 2;
      while ((u > 0) && ((u * (w - u)) / 2 > f)) u--;
      while ((u < ns - 2) && (((u + 1) * (w - u - 1)) / 2 <= f)) u++;
      const int v = u + 1 + (f - (u * (w - u)) / 2);

      const KK_FLOAT d0 = sx[3*v+0] - sx[3*u+0];
      const KK_FLOAT d1 = sx[3*v+1] - sx[3*u+1];
      const KK_FLOAT d2 = sx[3*v+2] - sx[3*u+2];
      const KK_FLOAT r2 = d0*d0 + d1*d1 + d2*d2;
      const KK_FLOAT *const tp = tpair + (styp[u] * nt + styp[v]) * CF::T4P_N;
      const KK_FLOAT out = tp[CF::T4P_OUTER];

      if ((r2 < maxcut_4b_padded_sq) && (r2 < out * out)) {
        const uint64_t bu = 1ull << u, bv = 1ull << v;
        Kokkos::atomic_or(&adjb[u], bv);
        Kokkos::atomic_or(&adjb[v], bu);
        const tagint tu = tag[sidx[u]], tv = tag[sidx[v]];
        if (tv >= tu) Kokkos::atomic_or(&ge[u], bv);
        if (tu >= tv) Kokkos::atomic_or(&ge[v], bu);
        if (sqrt(r2) < out) {
          Kokkos::atomic_or(&adjl[u], bv);
          Kokkos::atomic_or(&adjl[v], bu);
        }
      }
    }
  }

  team.team_barrier();

  // D: index the adjacent slot pairs (upper triangle, row-major) and the seed
  // candidates (j, k): j a j-candidate, k adjacent with tag[k] >= tag[j].

  {
    const uint64_t jmask = mu[T4_MU_J];
    int vp = 0, vc = 0;
    if (tr < ns) {
      vp = Kokkos::Experimental::popcount_builtin(adjb[tr] & pair_chimes_t4_above(tr));
      if ((jmask >> tr) & 1ull) vc = Kokkos::Experimental::popcount_builtin(adjb[tr] & ge[tr] & ~(1ull << tr));
    }
    int ip = vp, ic = vc;
    pair_chimes_t4_scan64(team, ip, ic);
    if (tr < ns) {
      pbase[tr] = ip - vp;
      cbase[tr] = ic - vc;
    }
    if (tr == ns - 1) {
      mi[T4_MI_NP] = ip;
      mi[T4_MI_NC] = ic;
    }
  }

  team.team_barrier();

  const int np = mi[T4_MI_NP];
  const int nc = mi[T4_MI_NC];

  if (team4b_debug && (tr == 0)) {
    Kokkos::atomic_max(&d_t4_stat(T4_ST_MAXNS), ns);
    Kokkos::atomic_max(&d_t4_stat(T4_ST_MAXNP), np);
  }

  if (ns + np > ecap) {
    // the next tier; tier 2 holds any owner with ns <= T4_SCAP
    if (tr == 0) {
      if ((TIER == 0) && (ns + np <= t4_ecap[T4_TMID])) {
        const int w = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_NM), 1);
        d_t4_list(3 * t4_nlist + w) = i;
      } else if ((TIER == 0) || (TIER == T4_TMID)) {
        if (ns + np > t4_split) {
          const int w = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_N1F), 1);
          d_t4_list(w) = i;
        } else {
          const int w = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_N1B), 1);
          d_t4_list(t4_nlist - 1 - w) = i;
        }
      } else {
        const int w = Kokkos::atomic_fetch_add(&d_t4_stat(T4_ST_N2), 1);
        d_t4_list(t4_nlist + w) = i;
      }
    }
    return;
  }

  if (team4b_debug && (tr == 0)) Kokkos::atomic_add(&d_t4_stat(T4_ST_NT0 + TIER), 1);

  // E: per adjacent slot pair, its basis.  Entry ns+p.

  for (int p = tr; p < np; p += ts) {
    const int u = pair_chimes_t4_row(pbase, ns, p);
    const int v = pair_chimes_t4_select(adjb[u] & pair_chimes_t4_above(u), p - pbase[u]);

    KK_FLOAT dr[3];
    dr[0] = sx[3*v+0] - sx[3*u+0];
    dr[1] = sx[3*v+1] - sx[3*u+1];
    dr[2] = sx[3*v+2] - sx[3*u+2];
    const KK_FLOAT r = sqrt(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]);

    const KK_FLOAT *const tp = tpair + (styp[u] * nt + styp[v]) * CF::T4P_N;
    KK_FLOAT Tn[NB], Tnd[NB], fc, fcd;
    cf.template team4b_basis_axis<NB>(r, tp[CF::T4P_INVM], tp[CF::T4P_XAVG], tp[CF::T4P_INVXD],
                                      tp[CF::T4P_INNER], tp[CF::T4P_OUTER], Tn, Tnd, fc, fcd);

    KK_FLOAT *const e = ent + (ns + p) * ES;
    for (int q = 0; q < NB; q++) {
      e[2*q] = Tn[q];
      e[2*q+1] = Tnd[q];
    }
    e[EO_FC] = fc;
    e[EO_FC+1] = fcd;
    e[EO_R] = static_cast<KK_FLOAT>(1.0) / r;
    fsa[(ns + p) * FS] = 0.0;
  }

  team.team_barrier();

  // F: seeds and quadruplets, in chunks of one seed candidate per thread.  A
  // chunk's quadruplets are bucketed by type into the queue (heaviest types
  // first, so lanes of a wave mostly run one coefficient range), then
  // evaluated one per thread.  Candidates whose quadruplets would overflow the
  // queue are deferred to the next chunk.

  const uint64_t live = mu[T4_MU_LIVE];
  int nbuilt = 0;

  // Queue entries are units: a seed (a,b), a fourth-atom type and up to ug of
  // its fourth atoms l, packed a | b<<6 | (g-1)<<12 | l_0<<14 | l_1<<20 | l_2<<26.
  // The seed-hoisted evaluation shares the seed part across a unit's quads; the
  // flat one takes one quadruplet per entry.  Tier 0 takes fewer quadruplets
  // per unit (UM): each one's sums stay live through the force tail of the
  // others, and for tier 0's owners the registers that frees are worth more
  // than the seed parts shared.
  constexpr int UM = (TIER == 0) ? T4_UMAX0 : ((TIER == T4_TMID) ? T4_UMAXM : T4_UMAX);
  const int ug = t4_hoist ? MIN(t4_unit, UM) : 1;

  for (int cb0 = 0; cb0 < nc; ) {
#if defined(LMP_CHIMES_AMD_WAVE64) || (defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__))
    // thread b < 64: coefficient groups per unit of queue bucket b, for the
    // lanes per unit (loaded here, used after the seeds are formed)
    static_assert(NBKT == 64, "team 4-body lanes per unit: one bucket per thread of the first 64");
    const int bgrp = (tr < NBKT) ? d_t4_bng(ti * NBKT + tr) : 0;
#endif
    const int cand = cb0 + tr;
    int a = 0, b = 0, k3 = 0, ecnt = 0;
    uint64_t lv = 0, lmask = 0;

    if (cand < nc) {
      a = pair_chimes_t4_row(cbase, ns, cand);
      b = pair_chimes_t4_select(adjb[a] & ge[a] & ~(1ull << a), cand - cbase[a]);

      k3 = styp[a] * nt + styp[b];
      const int vm = vm3[k3];

      if (vm) {
        // ComputeNeigh3Body's 3-body cutoffs: a 4-mer is only built on a valid 3-mer
        const KK_FLOAT d0 = sx[3*b+0] - sx[3*a+0];
        const KK_FLOAT d1 = sx[3*b+1] - sx[3*a+1];
        const KK_FLOAT d2 = sx[3*b+2] - sx[3*a+2];
        const KK_FLOAT r2_ab = d0*d0 + d1*d1 + d2*d2;

        if ((sr2[a] < c3sq[3*k3+0]) && (sr2[b] < c3sq[3*k3+1]) && (r2_ab < c3sq[3*k3+2]) &&
            (r2_ab < maxcut_3b_padded_sq)) {
          uint64_t tm = 0;
          for (int t = 0; t < nt; t++)
            if ((vm >> t) & 1) tm |= tmask[t];

          lmask = adjb[a] & adjb[b] & ge[a] & ge[b] & tm & ~((1ull << a) | (1ull << b));

          if (((live >> a) & (live >> b) & (adjl[a] >> b)) & 1ull)
            lv = lmask & adjl[a] & adjl[b] & live;
          if (ug == 1) {
            ecnt = Kokkos::Experimental::popcount_builtin(lv);
          } else {
            for (int t = 0; t < nt; t++)
              ecnt += (Kokkos::Experimental::popcount_builtin(lv & tmask[t]) + ug - 1) / ug;
          }
        }
      }
    }

    int qtot;
    const int ex = pair_chimes_t4_scan(team, ecnt, wsum, qtot);
    const bool acc = (cand < nc) && (ex + ecnt <= t4_qcap);

    if (acc) {
      Kokkos::atomic_add(&mi[T4_MI_M], 1);
      nbuilt += Kokkos::Experimental::popcount_builtin(lmask);
      if (ecnt) {
        for (int t = 0; t < nt; t++) {
          const int c = Kokkos::Experimental::popcount_builtin(lv & tmask[t]);
          if (c) Kokkos::atomic_add(&hist[qbkt[k3 * nt + t]], (c + ug - 1) / ug);
        }
      }
    }

    team.team_barrier();

    {
      int hv = (tr < NBKT) ? hist[tr] : 0;
      const int h0 = hv;
#if defined(LMP_CHIMES_AMD_WAVE64) || (defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__))
      int gv = h0 * bgrp;    // the coefficient groups of the bucket's units
#else
      int gv = 0;
#endif
      pair_chimes_t4_scan64(team, hv, gv);
      if (tr < NBKT) hist[tr] = hv - h0;
      if (tr == NBKT - 1) mi[T4_MI_QN] = hv;
#if defined(LMP_CHIMES_AMD_WAVE64)
      // The lanes per unit (see below), wave 0 with lane b on bucket b: a unit
      // of G groups gets at least 2^k lanes if G >= 2^k * tau, where tau is the
      // groups per lane when every unit takes one lane of the fewest passes
      // of the team, and so does every unit queued before one that does.
      if (t4_hoist && (t4_lanes > 1) && (tr < 64) && ((ts & 63) == 0)) {
        const int nq = __builtin_amdgcn_readlane(hv, 63);
        const int ng = __builtin_amdgcn_readlane(gv, 63);
        const int glanes = bgrp * ((nq + ts - 1) / ts) * ts;
        for (int k = 1; k <= T4_LLOG; k++) {
          const uint64_t m = __ballot((h0 > 0) && ((1 << k) <= t4_lanes) && (bgrp >= (1 << k)) &&
                                      (glanes >= (ng << k)));
          const int nb = m ? 64 - Kokkos::Experimental::countl_zero_builtin(m) : 0;
          const int u = __builtin_amdgcn_readlane(hv, nb ? nb - 1 : 0);
          if (tr == 0) mi[T4_MI_UL + k - 1] = nb ? u : 0;
        }
      }
#elif defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
      // The same, with the 64 buckets on the first two warps.  hv and gv are
      // inclusive prefixes over all 64 buckets, so thread 63 holds the totals;
      // they and each warp's last qualifying bucket go through wsum.
      const bool lanes_on = t4_hoist && (t4_lanes > 1) && ((ts & 31) == 0) && (ts >= 64);
      if (lanes_on && (tr == NBKT - 1)) {
        wsum[0] = hv;
        wsum[1] = gv;
      }
#endif
    }

    team.team_barrier();

#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
    if (t4_hoist && (t4_lanes > 1) && ((ts & 31) == 0) && (ts >= 64)) {
      if (tr < NBKT) {
        const int nq = wsum[0];
        const int ng = wsum[1];
        // this bucket's units, from the exclusive starts
        const int h0 = ((tr + 1 < NBKT) ? hist[tr + 1] : mi[T4_MI_QN]) - hist[tr];
        const int glanes = bgrp * ((nq + ts - 1) / ts) * ts;
        for (int k = 1; k <= T4_LLOG; k++) {
          const unsigned m = __ballot_sync(0xffffffffu, (h0 > 0) && ((1 << k) <= t4_lanes) &&
                                           (bgrp >= (1 << k)) && (glanes >= (ng << k)));
          if ((tr & 31) == 0) wsum[2 + 2 * (k - 1) + (tr >> 5)] = m ? (tr & 32) + 32 - __clz(m) : 0;
        }
      }
      team.team_barrier();
      if (tr == 0)
        for (int k = 1; k <= T4_LLOG; k++) {
          const int nb = MAX(wsum[2 + 2 * (k - 1)], wsum[2 + 2 * (k - 1) + 1]);
          mi[T4_MI_UL + k - 1] = nb ? ((nb < NBKT) ? hist[nb] : mi[T4_MI_QN]) : 0;
        }
      team.team_barrier();
    }
#endif

    if (acc && ecnt) {
      for (int t = 0; t < nt; t++) {
        uint64_t m = lv & tmask[t];
        const int c = Kokkos::Experimental::popcount_builtin(m);
        if (!c) continue;
        int pos = Kokkos::atomic_fetch_add(&hist[qbkt[k3 * nt + t]], (c + ug - 1) / ug);
        while (m) {
          unsigned int en = (unsigned int) (a | (b << 6));
          int g = 0;
          while (m && (g < ug)) {
            const int l = Kokkos::Experimental::countr_zero_builtin(m);
            m &= m - 1;
            en |= ((unsigned int) l) << (14 + 6 * g);
            g++;
          }
          queue[pos++] = en | ((unsigned int) (g - 1) << 12);
        }
      }
    }

    team.team_barrier();

    const int qn = mi[T4_MI_QN];
    const int macc = mi[T4_MI_M];

    // Once the last chunk's seeds are formed, sr2, adjl, ge and cbase are free:
    // clear the flush's slot vectors there while the quadruplets run.
    if (cb0 + macc >= nc)
      for (int m = tr; m < 3 * T4_SCAP + 4; m += ts) vv[m] = 0.0;

    // Lanes per unit: a unit's coefficient groups are spread over nl adjacent
    // lanes of one wave (every nl-th group each), their partial sums combined
    // by shuffles, and the unit's quadruplets finished by different lanes.  A
    // wave takes as long as its slowest lane and the chunk as its slowest
    // wave, so nl, a power of two, follows the unit's groups (set per bucket
    // on AMD GPUs above; one lane elsewhere).  The units are laid out over
    // virtual lanes in queue order with nl non-increasing, so a unit's lanes
    // are aligned within one wave; the passes over the team alternate
    // direction, so the waves that took the heaviest units of one pass take
    // the lightest of the next.
    int q = 0, sub = 0, nl = 1;
    const int nvl = pair_chimes_t4_lane(mi + T4_MI_UL, qn, 0, q, sub, nl);

    for (int pass = 0; pass * ts < nvl; pass++) {
      const int w = pass * ts + ((pass & 1) ? ts - 1 - tr : tr);
      if (w >= nvl) continue;
      pair_chimes_t4_lane(mi + T4_MI_UL, qn, w, q, sub, nl);
      const unsigned int en = queue[q];
      const int sa = (int) (en & 63u);
      const int sb = (int) ((en >> 6) & 63u);
      const int g = (int) ((en >> 12) & 3u) + 1;
      if (team4b_debug && (sub == 0)) Kokkos::atomic_add(&d_t4_stat(T4_ST_NU + T4_UMAX * TIER + g - 1), 1);

      // Entry of the slot pair (u,v), u != v.
      auto pair_entry = [&](const int s1, const int s2) {
        const int u = (s1 < s2) ? s1 : s2, v = (s1 < s2) ? s2 : s1;
        return ns + pbase[u] + Kokkos::Experimental::popcount_builtin(adjb[u] & pair_chimes_t4_above(u) & ((1ull << v) - 1ull));
      };

      // Entries of the six pairs in compute_4B's order ij, ik, il, jk, jl, kl;
      // il, jl and kl per quadruplet of the unit.
      const int ep3 = pair_entry(sa, sb);
      int scq[UM], ep4q[UM], ep5q[UM];
      for (int j = 0; j < UM; j++) {
        const int sc = (j < g) ? (int) ((en >> (14 + 6 * j)) & 63u) : (int) ((en >> 14) & 63u);
        scq[j] = sc;
        ep4q[j] = pair_entry(sa, sc);
        ep5q[j] = pair_entry(sb, sc);
      }

      const KK_FLOAT *const b0 = ent + sa * ES;
      const KK_FLOAT *const b1 = ent + sb * ES;
      const KK_FLOAT *const b3 = ent + ep3 * ES;

      // poly and its six pair derivatives per quadruplet of the unit
      KK_FLOAT Eq[UM], Fq[UM][6];
      for (int j = 0; j < UM; j++) {
        Eq[j] = 0.0;
        for (int p = 0; p < 6; p++) Fq[j][p] = 0.0;
      }

      const int q3 = (styp[sa] * nt + styp[sb]) * nt + styp[scq[0]];
      const int c0 = qbeg[q3];
      const int c1 = qend[q3];

      if (t4_hoist) {
        // Seed-hoisted: per group of coefficients sharing their l-part powers
        // u = (il, jl, kl), the seed part S_u = sum_c C_c T_ij T_ik T_jk and its
        // ij, ik, jk derivatives are formed once for the unit; each quadruplet
        // then adds L_u * S_u and its derivatives, L_u = T_il T_jl T_kl.  The
        // same terms as poly_4B_permuted, summed in a different order.
        const char *const pA = (const char *) b0;
        const char *const pB = (const char *) b1;
        const char *const pAB = (const char *) b3;
        const char *pC[UM], *pAC[UM], *pBC[UM];
        for (int j = 0; j < UM; j++) {
          pC[j] = (const char *) (ent + scq[j] * ES);
          pAC[j] = (const char *) (ent + ep4q[j] * ES);
          pBC[j] = (const char *) (ent + ep5q[j] * ES);
        }

        // Groups are three records (header, two inner); the next group's records
        // are loaded before this group's (T,T') reads are issued, and all reads
        // before the arithmetic, as in the flat loop below.
        const int gstride = 3 * nl;
        const int rb = c0 + 3 * sub;
        if (rb < c1) {
          typename CF::Team4BRec hd = cf.d_t4_hrec(rb);
          typename CF::Team4BRec e1 = cf.d_t4_hrec(rb + 1);
          typename CF::Team4BRec e2 = cf.d_t4_hrec(rb + 2);

          for (int r = rb; r < c1; r += gstride) {
            const int rn = (r + gstride < c1) ? r + gstride : r;
            const typename CF::Team4BRec nh = cf.d_t4_hrec(rn);
            const typename CF::Team4BRec n1 = cf.d_t4_hrec(rn + 1);
            const typename CF::Team4BRec n2 = cf.d_t4_hrec(rn + 2);
            T4_SCHED_BARRIER();

            KK_FLOAT ts[2][3], ds[2][3];
            auto seed_read = [&](const unsigned int w, KK_FLOAT (&t)[3], KK_FLOAT (&d)[3]) {
              const KK_FLOAT *const q0 = (const KK_FLOAT *) (pA + (w & 255u));
              const KK_FLOAT *const q1 = (const KK_FLOAT *) (pB + ((w >> 8) & 255u));
              const KK_FLOAT *const qq3 = (const KK_FLOAT *) (pAB + ((w >> 16) & 255u));
              t[0] = q0[0]; d[0] = q0[1];
              t[1] = q1[0]; d[1] = q1[1];
              t[2] = qq3[0]; d[2] = qq3[1];
            };
            seed_read(e1.off_a, ts[0], ds[0]);
            seed_read(e2.off_a, ts[1], ds[1]);

            const unsigned int wl = hd.off_a;
            KK_FLOAT tl[UM][3], dl[UM][3];
            for (int j = 0; j < UM; j++) {
              for (int p = 0; p < 3; p++) tl[j][p] = dl[j][p] = 0.0;
              if ((j > 0) && (j >= g)) continue;
              const KK_FLOAT *const q2 = (const KK_FLOAT *) (pC[j] + (wl & 255u));
              const KK_FLOAT *const q4 = (const KK_FLOAT *) (pAC[j] + ((wl >> 8) & 255u));
              const KK_FLOAT *const q5 = (const KK_FLOAT *) (pBC[j] + ((wl >> 16) & 255u));
              tl[j][0] = q2[0]; dl[j][0] = q2[1];
              tl[j][1] = q4[0]; dl[j][1] = q4[1];
              tl[j][2] = q5[0]; dl[j][2] = q5[1];
            }
            T4_SCHED_BARRIER();

            KK_FLOAT S = 0.0, Sij = 0.0, Sik = 0.0, Sjk = 0.0;
            const KK_FLOAT ce[2] = {e1.c, e2.c};
            for (int m = 0; m < 2; m++) {
              const KK_FLOAT t0 = ts[m][0], d0 = ds[m][0];
              const KK_FLOAT t1 = ts[m][1], d1 = ds[m][1];
              const KK_FLOAT t3 = ts[m][2], d3 = ds[m][2];
              const KK_FLOAT t01 = t0 * t1;
              const KK_FLOAT ct3 = ce[m] * t3;
              S   += t01 * ct3;
              Sij += d0 * t1 * ct3;
              Sik += t0 * d1 * ct3;
              Sjk += ce[m] * t01 * d3;
            }

            for (int j = 0; j < UM; j++) {
              if ((j > 0) && (j >= g)) continue;
              const KK_FLOAT t45 = tl[j][1] * tl[j][2];
              const KK_FLOAT L = tl[j][0] * t45;
              Eq[j]    += L * S;
              Fq[j][0] += L * Sij;
              Fq[j][1] += L * Sik;
              Fq[j][3] += L * Sjk;
              Fq[j][2] += dl[j][0] * t45 * S;
              Fq[j][4] += tl[j][0] * dl[j][1] * tl[j][2] * S;
              Fq[j][5] += tl[j][0] * tl[j][1] * dl[j][2] * S;
            }

            hd = nh;
            e1 = n1;
            e2 = n2;
          }
        }

#if defined(LMP_CHIMES_AMD_WAVE64)
        // combine the unit's lanes; every lane ends with the full sums
        for (int o = 1; o < nl; o <<= 1)
          for (int j = 0; j < UM; j++) {
            if ((j > 0) && (j >= g)) continue;
            Eq[j] += __shfl_xor(Eq[j], o, 64);
            for (int p = 0; p < 6; p++) Fq[j][p] += __shfl_xor(Fq[j][p], o, 64);
          }
#elif defined(KOKKOS_ENABLE_CUDA) && defined(__CUDA_ARCH__)
        // the same with warp shuffles; only the unit's nl aligned lanes take
        // part, since the units of a warp differ in nl and in g
        if (nl > 1) {
          unsigned lid;
          asm("mov.u32 %0, %%laneid;" : "=r"(lid));
          const unsigned umask = ((1u << nl) - 1u) << (lid & ~(unsigned) (nl - 1));
          for (int o = 1; o < nl; o <<= 1)
            for (int j = 0; j < UM; j++) {
              if ((j > 0) && (j >= g)) continue;
              Eq[j] += __shfl_xor_sync(umask, Eq[j], o);
              for (int p = 0; p < 6; p++) Fq[j][p] += __shfl_xor_sync(umask, Fq[j][p], o);
            }
        }
#endif
      } else {
        // poly_4B_permuted, with each basis value read from shared memory at the
        // coefficient's power instead of selected from a register array.  Two
        // coefficients per iteration, so their loads overlap; the sums still run
        // in coefficient order.  One quadruplet per entry here.
        KK_FLOAT E = 0.0, F0 = 0.0, F1 = 0.0, F2 = 0.0, F3 = 0.0, F4 = 0.0, F5 = 0.0;

        const char *const e0p = (const char *) b0;
        const char *const e1p = (const char *) b1;
        const char *const e2p = (const char *) (ent + scq[0] * ES);
        const char *const e3p = (const char *) b3;
        const char *const e4p = (const char *) (ent + ep4q[0] * ES);
        const char *const e5p = (const char *) (ent + ep5q[0] * ES);

        auto term = [&](const KK_FLOAT coeff, const unsigned int wa, const unsigned int wb) {
          const KK_FLOAT *const q0 = (const KK_FLOAT *) (e0p + (wa & 255u));
          const KK_FLOAT *const q1 = (const KK_FLOAT *) (e1p + ((wa >> 8) & 255u));
          const KK_FLOAT *const q2 = (const KK_FLOAT *) (e2p + ((wa >> 16) & 255u));
          const KK_FLOAT *const qq3 = (const KK_FLOAT *) (e3p + (wa >> 24));
          const KK_FLOAT *const qq4 = (const KK_FLOAT *) (e4p + (wb & 255u));
          const KK_FLOAT *const qq5 = (const KK_FLOAT *) (e5p + ((wb >> 8) & 255u));

          const KK_FLOAT t0 = q0[0], d0 = q0[1];
          const KK_FLOAT t1 = q1[0], d1 = q1[1];
          const KK_FLOAT t2 = q2[0], d2 = q2[1];
          const KK_FLOAT t3 = qq3[0], d3 = qq3[1];
          const KK_FLOAT t4 = qq4[0], d4 = qq4[1];
          const KK_FLOAT t5 = qq5[0], d5 = qq5[1];

          const KK_FLOAT t012 = t0 * t1 * t2;
          const KK_FLOAT t34 = t3 * t4;
          const KK_FLOAT t345 = t34 * t5;
          const KK_FLOAT ct345 = coeff * t345;

          E  += t012 * ct345;
          F0 += d0 * t1 * t2 * ct345;
          F1 += d1 * t0 * t2 * ct345;
          F2 += d2 * t0 * t1 * ct345;
          F3 += coeff * t012 * d3 * t4 * t5;
          F4 += coeff * t012 * t3 * d4 * t5;
          F5 += coeff * t012 * t34 * d5;
        };

        int cc = c0;
        for (; cc + 1 < c1; cc += 2) {
          const typename CF::Team4BRec ra = cf.d_t4_rec(cc);
          const typename CF::Team4BRec rb = cf.d_t4_rec(cc + 1);
          term(ra.c, ra.off_a, ra.off_b);
          term(rb.c, rb.off_a, rb.off_b);
        }
        if (cc < c1) {
          const typename CF::Team4BRec ra = cf.d_t4_rec(cc);
          term(ra.c, ra.off_a, ra.off_b);
        }

        Eq[0] = E;
        Fq[0][0] = F0; Fq[0][1] = F1; Fq[0][2] = F2;
        Fq[0][3] = F3; Fq[0][4] = F4; Fq[0][5] = F5;
      }

      // compute_4B from here on, per quadruplet of the unit.  The pairs ij, ik
      // and jk are the unit's seed, shared by its quadruplets: their force
      // scalars are summed over the lane's quadruplets and added once.
      KK_FLOAT fs0 = 0.0, fs1 = 0.0, fs3 = 0.0;
      bool fsd = false;
      for (int j = 0; j < UM; j++) {
        if ((j >= g) || ((j & (nl - 1)) != sub)) continue;

        const int sc = scq[j];
        const KK_FLOAT *const b2 = ent + sc * ES;
        const KK_FLOAT *const b4 = ent + ep4q[j] * ES;
        const KK_FLOAT *const b5 = ent + ep5q[j] * ES;

        const KK_FLOAT poly = Eq[j];
        KK_FLOAT dpoly_dx[6];
        for (int p = 0; p < 6; p++) dpoly_dx[p] = Fq[j][p];

        KK_FLOAT fcut[6], fcutderiv[6], rinv[6];
        fcut[0] = b0[EO_FC]; fcutderiv[0] = b0[EO_FC+1]; rinv[0] = b0[EO_R];
        fcut[1] = b1[EO_FC]; fcutderiv[1] = b1[EO_FC+1]; rinv[1] = b1[EO_R];
        fcut[2] = b2[EO_FC]; fcutderiv[2] = b2[EO_FC+1]; rinv[2] = b2[EO_R];
        fcut[3] = b3[EO_FC]; fcutderiv[3] = b3[EO_FC+1]; rinv[3] = b3[EO_R];
        fcut[4] = b4[EO_FC]; fcutderiv[4] = b4[EO_FC+1]; rinv[4] = b4[EO_R];
        fcut[5] = b5[EO_FC]; fcutderiv[5] = b5[EO_FC+1]; rinv[5] = b5[EO_R];

        const KK_FLOAT fcut_all = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[4] * fcut[5];

        KK_FLOAT fcut_5[6];
        fcut_5[0] = fcut[1] * fcut[2] * fcut[3] * fcut[4] * fcut[5];
        fcut_5[1] = fcut[0] * fcut[2] * fcut[3] * fcut[4] * fcut[5];
        fcut_5[2] = fcut[0] * fcut[1] * fcut[3] * fcut[4] * fcut[5];
        fcut_5[3] = fcut[0] * fcut[1] * fcut[2] * fcut[4] * fcut[5];
        fcut_5[4] = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[5];
        fcut_5[5] = fcut[0] * fcut[1] * fcut[2] * fcut[3] * fcut[4];

        KK_FLOAT force_scalar[6];
        for (int p = 0; p < 6; p++)
          force_scalar[p] = (fcut_all * dpoly_dx[p] + fcutderiv[p] * fcut_5[p] * poly) * rinv[p];

        fs0 += force_scalar[0];
        fs1 += force_scalar[1];
        fs3 += force_scalar[3];
        fsd = true;
        Kokkos::atomic_add(&fsa[sc * FS], force_scalar[2]);
        Kokkos::atomic_add(&fsa[ep4q[j] * FS], force_scalar[4]);
        Kokkos::atomic_add(&fsa[ep5q[j] * FS], force_scalar[5]);

        if (EVFLAG == 2) {
          if (cf.eflag) ev.evdwl += poly * fcut_all;
        } else if (EVFLAG) {
          KK_FLOAT energy = 0.0;
          if (cf.eflag) energy += poly * fcut_all;

          KK_FLOAT stensor[6];
          for (int n = 0; n < 6; n++) stensor[n] = 0.0;

          if (vflag_either) {
            // The six pair vectors as compute_4B receives them.
            const KK_FLOAT xa[4][3] = {{xi0, xi1, xi2},
                                       {sx[3*sa+0], sx[3*sa+1], sx[3*sa+2]},
                                       {sx[3*sb+0], sx[3*sb+1], sx[3*sb+2]},
                                       {sx[3*sc+0], sx[3*sc+1], sx[3*sc+2]}};
            const int pa[6] = {0, 0, 0, 1, 1, 2};
            const int pb[6] = {1, 2, 3, 2, 3, 3};
            for (int p = 0; p < 6; p++) {
              KK_FLOAT dr[3];
              for (int d = 0; d < 3; d++) dr[d] = xa[pb[p]][d] - xa[pa[p]][d];
              stensor[0] -= force_scalar[p] * dr[0] * dr[0];
              stensor[1] -= force_scalar[p] * dr[0] * dr[1];
              stensor[2] -= force_scalar[p] * dr[0] * dr[2];
              stensor[3] -= force_scalar[p] * dr[1] * dr[1];
              stensor[4] -= force_scalar[p] * dr[1] * dr[2];
              stensor[5] -= force_scalar[p] * dr[2] * dr[2];
            }
          }

          int atmidxlst[6][2];
          atmidxlst[0][0] = i;
          atmidxlst[0][1] = sidx[sa];
          atmidxlst[1][0] = i;
          atmidxlst[1][1] = sidx[sb];
          atmidxlst[2][0] = i;
          atmidxlst[2][1] = sidx[sc];

          ev_tally_mb<NEIGHFLAG>(4, 6, atmidxlst, energy, stensor, ev);
        }
      }
      if (fsd) {
        Kokkos::atomic_add(&fsa[sa * FS], fs0);
        Kokkos::atomic_add(&fsa[sb * FS], fs1);
        Kokkos::atomic_add(&fsa[ep3 * FS], fs3);
      }
    }

    team.team_barrier();

    if (tr <= NBKT) hist[tr] = 0;
    if (tr == 0) mi[T4_MI_M] = 0;
    cb0 += macc;
  }

  if (team4b_debug) {
    if (nbuilt) Kokkos::atomic_add(&mi[T4_MI_NB], nbuilt);
  }

  // G: flush.  A pair's accumulated scalar A gives +A*d to its first slot and
  // -A*d to its second (d = x_second - x_first), as compute_4B's per-pair force
  // terms do; slot-slot pairs go into per-slot vectors first so every atom gets
  // one global update per component.  The last chunk's closing barrier already
  // ended all evaluation and the vectors were cleared during it; without any
  // chunk they are cleared here.

  if (nc == 0) {
    for (int m = tr; m < 3 * T4_SCAP + 4; m += ts) vv[m] = 0.0;
    team.team_barrier();
  }

  for (int p = tr; p < np; p += ts) {
    const KK_FLOAT A = fsa[(ns + p) * FS];
    if (A == static_cast<KK_FLOAT>(0.0)) continue;
    const int u = pair_chimes_t4_row(pbase, ns, p);
    const int v = pair_chimes_t4_select(adjb[u] & pair_chimes_t4_above(u), p - pbase[u]);
    for (int d = 0; d < 3; d++) {
      const KK_FLOAT fd = A * (sx[3*v+d] - sx[3*u+d]);
      Kokkos::atomic_add(&vv[3*u+d], fd);
      Kokkos::atomic_add(&vv[3*v+d], -fd);
    }
  }

  // Energy-only steps: this owner's energy, one partial per wave after the
  // slot vectors, summed in wave order once the barrier below has passed.
  [[maybe_unused]] KK_ACC_FLOAT eown = 0.0;
  if constexpr (EVFLAG == 2) {
#if defined(LMP_CHIMES_AMD_WAVE64)
    KK_ACC_FLOAT e = ev.evdwl;
    for (int d = 32; d >= 1; d >>= 1) e += __shfl_down(e, d, 64);
    if ((tr & 63) == 0) ((KK_ACC_FLOAT *) (vv + T4_VV_E))[tr >> 6] = e;
#else
    eown = ev.evdwl;
    team.team_reduce(Kokkos::Sum<KK_ACC_FLOAT>(eown));
#endif
    ev.evdwl = 0.0;
  }

  team.team_barrier();

  auto slot_flush = [&](const int s, KK_FLOAT &fi0, KK_FLOAT &fi1, KK_FLOAT &fi2) {
    const KK_FLOAT A = fsa[s * FS];
    KK_FLOAT dr[3];
    dr[0] = sx[3*s+0] - xi0;
    dr[1] = sx[3*s+1] - xi1;
    dr[2] = sx[3*s+2] - xi2;
    const KK_FLOAT f0 = vv[3*s+0] - A * dr[0];
    const KK_FLOAT f1 = vv[3*s+1] - A * dr[1];
    const KK_FLOAT f2 = vv[3*s+2] - A * dr[2];
    if ((f0 != static_cast<KK_FLOAT>(0.0)) || (f1 != static_cast<KK_FLOAT>(0.0)) || (f2 != static_cast<KK_FLOAT>(0.0))) {
      const int n = sidx[s];
      a_f(n,0) += f0;
      a_f(n,1) += f1;
      a_f(n,2) += f2;
    }
    fi0 = A * dr[0];
    fi1 = A * dr[1];
    fi2 = A * dr[2];
  };

#if defined(LMP_CHIMES_AMD_WAVE64)
  // ns <= 64: the first wave holds every slot and reduces the owner's force
  // across its lanes, so no further barrier is needed
  if (tr < T4_SCAP) {
    KK_FLOAT fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;
    if (tr < ns) slot_flush(tr, fi0, fi1, fi2);
    for (int d = 32; d >= 1; d >>= 1) {
      fi0 += __shfl_down(fi0, d, 64);
      fi1 += __shfl_down(fi1, d, 64);
      fi2 += __shfl_down(fi2, d, 64);
    }
    if (tr == 0) {
      a_f(i,0) += fi0;
      a_f(i,1) += fi1;
      a_f(i,2) += fi2;
      if (team4b_debug) Kokkos::atomic_add(&d_t4_nquad(), (unsigned long long) mi[T4_MI_NB]);
      if constexpr (EVFLAG == 2) {
        const KK_ACC_FLOAT *const ew = (const KK_ACC_FLOAT *) (vv + T4_VV_E);
        KK_ACC_FLOAT e = 0.0;
        for (int w = 0; w < (ts + 63) / 64; w++) e += ew[w];
        d_t4_epart(i) = e;
      }
    }
  }
#else
  for (int s = tr; s < ns; s += ts) {
    KK_FLOAT fi0, fi1, fi2;
    slot_flush(s, fi0, fi1, fi2);
    if (fi0 != 0.0) Kokkos::atomic_add(&vv[3*T4_SCAP+0], fi0);
    if (fi1 != 0.0) Kokkos::atomic_add(&vv[3*T4_SCAP+1], fi1);
    if (fi2 != 0.0) Kokkos::atomic_add(&vv[3*T4_SCAP+2], fi2);
  }

  team.team_barrier();

  if (tr == 0) {
    a_f(i,0) += vv[3*T4_SCAP+0];
    a_f(i,1) += vv[3*T4_SCAP+1];
    a_f(i,2) += vv[3*T4_SCAP+2];
    if (team4b_debug) Kokkos::atomic_add(&d_t4_nquad(), (unsigned long long) mi[T4_MI_NB]);
    if constexpr (EVFLAG == 2) d_t4_epart(i) = eown;
  }
#endif
}

/* ----------------------------------------------------------------------
   One quadruplet the flat way: Compute4Body's body for given atoms.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::team4b_quad(const int i, const int j, const int k, const int l,
                                               EV_FLOAT &ev) const
{
  const auto v_f = ScatterViewHelper<NeedDup_v<NEIGHFLAG,DeviceType>,decltype(dup_f),decltype(ndup_f)>::get(dup_f,ndup_f);
  const auto a_f = v_f.template access<AtomicDup_v<NEIGHFLAG,DeviceType>>();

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
  for (int idx = 0; idx < 4*CHDIM; idx++) force_4b[idx] = 0.0;

  KK_FLOAT stensor[6];
  for (int n = 0; n < 6; n++) stensor[n] = 0.0;

  chimes_calculatorKK.compute_4B(dist_4b, dr_4b, typ_idxs_4b, force_4b, stensor, energy);

  for (int idx = 0; idx < 3; idx++) {
    a_f(i,idx) += force_4b[idx];
    a_f(j,idx) += force_4b[CHDIM+idx];
    a_f(k,idx) += force_4b[2*CHDIM+idx];
    a_f(l,idx) += force_4b[3*CHDIM+idx];
  }

  if (EVFLAG == 2) {
    Kokkos::atomic_add(&d_t4_epart(i), (KK_ACC_FLOAT) energy);
  } else if (EVFLAG) {
    int atmidxlst[6][2];
    atmidxlst[0][0] = i;
    atmidxlst[0][1] = j;
    atmidxlst[1][0] = i;
    atmidxlst[1][1] = k;
    atmidxlst[2][0] = i;
    atmidxlst[2][1] = l;
    ev_tally_mb<NEIGHFLAG>(4, 6, atmidxlst, energy, stensor, ev);
  }
}

/* ----------------------------------------------------------------------
   Direct kernel: owners with more slots than an adjacency word holds.  A
   work item is one listed owner and one position of its neighbor list: it
   applies neigh_2B_item's tests to that neighbor as j, then walks
   ComputeNeigh3Body's k loop and ComputeNeigh4Body's l loop with their
   predicates unchanged, evaluating each quadruplet by compute_4B.  A fixed
   thread count strides over the items, so an empty list costs one counter
   read per thread.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam4BDirect<NEIGHFLAG,EVFLAG>,
                                               const int &ii) const
{
  EV_FLOAT ev;
  this->template operator()<NEIGHFLAG,EVFLAG>(TagPairCHIMESTeam4BDirect<NEIGHFLAG,EVFLAG>(), ii, ev);
}

template<class DeviceType>
template<int NEIGHFLAG, int EVFLAG>
KOKKOS_INLINE_FUNCTION
void PairCHIMESKokkos<DeviceType>::operator() (TagPairCHIMESTeam4BDirect<NEIGHFLAG,EVFLAG>,
                                               const int &tid, EV_FLOAT &ev) const
{
  const int nover = d_t4_stat(T4_ST_N3);
  if (nover == 0) return;

  const auto &cf = chimes_calculatorKK;
  const int natmtyps = cf.natmtyps;
  const KK_FLOAT skin = mb_skin;
  const long mn = (long) d_neighbors.extent(1);
  const long nitem = (long) nover * mn;

  for (long item = tid; item < nitem; item += T4_NDIRECT) {
    const int i = d_t4_list(2 * t4_nlist + (int) (item / mn));
    const int jj = (int) (item % mn);
    const int jnum = d_numneigh[i];
    if (jj >= jnum) continue;

    const tagint itag = tag[i];
    const int ti = d_chimes_type[type[i]-1];
    const uint64_t *const mask3_i = &d_mask3[(size_t) i * mask_words];
    const uint64_t *const mask4_i = &d_mask4[(size_t) i * mask_words];
    const int nword = (jnum + 63) >> 6;

    // neigh_2B_item
    const int j = d_neighbors(i,jj) & NEIGHMASK;
    const tagint jtag = tag[j];
    if (j == i) continue;
    if (jtag <= itag) continue;
    const KK_FLOAT distsq_ij = get_distsq(i,j);
    if (distsq_ij >= maxcut_2b_padded_sq) continue;
    const int tj = d_chimes_type[type[j]-1];
    {
      const int pair_idx = cf.c_atom_int_pair_map(ti*natmtyps + tj);
      const KK_FLOAT cutoff_ij = cf.c_chimes_2b_cutoff(pair_idx,1) + skin;
      if (distsq_ij >= cutoff_ij*cutoff_ij) continue;
    }

    // ComputeNeigh3Body
    if (distsq_ij >= maxcut_3b_padded_sq) continue;

    for (int wk = 0; wk < nword; wk++) {
      uint64_t mk = mask3_i[wk];
      if (wk == nword - 1) {
        const int rem = jnum - (wk << 6);
        if (rem < 64) mk &= ((uint64_t) 1 << rem) - 1;
      }
      while (mk) {
        const int kk = (wk << 6) + Kokkos::Experimental::countr_zero_builtin(mk);
        mk &= mk - 1;

        const int k = d_neighbors(i,kk) & NEIGHMASK;
        const tagint ktag = tag[k];
        if ((k == i) || (k == j)) continue;
        if ((ktag < itag) || (ktag < jtag)) continue;

        const KK_FLOAT distsq_ik = get_distsq(i,k);
        const KK_FLOAT distsq_jk = get_distsq(j,k);
        if ((distsq_ik >= maxcut_3b_padded_sq) || (distsq_jk >= maxcut_3b_padded_sq)) continue;

        const int tk = d_chimes_type[type[k]-1];
        const int type_idx = ti*natmtyps*natmtyps + tj*natmtyps + tk;
        const int tripidx = cf.c_atom_int_trip_map[type_idx];
        if (tripidx < 0) continue;

        const KK_FLOAT cutoff_0 = cf.c_chimes_3b_cutoff(tripidx,cf.c_pair_int_trip_map(type_idx,0),1) + skin;
        if (distsq_ij >= cutoff_0*cutoff_0) continue;
        const KK_FLOAT cutoff_1 = cf.c_chimes_3b_cutoff(tripidx,cf.c_pair_int_trip_map(type_idx,1),1) + skin;
        if (distsq_ik >= cutoff_1*cutoff_1) continue;
        const KK_FLOAT cutoff_2 = cf.c_chimes_3b_cutoff(tripidx,cf.c_pair_int_trip_map(type_idx,2),1) + skin;
        if (distsq_jk >= cutoff_2*cutoff_2) continue;

        if ((distsq_ij >= maxcut_4b_padded_sq) || (distsq_ik >= maxcut_4b_padded_sq) ||
            (distsq_jk >= maxcut_4b_padded_sq)) continue;

        // ComputeNeigh4Body
        for (int wl = 0; wl < nword; wl++) {
          uint64_t ml = mask4_i[wl];
          if (wl == nword - 1) {
            const int rem = jnum - (wl << 6);
            if (rem < 64) ml &= ((uint64_t) 1 << rem) - 1;
          }
          while (ml) {
            const int ll = (wl << 6) + Kokkos::Experimental::countr_zero_builtin(ml);
            ml &= ml - 1;

            const int l = d_neighbors(i,ll) & NEIGHMASK;
            const tagint ltag = tag[l];
            if ((l == i) || (l == j) || (l == k)) continue;
            if ((ltag < itag) || (ltag < jtag) || (ltag < ktag)) continue;

            const KK_FLOAT distsq_il = get_distsq(i,l);
            const KK_FLOAT distsq_jl = get_distsq(j,l);
            if (distsq_jl >= maxcut_4b_padded_sq) continue;
            const KK_FLOAT distsq_kl = get_distsq(k,l);
            if (distsq_kl >= maxcut_4b_padded_sq) continue;

            const int tl = d_chimes_type[type[l]-1];
            const int idx = ti*natmtyps*natmtyps*natmtyps + tj*natmtyps*natmtyps + tk*natmtyps + tl;
            const int quadidx = cf.c_atom_int_quad_map[idx];
            if (quadidx < 0) continue;

            const KK_FLOAT c0 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,0),1) + skin;
            if (distsq_ij >= c0*c0) continue;
            const KK_FLOAT c1 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,1),1) + skin;
            if (distsq_ik >= c1*c1) continue;
            const KK_FLOAT c2 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,2),1) + skin;
            if (distsq_il >= c2*c2) continue;
            const KK_FLOAT c3 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,3),1) + skin;
            if (distsq_jk >= c3*c3) continue;
            const KK_FLOAT c4 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,4),1) + skin;
            if (distsq_jl >= c4*c4) continue;
            const KK_FLOAT c5 = cf.c_chimes_4b_cutoff(quadidx,cf.c_pair_int_quad_map(idx,5),1) + skin;
            if (distsq_kl >= c5*c5) continue;

            if (team4b_debug) Kokkos::atomic_add(&d_t4_nquad(), 1ULL);
            team4b_quad<NEIGHFLAG,EVFLAG>(i, j, k, l, ev);
          }
        }
      }
    }
  }
}

/* ----------------------------------------------------------------------
   Host: decide once per step whether the team path runs.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairCHIMESKokkos<DeviceType>::team4b_select()
{
  using CF = chimesFFKokkos<DeviceType>;

  if (team4b_mode < 0) {
    // internal debug switches, see chimes_debug_switch()
    team4b_mode = chimes_debug_switch(lmp, "CHIMES_TEAM4B", 1);
    team4b_debug = chimes_debug_switch(lmp, "CHIMES_TEAM4B_DEBUG", 0);

    t4_tsize[0] = 256;
    t4_tsize[1] = 512;
    t4_tsize[2] = 256;
    t4_tsize[3] = 256;
    t4_qcap = 512;
    t4_hoist = 1;
    t4_unit = T4_UMAX;
    t4_lanes = 1 << T4_LLOG;

    // Entries per tier: the most that fit the shared memory a team may use
    // (tier 0 a share that leaves room for teams0 teams per CU, tier 1 the
    // whole T4_SMEM), less the 16 bytes of alignment slack this kernel requests
    // and what Kokkos reserves (8 * (team size + 2) bytes).  Shared memory is
    // allocated in 512-byte granules.
    const int nt = chimes_calculatorKK.natmtyps;
    // At four teams per CU the share is one granule less than a quarter: the
    // allocation is a few bytes over the layout total and would round up.
    const int smem = MIN(T4_SMEM, (int) Kokkos::TeamPolicy<DeviceType>::scratch_size_max(0));
    const int share0 = (T4_TEAMS0 >= 4) ? (smem / T4_TEAMS0) - 512 : (smem / T4_TEAMS0);
    const int budget[2] = {share0 & ~511, smem};
    int ecap2 = 0;                              // tier 0 at two teams per CU
    for (int t = 0; t < 2; t++) {
      const PairCHIMEST4Layout base = pair_chimes_t4_layout(0, t4_qcap, t4_tsize[t], nt, CF::T4_NBUCKET);
      const int reserve = 16 + 8 * (t4_tsize[t] + 2);
      const int avail = budget[t] - base.total - reserve;
      t4_ecap[t] = MAX(avail / (T4_EDBL * (int) sizeof(KK_FLOAT)), 2 * T4_SCAP);
      if (t == 0) ecap2 = MAX((smem / 2 - base.total - reserve) / (T4_EDBL * (int) sizeof(KK_FLOAT)), 2 * T4_SCAP);
    }
    // The middle tier: two teams per CU.  It takes the owners tier 0 hands on
    // that fit its layout, depending on the owner count (see team4b_compute);
    // off where tier 0 runs at that occupancy already.
    {
      const PairCHIMEST4Layout base = pair_chimes_t4_layout(0, t4_qcap, t4_tsize[3], nt, CF::T4_NBUCKET);
      const int reserve = 16 + 8 * (t4_tsize[3] + 2);
      t4_ecap[3] = MAX((smem / 2 - base.total - reserve) / (T4_EDBL * (int) sizeof(KK_FLOAT)), 2 * T4_SCAP);
    }
    if (t4_ecap[3] <= t4_ecap[0]) t4_ecap[3] = 0;
    t4_nsdirect = T4_SCAP;
    t4_ecap[2] = T4_GCAP;
    t4_split = (MAX(t4_ecap[0], t4_ecap[3]) + t4_ecap[1]) / 2;

    // The energy/virial variant runs two teams per CU (it has more registers
    // live), and its reduction takes a little more shared memory (measured 512
    // bytes at 256 threads); give it its own capacity.
    t4_ecap0_ev = MAX(ecap2 - (1024 / (T4_EDBL * (int) sizeof(KK_FLOAT)) + 1), 2 * T4_SCAP);


    if ((comm->me == 0) && team4b_mode && team4b_debug)
      utils::logmesg(lmp, "ChIMES/kk: 4-body owner-team kernel {} (entries tier 0 / middle / 1 / 2 "
                     "{} / {} / {} / {}, queue {}, team sizes {} / {} / {} / {}){}\n",
                     chimes_calculatorKK.team4b_ok ? "on" : "unavailable", t4_ecap[0], t4_ecap[3],
                     t4_ecap[1], t4_ecap[2], t4_qcap, t4_tsize[0], t4_tsize[3], t4_tsize[1], t4_tsize[2],
                     team4b_debug ? ", debug counts" : "");
  }

  t4_on = (team4b_mode != 0) && (chimes_calculatorKK.poly_orders[2] > 0) &&
          chimes_calculatorKK.team4b_ok;

  // Per owner type and queue bucket: the coefficient groups of a unit (the
  // seed-hoisted layout's groups of the bucket's type; the most, if types
  // share the bucket), from which the lanes per unit are chosen.  Rebuilt
  // with the coefficient tables.
  const auto &cf = chimes_calculatorKK;
  const int nt = cf.natmtyps;
  if (t4_on && ((t4_bng_of != cf.d_t4_hbeg.data()) ||
                (d_t4_bng.extent(0) != (size_t) nt * CF::T4_NBUCKET))) {
    d_t4_bng = Kokkos::View<int*,DeviceType>("chimes:t4_bng", (size_t) nt * CF::T4_NBUCKET);
    auto h_bkt = Kokkos::create_mirror_view_and_copy(LMPHostType(), cf.d_t4_bkt);
    auto h_hbeg = Kokkos::create_mirror_view_and_copy(LMPHostType(), cf.d_t4_hbeg);
    auto h_hend = Kokkos::create_mirror_view_and_copy(LMPHostType(), cf.d_t4_hend);
    auto h_bng = Kokkos::create_mirror_view(d_t4_bng);
    for (int m = 0; m < (int) h_bng.extent(0); m++) h_bng(m) = 0;
    const int nt3 = nt * nt * nt;
    for (int idx = 0; idx < nt3 * nt; idx++) {
      const int m = (idx / nt3) * CF::T4_NBUCKET + h_bkt(idx);
      h_bng(m) = MAX(h_bng(m), (h_hend(idx) - h_hbeg(idx)) / 3);
    }
    Kokkos::deep_copy(d_t4_bng, h_bng);
    t4_bng_of = cf.d_t4_hbeg.data();
  }
}

/* ----------------------------------------------------------------------
   Host: launch the tiers and the Direct kernel for this step.
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NEIGHFLAG>
void PairCHIMESKokkos<DeviceType>::team4b_compute(EV_FLOAT &ev_out)
{
  using CF = chimesFFKokkos<DeviceType>;
  typedef typename DeviceType::execution_space exec_space;

  const int nlocal = atom->nlocal;
  const int nt = chimes_calculatorKK.natmtyps;

  // four lists of up to nlocal owners: tier 1 (two-ended), tier 2, Direct, middle
  if (t4_nlist < MAX(nlocal,1)) {
    t4_nlist = MAX(nlocal,1);
    d_t4_list = Kokkos::View<int*,DeviceType>("chimes:t4_list", 4 * (size_t) t4_nlist);
  }
  if (d_t4_stat.extent(0) < T4_ST_N)
    d_t4_stat = Kokkos::View<int*,DeviceType>("chimes:t4_stat", T4_ST_N);

  // persistent teams: tier 0 as many per CU as its layout and launch bounds
  // allow (T4_TEAMS0, two for the energy/virial reduction), tier 1 one per CU
  // (its layout takes the whole shared memory), tier 2 two per CU, each with
  // its own slice of the global table
  const int ncu = MAX(1, (int) (exec_space().concurrency() / 2048));
  const int nteam1 = ncu;
  const int nteam2 = 2 * ncu;
  const int nteamm = 2 * ncu;                   // middle tier: two per CU

  // The middle tier takes the medium owners off tier 1, which pays when there
  // are enough of them for tier 1 and its own teams to run at full rate.  With
  // fewer, tier 1's time is set by its longest chain of owners and the extra
  // launch costs more than the middle tier saves (TATB on one MI300A GCD, both
  // tiers per step: 24576 atoms -187 us, 12288 -64 us, 6144 0).  For this call
  // then its owners stay with tier 1; the kernels read t4_ecap from their copy
  // of this object.
  const int ecapm = t4_ecap[T4_TMID];
  const bool mid = (ecapm > 0) && (inum >= T4_MIDMIN * ncu);
  if (!mid) t4_ecap[T4_TMID] = 0;
  if (d_t4_gent.extent(0) < (size_t) nteam2 * T4_GCAP * T4_EDBL)
    d_t4_gent = Kokkos::View<KK_FLOAT*,DeviceType>(
        Kokkos::view_alloc("chimes:t4_gent", Kokkos::WithoutInitializing),
        (size_t) nteam2 * T4_GCAP * T4_EDBL);

  Kokkos::deep_copy(exec_space(), d_t4_stat, 0);
  if (team4b_debug) Kokkos::deep_copy(exec_space(), d_t4_nquad, 0ULL);

  // Steps that need the global energy alone (most thermo steps: the virial
  // comes from fdotr) run the EVFLAG == 2 kernels, which do not reduce: each
  // owner's energy goes to d_t4_epart and is summed below in a fixed order.
  const bool eonly = evflag && !eflag_atom && !vflag_either;
  const bool reduce = evflag && !eonly;
  if (eonly && ((int) d_t4_epart.extent(0) < MAX(nlocal,1)))
    d_t4_epart = Kokkos::View<KK_ACC_FLOAT*,DeviceType>(
        Kokkos::view_alloc("chimes:t4_epart", Kokkos::WithoutInitializing), MAX(nlocal,1));

  // Kokkos may allow fewer threads per team for the reducing (energy/virial)
  // variants; the layout only shrinks with the team size, so clamping is safe.
  int tsz[4] = {t4_tsize[0], t4_tsize[1], t4_tsize[2], t4_tsize[3]};
  if (reduce)
    for (int t = 0; t < 4; t++) tsz[t] = MIN(tsz[t], 256);

  // The kernels read t4_ecap from their copy of this object, so the
  // energy/virial capacity is swapped in for this launch and restored below.
  const int ecap0 = t4_ecap[0];
  if (reduce) t4_ecap[0] = t4_ecap0_ev;
  const int nteam0 = MAX(1, MIN(inum, (reduce ? 2 : T4_TEAMS0) * ncu));

  size_t shmem[4];
  for (int t = 0; t < 4; t++)
    shmem[t] = (size_t) pair_chimes_t4_layout((t == 2) ? 0 : t4_ecap[t], t4_qcap, tsz[t], nt,
                                              CF::T4_NBUCKET).total + 16;

#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
  using B0 = Kokkos::LaunchBounds<256,T4_TEAMS0>;
  using B0R = Kokkos::LaunchBounds<256,2>;      // the energy/virial reduction
  using BM = Kokkos::LaunchBounds<256,2>;
  using B1 = Kokkos::LaunchBounds<512,1>;
  using B2 = Kokkos::LaunchBounds<256,1>;
#else
  using B0 = Kokkos::LaunchBounds<>;
  using B0R = Kokkos::LaunchBounds<>;
  using BM = Kokkos::LaunchBounds<>;
  using B1 = Kokkos::LaunchBounds<>;
  using B2 = Kokkos::LaunchBounds<>;
#endif

  EV_FLOAT ev;

  if (eonly) {
    chimes_for("CHIMESTeam4B_0",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,2,0>,B0>(nteam0, tsz[0])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[0])));
    if (mid)
      chimes_for("CHIMESTeam4B_M",
          Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,2,T4_TMID>,BM>(nteamm, tsz[3])
          .set_scratch_size(0, Kokkos::PerTeam(shmem[3])));
    chimes_for("CHIMESTeam4B_1",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,2,1>,B1>(nteam1, tsz[1])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[1])));
    chimes_for("CHIMESTeam4B_2",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,2,2>,B2>(nteam2, tsz[2])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[2])));
    chimes_for("CHIMESTeam4BDirect",
        Kokkos::RangePolicy<DeviceType,TagPairCHIMESTeam4BDirect<NEIGHFLAG,2>>(0, T4_NDIRECT));
    const auto l_epart = d_t4_epart;
    const auto l_ilist = d_ilist;
    KK_ACC_FLOAT esum = 0.0;
    Kokkos::parallel_reduce("CHIMESTeam4BEnergy", Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, KK_ACC_FLOAT &e) { e += l_epart(l_ilist(ii)); }, esum);
    ev.evdwl += esum;
  } else if (evflag) {
    EV_FLOAT e0, e1, e2, e3, em;
    Kokkos::parallel_reduce("CHIMESTeam4B_0",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,1,0>,B0R>(nteam0, tsz[0])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[0])), *this, e0);
    if (mid)
      Kokkos::parallel_reduce("CHIMESTeam4B_M",
          Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,1,T4_TMID>,BM>(nteamm, tsz[3])
          .set_scratch_size(0, Kokkos::PerTeam(shmem[3])), *this, em);
    Kokkos::parallel_reduce("CHIMESTeam4B_1",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,1,1>,B1>(nteam1, tsz[1])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[1])), *this, e1);
    Kokkos::parallel_reduce("CHIMESTeam4B_2",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,1,2>,B2>(nteam2, tsz[2])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[2])), *this, e2);
    Kokkos::parallel_reduce("CHIMESTeam4BDirect",
        Kokkos::RangePolicy<DeviceType,TagPairCHIMESTeam4BDirect<NEIGHFLAG,1>>(0, T4_NDIRECT), *this, e3);
    ev += e0;
    ev += em;
    ev += e1;
    ev += e2;
    ev += e3;
  } else {
    chimes_for("CHIMESTeam4B_0",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,0,0>,B0>(nteam0, tsz[0])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[0])));
    if (mid)
      chimes_for("CHIMESTeam4B_M",
          Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,0,T4_TMID>,BM>(nteamm, tsz[3])
          .set_scratch_size(0, Kokkos::PerTeam(shmem[3])));
    chimes_for("CHIMESTeam4B_1",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,0,1>,B1>(nteam1, tsz[1])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[1])));
    chimes_for("CHIMESTeam4B_2",
        Kokkos::TeamPolicy<DeviceType,TagPairCHIMESTeam4B<NEIGHFLAG,0,2>,B2>(nteam2, tsz[2])
        .set_scratch_size(0, Kokkos::PerTeam(shmem[2])));
    chimes_for("CHIMESTeam4BDirect",
        Kokkos::RangePolicy<DeviceType,TagPairCHIMESTeam4BDirect<NEIGHFLAG,0>>(0, T4_NDIRECT));
  }

  ev_out = ev;
  t4_ecap[0] = ecap0;
  t4_ecap[T4_TMID] = ecapm;

  if (team4b_debug) {
    auto h_stat = Kokkos::create_mirror_view_and_copy(LMPHostType(), d_t4_stat);
    auto h_nquad = Kokkos::create_mirror_view_and_copy(LMPHostType(), d_t4_nquad);
    if (comm->me == 0)
      utils::logmesg(lmp, "ChIMES/kk team4b step {}: quadruplets {} (flat build {}); owners by tier "
                     "(0 / middle / 1 / 2) {} / {} / {} / {}, direct {}; listed {} / {}+{} / {}, "
                     "fetched {} / {} / {}; max slots {}, max pairs {}; {} CUs\n",
                     update->ntimestep, h_nquad(), tot_4mers, h_stat(T4_ST_NT0),
                     h_stat(T4_ST_NT0+T4_TMID), h_stat(T4_ST_NT0+1), h_stat(T4_ST_NT0+2),
                     h_stat(T4_ST_N3), h_stat(T4_ST_NM), h_stat(T4_ST_N1F), h_stat(T4_ST_N1B),
                     h_stat(T4_ST_N2), h_stat(T4_ST_FM), h_stat(T4_ST_F1), h_stat(T4_ST_F2),
                     h_stat(T4_ST_MAXNS), h_stat(T4_ST_MAXNP), ncu);
    if (comm->me == 0) {
      std::string u = "ChIMES/kk team4b queued units by size (1..3), tier 0 / 1 / 2 / middle:";
      for (int t = 0; t < 4; t++)
        for (int g = 0; g < T4_UMAX; g++) u += fmt::format(" {}", h_stat(T4_ST_NU + T4_UMAX * t + g));
      utils::logmesg(lmp, u + "\n");
    }
  }
}

}    // namespace LAMMPS_NS

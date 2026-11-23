/*
    ChIMES Calculator
    Copyright (C) 2020 Rebecca K. Lindsey, Nir Goldman, and Laurence E. Fried
    Contributing Author: Stan Moore (2025)
*/

#ifndef _chimesFF_KOKKOS_h
#define _chimesFF_KOKKOS_h

#include "chimesFF.h"
#include "kokkos_type.h"
#include "memory_kokkos.h"

#include<iostream>
#include<iomanip>
#include<fstream>
#include<string>
#include<sstream>
#include<cstdlib>
#include<algorithm>
#include<cmath>
#include<map>

#define pi 3.14159265359

constexpr int MAX_2B_POLY = 13;
constexpr int MAX_3B_POLY = 9;
constexpr int MAX_4B_POLY = 4;

// Notes:
//
// 1. A Morse-style coordinate transformation is hard-coded (see set_cheby_polys)
// 2. Polynomials are hard-coded over the domain [-1,1]
// 3. A cubic style cutoff is assumed, and Tersoff is the only other style considered (see get_fcut)


#define CHDIM 3 // The number of spatial dimensions.

// Largest growth of the monomial rewrite of the 3-body cube (see
// build_grouped_tables) the device path accepts with single-precision
// arithmetic.
constexpr double CHIMES_MONO_MAX_GROWTH_SP = 32.0;

// The coefficients of get_fcut's Tersoff ramp series, a[k] and b[k] interleaved
// (the same values), for team4b_fcut, which reads them from this table one pair
// per step of a rolled loop instead of holding all twenty in registers.
// The loop indexes the table at run time, so device code reads it from memory:
// CUDA needs it in constant memory, since a constexpr array lives on the host.
#if defined(KOKKOS_ENABLE_CUDA) && defined(__CUDACC__)
__constant__ constexpr KK_FLOAT CHIMES_FCUT_AB[20] = {
#else
constexpr KK_FLOAT CHIMES_FCUT_AB[20] = {
#endif
  3.14159265359000006157e+00,  3.14159265359000006157e+00,
  -5.16771278005099077291e+00, -1.55031383401529723187e+01,
  2.55016403987818485177e+00,  1.27508201993909242589e+01,
  -5.99264529321068328827e-01, -4.19485170524747807974e+00,
  8.21458866111769159257e-02,  7.39312979500592271087e-01,
  -7.37043094571968905593e-03, -8.10747404029165813499e-02,
  4.66302805768011756956e-04,  6.06193647498415311148e-03,
  -2.19153534478518640662e-05, -3.28730301717777937277e-04,
  7.95205400148441492740e-07,  1.35184918025235052707e-05,
  -2.29484289972985861299e-08, -4.36020150948673113306e-07};
#define USE_DISTANCE_TENSOR 0 // Use tensor of distances in computing stresses.

template<class DeviceType>
class chimesFFKokkos : public chimesFF
{
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  ////////////////////////
  // General parameters
  ////////////////////////

  int d_poly_orders[3];    // [bodiedness-1]; i.e. 12 = 2-body only, 12th order; 12 5 = 2+3-body, 0 5 = 3-body only, 5th order

  ////////////////////////
  // Functions
  ////////////////////////

  chimesFFKokkos();
  ~chimesFFKokkos() override;

  // Lean copy: see the definition.  Kokkos copies this object on every launch.
  chimesFFKokkos(const chimesFFKokkos &other);
  chimesFFKokkos &operator=(const chimesFFKokkos &) = delete;

  void read_parameters(std::string paramfile) override;

  KOKKOS_INLINE_FUNCTION
  void compute_1B(const int typ_idx, KK_FLOAT & energy) const;

  // 2+B compute functions overloaded with force_scalar var for compatibility with LAMMPS

  KOKKOS_INLINE_FUNCTION
  void compute_2B(const KK_FLOAT dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const;

  KOKKOS_INLINE_FUNCTION
  void compute_2B(const KK_FLOAT dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT& force_scalar) const;

  KOKKOS_FORCEINLINE_FUNCTION
  void compute_3B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const;

  KOKKOS_FORCEINLINE_FUNCTION
  void compute_3B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force,KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT* force_scalar) const;

  KOKKOS_FORCEINLINE_FUNCTION
  void compute_4B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy) const;

  KOKKOS_FORCEINLINE_FUNCTION
  void compute_4B(const KK_FLOAT* dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force, KK_FLOAT* stress, KK_FLOAT & energy, KK_FLOAT* force_scalar) const;

  // Functions to aid using ChIMES Calculator for fitting

  void build_pair_int_trip_map() override;
  void build_pair_int_quad_map() override;

  int eflag,vflag;

 private:

  typename AT::t_kkfloat_1d d_morse_var;      // [npairs]; morse_lambda
  typename AT::t_kkfloat_1d_const_um c_morse_var;

  KK_FLOAT d_penalty_params[2]; // [2];  Second dimension: [0] = A_pen, [1] = d_pen

  // inner_smooth_distance and fcut_var in the device arithmetic's precision
  // (the base class keeps them in double), so a mixed-precision build does
  // not evaluate the expressions that use them in double
  KK_FLOAT smooth_kk = 0.0, fcut_var_kk = 0.0;
  typename AT::t_kkfloat_1d d_energy_offsets; // [natmtyps]; Single atom ChIMES energies
  typename AT::t_kkfloat_1d_const_um c_energy_offsets;

 public:

  ////////////////////////
  // Definitions for pair, triplet, and quadruplet types
  ////////////////////////

  // 2-body maps

  typename AT::t_int_1d d_atom_int_pair_map; // [nmaps] "fast" maps, based on atom type index
  typename AT::t_int_1d_const_um c_atom_int_pair_map;

  // 3-body maps

  typename AT::t_int_1d d_atom_int_trip_map;    // [nmaps] "fast" maps, based on atom type index         // gives the correspoding parameter index (i.e. 3) for a unique integer built from type index of three atoms of arbitrary order
  typename AT::t_int_1d_const_um c_atom_int_trip_map;

  typename AT::t_int_2d d_pair_int_trip_map;  // Gives the atom pair indices for an arbitrary triplet of atom types.
  typename AT::t_int_2d_const_um c_pair_int_trip_map;

  // 4-body maps

  typename AT::t_int_1d d_atom_int_quad_map; // [nmaps] "fast" maps, based on atom type index         // gives the correspoding parameter index (i.e. 3) for a unique integer built from type index of four atoms of arbitrary order
  typename AT::t_int_1d_const_um c_atom_int_quad_map;

  typename AT::t_int_2d d_pair_int_quad_map;  // Gives the atom pair indices for an arbitrary quad of atom types.
  typename AT::t_int_2d_const_um c_pair_int_quad_map;

  ////////////////////////
  // Polynomial parameters
  ////////////////////////

  // number of coefficients for the pair/triplet/quadruplet type

  typename AT::t_int_1d d_ncoeffs_2b;        // [npairs]
  typename AT::t_int_1d_const_um c_ncoeffs_2b;

  typename AT::t_int_2d d_chimes_2b_pows;    // [npairs][npowers] power for the coresponding parameter
  typename AT::t_int_2d_const_um c_chimes_2b_pows;

  typename AT::t_kkfloat_2d d_chimes_2b_params;    // [npairs][npowers] 2-body polynomial coefficients
  typename AT::t_kkfloat_2d_const_um c_chimes_2b_params;

  typename AT::t_kkfloat_1d_2 d_chimes_2b_cutoff;  // [npairs][2] inner and outer cutoff for pair
  typename AT::t_kkfloat_1d_2_const_um c_chimes_2b_cutoff;

  typename AT::t_int_1d d_ncoeffs_3b;              // [ntrips]
  typename AT::t_int_1d_const_um c_ncoeffs_3b;

  typename AT::t_int_3d d_chimes_3b_powers;    // [ntrips][nparams][constit. pair]
  typename AT::t_int_3d_const_um c_chimes_3b_powers;

  typename AT::t_kkfloat_2d d_chimes_3b_params;    // [ntrips][nparams]
  typename AT::t_kkfloat_2d_const_um c_chimes_3b_params;

  typename AT::t_kkfloat_3d d_chimes_3b_cutoff;    // [ntrips][constit. pair][2] inner and outer cutoff for pair 1
  typename AT::t_kkfloat_3d_const_um c_chimes_3b_cutoff;

  typename AT::t_int_1d d_ncoeffs_4b;          // [nquads]
  typename AT::t_int_1d_const_um c_ncoeffs_4b;

  typename AT::t_int_3d d_chimes_4b_powers;    // [nquads][nparams][constit. pair]
  typename AT::t_int_3d_const_um c_chimes_4b_powers;

  typename AT::t_kkfloat_2d d_chimes_4b_params;    // [nquads][nparams]
  typename AT::t_kkfloat_2d_const_um c_chimes_4b_params;

  typename AT::t_kkfloat_3d d_chimes_4b_cutoff;    // [nquads][constit. pair][2] inner and outer cutoff for pair 1
  typename AT::t_kkfloat_3d_const_um c_chimes_4b_cutoff;

  ////////////////////////
  // Coefficient-tree ("grouped") representation of poly_3B / poly_4B
  //
  // The sparse flat polynomial loop re-multiplies the same Chebyshev factors for
  // every coefficient sharing a leading power tuple.  Arranged as a tree over the
  // leading npairs-1 powers, each shared subtree product is formed once: the leaf
  // accumulates two sums and every level up multiplies by its own Chebyshev value
  // and carries one more derivative accumulator (mirrors the CPU build_grouped /
  // poly_XB_grouped in src/MANYBODY/chimesFF.cpp).
  //
  // Built on the host per cluster type_idx (packed atom-type index, the key
  // compute_3B/4B already form), keeping the CPU cost model that accepts the tree
  // only where it beats the flat loop.  Flattened into device Views as an explicit
  // tree: each node stores its power and a [cbeg,cend) range of GLOBAL child
  // indices in the next level's arrays, so the evaluator walks ranges with no
  // per-tree base arithmetic.  d_g3_l0_beg/end(type_idx) give the root node range,
  // or beg<0 to fall back to the flat poly_3B path.
  ////////////////////////

  // 3-body: two group levels (ij, ik) over a leaf (jk).
  typename AT::t_int_1d d_g3_l0_beg, d_g3_l0_end;   // [ntypes3] root node range, or beg=-1
  typename AT::t_int_1d_const_um c_g3_l0_beg, c_g3_l0_end;
  typename AT::t_int_1d d_g3_l0_pow, d_g3_l0_cbeg, d_g3_l0_cend;  // [nl0_3] level-0 nodes
  typename AT::t_int_1d_const_um c_g3_l0_pow, c_g3_l0_cbeg, c_g3_l0_cend;
  typename AT::t_int_1d d_g3_l1_pow, d_g3_l1_cbeg, d_g3_l1_cend;  // [nl1_3] level-1 nodes
  typename AT::t_int_1d_const_um c_g3_l1_pow, c_g3_l1_cbeg, c_g3_l1_cend;
  typename AT::t_int_1d d_g3_leaf_pow;             // [nleaf_3] leaf power (jk)
  typename AT::t_int_1d_const_um c_g3_leaf_pow;
  typename AT::t_kkfloat_1d d_g3_leaf_c;           // [nleaf_3] leaf coefficient
  typename AT::t_kkfloat_1d_const_um c_g3_leaf_c;

  ////////////////////////
  // Dense 3-body coefficients with the pair permutation pre-applied.
  //
  // A dense evaluator subscripts the basis arrays with its own loop counters, which
  // is the one pattern the compiler can promote into registers -- but only if the
  // arrays' addresses never escape.  The existing dense path defeats that: it builds
  // a run-time table of pointers (Tn[j] = &Tn_ij[0], ... selected via
  // pair_int_trip_map) so that the coefficient layout can be matched by permuting
  // the *arrays*.  Taking those addresses forces Tn/Tnd into scratch memory.
  //
  // Here the permutation is baked into the *coefficients* on the host instead, once
  // per packed atom-type index, so the device addresses Tn_ij/Tn_ik/Tn_jk directly.
  // With a compile-time polynomial order the arrays can then stay in registers.
  // Scratch traffic from these arrays dominates the 3-body kernel on MI300A.
  //
  // Built from the sparse parameters (no CHIMES_DENSE_COEFFS needed).
  // Layout: [type_idx][(q_ij*dim + q_ik)*dim + q_jk], dim = poly_orders[1]+1.
  ////////////////////////

  typename AT::t_kkfloat_2d d_dense3_params;       // [ntypes3][dim^3]
  typename AT::t_kkfloat_2d_const_um c_dense3_params;
  int dense3_dim = 0;                              // dim, or 0 if not built

  // The same cube with its innermost (jk) rows rewritten as plain polynomials in
  // the transformed coordinate, so the innermost sum can be taken by Horner's
  // rule and the jk basis arrays need not exist at all.  Layout matches
  // d_dense3_params exactly, so the two are interchangeable row by row.
  //
  // The rewrite is exact in real arithmetic but its coefficients grow, costing
  // accuracy; it is refused unless that growth stays within
  // chimesFF::mono_max_growth, and "pair_style chimesFF exact yes" sets that to
  // zero and so declines it everywhere.  dense3_mono_ok records whether every
  // row was accepted -- it is all or nothing, because the evaluator is chosen
  // at compile time and cannot switch per cluster type.

  typename AT::t_kkfloat_2d d_dense3_mono;         // [ntypes3][dim^3]
  typename AT::t_kkfloat_2d_const_um c_dense3_mono;
  bool dense3_mono_ok = false;

  // The cube with both of its last two axes (ik and jk) rewritten as plain
  // polynomials, for stage 2 of the team kernel: there the ij axis is
  // contracted once per row segment, and each triplet then only needs
  // sum_bc G_bc y^b z^c, taken by Horner's rule in z.  Same layout as
  // d_dense3_params and the same gate as d_dense3_mono, applied to the growth
  // of both rewrites together; where it is refused (or with "exact yes")
  // stage 2 reads d_dense3_params as before.
  typename AT::t_kkfloat_2d d_dense3_mono2;        // [ntypes3][dim^3]
  typename AT::t_kkfloat_2d_const_um c_dense3_mono2;
  bool dense3_mono2_ok = false;

  // Dense evaluator over the permutation-baked table: no pointer indirection, and
  // the basis arrays are passed by reference so their address does not escape.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_permuted(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                              const KK_FLOAT (&Tn_ij)[NARR], const KK_FLOAT (&Tn_ik)[NARR],
                              const KK_FLOAT (&Tn_jk)[NARR], const KK_FLOAT (&Tnd_ij)[NARR],
                              const KK_FLOAT (&Tnd_ik)[NARR], const KK_FLOAT (&Tnd_jk)[NARR]) const;

  // Per-(pair type, body order) Morse transform constants, tabulated once on the
  // host.  set_cheby_polys derives these from morse_var and the two cutoffs on
  // every single call:
  //
  //   x_min = exp(-inner/morse);  x_max = exp(-outer/morse);
  //   x_avg = (x_max+x_min)/2;    x_diff = -(x_max-x_min)/2
  //
  // That is two of the three exp() calls it makes -- six of nine per 3-mer,
  // twelve of eighteen per 4-mer -- plus two divisions, none of which depend on
  // the configuration.  The CPU branch tabulated the same quantities
  // (chimesSlotConst) and it was worth 12% there.
  //
  // Keyed by (pair parameter slot, body order), NOT by pair slot alone: a model
  // may give the same pair a different outer cutoff in the 2-, 3- and 4-body
  // terms, and the published TATB parameters do exactly that (6 / 5 / 4 via
  // "SPECIAL 3B S_MAXIM" and "SPECIAL 4B S_MAXIM").  The Morse lambda always
  // comes from the pair type, the cutoffs always from the term being evaluated.
  //
  // Rows are [pair_idx*3 + body] with body 0,1,2 for the 2-, 3- and 4-body term.
  // Small: npairs * 3 * SLOT_NFIELD doubles.
  //
  // This still assumes a given pair slot has ONE cutoff pair within a body order,
  // which holds when the per-cluster cutoffs are per pair type; build_slot_tables
  // verifies that against chimes_3b_cutoff/chimes_4b_cutoff and disables the
  // table if it ever fails, rather than silently evaluating the wrong potential.

  enum { SLOT_X_AVG = 0, SLOT_INV_X_DIFF, SLOT_INV_MORSE, SLOT_NFIELD };

  typename AT::t_kkfloat_2d d_slot_2b;             // [npairs*3][SLOT_NFIELD]
  typename AT::t_kkfloat_2d_const_um c_slot_2b;
  bool slot_tables_ok = false;

  void build_slot_tables();
  void check_slot_tables() const;

  // Read the Morse transform constants from the slot table rather than deriving
  // them per call.  Compile-time for the same reason as use_horner_3B: a second
  // evaluator compiled into this kernel enlarges its scratch frame.  Requires
  // slot_tables_ok, which build_slot_tables only sets if the table is valid.
#if defined(CHIMES_SLOT_TABLES_3B)
  static constexpr bool use_slot_tables_3B = true;
#else
  static constexpr bool use_slot_tables_3B = false;
#endif

  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void set_cheby_polys_slot(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR], KK_FLOAT dx,
                            const int slot_row, const KK_FLOAT inner_cutoff) const;




  // Everything needed to regenerate one pair axis' Chebyshev values on the fly,
  // instead of storing the whole sequence.  See stream_cheby_axis / the streaming
  // evaluator below: the 3-body kernel is register-bound, not FLOP-bound, so
  // recomputing a recurrence to free registers is a favourable trade.
  struct ChebyAxis {
    KK_FLOAT x;          // transformed (Morse) coordinate
    KK_FLOAT x2;         // 2*x, the recurrence multiplier
    KK_FLOAT dx_dr;      // d(transformed coordinate)/dr
    KK_FLOAT damp_fac;   // inner-cutoff damping factor (1.0 when in range)
    KK_FLOAT damp_add;   // inner_smooth_distance * (damp_fac - 1.0), 0.0 in range
  };

  // Rolling recurrence state for one streamed axis: the last two Chebyshev values
  // of the first kind (T) and of the second kind (U, which the derivative needs).
  struct ChebyState {
    KK_FLOAT tn_c = 0.0, tn_p = 0.0;
    KK_FLOAT u_c = 0.0, u_p = 0.0;
  };

  // Produce the Chebyshev value and derivative at power i for a streamed axis,
  // advancing the rolling state.  Must be called with i = 0, 1, 2, ... in order.
  // Bitwise-identical to element i of the set_cheby_polys arrays.
  KOKKOS_INLINE_FUNCTION
  void cheby_axis_step(const ChebyAxis &ax, const int i, ChebyState &st,
                       KK_FLOAT &tn, KK_FLOAT &tnd) const;

  // Set up an axis for streaming, returning the recurrence state rather than
  // filling an array.  Must produce values bitwise-identical to set_cheby_polys.
  KOKKOS_INLINE_FUNCTION
  ChebyAxis init_cheby_axis(KK_FLOAT dx, const KK_FLOAT morse,
                            const KK_FLOAT inner_cutoff, const KK_FLOAT outer_cutoff) const;

  // init_cheby_axis with the transform constants read from the slot table instead
  // of re-derived; see build_slot_tables.  Bitwise identical to it.
  KOKKOS_INLINE_FUNCTION
  ChebyAxis init_cheby_axis_slot(KK_FLOAT dx, const int slot_row,
                                 const KK_FLOAT inner_cutoff) const;

  // Streaming dense evaluator: the outermost pair axis (ij) is regenerated by its
  // Chebyshev recurrence in the loop nest instead of being stored, dropping the
  // live basis values from 6*NARR to 4*NARR doubles.  Measured on MI300A: scratch
  // 560 -> 512 B/lane, AGPRs 94 -> 84, and Loop time 3.018 -> 2.991 s as the mean
  // of four interleaved rebuild-and-remeasure rounds (the streamed variant won
  // every round; sequential batches overstate this at ~2%, so interleave).
  //
  // Streaming the ik axis as well was tried and is NOT a win -- its recurrence has
  // to restart once per outer iteration, and with the outer loops rolled to keep
  // the recurrence rolling the result was neutral (3.04-3.07 s).  Leaving the two
  // inner axes stored is the measured optimum.
  //
  // Whether streaming pays at all is a property of the backend, not of the model:
  // see use_streamed_3B below.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_streamed(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                              const ChebyAxis &ax_ij,
                              const KK_FLOAT (&Tn_ik)[NARR], const KK_FLOAT (&Tnd_ik)[NARR],
                              const KK_FLOAT (&Tn_jk)[NARR],
                              const KK_FLOAT (&Tnd_jk)[NARR]) const;

  // As above, but the innermost (jk) sum is taken by Horner's rule over the
  // rewritten coefficient cube, so the jk basis arrays are not needed either:
  // only the ik axis stays materialized.  That removes 2*dim live doubles from
  // the kernel, which is the quantity both 3-body kernels are bound by.
  //
  // The inner-cutoff damping folds in without a fallback path, unlike the host's
  // batched version.  set_cheby_polys computes the damped arrays as
  //   Tn_damped  = Tn  + damp_add * Tnd_raw
  //   Tnd_damped = damp_fac * Tnd_raw
  // both affine in the raw values, and the Horner descent yields V = sum_k r_k x^k
  // with D = dV/dx, from which Tnd_raw's contribution is dx_dr * D.  So the two
  // sums the evaluator needs are
  //   S  = V + damp_add * dx_dr * D
  //   Sd = damp_fac * dx_dr * D
  // which reduce to V and dx_dr*D in range, where damp_fac = 1 and damp_add = 0.
  //
  // Costs the same FMA count as the stored form and no coefficient traffic, but
  // couples the two accumulators into one chain where the stored form has two
  // independent ones -- fewer registers against less instruction-level
  // parallelism, which is why this has to be measured rather than assumed.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_horner(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                            const ChebyAxis &ax_ij, const ChebyAxis &ax_jk,
                            const KK_FLOAT (&Tn_ik)[NARR], const KK_FLOAT (&Tnd_ik)[NARR]) const;

  // Pick the 3-body dense evaluator per backend: stream the ij axis from its
  // recurrence, or keep all six basis arrays materialized.  Streaming trades
  // arithmetic for live registers, so it only wins where the kernel is register-
  // bound *and* recomputation is cheap relative to the spill it avoids.
  //
  // Measured on the TATB benchmark (24,576 atoms), interleaved A/B rebuilds:
  //   MI300A / gfx942 (HIP): streamed 2.991 s vs stored 3.018 s -- streaming WINS
  //                          (scratch 560 -> 512 B/lane, AGPRs 94 -> 84).
  //   H100 / sm_90 (CUDA):   stored 2.310 s vs streamed 2.320 s -- streaming LOSES
  //                          by ~0.4%, winning 1 of 3 interleaved rounds.
  // On CUDA the six arrays already fit without spilling, so the recurrence's extra
  // dependent FLOPs are pure cost.  Both evaluators are bitwise identical, so this
  // is purely a performance switch.
  //
  // Note the margin here is small and was larger (~1%) when measured against the
  // stale CUDA 3-body launch bounds this branch also removed: the two interact, so
  // re-measure both together if either is revisited.
#if defined(KOKKOS_ENABLE_HIP)
  static constexpr bool use_streamed_3B = true;
#else
  static constexpr bool use_streamed_3B = false;
#endif

  // Take the innermost 3-body sum by Horner's rule over the rewritten cube
  // (poly_3B_dense_horner), which removes the jk basis arrays entirely.
  //
  // Compile-time, and deliberately not a runtime flag: compiling an evaluator
  // that is never called still enlarges this kernel's scratch frame (measured at
  // ~5% once before on gfx942), which would swamp the effect being measured.
  // Build twice and interleave instead.
  //
  // Only reachable when dense3_mono_ok, i.e. when the rewrite was accepted; falls
  // back to the stored evaluator otherwise, so "exact yes" still works.
#if defined(CHIMES_HORNER_3B)
  static constexpr bool use_horner_3B = true;
#else
  static constexpr bool use_horner_3B = false;
#endif

  ////////////////////////
  // Owner-atom team 3-body path (PairCHIMESKokkos TagPairCHIMESTeam3B).
  //
  // The team path evaluates every triplet of one owned atom i inside one team
  // and caches, per neighbor s of i, the ij/ik Chebyshev axis and cutoff
  // function of the pair (i,s).  That is only the same arithmetic as compute_3B
  // if the 3-body (inner, outer) cutoffs of a pair depend on the pair type
  // alone, not on the triplet type it occurs in; build_team3_tables checks that
  // and leaves team3_ok false otherwise, in which case the per-triplet path is
  // used.  Rows are pair types; unused pair types get outer = -1 so no
  // distance passes them.
  ////////////////////////

  typename AT::t_kkfloat_1d_2 d_team3_cut;        // [npairs][2] 3-body inner, outer
  typename AT::t_kkfloat_1d_2_const_um c_team3_cut;
  bool team3_ok = false;

  // The 2-body coefficients as one dense row per pair type, d_dense2(pair, q)
  // for q = power+1 (the Chebyshev index poly_2B uses), zero where a power is
  // absent.  Built only when every pair's powers are strictly increasing, so
  // that summing the dense row in q order adds the same terms in the same
  // order as poly_2B (an absent power adds an exact zero).
  typename AT::t_kkfloat_2d d_dense2;              // [npairs][MAX_2B_POLY]
  typename AT::t_kkfloat_2d_const_um c_dense2;
  bool dense2_ok = false;

  void build_dense2_table();

  // compute_2B with the Chebyshev arrays filled and summed by loops of
  // compile-time length MAX_2B_POLY, the run-time order a guard inside them,
  // so the arrays stay in registers instead of scratch.  Requires dense2_ok;
  // same arithmetic as compute_2B.
  KOKKOS_FORCEINLINE_FUNCTION
  void compute_2B_dense(const KK_FLOAT dx, const KK_FLOAT* dr, const int* typ_idxs, KK_FLOAT* force,
                        KK_FLOAT* stress, KK_FLOAT &energy) const;

  void build_team3_tables();

  // Cached per-pair quantities for the (owner, neighbor) pair: the Chebyshev
  // axis and the cutoff function, exactly as compute_3B forms them for its ij
  // and ik pairs.
  KOKKOS_INLINE_FUNCTION
  void team3_pair_setup(const KK_FLOAT r, const int pair_idx, ChebyAxis &ax,
                        KK_FLOAT &fc, KK_FLOAT &fcd) const
  {
    ax = init_cheby_axis(r, c_morse_var[pair_idx], c_team3_cut(pair_idx,0), c_team3_cut(pair_idx,1));
    get_fcut(r, c_team3_cut(pair_idx,1), fc, fcd);
  }

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT morse_of_pair(const int pair_idx) const { return c_morse_var[pair_idx]; }

  // The damping terms team3_pair_setup's axis has for a distance inside the
  // pair's 3-body inner cutoff, by init_cheby_axis's expressions.
  KOKKOS_INLINE_FUNCTION
  void team3_damp(const KK_FLOAT r, const int pair_idx, ChebyAxis &ax) const
  {
    const KK_FLOAT inner_cutoff = c_team3_cut(pair_idx,0);
    ax.damp_fac = exp((r - inner_cutoff) / smooth_kk);
    ax.damp_add = smooth_kk * (ax.damp_fac - static_cast<KK_FLOAT>(1.0));
  }

  // Fill the stored Chebyshev arrays from a cached axis.  Every expression is
  // the one set_cheby_polys uses on the same x and dx_dr, so the arrays are
  // the bits that function would have produced for the same distance.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void fill_cheby_from_axis(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR], const ChebyAxis &ax) const;

  // compute_3B for one fixed polynomial order, with the ij and ik axes and
  // cutoff functions supplied by the caller (cached per neighbor) and the
  // cutoff checks already done.  Everything else -- the jk setup, the
  // evaluator and the force/stress formation -- is compute_3B's code, so the
  // per-triplet results are the same.
  // compute_3B for one fixed polynomial order, split in two so a caller can
  // drop the geometry from registers while the polynomial runs and re-read
  // it afterwards.  compute_3B_team_poly takes the ij and ik axes cached per
  // neighbor and does compute_3B's jk setup and evaluator; compute_3B_team_force
  // is compute_3B's cutoff product and force/stress formation, given the jk
  // cutoff function (team3_jk_fcut).  Together they are compute_3B's
  // arithmetic, so the per-triplet results are the same.
  // poly_3B_dense_streamed with the next row of coefficients loaded before
  // the current one is used, so a row's loads overlap the previous row's
  // arithmetic.  Same arithmetic in the same order.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_streamed_pf(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                                 const ChebyAxis &ax_ij,
                                 const KK_FLOAT (&Tn_ik)[NARR], const KK_FLOAT (&Tnd_ik)[NARR],
                                 const KK_FLOAT (&Tn_jk)[NARR],
                                 const KK_FLOAT (&Tnd_jk)[NARR]) const;

  // Stage 2 of the team path: the cube contracted over the ij axis once per
  // (owner, j, type_k) segment.  team3_build_G2 gives lane r of a 4-lane
  // group rows r and r+4 of
  //   G_bc  = sum_a Tn_ij[a]  C_abc,   Gd_bc = sum_a Tnd_ij[a] C_abc
  // (zero for a row past ORDER), loading each coefficient row one a ahead and
  // sharing the ij recurrence between the two rows.  C is d_dense3_mono2 if
  // mono is set, else d_dense3_params.
  template<int ORDER>
  KOKKOS_INLINE_FUNCTION
  void team3_build_G2(const int type_idx, const int r, const bool mono, const ChebyAxis &ax_ij,
                      KK_FLOAT (&G0)[MAX_3B_POLY], KK_FLOAT (&Gd0)[MAX_3B_POLY],
                      KK_FLOAT (&G1)[MAX_3B_POLY], KK_FLOAT (&Gd1)[MAX_3B_POLY]) const;

  // Element r of the arrays fill_cheby_from_axis<ORDER> would build from the
  // axis, by the same recurrence run r steps (zero for r > ORDER).
  template<int ORDER>
  KOKKOS_INLINE_FUNCTION
  void team3_cheby_elem(const ChebyAxis &ax, const int r, KK_FLOAT &tn, KK_FLOAT &tnd) const;

  // cheby_axis_step and init_cheby_axis, for the kernel's jk pairs.
  KOKKOS_INLINE_FUNCTION
  void team3_axis_step(const ChebyAxis &ax, const int i, ChebyState &st, KK_FLOAT &tn,
                       KK_FLOAT &tnd) const
  {
    cheby_axis_step(ax, i, st, tn, tnd);
  }

  KOKKOS_INLINE_FUNCTION
  ChebyAxis team3_jk_axis(const KK_FLOAT r_jk, const KK_FLOAT morse_jk, const KK_FLOAT in_jk,
                          const KK_FLOAT out_jk) const
  {
    return init_cheby_axis(r_jk, morse_jk, in_jk, out_jk);
  }

  // The jk-pair constants of team3_jk_axis and of the jk cutoff function,
  // which depend only on the pair type: {1/morse, x_avg, 1/x_diff} of
  // init_cheby_axis and the ramp scale and midpoint of get_fcut's Tersoff
  // cutoff, by those functions' expressions.  The kernel tabulates them per
  // type pair, and team3_jk_axis_tab and team3_jk_fcut then give the bits
  // team3_jk_axis and get_fcut give, without their divisions and
  // exponentials per triplet.
  KOKKOS_INLINE_FUNCTION
  void team3_jk_consts(const KK_FLOAT morse, const KK_FLOAT inner_cutoff,
                       const KK_FLOAT outer_cutoff, KK_FLOAT (&c)[5]) const;

  KOKKOS_INLINE_FUNCTION
  ChebyAxis team3_jk_axis_tab(KK_FLOAT dx, const KK_FLOAT inv_morse, const KK_FLOAT x_avg,
                              const KK_FLOAT inv_x_diff, const KK_FLOAT inner_cutoff) const
  {
    // init_cheby_axis from here on, expression for expression
    const KK_FLOAT dx_orig = dx;
    const bool out_of_range = (dx < inner_cutoff);
    if (out_of_range) dx = inner_cutoff;

    const KK_FLOAT exprlen = exp(-dx * inv_morse);

    ChebyAxis ax;
    ax.x = (exprlen - x_avg) * inv_x_diff;
    ax.x2 = static_cast<KK_FLOAT>(2.0) * ax.x;
    ax.dx_dr = (-exprlen * inv_morse) * inv_x_diff;

    if (out_of_range) {
      ax.damp_fac = exp((dx_orig - inner_cutoff) / smooth_kk);
      ax.damp_add = smooth_kk * (ax.damp_fac - static_cast<KK_FLOAT>(1.0));
    } else {
      ax.damp_fac = 1.0;
      ax.damp_add = 0.0;
    }
    return ax;
  }

  KOKKOS_INLINE_FUNCTION
  void team3_jk_fcut(const KK_FLOAT dx, const KK_FLOAT outer_cutoff, const KK_FLOAT fcut_dscale,
                     const KK_FLOAT fcut_mid, KK_FLOAT &fcut, KK_FLOAT &fcutderiv) const;

  template<int ORDER>
  KOKKOS_FORCEINLINE_FUNCTION
  void compute_3B_team_poly(const KK_FLOAT r_jk, const int type_idx,
                            const ChebyAxis &ax_ij, const ChebyAxis &ax_ik,
                            const KK_FLOAT morse_jk, const KK_FLOAT in_jk, const KK_FLOAT out_jk,
                            KK_FLOAT &poly, KK_FLOAT *dpoly_dx) const;

  KOKKOS_FORCEINLINE_FUNCTION
  void compute_3B_team_force(const KK_FLOAT *dx, const KK_FLOAT *dr, const KK_FLOAT fc_ij,
                             const KK_FLOAT fcd_ij, const KK_FLOAT fc_ik, const KK_FLOAT fcd_ik,
                             const KK_FLOAT fc_jk, const KK_FLOAT fcd_jk, const KK_FLOAT poly,
                             const KK_FLOAT *dpoly_dx, KK_FLOAT *force, KK_FLOAT *stress,
                             KK_FLOAT &energy) const;


  ////////////////////////
  // Sparse 4-body coefficients with the pair permutation pre-applied.
  //
  // The 4-body term gets the same treatment as the 3-body one above, but stays
  // sparse: a dense cube would be dim^6 = 4096 entries per type against at most
  // 156 non-zero coefficients for a typical model, a 26x increase in the inner
  // loop, so density is not the part worth copying.  What is worth copying is
  // removing the indirection: poly_4B reads a power as
  // chimes_4b_powers(coeff, pair_int_quad_map(type_idx, p)) -- a 2D lookup through
  // a run-time permuted index, gathered into a local powers[6] array -- for each
  // of the six pairs of every coefficient.
  //
  // Here the permutation is applied on the host, so the device walks one
  // contiguous run per type with the six powers already in runtime pair order.
  // Layout: d_perm4_pow(slot, p) and d_perm4_c(slot), with the coefficients of
  // type_idx occupying [d_perm4_beg(type_idx), d_perm4_end(type_idx)).
  ////////////////////////

  typename AT::t_int_1d d_perm4_beg, d_perm4_end;  // [ntypes4] run of this type, beg<0 if none
  typename AT::t_int_1d_const_um c_perm4_beg, c_perm4_end;
  typename AT::t_int_2d d_perm4_pow;               // [nslots][6] powers in runtime pair order
  typename AT::t_int_2d_const_um c_perm4_pow;
  typename AT::t_kkfloat_1d d_perm4_c;             // [nslots] coefficient
  typename AT::t_kkfloat_1d_const_um c_perm4_c;
  bool perm4_built = false;

  KOKKOS_INLINE_FUNCTION
  void poly_4B_permuted(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                        const KK_FLOAT* Tn_ij, const KK_FLOAT* Tn_ik, const KK_FLOAT* Tn_il,
                        const KK_FLOAT* Tn_jk, const KK_FLOAT* Tn_jl, const KK_FLOAT* Tn_kl,
                        const KK_FLOAT* Tnd_ij, const KK_FLOAT* Tnd_ik, const KK_FLOAT* Tnd_il,
                        const KK_FLOAT* Tnd_jk, const KK_FLOAT* Tnd_jl, const KK_FLOAT* Tnd_kl) const;

  ////////////////////////
  // Tables for the owner-atom team kernel of the 4-body term (PairCHIMESKokkos,
  // TagPairCHIMESTeam4B).  That kernel computes the Chebyshev basis of every pair
  // once per owner atom and reads it from shared memory, so it needs the basis of
  // a pair to depend on the pair's two atom types only.  build_team4b_tables
  // checks that (one inner/outer 4-body cutoff per pair type, a symmetric pair
  // map), that every power fits the T4_NB-entry basis and the 2-bit packing, and
  // that the type count fits the kernel's masks; team4b_ok stays false otherwise
  // and the flat 4-mer path is used.
  ////////////////////////

  static constexpr int T4_NB = 3;          // powers 0..T4_NB-1 (2 bits each when packed)
  static constexpr int T4_NTYPE = 6;       // most atom types the team kernel supports
  static constexpr int T4_NBUCKET = 64;    // ordering buckets per owner type

  // One permutation-baked coefficient: its value and, per pair in runtime order
  // (ij, ik, il, jk, jl, kl), the byte offset of its power's (T,T') pair within
  // the pair's basis entry, one byte each from the low bits up: pairs 0-3 in
  // off_a, 4-5 in off_b.  16 bytes, so one record is a single 128-bit load.
  struct alignas(16) Team4BRec {
    KK_FLOAT c;
    unsigned int off_a;
    unsigned int off_b;
  };

  // Per type pair (t_a*natmtyps + t_b), T4P_N values: Morse lambda, 4-body inner
  // and outer cutoff (outer 0 if no 4-body type uses the pair), 2-body outer
  // cutoff, set_cheby_polys's three transform constants (see team4b_axis) and
  // the squared outer cutoff.
  enum { T4P_MORSE = 0, T4P_INNER, T4P_OUTER, T4P_CUT2, T4P_INVM, T4P_XAVG, T4P_INVXD,
         T4P_OUT2, T4P_N };
  typename AT::t_kkfloat_1d d_t4_pair;
  // Per (t_i,t_j,t_k): bit t set iff the quadruplet type (t_i,t_j,t_k,t) is not excluded.
  typename AT::t_int_1d d_t4_vmask;
  // Per packed 4-body type index: ordering bucket in [0,T4_NBUCKET), types with
  // the most coefficients first, so a wave's lanes have similar trip counts.
  typename AT::t_int_1d d_t4_bkt;
  // Coefficient records, laid out like d_perm4_c (same c_perm4_beg/end ranges).
  Kokkos::View<Team4BRec*, DeviceType> d_t4_rec;

  // The same coefficients grouped by their l-part powers (il, jl, kl), for the
  // seed-hoisted evaluation: per type, a run [d_t4_hbeg, d_t4_hend) of groups of
  // three records, a header (off_a: il, jl, kl offsets) and two inner records
  // (c; off_a: ij, ik, jk offsets), the second zero when the group has one
  // coefficient.  Offsets are 16 * power, as in d_t4_rec.
  Kokkos::View<Team4BRec*, DeviceType> d_t4_hrec;
  typename AT::t_int_1d d_t4_hbeg, d_t4_hend;
  bool team4b_ok = false;

  void build_team4b_tables();

  // The 4-body Chebyshev basis and cutoff of one pair, by the same expressions
  // compute_4B evaluates (set_cheby_polys, get_fcut), for powers 0..NB-1, in two
  // parts: team4b_axis is set_cheby_polys's configuration-independent prologue
  // for one pair type (two of its three exp and both divisions), and
  // team4b_basis_axis the rest from those constants on.  None of the prologue's
  // expressions can be contracted into an FMA, so the constants evaluated once
  // per pair type on the device have the bits set_cheby_polys computes inline.
  static KOKKOS_INLINE_FUNCTION
  void team4b_axis(const KK_FLOAT morse, const KK_FLOAT inner, const KK_FLOAT outer,
                   KK_FLOAT &inv_morse, KK_FLOAT &x_avg, KK_FLOAT &inv_x_diff)
  {
    inv_morse = static_cast<KK_FLOAT>(1.0) / morse;
    const KK_FLOAT x_min = exp(-inner * inv_morse);
    const KK_FLOAT x_max = exp(-outer * inv_morse);
    x_avg = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
    const KK_FLOAT x_diff = -static_cast<KK_FLOAT>(0.5) * (x_max - x_min);   // negated: special for Morse style
    inv_x_diff = static_cast<KK_FLOAT>(1.0) / x_diff;
  }

  template<int NB>
  KOKKOS_INLINE_FUNCTION
  void team4b_basis_axis(const KK_FLOAT r, const KK_FLOAT inv_morse, const KK_FLOAT x_avg,
                         const KK_FLOAT inv_x_diff, const KK_FLOAT inner, const KK_FLOAT outer,
                         KK_FLOAT (&Tn)[NB], KK_FLOAT (&Tnd)[NB], KK_FLOAT &fc, KK_FLOAT &fcd) const
  {
    constexpr int ORDER = NB - 1;

    KK_FLOAT dx = r;
    const KK_FLOAT dx_orig = dx;
    const bool out_of_range = (dx < inner);
    if (out_of_range) dx = inner;

    const KK_FLOAT exprlen = exp(-dx * inv_morse);
    const KK_FLOAT x = (exprlen - x_avg) * inv_x_diff;
    const KK_FLOAT dx_dr = (-exprlen * inv_morse) * inv_x_diff;

    Tn[0] = 1.0;
    Tnd[0] = 1.0;

    if constexpr (ORDER >= 1) {
      Tn[1] = x;
      Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;
    }

    if constexpr (ORDER >= 2) {
#pragma unroll
      for (int i = 2; i <= ORDER; i++) {
        Tn[i]  = static_cast<KK_FLOAT>(2.0) * x *  Tn[i-1] -  Tn[i-2];
        Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
      }
    }

#pragma unroll
    for (int i = ORDER; i >= 1; i--)
      Tnd[i] = i * dx_dr * Tnd[i-1];

    Tnd[0] = 0.0;

    if (out_of_range) {
      const KK_FLOAT damp_fac = exp((dx_orig - inner) / smooth_kk);

#pragma unroll
      for (int i = 0; i <= ORDER; i++) {
        Tn[i] += smooth_kk * (damp_fac - static_cast<KK_FLOAT>(1.0)) * Tnd[i];
        Tnd[i] *= damp_fac;
      }
    }

    team4b_fcut(r, outer, fc, fcd);
  }

  // get_fcut, operation for operation, with the Tersoff series evaluated in a
  // rolled loop over CHIMES_FCUT_AB.  Unrolled, its twenty constants are what
  // sets the register count of the 4-body team kernel (they are live with the
  // rest of the basis), and the kernel needs at most 168 VGPRs for three teams
  // per CU.
  KOKKOS_INLINE_FUNCTION
  void team4b_fcut(const KK_FLOAT dx, const KK_FLOAT outer_cutoff, KK_FLOAT &fcut,
                   KK_FLOAT &fcutderiv) const
  {
    if (fcut_type != fcutType::TERSOFF) {
      get_fcut(dx, outer_cutoff, fcut, fcutderiv);
      return;
    }

    constexpr KK_FLOAT PI_PHASE = 6.587282140275116e-14;    // see get_fcut
    const KK_FLOAT THRESH = outer_cutoff - fcut_var_kk*outer_cutoff;

    if (dx < THRESH) {
      fcut = 1.0;
      fcutderiv = 0.0;
    } else if (dx > outer_cutoff) {
      fcut = 0.0;
      fcutderiv = 0.0;
    } else {
      const KK_FLOAT fcut_span = outer_cutoff - THRESH;
      const KK_FLOAT fcut_dscale = static_cast<KK_FLOAT>(1.0) / fcut_span;
      const KK_FLOAT fcut_mid = static_cast<KK_FLOAT>(0.5)*(THRESH + outer_cutoff) - PI_PHASE*fcut_span;

      const KK_FLOAT s = (dx - fcut_mid) * fcut_dscale;
      const KK_FLOAT y = s*s;

      KK_FLOAT p = CHIMES_FCUT_AB[18];
      KK_FLOAT q = CHIMES_FCUT_AB[19];
#pragma unroll 1
      for (int k = 8; k >= 0; k--) {
        p = p*y + CHIMES_FCUT_AB[2*k];
        q = q*y + CHIMES_FCUT_AB[2*k+1];
      }

      fcut = static_cast<KK_FLOAT>(0.5) - static_cast<KK_FLOAT>(0.5) * (p * s);
      fcutderiv = -static_cast<KK_FLOAT>(0.5) * q * fcut_dscale;
    }
  }

  // 4-body: five group levels (ij, ik, il, jk, jl) over a leaf (kl), same
  // explicit-tree layout as the 3-body case.  Indexed by the packed atom-type
  // index type_idx (natmtyps^4).  d_g4_l0_beg(type_idx) < 0 -> flat poly_4B.
  typename AT::t_int_1d d_g4_l0_beg, d_g4_l0_end;   // [ntypes4] root node range, or beg=-1
  typename AT::t_int_1d_const_um c_g4_l0_beg, c_g4_l0_end;
  typename AT::t_int_1d d_g4_l0_pow, d_g4_l0_cbeg, d_g4_l0_cend;  // level-0 nodes (ij)
  typename AT::t_int_1d_const_um c_g4_l0_pow, c_g4_l0_cbeg, c_g4_l0_cend;
  typename AT::t_int_1d d_g4_l1_pow, d_g4_l1_cbeg, d_g4_l1_cend;  // level-1 nodes (ik)
  typename AT::t_int_1d_const_um c_g4_l1_pow, c_g4_l1_cbeg, c_g4_l1_cend;
  typename AT::t_int_1d d_g4_l2_pow, d_g4_l2_cbeg, d_g4_l2_cend;  // level-2 nodes (il)
  typename AT::t_int_1d_const_um c_g4_l2_pow, c_g4_l2_cbeg, c_g4_l2_cend;
  typename AT::t_int_1d d_g4_l3_pow, d_g4_l3_cbeg, d_g4_l3_cend;  // level-3 nodes (jk)
  typename AT::t_int_1d_const_um c_g4_l3_pow, c_g4_l3_cbeg, c_g4_l3_cend;
  typename AT::t_int_1d d_g4_l4_pow, d_g4_l4_cbeg, d_g4_l4_cend;  // level-4 nodes (jl)
  typename AT::t_int_1d_const_um c_g4_l4_pow, c_g4_l4_cbeg, c_g4_l4_cend;
  typename AT::t_int_1d d_g4_leaf_pow;             // leaf power (kl)
  typename AT::t_int_1d_const_um c_g4_leaf_pow;
  typename AT::t_kkfloat_1d d_g4_leaf_c;           // leaf coefficient
  typename AT::t_kkfloat_1d_const_um c_g4_leaf_c;

 public:

  void build_grouped_tables();

  // Model checks behind PairCHIMESKokkos's choice of cluster build and atom
  // order (see the definitions).  Each returns "" if the model passes, else a
  // description of the first cluster type that does not.
  std::string cutoff_nesting_issue() const;
  std::string order_dependence_issue() const;

 private:

  // Tools for compute functions

  KOKKOS_INLINE_FUNCTION
  void set_cheby_polys(KK_FLOAT* Tn, KK_FLOAT* Tnd, KK_FLOAT dx, const KK_FLOAT morse,
                       const KK_FLOAT inner_cutoff, const KK_FLOAT outer_cutoff, const int order) const;

  // Array-reference overload with the polynomial order as a template parameter.
  // The pointer form above forces the caller's arrays into addressable (scratch)
  // memory, because taking their address defeats SROA.  Passing a reference to a
  // fixed-size array keeps the allocation visible to the optimizer, and a
  // compile-time ORDER makes the recurrence trip counts constant.
  template<int ORDER, int NARR>
  KOKKOS_INLINE_FUNCTION
  void set_cheby_polys(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR], KK_FLOAT dx,
                       const KK_FLOAT morse, const KK_FLOAT inner_cutoff,
                       const KK_FLOAT outer_cutoff) const;

  KOKKOS_INLINE_FUNCTION
  void poly_2B(KK_FLOAT &e, KK_FLOAT &f0, int ncoeffs_2b, int pair_idx,
               KK_FLOAT* Tn, KK_FLOAT* Tnd) const;

  KOKKOS_INLINE_FUNCTION
  void poly_3B(KK_FLOAT &e, KK_FLOAT *f, int ncoeffs_3b, int tripidx, int idx,
               KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk,
               KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const;

  // Coefficient-tree evaluator; walks the flattened tree rooted at type_idx.
  KOKKOS_INLINE_FUNCTION
  void poly_3B_grouped(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                       KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk,
                       KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const;

  KOKKOS_INLINE_FUNCTION
  void poly_4B_grouped(KK_FLOAT &e, KK_FLOAT *f, int type_idx,
                       KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                       KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                       KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                       KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const;

  // Evaluates the 3-Body chebyshev polynomial in dense format

  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, int ncoeffs_3b,
                     int tripidx, KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik,
                     KK_FLOAT* Tn_jk, KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik,
                     KK_FLOAT* Tnd_jk) const;

  // Loop evaluators for poly_3B_dense

  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_loop1(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                           int ncoeffs_3b, int tripidx, KK_FLOAT* Tn_ij,
                           KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk, KK_FLOAT* Tnd_ij,
                           KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const;

  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_loop2(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                           int ncoeffs_3b, int tripidx, KK_FLOAT* Tn_ij,
                           KK_FLOAT* Tn_ik, KK_FLOAT* Tn_jk, KK_FLOAT* Tnd_ij,
                           KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_jk) const;

  // Third dense flavor: max_poly is a compile-time constant, so the triple loop
  // has constant trip counts.  The compiler can then fully unroll it, which makes
  // every Tn/Tnd subscript a constant and lets SROA promote those arrays out of
  // (scratch) memory into registers.  On MI300A the runtime-bound flavors leave
  // ~900 bytes/lane of scratch traffic, which dominates the kernel; see the
  // dispatch in poly_3B_dense for how a template instance is selected.
  template<int MAX_POLY>
  KOKKOS_INLINE_FUNCTION
  void poly_3B_dense_template(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2,
                              int tripidx, const KK_FLOAT* Tn_ij,
                              const KK_FLOAT* Tn_ik, const KK_FLOAT* Tn_jk, const KK_FLOAT* Tnd_ij,
                              const KK_FLOAT* Tnd_ik, const KK_FLOAT* Tnd_jk) const;

  KOKKOS_INLINE_FUNCTION
  void poly_4B(KK_FLOAT &e, KK_FLOAT *f, int ncoeffs_4b, int quadidx, int idx,
               KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
               KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
               KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
               KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const;

  // Evaluates the 4-body Chebyshev polynomial in dense format

  KOKKOS_INLINE_FUNCTION
  void poly_4B_dense(KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3, KK_FLOAT &f4,
                     KK_FLOAT &f5, int ncoeffs_4b, int quadidx, KK_FLOAT* Tn_ij,
                     KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il, KK_FLOAT* Tn_jk,
                     KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl, KK_FLOAT* Tnd_ij,
                     KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il, KK_FLOAT* Tnd_jk,
                     KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const;

  // Loop1 uses a flat loop to evaluate a dense 4-body polynomial

  KOKKOS_INLINE_FUNCTION
  void poly_4B_dense_loop1(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3,
                           KK_FLOAT &f4, KK_FLOAT &f5, int ncoeffs_4b, int quadidx,
                           KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                           KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                           KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                           KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const;

  // Innver evaluation loop for dense 4 body poly.  2nd. variant.

  KOKKOS_INLINE_FUNCTION
  void poly_4B_dense_loop2(int max_poly, KK_FLOAT &e, KK_FLOAT &f0, KK_FLOAT &f1, KK_FLOAT &f2, KK_FLOAT &f3,
                           KK_FLOAT &f4, KK_FLOAT &f5, int ncoeffs_4b, int quadidx,
                           KK_FLOAT* Tn_ij, KK_FLOAT* Tn_ik, KK_FLOAT* Tn_il,
                           KK_FLOAT* Tn_jk, KK_FLOAT* Tn_jl, KK_FLOAT* Tn_kl,
                           KK_FLOAT* Tnd_ij, KK_FLOAT* Tnd_ik, KK_FLOAT* Tnd_il,
                           KK_FLOAT* Tnd_jk, KK_FLOAT* Tnd_jl, KK_FLOAT* Tnd_kl) const;

  KOKKOS_INLINE_FUNCTION
  void set_polys_out_of_range(KK_FLOAT* d_Tn, KK_FLOAT* d_Tnd, KK_FLOAT dx, KK_FLOAT x,
                              int poly_order, KK_FLOAT inner_cutoff, KK_FLOAT exprlen, KK_FLOAT dx_dr) const;

  KOKKOS_INLINE_FUNCTION
  void get_fcut(const KK_FLOAT dx, const KK_FLOAT outer_cutoff, KK_FLOAT & fcut, KK_FLOAT & fcutderiv) const;
  KOKKOS_INLINE_FUNCTION
  void tersoff_ramp(const KK_FLOAT dx, const KK_FLOAT fcut_mid, const KK_FLOAT fcut_dscale,
                    KK_FLOAT &fcut, KK_FLOAT &fcutderiv) const;
  // pi is CHIMES_PI (12 digits); see get_fcut
  static constexpr KK_FLOAT TERSOFF_PI_PHASE = 6.587282140275116e-14;

  KOKKOS_INLINE_FUNCTION
  void get_penalty(const KK_FLOAT dx, const int & pair_idx, KK_FLOAT & E_penalty, KK_FLOAT & force_scalar) const;

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT dr2_3B(const KK_FLOAT* dr2, int i, int j, int k, int l) const;

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT dr2_4B(const KK_FLOAT* dr2, int i, int j, int k, int l) const;

  KOKKOS_INLINE_FUNCTION
  void init_distance_tensor(KK_FLOAT* dr2, const KK_FLOAT* dr, int natoms) const;
};

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::get_fcut(const KK_FLOAT dx, const KK_FLOAT outer_cutoff, KK_FLOAT & fcut, KK_FLOAT & fcutderiv) const
{
  if (fcut_type == fcutType::CUBIC) {
    const KK_FLOAT fcut0 = (static_cast<KK_FLOAT>(1.0) - dx/outer_cutoff);
    fcut = fcut0*fcut0*fcut0;               // was pow(fcut0,3.0)
    fcutderiv = fcut0*fcut0;                // was pow(fcut0,2.0)
    fcutderiv *= -static_cast<KK_FLOAT>(1.0) * static_cast<KK_FLOAT>(3.0) /outer_cutoff;
  } else if (fcut_type == fcutType::TERSOFF) {

    // The modified-sine ramp is evaluated from a Taylor series of sin(pi*s)
    // rather than a library sin()/cos() call: double-precision transcendentals
    // are slow on the GPU, and this cutoff is on the 2-/3-/4-body hot path.
    // See src/MANYBODY/chimesFF.cpp (chimes_fcut_batch) for the CPU original.
    //
    // pi is CHIMES_PI (pi truncated to 12 digits); the cutoff is defined in
    // terms of it, so sin(x + CHIMES_PI) is not exactly -sin(x).  TERSOFF_PI_PHASE folds
    // that residual into the ramp midpoint so the series reproduces the original
    // argument.  a[] are the coefficients of sin(pi*s) = s*sum_k a[k]*s^(2k),
    // b[k] = (2k+1)*a[k] are those of its s-derivative pi*cos(pi*s).  (The same
    // values are in CHIMES_FCUT_AB, for team4b_fcut.)

    const KK_FLOAT THRESH = outer_cutoff - fcut_var_kk*outer_cutoff;

    if (dx < THRESH) {         // Case 1: distance is less than the fcut kick-in distance
      fcut = 1.0;
      fcutderiv = 0.0;
    } else if (dx > outer_cutoff) {    // Case 2: distance is greater than the cutoff
      fcut = 0.0;
      fcutderiv = 0.0;
    } else {                   // Case 3: modified sine ramp, evaluated as a series
      const KK_FLOAT fcut_span = outer_cutoff - THRESH;
      const KK_FLOAT fcut_dscale = static_cast<KK_FLOAT>(1.0) / fcut_span;
      const KK_FLOAT fcut_mid = static_cast<KK_FLOAT>(0.5)*(THRESH + outer_cutoff) - TERSOFF_PI_PHASE*fcut_span;
      tersoff_ramp(dx, fcut_mid, fcut_dscale, fcut, fcutderiv);
    }
  }
}

/* ---------------------------------------------------------------------- */

// The ramp of get_fcut's Tersoff cutoff at dx, from its midpoint and scale.
template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::tersoff_ramp(const KK_FLOAT dx, const KK_FLOAT fcut_mid,
                                              const KK_FLOAT fcut_dscale, KK_FLOAT &fcut,
                                              KK_FLOAT &fcutderiv) const
{
    constexpr KK_FLOAT a[10] = {
      3.14159265359000006157e+00, -5.16771278005099077291e+00,
      2.55016403987818485177e+00, -5.99264529321068328827e-01,
      8.21458866111769159257e-02, -7.37043094571968905593e-03,
      4.66302805768011756956e-04, -2.19153534478518640662e-05,
      7.95205400148441492740e-07, -2.29484289972985861299e-08};
    constexpr KK_FLOAT b[10] = {
      3.14159265359000006157e+00, -1.55031383401529723187e+01,
      1.27508201993909242589e+01, -4.19485170524747807974e+00,
      7.39312979500592271087e-01, -8.10747404029165813499e-02,
      6.06193647498415311148e-03, -3.28730301717777937277e-04,
      1.35184918025235052707e-05, -4.36020150948673113306e-07};

  const KK_FLOAT s = (dx - fcut_mid) * fcut_dscale;
  const KK_FLOAT y = s*s;

  KK_FLOAT p = a[9];
  KK_FLOAT q = b[9];
  for (int k = 8; k >= 0; k--) {
    p = p*y + a[k];
    q = q*y + b[k];
  }

  fcut = static_cast<KK_FLOAT>(0.5) - static_cast<KK_FLOAT>(0.5) * (p * s);             // 0.5 + 0.5*sin(fcut0), fcut0 = pi*s + pi/2
  fcutderiv = -static_cast<KK_FLOAT>(0.5) * q * fcut_dscale;     // 0.5*cos(fcut0)*d(fcut0)/ddx
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::team3_jk_consts(const KK_FLOAT morse, const KK_FLOAT inner_cutoff,
                                                 const KK_FLOAT outer_cutoff,
                                                 KK_FLOAT (&c)[5]) const
{
  // init_cheby_axis's transform constants
  const KK_FLOAT inv_morse = static_cast<KK_FLOAT>(1.0) / morse;
  const KK_FLOAT x_min = exp(-inner_cutoff * inv_morse);
  const KK_FLOAT x_max = exp(-outer_cutoff * inv_morse);
  const KK_FLOAT x_avg  = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
  const KK_FLOAT x_diff = -static_cast<KK_FLOAT>(0.5) * (x_max - x_min);   // negated: special for Morse style
  c[0] = inv_morse;
  c[1] = x_avg;
  c[2] = static_cast<KK_FLOAT>(1.0) / x_diff;

  // get_fcut's Tersoff ramp scale and midpoint (unused by the cubic cutoff)
  const KK_FLOAT THRESH = outer_cutoff - fcut_var_kk*outer_cutoff;
  const KK_FLOAT fcut_span = outer_cutoff - THRESH;
  c[3] = static_cast<KK_FLOAT>(1.0) / fcut_span;
  c[4] = static_cast<KK_FLOAT>(0.5)*(THRESH + outer_cutoff) - TERSOFF_PI_PHASE*fcut_span;
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::team3_jk_fcut(const KK_FLOAT dx, const KK_FLOAT outer_cutoff,
                                               const KK_FLOAT fcut_dscale, const KK_FLOAT fcut_mid,
                                               KK_FLOAT &fcut, KK_FLOAT &fcutderiv) const
{
  if (fcut_type == fcutType::TERSOFF) {
    const KK_FLOAT THRESH = outer_cutoff - fcut_var_kk*outer_cutoff;
    if (dx < THRESH) {
      fcut = 1.0;
      fcutderiv = 0.0;
    } else if (dx > outer_cutoff) {
      fcut = 0.0;
      fcutderiv = 0.0;
    } else {
      tersoff_ramp(dx, fcut_mid, fcut_dscale, fcut, fcutderiv);
    }
  } else {
    get_fcut(dx, outer_cutoff, fcut, fcutderiv);
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::get_penalty(const KK_FLOAT dx, const int& pair_idx, KK_FLOAT& E_penalty, KK_FLOAT& force_scalar) const
{
  KK_FLOAT r_penalty = 0.0;

  E_penalty    = 0.0;
  force_scalar = 1.0;

  if (dx - d_penalty_params[0] < c_chimes_2b_cutoff(pair_idx,0)) { // Then we're within the penalty-enforced region of distance space
    r_penalty = c_chimes_2b_cutoff(pair_idx,0) + d_penalty_params[0] - dx;
  }

  if (r_penalty > static_cast<KK_FLOAT>(0.0)) {
    E_penalty    = r_penalty * r_penalty * r_penalty * d_penalty_params[1];

    force_scalar = -static_cast<KK_FLOAT>(3.0) * r_penalty * r_penalty * d_penalty_params[1];
  }
}

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::set_cheby_polys_slot(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR],
                                     KK_FLOAT dx, const int slot_row,
                                     const KK_FLOAT inner_cutoff) const
// set_cheby_polys with the configuration-independent constants read from
// c_slot_2b instead of re-derived.  Two of its three exp() calls and both of its
// divisions go away; what remains is the one exp() that depends on the
// separation.
//
// Bit-identical to set_cheby_polys by construction: the tabulated values are
// produced by the identical expressions on the host, and every expression here
// that consumes them is unchanged, including the order of operations.
{
  static_assert(ORDER < NARR, "Chebyshev order exceeds array bound");

  const KK_FLOAT x_avg = c_slot_2b(slot_row, SLOT_X_AVG);
  const KK_FLOAT inv_x_diff = c_slot_2b(slot_row, SLOT_INV_X_DIFF);
  const KK_FLOAT inv_morse = c_slot_2b(slot_row, SLOT_INV_MORSE);


  const KK_FLOAT dx_orig = dx;
  const bool out_of_range = (dx < inner_cutoff);
  if (out_of_range) dx = inner_cutoff;

  const KK_FLOAT exprlen = exp(-dx * inv_morse);
  const KK_FLOAT x = (exprlen - x_avg) * inv_x_diff;
  const KK_FLOAT dx_dr = (-exprlen * inv_morse) * inv_x_diff;

  Tn[0] = 1.0;
  Tnd[0] = 1.0;

  if constexpr (ORDER >= 1) {
    Tn[1] = x;
    Tnd[1] = 2.0 * x;
  }

  if constexpr (ORDER >= 2) {
#pragma unroll
    for (int i = 2; i <= ORDER; i++) {
      Tn[i]  = 2.0 * x *  Tn[i-1] -  Tn[i-2];
      Tnd[i] = 2.0 * x * Tnd[i-1] - Tnd[i-2];
    }
  }

#pragma unroll
  for (int i = ORDER; i >= 1; i--)
    Tnd[i] = i * dx_dr * Tnd[i-1];

  Tnd[0] = 0.0;

  if (out_of_range) {
    const KK_FLOAT damp_fac = exp((dx_orig - inner_cutoff) / smooth_kk);

#pragma unroll
    for (int i = 0; i <= ORDER; i++) {
      Tn[i] += smooth_kk * (damp_fac - static_cast<KK_FLOAT>(1.0)) * Tnd[i];
      Tnd[i] *= damp_fac;
    }
  }
}

template<class DeviceType>
template<int ORDER, int NARR>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::set_cheby_polys(KK_FLOAT (&Tn)[NARR], KK_FLOAT (&Tnd)[NARR], KK_FLOAT dx,
                                     const KK_FLOAT morse, const KK_FLOAT inner_cutoff,
                                     const KK_FLOAT outer_cutoff) const
// Compile-time-order, by-reference version of set_cheby_polys below.  Numerically
// identical to it; see the declaration for why the array reference matters.
{
  static_assert(ORDER < NARR, "Chebyshev order exceeds array bound");

  const KK_FLOAT inv_morse = static_cast<KK_FLOAT>(1.0) / morse;

  const KK_FLOAT x_min = exp(-inner_cutoff * inv_morse);
  const KK_FLOAT x_max = exp(-outer_cutoff * inv_morse);

  const KK_FLOAT x_avg  = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
  const KK_FLOAT x_diff = -static_cast<KK_FLOAT>(0.5) * (x_max - x_min);   // negated: special for Morse style

  const KK_FLOAT inv_x_diff = static_cast<KK_FLOAT>(1.0) / x_diff;

  const KK_FLOAT dx_orig = dx;
  const bool out_of_range = (dx < inner_cutoff);
  if (out_of_range) dx = inner_cutoff;

  const KK_FLOAT exprlen = exp(-dx * inv_morse);
  const KK_FLOAT x = (exprlen - x_avg) * inv_x_diff;
  const KK_FLOAT dx_dr = (-exprlen * inv_morse) * inv_x_diff;

  Tn[0] = 1.0;
  Tnd[0] = 1.0;

  if constexpr (ORDER >= 1) {
    Tn[1] = x;
    Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;
  }

  if constexpr (ORDER >= 2) {
#pragma unroll
    for (int i = 2; i <= ORDER; i++) {
      Tn[i]  = static_cast<KK_FLOAT>(2.0) * x *  Tn[i-1] -  Tn[i-2];
      Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
    }
  }

#pragma unroll
  for (int i = ORDER; i >= 1; i--)
    Tnd[i] = i * dx_dr * Tnd[i-1];

  Tnd[0] = 0.0;

  if (out_of_range) {
    // Inside the inner cutoff the derivative is damped continuously to zero;
    // x, exprlen and dx_dr above were evaluated at the inner cutoff.
    const KK_FLOAT damp_fac = exp((dx_orig - inner_cutoff) / smooth_kk);

#pragma unroll
    for (int i = 0; i <= ORDER; i++) {
      Tn[i] += smooth_kk * (damp_fac - static_cast<KK_FLOAT>(1.0)) * Tnd[i];
      Tnd[i] *= damp_fac;
    }
  }
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
typename chimesFFKokkos<DeviceType>::ChebyAxis
chimesFFKokkos<DeviceType>::init_cheby_axis(KK_FLOAT dx, const KK_FLOAT morse,
                                     const KK_FLOAT inner_cutoff, const KK_FLOAT outer_cutoff) const
// Prologue of set_cheby_polys, stopping short of filling the arrays.  Every
// expression here is copied verbatim from that function so that the streamed
// values are bitwise identical to the stored ones.
{
  const KK_FLOAT inv_morse = static_cast<KK_FLOAT>(1.0) / morse;

  const KK_FLOAT x_min = exp(-inner_cutoff * inv_morse);
  const KK_FLOAT x_max = exp(-outer_cutoff * inv_morse);

  const KK_FLOAT x_avg  = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
  const KK_FLOAT x_diff = -static_cast<KK_FLOAT>(0.5) * (x_max - x_min);   // negated: special for Morse style

  const KK_FLOAT inv_x_diff = static_cast<KK_FLOAT>(1.0) / x_diff;

  const KK_FLOAT dx_orig = dx;
  const bool out_of_range = (dx < inner_cutoff);
  if (out_of_range) dx = inner_cutoff;

  const KK_FLOAT exprlen = exp(-dx * inv_morse);

  ChebyAxis ax;
  ax.x = (exprlen - x_avg) * inv_x_diff;
  ax.x2 = static_cast<KK_FLOAT>(2.0) * ax.x;                   // exact: scaling by a power of two
  ax.dx_dr = (-exprlen * inv_morse) * inv_x_diff;

  if (out_of_range) {
    // Inside the inner cutoff the derivative is damped continuously to zero;
    // x, exprlen and dx_dr above were evaluated at the inner cutoff.
    ax.damp_fac = exp((dx_orig - inner_cutoff) / smooth_kk);
    ax.damp_add = smooth_kk * (ax.damp_fac - static_cast<KK_FLOAT>(1.0));
  } else {
    // Neutral values, so the epilogue can be applied unconditionally: adding 0.0
    // and multiplying by 1.0 are exact, which keeps the in-range path unchanged
    // while avoiding a divergent branch in the innermost loop.
    ax.damp_fac = 1.0;
    ax.damp_add = 0.0;
  }

  return ax;
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
typename chimesFFKokkos<DeviceType>::ChebyAxis
chimesFFKokkos<DeviceType>::init_cheby_axis_slot(KK_FLOAT dx, const int slot_row,
                                     const KK_FLOAT inner_cutoff) const
// init_cheby_axis with the transform constants read from the slot table.  Every
// expression that consumes them is copied verbatim from that function, so the
// values are bitwise identical.
{
  const KK_FLOAT x_avg = c_slot_2b(slot_row, SLOT_X_AVG);
  const KK_FLOAT inv_x_diff = c_slot_2b(slot_row, SLOT_INV_X_DIFF);
  const KK_FLOAT inv_morse = c_slot_2b(slot_row, SLOT_INV_MORSE);

  const KK_FLOAT dx_orig = dx;
  const bool out_of_range = (dx < inner_cutoff);
  if (out_of_range) dx = inner_cutoff;

  const KK_FLOAT exprlen = exp(-dx * inv_morse);

  ChebyAxis ax;
  ax.x = (exprlen - x_avg) * inv_x_diff;
  ax.x2 = 2.0 * ax.x;                   // exact: scaling by a power of two
  ax.dx_dr = (-exprlen * inv_morse) * inv_x_diff;

  if (out_of_range) {
    ax.damp_fac = exp((dx_orig - inner_cutoff) / smooth_kk);
    ax.damp_add = smooth_kk * (ax.damp_fac - static_cast<KK_FLOAT>(1.0));
  } else {
    ax.damp_fac = 1.0;
    ax.damp_add = 0.0;
  }

  return ax;
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::cheby_axis_step(const ChebyAxis &ax, const int i, ChebyState &st,
                                     KK_FLOAT &tn, KK_FLOAT &tnd) const
// One step of the two Chebyshev recurrences, replacing element i of the arrays
// that set_cheby_polys would have filled.  Call with i = 0, 1, 2, ... in order.
//
// set_cheby_polys builds T (first kind) in Tn and U (second kind) in Tnd, then
// rewrites Tnd[i] = i * dx_dr * U[i-1] and finally applies the inner-cutoff
// damping.  Here the same values come out of a rolling two-term state, so the
// sequence never has to be stored.
{
  KK_FLOAT tn_new, u_new;

  if (i == 0) {
    tn_new = 1.0;                                 // T[0]
    u_new  = 1.0;                                 // U[0]
    tnd    = 0.0;                                 // Tnd[0] is defined to be zero
  } else {
    if (i == 1) {
      tn_new = ax.x;                              // T[1]
      u_new  = ax.x2;                             // U[1]
    } else {
      tn_new = ax.x2 * st.tn_c - st.tn_p;         // T[i]
      u_new  = ax.x2 * st.u_c  - st.u_p;          // U[i]
    }
    // st.u_c still holds U[i-1] at this point.
    tnd = (KK_FLOAT) i * ax.dx_dr * st.u_c;
  }

  st.tn_p = st.tn_c;  st.tn_c = tn_new;
  st.u_p  = st.u_c;   st.u_c  = u_new;

  // Damping epilogue: Tn uses the underived Tnd, so it must come first.
  tn  = tn_new + ax.damp_add * tnd;
  tnd = tnd * ax.damp_fac;
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void chimesFFKokkos<DeviceType>::set_cheby_polys(KK_FLOAT* Tn, KK_FLOAT* Tnd, KK_FLOAT dx, const KK_FLOAT morse,
                                     const KK_FLOAT inner_cutoff, const KK_FLOAT outer_cutoff, const int order) const
{
  // Currently assumes a Morse-style transformation has been requested

  // Sets the value of the Chebyshev polynomials (Tn) and their derivatives (Tnd).  Tnd is the derivative
  // with respect to the interatomic distance, not the transformed distance (x).

  // Do the Morse transformation.  morse and x_diff are per-call constants, so
  // reciprocate once and multiply: GPU double-precision division is many times
  // the cost of a multiply, and this runs 3x per 3-body / 6x per 4-body cluster.

  const KK_FLOAT inv_morse = static_cast<KK_FLOAT>(1.0) / morse;

  const KK_FLOAT x_min = exp(-inner_cutoff * inv_morse);
  const KK_FLOAT x_max = exp(-outer_cutoff * inv_morse);

  const KK_FLOAT x_avg   = static_cast<KK_FLOAT>(0.5) * (x_max + x_min);
  KK_FLOAT x_diff  = static_cast<KK_FLOAT>(0.5) * (x_max - x_min);

  x_diff *= -1.0; // Special for Morse style

  const KK_FLOAT inv_x_diff = static_cast<KK_FLOAT>(1.0) / x_diff;

  bool out_of_range;
  const KK_FLOAT dx_orig = dx;

  // The case dx > outer_cutoff is not treated, because it is assumed that the outer smoothing
  //  function will be zero for dx > outer_cutoff

  if (dx < inner_cutoff) {
    out_of_range = true;
    dx = inner_cutoff;
  } else
    out_of_range = false;

  const KK_FLOAT exprlen = exp(-dx * inv_morse);
  const  KK_FLOAT x = (exprlen - x_avg) * inv_x_diff;
  const KK_FLOAT dx_dr = (-exprlen * inv_morse) * inv_x_diff;

  if (!out_of_range) {

    // Generate Chebyshev polynomials by recursion.
    //
    // What we're doing here. Want to fit using Cheby polynomials of the 1st kinD[i]. "T_n(x)."
    // We need to calculate the derivative of these polynomials.
    // Derivatives are defined through use of Cheby polynomials of the 2nd kind "U_n(x)", as:
    //
    // d/dx[ T_n(x) = n * U_n-1(x)]
    //
    // So we need to first set up the 1st-kind polynomials ("Tn[]")
    // Then, to compute the derivatives ("Tnd[]"), first set equal to the 2nd-kind, then multiply by n to get the der's

    // First two 1st-kind Chebys:

    Tn[0] = 1.0;
    Tn[1] = x;

    // Start the derivative setup. Set the first two 1st-kind Cheby's equal to the first two of the 2nd-kind

    Tnd[0] = 1.0;
    Tnd[1] = static_cast<KK_FLOAT>(2.0) * x;

    // Use recursion to set up the higher n-value Tn and Tnd's

    for (int i = 2; i <= order; i++) {
      Tn[i]  = static_cast<KK_FLOAT>(2.0) * x *  Tn[i-1] -  Tn[i-2];
      Tnd[i] = static_cast<KK_FLOAT>(2.0) * x * Tnd[i-1] - Tnd[i-2];
    }

    // Now multiply by n to convert Tnd's to actual derivatives of Tn

    // The following dx_dr compuation assumes a Morse transformation
    // DERIV_CONST is no longer used. (old way: dx_dr = DERIV_CONST*cheby_var_deriv(x_diff, rlen, ff_2body.LAMBDA, ff_2body.CHEBY_TYPE, exprlen);)

    for (int i = order; i >= 1; i--)
      Tnd[i] = i * dx_dr * Tnd[i-1];

    Tnd[0] = 0.0;
  } else { // out_of_range == true
    //////cout << "Warning: An intermolecular distance less than the inner cutoff = " << inner_cutoff << " was found\n ";
    //////cout << "         Distance = " << dx_orig << endl;

    set_polys_out_of_range(Tn, Tnd, dx_orig, x, order, inner_cutoff, exprlen, dx_dr);
  }
}

#include "chimesFF_kokkos_impl.h"
#endif

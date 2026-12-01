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
FixStyle(append/atoms,FixAppendAtoms);
// clang-format on
#else

#ifndef FIX_APPEND_ATOMS_H
#define FIX_APPEND_ATOMS_H

#include "fix.h"

namespace LAMMPS_NS {

class FixAppendAtoms : public Fix {
 public:
  FixAppendAtoms(class LAMMPS *, int, char **);
  ~FixAppendAtoms() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void pre_exchange() override;
  void initial_integrate(int) override;
  void post_force(int) override;

 protected:
  virtual void add_atoms();
  int get_spatial();
  void store_template();
  int append_lattice();
  int append_template();

  int spatflag, xloflag, xhiflag, yloflag, yhiflag, zloflag, zhiflag;
  int ranflag, tempflag, xseed, tseed;
  double ranx, rany, ranz, t_target, t_period, t_extent;
  class RanMars *randomx;
  class RanMars *randomt;
  int scaleflag, freq;
  int nbasis;
  int *basistype;
  int advance, advance_sum;
  double size, spatlead;
  char *spatialid;
  int spatcol;
  class Fix *spatialfix;

  // copies of the atoms of a group appended instead of a lattice
  // (template keyword): types and positions of the atoms in the x/y
  // column of this MPI rank, if it adds atoms

  int templateflag, templategroup, template_stored;
  char *templateid;
  double template_zmax;
  std::vector<int> template_type;
  std::vector<double> template_x;
  double tfactor;
  double *gfactor1, *gfactor2;
};

}    // namespace LAMMPS_NS

#endif
#endif

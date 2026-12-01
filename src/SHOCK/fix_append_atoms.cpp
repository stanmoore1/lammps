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

#include "fix_append_atoms.h"

#include "arg_info.h"
#include "atom.h"
#include "atom_vec.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "lattice.h"
#include "modify.h"
#include "random_mars.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

static constexpr double BIG = 1.0e30;

// fractions of the step of the profile at the leading and trailing edge of the wave

static constexpr double LEADING_EDGE = 0.1;
static constexpr double TRAILING_EDGE = 0.6;

/* ---------------------------------------------------------------------- */

FixAppendAtoms::FixAppendAtoms(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg), randomx(nullptr), randomt(nullptr), basistype(nullptr),
  spatialid(nullptr), spatialfix(nullptr), gfactor1(nullptr), gfactor2(nullptr),
  templateid(nullptr)
{
  force_reneighbor = 1;
  next_reneighbor = -1;
  time_depend = 1;

  if (narg < 4) utils::missing_cmd_args(FLERR,"fix append/atoms", error);

  // default settings

  scaleflag = 1;
  spatflag = 0;
  spatcol = 0;
  spatlead = 0.0;
  freq = 0;
  size = 0.0;
  templateflag = templategroup = template_stored = 0;
  template_zmax = 0.0;
  xloflag = xhiflag = yloflag = yhiflag = zloflag = zhiflag = 0;

  tempflag = 0;

  ranflag = 0;
  ranx = 0.0;
  rany = 0.0;
  ranz = 0.0;

  // a lattice is only needed without the template keyword: checked below

  nbasis = domain->lattice->nbasis;
  basistype = new int[MAX(nbasis,1)];
  for (int i = 0; i < nbasis; i++) basistype[i] = 1;

  int iarg = 0;
  iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"xlo") == 0) {
      error->all(FLERR,"Only zhi currently implemented for fix append/atoms");
      xloflag = 1;
      box_change |= BOX_CHANGE_X;
      iarg++;
      if (domain->boundary[0][0] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"xhi") == 0) {
      error->all(FLERR,"Only zhi currently implemented for fix append/atoms");
      xhiflag = 1;
      box_change |= BOX_CHANGE_X;
      iarg++;
      if (domain->boundary[0][1] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"ylo") == 0) {
      error->all(FLERR,"Only zhi currently implemented for fix append/atoms");
      yloflag = 1;
      box_change |= BOX_CHANGE_Y;
      iarg++;
      if (domain->boundary[1][0] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"yhi") == 0) {
      error->all(FLERR,"Only zhi currently implemented for fix append/atoms");
      yhiflag = 1;
      box_change |= BOX_CHANGE_Y;
      iarg++;
      if (domain->boundary[1][1] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"zlo") == 0) {
      error->all(FLERR,"Only zhi currently implemented for fix append/atoms");
      zloflag = 1;
      box_change |= BOX_CHANGE_Z;
      iarg++;
      if (domain->boundary[2][0] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"zhi") == 0) {
      zhiflag = 1;
      box_change |= BOX_CHANGE_Z;
      iarg++;
      if (domain->boundary[2][1] != 3)
        error->all(FLERR,"Append boundary must be shrink/minimum");
    } else if (strcmp(arg[iarg],"freq") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      freq = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg],"spatial") == 0) {
      if (iarg+3 > narg) utils::missing_cmd_args(FLERR, "fix append/atoms spatial", error);

      // f_ID[col]: column col of the global array of a fix ave/chunk

      ArgInfo argi(arg[iarg+1], ArgInfo::FIX);
      if ((argi.get_type() != ArgInfo::FIX) || (argi.get_dim() != 1))
        error->all(FLERR, iarg+1, "Fix append/atoms spatial requires a column of a fix "
                   "ave/chunk in the form f_ID[col]");
      spatflag = 1;
      delete[] spatialid;
      spatialid = utils::strdup(argi.get_name());
      spatcol = argi.get_index1();
      spatlead = utils::numeric(FLERR,arg[iarg+2],false,lmp);
      if (spatlead <= 0.0)
        error->all(FLERR, iarg+2, "Fix append/atoms spatial distance must be > 0.0");
      iarg += 3;
    } else if (strcmp(arg[iarg],"template") == 0) {
      if (iarg+2 > narg) utils::missing_cmd_args(FLERR, "fix append/atoms template", error);
      templateflag = 1;
      delete[] templateid;
      templateid = utils::strdup(arg[iarg+1]);
      iarg += 2;
    } else if (strcmp(arg[iarg],"basis") == 0) {
      if (iarg+3 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      int ibasis = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      int itype = utils::inumeric(FLERR,arg[iarg+2],false,lmp);
      if (ibasis <= 0 || ibasis > nbasis || itype <= 0 || itype > atom->ntypes)
        error->all(FLERR,"Invalid basis setting in fix append/atoms command");
      basistype[ibasis-1] = itype;
      iarg += 3;
    } else if (strcmp(arg[iarg],"size") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      size = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg],"units") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      if (strcmp(arg[iarg+1],"box") == 0) scaleflag = 0;
      else if (strcmp(arg[iarg+1],"lattice") == 0) scaleflag = 1;
      else error->all(FLERR,"Illegal fix append/atoms command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"random") == 0) {
      if (iarg+5 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      ranflag = 1;
      ranx = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      rany = utils::numeric(FLERR,arg[iarg+2],false,lmp);
      ranz = utils::numeric(FLERR,arg[iarg+3],false,lmp);
      xseed = utils::inumeric(FLERR,arg[iarg+4],false,lmp);
      if (xseed <= 0) error->all(FLERR,"Illegal fix append/atoms command");
      delete randomx;
      randomx = new RanMars(lmp,xseed + comm->me);
      iarg += 5;
    } else if (strcmp(arg[iarg],"temp") == 0) {
      if (iarg+5 > narg) error->all(FLERR,"Illegal fix append/atoms command");
      tempflag = 1;
      t_target = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      t_period = utils::numeric(FLERR,arg[iarg+2],false,lmp);
      tseed    = utils::inumeric(FLERR,arg[iarg+3],false,lmp);
      t_extent = utils::numeric(FLERR,arg[iarg+4],false,lmp);
      if (t_target <= 0) error->all(FLERR,"Illegal fix append/atoms command");
      if (t_period <= 0) error->all(FLERR,"Illegal fix append/atoms command");
      if (t_extent <= 0) error->all(FLERR,"Illegal fix append/atoms command");
      if (tseed <= 0) error->all(FLERR,"Illegal fix append/atoms command");
      delete randomt;
      randomt = new RanMars(lmp,tseed + comm->me);
      delete[] gfactor1;
      delete[] gfactor2;
      gfactor1 = new double[atom->ntypes+1];
      gfactor2 = new double[atom->ntypes+1];
      iarg += 5;
    } else error->all(FLERR,"Illegal fix append/atoms command");
  }

  if ((xloflag || xhiflag) && domain->xperiodic)
    error->all(FLERR,"Cannot use append/atoms in periodic dimension");
  if ((yloflag || yhiflag) && domain->yperiodic)
    error->all(FLERR,"Cannot use append/atoms in periodic dimension");
  if ((zloflag || zhiflag) && domain->zperiodic)
    error->all(FLERR,"Cannot use append/atoms in periodic dimension");

  if (domain->triclinic == 1)
    error->all(FLERR,"Cannot append atoms to a triclinic box");
  if (freq <= 0)
    error->all(FLERR, "Fix append/atoms requires the freq keyword with a value > 0");
  if (!templateflag && (domain->lattice->nbasis == 0))
    error->all(FLERR,"Fix append/atoms requires a lattice be defined");
  if (templateflag) {
    templategroup = group->find(templateid);
    if (templategroup < 0)
      error->all(FLERR, "Fix append/atoms template group {} does not exist", templateid);
  }

  // setup scaling

  double xscale,yscale,zscale;
  if (scaleflag) {
    xscale = domain->lattice->xlattice;
    yscale = domain->lattice->ylattice;
    zscale = domain->lattice->zlattice;
  }
  else xscale = yscale = zscale = 1.0;

  if (xloflag || xhiflag) size *= xscale;
  if (yloflag || yhiflag) size *= yscale;
  if (zloflag || zhiflag) size *= zscale;
  if (spatflag) spatlead *= zscale;
  if (templateflag && (size <= 0.0))
    error->all(FLERR, "Fix append/atoms template requires the size keyword with the period "
               "of the template along z");

  if (ranflag) {
    ranx *= xscale;
    rany *= yscale;
    ranz *= zscale;
  }
}

/* ---------------------------------------------------------------------- */

FixAppendAtoms::~FixAppendAtoms()
{
  if (copymode) return;

  delete[] basistype;
  delete[] templateid;

  if (ranflag) delete randomx;
  if (spatflag) delete[] spatialid;
  if (tempflag) {
    delete randomt;
    delete[] gfactor1;
    delete[] gfactor2;
  }
}

/* ---------------------------------------------------------------------- */

int FixAppendAtoms::setmask()
{
  int mask = 0;
  mask |= PRE_EXCHANGE;
  mask |= INITIAL_INTEGRATE;
  mask |= POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixAppendAtoms::initial_integrate(int /*vflag*/)
{
  if (update->ntimestep % freq == 0) next_reneighbor = update->ntimestep;
}

/* ---------------------------------------------------------------------- */

void FixAppendAtoms::init()
{
  if (spatflag) {
    spatialfix = modify->get_fix_by_id(spatialid);
    if (!spatialfix)
      error->all(FLERR, Error::NOLASTLINE, "Fix ID {} for fix append/atoms spatial does not exist",
                 spatialid);
    if (!utils::strmatch(spatialfix->style, "^ave/chunk"))
      error->all(FLERR, Error::NOLASTLINE, "Fix {} for fix append/atoms spatial is not fix style "
                 "ave/chunk", spatialid);
    if ((spatcol < 3) || (spatcol > spatialfix->size_array_cols))
      error->all(FLERR, Error::NOLASTLINE, "Fix append/atoms spatial column {} is not a value "
                 "column of fix {}", spatcol, spatialid);
    if (freq % spatialfix->global_freq)
      error->all(FLERR, Error::NOLASTLINE, "Fix append/atoms freq must be a multiple of the "
                 "output frequency of fix {}", spatialid);
    if (templateflag && (spatlead <= size) && (comm->me == 0))
      error->warning(FLERR, "Fix append/atoms spatial distance is not larger than the size of "
                     "the frozen top layer");
  }
}

/* ---------------------------------------------------------------------- */

void FixAppendAtoms::setup(int vflag)
{
  if (templateflag && !template_stored) store_template();
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   store the types and positions of the atoms of the template group.
   the MPI ranks broadcast their template atoms in turn; the ranks that
   append atoms keep the atoms in their x/y column of the domain, so no
   rank needs to store the whole template
------------------------------------------------------------------------- */

void FixAppendAtoms::store_template()
{
  const int tbit = group->bitmask[templategroup];
  double **x = atom->x;
  int *type = atom->type;
  int *mask = atom->mask;
  const int nlocal = atom->nlocal;

  std::vector<double> mine;
  double zmax = -BIG;
  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & tbit) {
      mine.push_back(type[i]);
      mine.push_back(x[i][0]);
      mine.push_back(x[i][1]);
      mine.push_back(x[i][2]);
      zmax = MAX(zmax, x[i][2]);
    }
  }
  MPI_Allreduce(&zmax, &template_zmax, 1, MPI_DOUBLE, MPI_MAX, world);

  bigint ntemplate = mine.size() / 4;
  bigint ntotal;
  MPI_Allreduce(&ntemplate, &ntotal, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (ntotal == 0)
    error->all(FLERR, Error::NOLASTLINE, "Fix append/atoms template group {} has no atoms",
               templateid);

  const int addflag = (comm->layout != Comm::LAYOUT_TILED) ?
      (comm->myloc[2] == comm->procgrid[2] - 1) : (comm->mysplit[2][1] == 1.0);
  const double *sublo = domain->sublo;
  const double *subhi = domain->subhi;

  template_type.clear();
  template_x.clear();
  std::vector<double> buf;
  for (int iproc = 0; iproc < comm->nprocs; iproc++) {
    int n = (iproc == comm->me) ? mine.size() : 0;
    MPI_Bcast(&n, 1, MPI_INT, iproc, world);
    if (iproc == comm->me) buf = mine;
    else buf.resize(n);
    MPI_Bcast(buf.data(), n, MPI_DOUBLE, iproc, world);
    if (!addflag) continue;
    for (int m = 0; m < n; m += 4) {
      if ((buf[m+1] >= sublo[0]) && (buf[m+1] < subhi[0]) &&
          (buf[m+2] >= sublo[1]) && (buf[m+2] < subhi[1])) {
        template_type.push_back(static_cast<int>(buf[m]));
        template_x.push_back(buf[m+1]);
        template_x.push_back(buf[m+2]);
        template_x.push_back(buf[m+3]);
      }
    }
  }
  template_stored = 1;
}

/* ---------------------------------------------------------------------- */

int FixAppendAtoms::get_spatial()
{
  // the wave front is located on rank 0 from the profile of a fix ave/chunk
  // with bins along z: column 1 = bin coordinate, column 2 = number of atoms

  int advance = 0;
  if (comm->me == 0) {
    std::vector<double> pos, val;
    const int nrows = spatialfix->size_array_rows;
    for (int i = 0; i < nrows; i++) {
      if (spatialfix->compute_array(i, 1) > 0.0) {
        pos.push_back(spatialfix->compute_array(i, 0));
        val.push_back(spatialfix->compute_array(i, spatcol - 1));
      }
    }

    // average the values in the "header" bins next to the piston (high)
    // and ahead of the wave (low), ignoring the first and last bin.
    // the leading edge of the front is the bin nearest to zhi above 10%
    // of the step, the trailing edge the bin farthest from zlo above 60%

    const int n = pos.size();
    const double binsize = (n > 1) ? (pos[1] - pos[0]) : 0.0;
    const int header = (binsize > 0.0) ? MAX(1, static_cast<int>(size / binsize)) : 1;

    if (n >= 2 * header + 3) {
      double max_val = 0.0, min_val = 0.0;
      for (int i = 1; i <= header; i++) max_val += val[i];
      for (int i = n - 2 * header; i <= n - 1 - header; i++) min_val += val[i];
      max_val /= header;
      min_val /= header;

      double front_lead = 0.0, front_trail = 0.0, front = 0.0;
      int found_lead = 0, found_trail = 0;
      for (int i = n - 1 - header; i > header; i--) {
        if (val[i] > min_val + LEADING_EDGE * (max_val - min_val)) {
          front_lead = pos[i];
          found_lead = 1;
          break;
        }
      }
      for (int i = header + 1; i <= n - 1 - header; i++) {
        if (val[i] > min_val + TRAILING_EDGE * (max_val - min_val)) {
          front_trail = pos[i];
          found_trail = 1;
        }
      }
      if (found_lead && found_trail && (front_lead - front_trail > spatlead / 2.0))
        front = front_lead;
      else if (found_lead && found_trail)
        front = 0.5 * (front_lead + front_trail);
      else if (found_lead)
        front = front_lead;
      else if (found_trail)
        front = front_trail;

      if ((found_lead || found_trail) && (domain->boxhi[2] - front < spatlead)) {
        advance = 1;
        utils::logmesg(lmp, "Fix append/atoms: wave front at z = {:.8g} within {:.8g} of zhi = "
                       "{:.8g}: adding atoms on step {}\n", front, spatlead, domain->boxhi[2],
                       update->ntimestep);
      }
    }
  }

  MPI_Bcast(&advance, 1, MPI_INT, 0, world);
  return advance;
}

/* ---------------------------------------------------------------------- */

void FixAppendAtoms::post_force(int /*vflag*/)
{
  double **f = atom->f;
  double **v = atom->v;
  double **x = atom->x;
  int  *type = atom->type;
  int nlocal = atom->nlocal;

  double gamma1,gamma2;
  double tsqrt = sqrt(t_target);

  if (atom->mass) {
    if (tempflag) {
      for (int i = 1; i <= atom->ntypes; i++) {
        gfactor1[i] = -atom->mass[i] / t_period / force->ftm2v;
        gfactor2[i] = sqrt(atom->mass[i]) *
          sqrt(24.0*force->boltz/t_period/update->dt/force->mvv2e) /
          force->ftm2v;
      }
    }
    for (int i = 0; i < nlocal; i++) {
      // SET TEMP AHEAD OF SHOCK
      if (tempflag && x[i][2] >= domain->boxhi[2] - t_extent) {
        gamma1 = gfactor1[type[i]];
        gamma2 = gfactor2[type[i]] * tsqrt;
        f[i][0] += gamma1*v[i][0] + gamma2*(randomt->uniform()-0.5);
        f[i][1] += gamma1*v[i][1] + gamma2*(randomt->uniform()-0.5);
        f[i][2] += gamma1*v[i][2] + gamma2*(randomt->uniform()-0.5);
      }
      // FREEZE ATOMS AT BOUNDARY
      if (x[i][2] >= domain->boxhi[2] - size) {
        f[i][0] = 0.0;
        f[i][1] = 0.0;
        f[i][2] = 0.0;
        v[i][0] = 0.0;
        v[i][1] = 0.0;
        v[i][2] = 0.0;
      }
    }
  } else {
    double *rmass = atom->rmass;
    double boltz = force->boltz;
    double dt = update->dt;
    double mvv2e = force->mvv2e;
    double ftm2v = force->ftm2v;

    for (int i = 0; i < nlocal; i++) {

      // set temp ahead of shock

      if (tempflag && x[i][2] >= domain->boxhi[2] - t_extent) {
        gamma1 = -rmass[i] / t_period / ftm2v;
        gamma2 = sqrt(rmass[i]) * sqrt(24.0*boltz/t_period/dt/mvv2e) / ftm2v;
        gamma2 *= tsqrt;
        f[i][0] += gamma1*v[i][0] + gamma2*(randomt->uniform()-0.5);
        f[i][1] += gamma1*v[i][1] + gamma2*(randomt->uniform()-0.5);
        f[i][2] += gamma1*v[i][2] + gamma2*(randomt->uniform()-0.5);
      }

      // freeze atoms at boundary

      if (x[i][2] >= domain->boxhi[2] - size) {
        f[i][0] = 0.0;
        f[i][1] = 0.0;
        f[i][2] = 0.0;
        v[i][0] = 0.0;
        v[i][1] = 0.0;
        v[i][2] = 0.0;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixAppendAtoms::pre_exchange()
{
  if (update->ntimestep % freq) return;
  if (spatflag && (get_spatial() == 0)) return;

  const int nlocal_previous = atom->nlocal;
  int addnode = templateflag ? append_template() : append_lattice();

  // initialize per-atom quantities of other fixes for the new atoms

  for (int i = nlocal_previous; i < atom->nlocal; i++) modify->create_attribute(i);

  bigint addtotal = 0;
  bigint addone = addnode;
  MPI_Allreduce(&addone, &addtotal, 1, MPI_LMP_BIGINT, MPI_SUM, world);

  if (addtotal) {
    domain->reset_box();
    atom->natoms += addtotal;
    if (atom->natoms < 0)
      error->all(FLERR,"Too many total atoms");
    if (atom->tag_enable) atom->tag_extend();
    if (atom->map_style != Atom::MAP_NONE) {
      atom->nghost = 0;
      atom->map_init();
      atom->map_set();
    }
  }
}

/* ----------------------------------------------------------------------
   add a layer of lattice points of thickness size on top of the system
------------------------------------------------------------------------- */

int FixAppendAtoms::append_lattice()
{
  int addnode = 0;
  int addflag = 0;
  if (comm->layout != Comm::LAYOUT_TILED) {
    if (comm->myloc[2] == comm->procgrid[2]-1) addflag = 1;
  } else {
    if (comm->mysplit[2][1] == 1.0) addflag = 1;
  }

  if (addflag) {
    double bboxlo[3],bboxhi[3];

    bboxlo[0] = domain->sublo[0]; bboxhi[0] = domain->subhi[0];
    bboxlo[1] = domain->sublo[1]; bboxhi[1] = domain->subhi[1];
    bboxlo[2] = domain->subhi[2]; bboxhi[2] = domain->subhi[2]+size;

    double xmin,ymin,zmin,xmax,ymax,zmax;
    xmin = ymin = zmin = BIG;
    xmax = ymax = zmax = -BIG;

    domain->lattice->bbox(1,bboxlo[0],bboxlo[1],bboxlo[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxhi[0],bboxlo[1],bboxlo[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxlo[0],bboxhi[1],bboxlo[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxhi[0],bboxhi[1],bboxlo[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxlo[0],bboxlo[1],bboxhi[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxhi[0],bboxlo[1],bboxhi[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxlo[0],bboxhi[1],bboxhi[2],xmin,ymin,zmin,xmax,ymax,zmax);
    domain->lattice->bbox(1,bboxhi[0],bboxhi[1],bboxhi[2],xmin,ymin,zmin,xmax,ymax,zmax);

    int ilo,ihi,jlo,jhi,klo,khi;
    ilo = static_cast<int> (xmin);
    jlo = static_cast<int> (ymin);
    klo = static_cast<int> (zmin);
    ihi = static_cast<int> (xmax);
    jhi = static_cast<int> (ymax);
    khi = static_cast<int> (zmax);

    if (xmin < 0.0) ilo--;
    if (ymin < 0.0) jlo--;
    if (zmin < 0.0) klo--;

    double **basis = domain->lattice->basis;
    double x[3];
    double *sublo = domain->sublo;
    double *subhi = domain->subhi;

    int i,j,k,m;
    for (k = klo; k <= khi; k++) {
      for (j = jlo; j <= jhi; j++) {
        for (i = ilo; i <= ihi; i++) {
          for (m = 0; m < nbasis; m++) {
            x[0] = i + basis[m][0];
            x[1] = j + basis[m][1];
            x[2] = k + basis[m][2];

            int flag = 0;
            // convert from lattice coords to box coords
            domain->lattice->lattice2box(x[0],x[1],x[2]);

            if (x[0] >= sublo[0] && x[0] < subhi[0] &&
                x[1] >= sublo[1] && x[1] < subhi[1] &&
                x[2] >= subhi[2] && x[2] < subhi[2]+size) flag = 1;
            else if (domain->dimension == 2 && x[1] >= domain->boxhi[1] &&
                     comm->myloc[1] == comm->procgrid[1]-1 &&
                     x[0] >= sublo[0] && x[0] < subhi[0]) flag = 1;

            if (flag) {
              if (ranflag) {
                x[0] += ranx * 2.0*(randomx->uniform()-0.5);
                x[1] += rany * 2.0*(randomx->uniform()-0.5);
                x[2] += ranz * 2.0*(randomx->uniform()-0.5);
              }
              addnode++;
              atom->avec->create_atom(basistype[m],x);
            }
          }
        }
      }
    }
  }

  return addnode;
}

/* ----------------------------------------------------------------------
   add a copy of the template atoms on top of the system, shifted along
   z by the number of template periods (size) that continues the periodic
   structure of the template
------------------------------------------------------------------------- */

int FixAppendAtoms::append_template()
{
  const int addflag = (comm->layout != Comm::LAYOUT_TILED) ?
      (comm->myloc[2] == comm->procgrid[2] - 1) : (comm->mysplit[2][1] == 1.0);
  if (!addflag) return 0;

  const double shift = size * (std::lround((domain->boxhi[2] - template_zmax) / size) + 1);
  const int n = template_type.size();
  double x[3];
  for (int m = 0; m < n; m++) {
    x[0] = template_x[3*m];
    x[1] = template_x[3*m+1];
    x[2] = template_x[3*m+2] + shift;
    atom->avec->create_atom(template_type[m], x);
  }
  return n;
}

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

// device-callable double precision vector helpers for the surface functions
// of the KOKKOS region styles.  they mirror the MathExtra functions and
// Region::point_on_line_segment() used by the host versions, so that the
// device code produces the same contacts as the host code.

#ifndef LMP_REGION_MATH_KOKKOS_H
#define LMP_REGION_MATH_KOKKOS_H

#include <Kokkos_Core.hpp>

namespace LAMMPS_NS {
namespace RegionMathKokkos {

  KOKKOS_INLINE_FUNCTION
  void copy3(const double *v, double *ans)
  {
    ans[0] = v[0];
    ans[1] = v[1];
    ans[2] = v[2];
  }

  KOKKOS_INLINE_FUNCTION
  void sub3(const double *v1, const double *v2, double *ans)
  {
    ans[0] = v1[0] - v2[0];
    ans[1] = v1[1] - v2[1];
    ans[2] = v1[2] - v2[2];
  }

  KOKKOS_INLINE_FUNCTION
  double dot3(const double *v1, const double *v2)
  {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  }

  KOKKOS_INLINE_FUNCTION
  void cross3(const double *v1, const double *v2, double *ans)
  {
    ans[0] = v1[1] * v2[2] - v1[2] * v2[1];
    ans[1] = v1[2] * v2[0] - v1[0] * v2[2];
    ans[2] = v1[0] * v2[1] - v1[1] * v2[0];
  }

  KOKKOS_INLINE_FUNCTION
  void norm3(double *v)
  {
    const double scale = 1.0 / Kokkos::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    v[0] *= scale;
    v[1] *= scale;
    v[2] *= scale;
  }

  // d = point on line segment a-b nearest to point c

  KOKKOS_INLINE_FUNCTION
  void point_on_line_segment(const double *a, const double *b, const double *c, double *d)
  {
    double ba[3], ca[3];

    sub3(b, a, ba);
    sub3(c, a, ca);

    // a segment of zero length (e.g. the tip of a cone) is a point: avoid 0/0

    const double lensq = dot3(ba, ba);
    const double t = (lensq > 0.0) ? dot3(ca, ba) / lensq : 0.0;
    if (t <= 0.0) {
      d[0] = a[0];
      d[1] = a[1];
      d[2] = a[2];
    } else if (t >= 1.0) {
      d[0] = b[0];
      d[1] = b[1];
      d[2] = b[2];
    } else {
      d[0] = a[0] + t * ba[0];
      d[1] = a[1] + t * ba[1];
      d[2] = a[2] + t * ba[2];
    }
  }

}    // namespace RegionMathKokkos
}    // namespace LAMMPS_NS

#endif

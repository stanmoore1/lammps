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

#ifdef REGION_CLASS
// clang-format off
RegionStyle(prism/kk,RegPrismKokkos<LMPDeviceType>);
RegionStyle(prism/kk/device,RegPrismKokkos<LMPDeviceType>);
RegionStyle(prism/kk/host,RegPrismKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_REGION_PRISM_KOKKOS_H
#define LMP_REGION_PRISM_KOKKOS_H

#include "region_prism.h"

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "region_math_kokkos.h"
#include "region_remap_kokkos.h"

namespace LAMMPS_NS {

struct TagRegPrismMatchAll{};

template<class DeviceType>
class RegPrismKokkos : public RegPrism, public KokkosBase {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  // maximum number of contacts a particle can have with this region, i.e. the
  // length of the contact list the caller has to provide.  matches RegPrism::cmax

  static constexpr int MAXCONTACT = 6;

  RegPrismKokkos(class LAMMPS *, int, char **);
  // checked conversion from a base class pointer, see the .cpp file
  static RegPrismKokkos<DeviceType> *cast(class Region *);

  void match_all_kokkos(int, DAT::tdual_int_1d) override;

  void prematch() override
  {
    Region::prematch();
    boxremap.capture(domain);
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagRegPrismMatchAll, const int&) const;

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int match_kokkos(double x, double y, double z) const
  {
    boxremap.remap(x,y,z);
    if (dynamic) inverse_transform(x,y,z);
    if (openflag) return 1;
    return !(k_inside(x,y,z) ^ interior);
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int surface_kokkos(double x, double y, double z, double cutoff, Contact *contact) const
  {
    int ncontact;
    double xs, ys, zs;
    double xnear[3], xorig[3];

    boxremap.remap(x, y, z);

    xorig[0] = x; xorig[1] = y; xorig[2] = z;
    if (dynamic)
      inverse_transform(x, y, z);

    xnear[0] = x; xnear[1] = y; xnear[2] = z;

    if (!openflag) {
      if (interior)
        ncontact = surface_interior_kokkos(xnear, cutoff, contact);
      else
        ncontact = surface_exterior_kokkos(xnear, cutoff, contact);
    } else {
      // most of the time, one of surface_int/ext() will return 0
      //   however, when exactly on top of a periodic boundary
      //   both could return 1, so run exterior then interior
      ncontact = surface_exterior_kokkos(xnear, cutoff, contact);
      if (ncontact == 0) ncontact = surface_interior_kokkos(xnear, cutoff, contact);
    }

    if (rotateflag && ncontact) {
      for (int i = 0; i < ncontact; i++) {
        xs = xnear[0] - contact[i].delx;
        ys = xnear[1] - contact[i].dely;
        zs = xnear[2] - contact[i].delz;
        forward_transform(xs, ys, zs);
        contact[i].delx = xorig[0] - xs;
        contact[i].dely = xorig[1] - ys;
        contact[i].delz = xorig[2] - zs;
      }
    }

    return ncontact;
  }

 private:
  int groupbit;
  RegionRemapKokkos boxremap;
  typename AT::t_int_1d d_match;
  typename AT::t_kkfloat_1d_3_lr_randomread d_x;
  typename AT::t_int_1d_randomread d_mask;

  // marker for no contact found yet, as in region_prism.cpp
  static constexpr double BIG = 1.0e200;

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int surface_interior_kokkos(double *x, double cutoff, Contact *contact) const
  {
    int i;
    double dot;
    const double *corner;

    // x is exterior to prism

    for (i = 0; i < 6; i++) {
      if (i % 2)
        corner = chi;
      else
        corner = clo;
      dot = (x[0] - corner[0]) * face[i][0] + (x[1] - corner[1]) * face[i][1] +
          (x[2] - corner[2]) * face[i][2];
      if (dot < 0.0) return 0;
    }

    // x is interior to prism or on its surface

    int n = 0;

    for (i = 0; i < 6; i++) {
      if (open_faces[i]) continue;
      if (i % 2)
        corner = chi;
      else
        corner = clo;
      dot = (x[0] - corner[0]) * face[i][0] + (x[1] - corner[1]) * face[i][1] +
          (x[2] - corner[2]) * face[i][2];
      if (dot < cutoff) {
        contact[n].r = dot;
        contact[n].delx = dot * face[i][0];
        contact[n].dely = dot * face[i][1];
        contact[n].delz = dot * face[i][2];
        contact[n].radius = 0;
        contact[n].iwall = i;
        n++;
      }
    }

    return n;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int surface_exterior_kokkos(double *x, double cutoff, Contact *contact) const
  {
    int i;
    double dot;
    const double *corner;
    double xp, yp, zp;

    // x is far enough from prism that there is no contact

    for (i = 0; i < 6; i++) {
      if (i % 2)
        corner = chi;
      else
        corner = clo;
      dot = (x[0] - corner[0]) * face[i][0] + (x[1] - corner[1]) * face[i][1] +
          (x[2] - corner[2]) * face[i][2];
      if (dot <= -cutoff) return 0;
    }

    // x is interior to prism

    for (i = 0; i < 6; i++) {
      if (i % 2)
        corner = chi;
      else
        corner = clo;
      dot = (x[0] - corner[0]) * face[i][0] + (x[1] - corner[1]) * face[i][1] +
          (x[2] - corner[2]) * face[i][2];
      if (dot <= 0.0) break;
    }

    if (i == 6) return 0;

    // x is exterior to prism or on its surface
    // xp,yp,zp = point on surface of prism that x is closest to
    //            could be edge or corner pt of prism
    // do not add contact point if r >= cutoff

    if (!find_nearest_kokkos(x, xp, yp, zp)) return 0;
    add_contact(0, x, xp, yp, zp, contact);
    contact[0].radius = 0;
    contact[0].iwall = 0;
    if (contact[0].r < cutoff) return 1;
    return 0;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int find_nearest_kokkos(double *x, double &xp, double &yp, double &zp) const
  {
    int i, j, k, iface;
    double xproj[3], xline[3], nearest[3];
    double dot;

    // generate successive xnear points, one nearest to x is (xp,yp,zp)
    // loop over 6 faces and 2 triangles in each face
    // xproj = x projected to plane of triangle
    // if xproj is inside or on triangle boundary, that is xnear
    // else: loop over 3 edges of triangle
    //       compute distance to edge line
    //       xnear = nearest point on line to xproj, bounded by segment end pts

    double distsq = BIG;

    for (int itri = 0; itri < 12; itri++) {
      iface = itri / 2;
      if (open_faces[iface]) continue;
      i = tri[itri][0];
      j = tri[itri][1];
      k = tri[itri][2];
      dot = (x[0] - corners[i][0]) * face[iface][0] + (x[1] - corners[i][1]) * face[iface][1] +
          (x[2] - corners[i][2]) * face[iface][2];
      xproj[0] = x[0] - dot * face[iface][0];
      xproj[1] = x[1] - dot * face[iface][1];
      xproj[2] = x[2] - dot * face[iface][2];
      if (inside_tri_kokkos(xproj, corners[i], corners[j], corners[k], face[iface])) {
        distsq = closest_kokkos(x, xproj, nearest, distsq);
      } else {
        RegionMathKokkos::point_on_line_segment(corners[i], corners[j], xproj, xline);
        distsq = closest_kokkos(x, xline, nearest, distsq);
        RegionMathKokkos::point_on_line_segment(corners[j], corners[k], xproj, xline);
        distsq = closest_kokkos(x, xline, nearest, distsq);
        RegionMathKokkos::point_on_line_segment(corners[i], corners[k], xproj, xline);
        distsq = closest_kokkos(x, xline, nearest, distsq);
      }
    }

    // no nearest point if all faces are open

    if (distsq == BIG) return 0;

    xp = nearest[0];
    yp = nearest[1];
    zp = nearest[2];
    return 1;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int inside_tri_kokkos(const double *x, const double *v1, const double *v2, const double *v3, const double *norm) const
  {
    double edge[3], pvec[3], xproduct[3];

    RegionMathKokkos::sub3(v2, v1, edge);
    RegionMathKokkos::sub3(x, v1, pvec);
    RegionMathKokkos::cross3(edge, pvec, xproduct);
    if (RegionMathKokkos::dot3(xproduct, norm) < 0.0) return 0;

    RegionMathKokkos::sub3(v3, v2, edge);
    RegionMathKokkos::sub3(x, v2, pvec);
    RegionMathKokkos::cross3(edge, pvec, xproduct);
    if (RegionMathKokkos::dot3(xproduct, norm) < 0.0) return 0;

    RegionMathKokkos::sub3(v1, v3, edge);
    RegionMathKokkos::sub3(x, v3, pvec);
    RegionMathKokkos::cross3(edge, pvec, xproduct);
    if (RegionMathKokkos::dot3(xproduct, norm) < 0.0) return 0;

    return 1;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  double closest_kokkos(const double *x, const double *near, double *nearest, double dsq) const
  {
    double delx = x[0] - near[0];
    double dely = x[1] - near[1];
    double delz = x[2] - near[2];
    double rsq = delx * delx + dely * dely + delz * delz;
    if (rsq >= dsq) return dsq;

    nearest[0] = near[0];
    nearest[1] = near[1];
    nearest[2] = near[2];
    return rsq;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void add_contact(int n, const double *x, double xp, double yp, double zp, Contact *contact) const
  {
    double delx = x[0] - xp;
    double dely = x[1] - yp;
    double delz = x[2] - zp;
    contact[n].r = Kokkos::sqrt(delx * delx + dely * dely + delz * delz);
    contact[n].radius = 0;
    contact[n].delx = delx;
    contact[n].dely = dely;
    contact[n].delz = delz;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void forward_transform(double &x, double &y, double &z) const
  {
    if (rotateflag) rotate(x, y, z, theta);
    if (moveflag) {
      x += dx;
      y += dy;
      z += dz;
    }
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int k_inside(double x, double y, double z) const
  {
    double da = hinv[0][0] * (x - xlo) + hinv[0][1] * (y - ylo) + hinv[0][2] * (z - zlo);
    double db = hinv[1][1] * (y - ylo) + hinv[1][2] * (z - zlo);
    double dc = hinv[2][2] * (z - zlo);

    if (da >= 0.0 && da <= 1.0 && db >= 0.0 && db <= 1.0 && dc >= 0.0 && dc <= 1.0) return 1;
    return 0;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void inverse_transform(double &x, double &y, double &z) const
  {
    if (moveflag) {
      x -= dx;
      y -= dy;
      z -= dz;
    }
    if (rotateflag) rotate(x,y,z,-theta);
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void rotate(double &x, double &y, double &z, double angle) const
  {
    double a[3],b[3],c[3],d[3],disp[3];

    double sine = sin(angle);
    double cosine = cos(angle);
    d[0] = x - point[0];
    d[1] = y - point[1];
    d[2] = z - point[2];
    double x0dotr = d[0]*runit[0] + d[1]*runit[1] + d[2]*runit[2];
    c[0] = x0dotr * runit[0];
    c[1] = x0dotr * runit[1];
    c[2] = x0dotr * runit[2];
    a[0] = d[0] - c[0];
    a[1] = d[1] - c[1];
    a[2] = d[2] - c[2];
    b[0] = runit[1]*a[2] - runit[2]*a[1];
    b[1] = runit[2]*a[0] - runit[0]*a[2];
    b[2] = runit[0]*a[1] - runit[1]*a[0];
    disp[0] = a[0]*cosine  + b[0]*sine;
    disp[1] = a[1]*cosine  + b[1]*sine;
    disp[2] = a[2]*cosine  + b[2]*sine;
    x = point[0] + c[0] + disp[0];
    y = point[1] + c[1] + disp[1];
    z = point[2] + c[2] + disp[2];
  }

};

}

#endif
#endif

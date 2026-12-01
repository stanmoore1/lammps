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
RegionStyle(ellipsoid/kk,RegEllipsoidKokkos<LMPDeviceType>);
RegionStyle(ellipsoid/kk/device,RegEllipsoidKokkos<LMPDeviceType>);
RegionStyle(ellipsoid/kk/host,RegEllipsoidKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_REGION_ELLIPSOID_KOKKOS_H
#define LMP_REGION_ELLIPSOID_KOKKOS_H

#include "region_ellipsoid.h"

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "region_math_kokkos.h"
#include "region_remap_kokkos.h"

#include <limits>

namespace LAMMPS_NS {

struct TagRegEllipsoidMatchAll{};

template<class DeviceType>
class RegEllipsoidKokkos : public RegEllipsoid, public KokkosBase {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  // maximum number of contacts a particle can have with this region, i.e. the
  // length of the contact list the caller has to provide.  matches RegEllipsoid::cmax

  static constexpr int MAXCONTACT = 1;

  RegEllipsoidKokkos(class LAMMPS *, int, char **);
  // checked conversion from a base class pointer, see the .cpp file
  static RegEllipsoidKokkos<DeviceType> *cast(class Region *);
  void init() override;

  void match_all_kokkos(int, DAT::tdual_int_1d) override;

  void prematch() override
  {
    Region::prematch();
    boxremap.capture(domain);
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagRegEllipsoidMatchAll, const int&) const;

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
  int dimension;             // cached domain->dimension: a device kernel
                             // cannot dereference the Domain pointer
  RegionRemapKokkos boxremap;
  typename AT::t_int_1d d_match;
  typename AT::t_kkfloat_1d_3_lr_randomread d_x;
  typename AT::t_int_1d_randomread d_mask;

  // iteration limit and tolerance of the root finders, as in region_ellipsoid.cpp
  static constexpr int maxIterations =
      std::numeric_limits<double>::digits - std::numeric_limits<double>::min_exponent;
  static constexpr double EPSILON = std::numeric_limits<double>::epsilon() * 2.0;

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int surface_interior_kokkos(double *x, double cutoff, Contact *contact) const
  {

    if (dimension == 3) {
      double delx = b * c * (x[0] - xc);
      double dely = a * c * (x[1] - yc);
      double delz = a * b * (x[2] - zc);
      double r = delx * delx + dely * dely + delz * delz;
      double rc = a * a * b * b * c * c;
      if (r > rc || r == 0.0) return 0;

      double a_r = a - cutoff;
      double b_r = b - cutoff;
      double c_r = c - cutoff;
      double delx_r = b_r * c_r * (x[0] - xc);
      double dely_r = a_r * c_r * (x[1] - yc);
      double delz_r = a_r * b_r * (x[2] - zc);
      double r_r = delx_r * delx_r + dely_r * dely_r + delz_r * delz_r;
      double rc_r = a_r * a_r * b_r * b_r * c_r * c_r;

      if (r_r > rc_r) {
        // sort the values
        double axes[3] = {a, b, c};
        double coords[3] = {Kokkos::fabs(x[0] - xc), Kokkos::fabs(x[1] - yc), Kokkos::fabs(x[2] - zc)};

        int min, max;
        if (axes[0] < axes[1]) {
          min = 0;
          max = 1;
        } else {
          min = 1;
          max = 0;
        }
        if (axes[min] > axes[2]) { min = 2; }
        if (axes[max] < axes[2]) { max = 2; }
        int mid = 3 - min - max;
        int sorting[3] = {min, mid, max};

        double x0[3];
        contact[0].r = DistancePointEllipsoid_kokkos(
            axes[sorting[2]], axes[sorting[1]], axes[sorting[0]], coords[sorting[2]],
            coords[sorting[1]], coords[sorting[0]], x0[sorting[2]], x0[sorting[1]], x0[sorting[0]]);
        contact[0].delx = x[0] - (Kokkos::copysign(x0[0], x[0] - xc) + xc);
        contact[0].dely = x[1] - (Kokkos::copysign(x0[1], x[1] - yc) + yc);
        contact[0].delz = x[2] - (Kokkos::copysign(x0[2], x[2] - zc) + zc);
        // the curvature of the ellipsoid is not computed: report a flat wall
        contact[0].radius = 0.0;
        contact[0].iwall = 0;
        contact[0].varflag = 1;
        return 1;
      }
      return 0;
    } else {
      double delx = b * (x[0] - xc);
      double dely = a * (x[1] - yc);
      double r = delx * delx + dely * dely;
      double rc = a * a * b * b;
      if (r > rc || r == 0.0) return 0;

      double a_r = a - cutoff;
      double b_r = b - cutoff;
      double delx_r = b_r * (x[0] - xc);
      double dely_r = a_r * (x[1] - yc);
      double r_r = delx_r * delx_r + dely_r * dely_r;
      double rc_r = a_r * a_r * b_r * b_r;

      if (r_r > rc_r) {
        double x0, x1;
        if (a >= b) {
          contact[0].r = DistancePointEllipse_kokkos(a, b, Kokkos::fabs(x[0] - xc), Kokkos::fabs(x[1] - yc), x0, x1);
          contact[0].delx = x[0] - (Kokkos::copysign(x0, x[0] - xc) + xc);
          contact[0].dely = x[1] - (Kokkos::copysign(x1, x[1] - yc) + yc);
        } else {
          contact[0].r = DistancePointEllipse_kokkos(b, a, Kokkos::fabs(x[1] - yc), Kokkos::fabs(x[0] - xc), x0, x1);
          contact[0].delx = x[0] - (Kokkos::copysign(x1, x[0] - xc) + xc);
          contact[0].dely = x[1] - (Kokkos::copysign(x0, x[1] - yc) + yc);
        }
        contact[0].delz = 0;
        // the curvature of the ellipsoid is not computed: report a flat wall
        contact[0].radius = 0.0;
        contact[0].iwall = 0;
        contact[0].varflag = 1;
        return 1;
      }
      return 0;
    }
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  int surface_exterior_kokkos(double *x, double cutoff, Contact *contact) const
  {
    if (dimension == 3) {
      double delx = b * c * (x[0] - xc);
      double dely = a * c * (x[1] - yc);
      double delz = a * b * (x[2] - zc);
      double r = delx * delx + dely * dely + delz * delz;
      double rc = a * a * b * b * c * c;
      if (r < rc) return 0;

      double a_r = a + cutoff;
      double b_r = b + cutoff;
      double c_r = c + cutoff;
      double delx_r = b_r * c_r * (x[0] - xc);
      double dely_r = a_r * c_r * (x[1] - yc);
      double delz_r = a_r * b_r * (x[2] - zc);
      double r_r = delx_r * delx_r + dely_r * dely_r + delz_r * delz_r;
      double rc_r = a_r * a_r * b_r * b_r * c_r * c_r;

      if (r_r < rc_r) {
        // sort the values
        double axes[3] = {a, b, c};
        double coords[3] = {Kokkos::fabs(x[0] - xc), Kokkos::fabs(x[1] - yc), Kokkos::fabs(x[2] - zc)};

        int min, max;
        if (axes[0] < axes[1]) {
          min = 0;
          max = 1;
        } else {
          min = 1;
          max = 0;
        }
        if (axes[min] > axes[2]) { min = 2; }
        if (axes[max] < axes[2]) { max = 2; }
        int mid = 3 - min - max;
        int sorting[3] = {min, mid, max};

        double x0[3];
        contact[0].r = DistancePointEllipsoid_kokkos(
            axes[sorting[2]], axes[sorting[1]], axes[sorting[0]], coords[sorting[2]],
            coords[sorting[1]], coords[sorting[0]], x0[sorting[2]], x0[sorting[1]], x0[sorting[0]]);
        contact[0].delx = x[0] - (Kokkos::copysign(x0[0], x[0] - xc) + xc);
        contact[0].dely = x[1] - (Kokkos::copysign(x0[1], x[1] - yc) + yc);
        contact[0].delz = x[2] - (Kokkos::copysign(x0[2], x[2] - zc) + zc);
        // the curvature of the ellipsoid is not computed: report a flat wall
        contact[0].radius = 0.0;
        contact[0].iwall = 0;
        contact[0].varflag = 1;
        return 1;
      }
      return 0;
    } else {
      double delx = b * c * (x[0] - xc);
      double dely = a * c * (x[1] - yc);
      double r = delx * delx + dely * dely;
      double rc = a * a * b * b;
      if (r < rc) return 0;

      double a_r = a + cutoff;
      double b_r = b + cutoff;
      double delx_r = b_r * (x[0] - xc);
      double dely_r = a_r * (x[1] - yc);
      double r_r = delx_r * delx_r + dely_r * dely_r;
      double rc_r = a_r * a_r * b_r * b_r;

      if (r_r < rc_r) {
        double x0, x1;
        if (a >= b) {
          contact[0].r = DistancePointEllipse_kokkos(a, b, Kokkos::fabs(x[0] - xc), Kokkos::fabs(x[1] - yc), x0, x1);
          contact[0].delx = x[0] - (Kokkos::copysign(x0, x[0] - xc) + xc);
          contact[0].dely = x[1] - (Kokkos::copysign(x1, x[1] - yc) + yc);
        } else {
          contact[0].r = DistancePointEllipse_kokkos(b, a, Kokkos::fabs(x[1] - yc), Kokkos::fabs(x[0] - xc), x0, x1);
          contact[0].delx = x[0] - (Kokkos::copysign(x1, x[0] - xc) + xc);
          contact[0].dely = x[1] - (Kokkos::copysign(x0, x[1] - yc) + yc);
        }
        contact[0].delz = 0;
        // the curvature of the ellipsoid is not computed: report a flat wall
        contact[0].radius = 0.0;
        contact[0].iwall = 0;
        contact[0].varflag = 1;
        return 1;
      }
      return 0;
    }
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  static double GetRoot2D_kokkos(double r0, double z0, double z1, double g)
  {
    const double n0 = r0 * z0;
    double s0 = z1 - 1.0;
    double s1 = (g < 0.0 ? 0.0 : Kokkos::sqrt(n0 * n0 + z1 * z1) - 1.0);
    double s = 0.0;
    for (int i = 0; i < maxIterations; ++i) {
      s = (s0 + s1) / 2.0;
      if (s == s0 || s == s1) { break; }
      const double ratio0 = n0 / (s + r0);
      const double ratio1 = z1 / (s + 1.0);
      g = ratio0 * ratio0 + ratio1 * ratio1 - 1.0;
      if ((g > 0.0) && (g > EPSILON)) {
        s0 = s;
      } else if ((g < 0.0) && (g < -EPSILON)) {
        s1 = s;
      } else {
        break;
      }
    }
    return s;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  static double DistancePointEllipse_kokkos(double e0, double e1, double y0, double y1, double &x0, double &x1)
  {
    double distance;
    if (y1 > 0.0) {
      if (y0 > 0.0) {
        double z0 = y0 / e0;
        double z1 = y1 / e1;
        double g = z0 * z0 + z1 * z1 - 1.0;
        if (g != 0.0) {
          double r0 = (e0 * e0) / (e1 * e1);
          double sbar = GetRoot2D_kokkos(r0, z0, z1, g);
          x0 = r0 * y0 / (sbar + r0);
          x1 = y1 / (sbar + 1.0);
          distance = Kokkos::sqrt((x0 - y0) * (x0 - y0) + (x1 - y1) * (x1 - y1));
        } else {
          x0 = y0;
          x1 = y1;
          distance = 0.0;
        }
      } else {
        x0 = 0.0;
        x1 = e1;
        distance = Kokkos::fabs(y1 - e1);
      }
    } else {
      double numer0 = e0 * y0;
      double denom0 = e0 * e0 - e1 * e1;
      if (numer0 < denom0) {
        double xde0 = numer0 / denom0;
        x0 = e0 * xde0;
        x1 = e1 * Kokkos::sqrt(1 - xde0 * xde0);
        distance = Kokkos::sqrt((x0 - y0) * (x0 - y0) + x1 * x1);
      } else {
        x0 = e0;
        x1 = 0.0;
        distance = Kokkos::fabs(y0 - e0);
      }
    }
    return distance;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  static double GetRoot3D_kokkos(double r0, double r1, double z0, double z1, double z2, double g)
  {
    const double n0 = r0 * z0;
    const double n1 = r1 * z1;
    double s0 = z2 - 1.0;
    double s1 = (g < 0.0 ? 0.0 : Kokkos::sqrt(n0 * n0 + n1 * n1 + z2 * z2) - 1.0);
    double s = 0.0;
    for (int i = 0; i < maxIterations; ++i) {
      s = (s0 + s1) / 2.0;
      if (s == s0 || s == s1) { break; }
      const double ratio0 = n0 / (s + r0);
      const double ratio1 = n1 / (s + r1);
      const double ratio2 = z2 / (s + 1.0);
      g = ratio0 * ratio0 + ratio1 * ratio1 + ratio2 * ratio2 - 1.0;
      if ((g > 0.0) && (g > EPSILON)) {
        s0 = s;
      } else if ((g < 0.0) && (g < -EPSILON)) {
        s1 = s;
      } else {
        break;
      }
    }
    return s;
  }

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  static double DistancePointEllipsoid_kokkos(double e0, double e1, double e2, double y0, double y1, double y2, double &x0, double &x1, double &x2)
  {
    double distance;
    if (y2 > 0.0) {
      if (y1 > 0.0) {
        if (y0 > 0.0) {
          double z0 = y0 / e0;
          double z1 = y1 / e1;
          double z2 = y2 / e2;
          double g = z0 * z0 + z1 * z1 + z2 * z2 - 1.0;
          if (g != 0.0) {
            double r0 = e0 * e0 / (e2 * e2);
            double r1 = e1 * e1 / (e2 * e2);
            double sbar = GetRoot3D_kokkos(r0, r1, z0, z1, z2, g);
            x0 = r0 * y0 / (sbar + r0);
            x1 = r1 * y1 / (sbar + r1);
            x2 = y2 / (sbar + 1.0);
            distance = Kokkos::sqrt((x0 - y0) * (x0 - y0) + (x1 - y1) * (x1 - y1) + (x2 - y2) * (x2 - y2));
          } else {
            x0 = y0;
            x1 = y1;
            x2 = y2;
            distance = 0.0;
          }
        } else {
          x0 = 0.0;
          distance = DistancePointEllipse_kokkos(e1, e2, y1, y2, x1, x2);
        }
      } else {
        if (y0 > 0.0) {
          x1 = 0.0;
          distance = DistancePointEllipse_kokkos(e0, e2, y0, y2, x0, x2);
        } else {
          x0 = 0.0;
          x1 = 0.0;
          x2 = e2;
          distance = Kokkos::fabs(y2 - e2);
        }
      }
    } else {
      double denom0 = e0 * e0 - e2 * e2;
      double denom1 = e1 * e1 - e2 * e2;
      double numer0 = e0 * y0;
      double numer1 = e1 * y1;
      bool computed = false;
      if (numer0 < denom0 && numer1 < denom1) {
        double xde0 = numer0 / denom0;
        double xde1 = numer1 / denom1;
        double xde0sqr = xde0 * xde0;
        double xde1sqr = xde1 * xde1;
        double discr = 1.0 - xde0sqr - xde1sqr;
        if (discr > 0.0) {
          x0 = e0 * xde0;
          x1 = e1 * xde1;
          x2 = e2 * Kokkos::sqrt(discr);
          distance = Kokkos::sqrt((x0 - y0) * (x0 - y0) + (x1 - y1) * (x1 - y1) + x2 * x2);
          computed = true;
        }
      }
      if (!computed) {
        x2 = 0.0;
        distance = DistancePointEllipse_kokkos(e0, e1, y0, y1, x0, x1);
      }
    }
    return distance;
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
    if (dimension == 3) {
      double delx = b * c * (x - xc);
      double dely = a * c * (y - yc);
      double delz = a * b * (z - zc);
      double r = delx * delx + dely * dely + delz * delz;
      double rc = a * a * b * b * c * c;
      if (r <= rc) return 1;
    } else {
      double delx = b * (x - xc);
      double dely = a * (y - yc);
      double r = delx * delx + dely * dely;
      double rc = a * a * b * b;
      if (r <= rc) return 1;
    }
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
    double va[3],vb[3],vc[3],vd[3],disp[3];

    double sine = sin(angle);
    double cosine = cos(angle);
    vd[0] = x - point[0];
    vd[1] = y - point[1];
    vd[2] = z - point[2];
    double x0dotr = vd[0]*runit[0] + vd[1]*runit[1] + vd[2]*runit[2];
    vc[0] = x0dotr * runit[0];
    vc[1] = x0dotr * runit[1];
    vc[2] = x0dotr * runit[2];
    va[0] = vd[0] - vc[0];
    va[1] = vd[1] - vc[1];
    va[2] = vd[2] - vc[2];
    vb[0] = runit[1]*va[2] - runit[2]*va[1];
    vb[1] = runit[2]*va[0] - runit[0]*va[2];
    vb[2] = runit[0]*va[1] - runit[1]*va[0];
    disp[0] = va[0]*cosine  + vb[0]*sine;
    disp[1] = va[1]*cosine  + vb[1]*sine;
    disp[2] = va[2]*cosine  + vb[2]*sine;
    x = point[0] + vc[0] + disp[0];
    y = point[1] + vc[1] + disp[1];
    z = point[2] + vc[2] + disp[2];
  }

};

}

#endif
#endif

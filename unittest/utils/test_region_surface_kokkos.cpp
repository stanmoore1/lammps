/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS Development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

// compare the device surface contacts of the KOKKOS region styles
// (surface_kokkos(), used by fix wall/region/kk) with the host contacts
// computed by Region::surface() of the same region object, for many
// random points and for all options that change the contact calculation:
// side in/out, open faces, moving and rotating regions, and variable shapes.

#include "domain.h"
#include "info.h"
#include "lammps.h"
#include "region.h"

#include "KOKKOS/kokkos_type.h"
#include "KOKKOS/region_block_kokkos.h"
#include "KOKKOS/region_cone_kokkos.h"
#include "KOKKOS/region_cylinder_kokkos.h"
#include "KOKKOS/region_ellipsoid_kokkos.h"
#include "KOKKOS/region_plane_kokkos.h"
#include "KOKKOS/region_prism_kokkos.h"
#include "KOKKOS/region_sphere_kokkos.h"

#include "../testing/core.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

// whether to print verbose output (i.e. not capturing LAMMPS screen output)
bool verbose = false;

namespace {

constexpr int NPOINTS = 20000;
constexpr int MAXC = 6;               // largest MAXCONTACT of all region styles
constexpr int NVAL = 1 + 6 * MAXC;    // ncontact + 6 values per contact

// random points in a cube with half width hw around the origin,
// plus points on the coordinate axes and planes, where the host code
// has special cases (e.g. a point on the axis of a cylinder or cone)

std::vector<double> make_points(double hw, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-hw, hw);
    std::vector<double> pts(3 * NPOINTS);
    for (int i = 0; i < NPOINTS; ++i) {
        for (int k = 0; k < 3; ++k)
            pts[3 * i + k] = dist(gen);
        int special = i % 10;
        if (special == 1) pts[3 * i] = pts[3 * i + 1] = 0.0;
        if (special == 2) pts[3 * i + 1] = pts[3 * i + 2] = 0.0;
        if (special == 3) pts[3 * i] = pts[3 * i + 2] = 0.0;
        if (special == 4) pts[3 * i + 2] = 0.0;
    }
    return pts;
}

class RegionSurfaceKokkos : public LAMMPSTest {
protected:
    void SetUp() override
    {
        lmp = nullptr;
        if (!Info::has_package("KOKKOS")) GTEST_SKIP() << "Test requires KOKKOS package";
        if (Info::has_accelerator_feature("KOKKOS", "api", "cuda") ||
            Info::has_accelerator_feature("KOKKOS", "api", "hip") ||
            Info::has_accelerator_feature("KOKKOS", "api", "sycl")) {
            if (!Info::has_kokkos_gpu_device()) GTEST_SKIP() << "No GPU for the KOKKOS GPU back end";
            args = {"-log", "none", "-echo", "screen", "-nocite", "-k", "on", "g", "1", "-sf", "kk"};
        } else {
            args = {"-log", "none", "-echo", "screen", "-nocite", "-k", "on", "-sf", "kk"};
        }
        testbinary = "RegionSurfaceKokkos";
        LAMMPSTest::SetUp();
    }

    void make_box(int dimension)
    {
        BEGIN_HIDE_OUTPUT();
        command("units lj");
        command(fmt::format("dimension {}", dimension));
        if (dimension == 2) {
            command("boundary p p p");
            command("region box block -10 10 -10 10 -0.5 0.5");
        } else {
            command("boundary f f f");
            command("region box block -10 10 -10 10 -10 10");
        }
        command("create_box 1 box");
        command("variable dx equal 0.37");
        command("variable dy equal -0.21");
        command("variable dz equal 0.53");
        command("variable theta equal 0.7");
        command("variable rad equal 2.3");
        command("variable xc equal 0.4");
        END_HIDE_OUTPUT();
    }

    // compare device and host contacts for one region; returns number of
    // points with at least one contact, so a test can verify it is meaningful

    template <class T> int compare(const std::string &def, double cutoff, double hw)
    {
        BEGIN_HIDE_OUTPUT();
        command("region test " + def + " units box");
        END_HIDE_OUTPUT();
        Region *region = lmp->domain->get_region_by_id("test");
        EXPECT_NE(region, nullptr);
        T *regionKK = T::cast(region);
        EXPECT_NE(regionKK, nullptr) << "region " << def << " is not of the expected class";
        if (!regionKK) return 0;

        region->prematch();

        auto pts = make_points(hw, std::hash<std::string>{}(def) & 0xffffff);
        using device = LMPDeviceType;
        Kokkos::View<double *[3], device> d_pts("pts", NPOINTS);
        Kokkos::View<double **, device> d_res("res", NPOINTS, NVAL);
        auto h_pts = Kokkos::create_mirror_view(d_pts);
        for (int i = 0; i < NPOINTS; ++i)
            for (int k = 0; k < 3; ++k)
                h_pts(i, k) = pts[3 * i + k];
        Kokkos::deep_copy(d_pts, h_pts);

        // the copy in the kernel must not free the memory of the region object

        region->copymode = 1;
        {
            T reg(*regionKK);
            Kokkos::parallel_for(
                "RegionSurfaceKokkos", Kokkos::RangePolicy<device>(0, NPOINTS),
                KOKKOS_LAMBDA(const int i) {
                    Region::Contact contact[T::MAXCONTACT];
                    int n = reg.surface_kokkos(d_pts(i, 0), d_pts(i, 1), d_pts(i, 2), cutoff,
                                               contact);
                    d_res(i, 0) = n;
                    for (int m = 0; m < n; ++m) {
                        d_res(i, 1 + 6 * m)     = contact[m].r;
                        d_res(i, 1 + 6 * m + 1) = contact[m].delx;
                        d_res(i, 1 + 6 * m + 2) = contact[m].dely;
                        d_res(i, 1 + 6 * m + 3) = contact[m].delz;
                        d_res(i, 1 + 6 * m + 4) = contact[m].radius;
                        d_res(i, 1 + 6 * m + 5) = contact[m].iwall;
                    }
                });
            Kokkos::fence();
        }
        region->copymode = 0;

        auto h_res = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_res);

        int ncontact = 0, nfail = 0;
        for (int i = 0; i < NPOINTS; ++i) {
            int n = region->surface(pts[3 * i], pts[3 * i + 1], pts[3 * i + 2], cutoff);
            if (n) ++ncontact;
            if (n != static_cast<int>(h_res(i, 0))) {
                if (nfail++ < 5)
                    ADD_FAILURE() << "region " << def << ": point (" << pts[3 * i] << ", "
                                  << pts[3 * i + 1] << ", " << pts[3 * i + 2] << ") host contacts "
                                  << n << " device contacts " << h_res(i, 0);
                continue;
            }
            for (int m = 0; m < n; ++m) {
                const Region::Contact &c = region->contact[m];
                const double host[6]     = {c.r, c.delx, c.dely, c.delz, c.radius,
                                            static_cast<double>(c.iwall)};
                for (int k = 0; k < 6; ++k) {
                    const double dev = h_res(i, 1 + 6 * m + k);
                    const double tol = 1.0e-12 * (1.0 + std::fabs(host[k]));
                    // NaN would pass the difference test, so check it explicitly
                    if (!std::isfinite(host[k]) || !std::isfinite(dev) ||
                        (std::fabs(dev - host[k]) > tol)) {
                        if (nfail++ < 5)
                            ADD_FAILURE() << "region " << def << ": point " << i << " contact "
                                          << m << " value " << k << " host " << host[k]
                                          << " device " << dev;
                    }
                }
            }
        }
        EXPECT_EQ(nfail, 0) << "region " << def;

        BEGIN_HIDE_OUTPUT();
        command("region test delete");
        END_HIDE_OUTPUT();
        return ncontact;
    }
};

}    // namespace

// each region definition must produce contacts for a sizable number of points

#define CHECK(type, def, cut, hw) EXPECT_GT((compare<type<LMPDeviceType>>(def, cut, hw)), 100)

TEST_F(RegionSurfaceKokkos, plane)
{
    make_box(3);
    CHECK(RegPlaneKokkos, "plane 0.1 0.2 0.3 0.3 -0.5 1.0", 1.5, 4.0);
    CHECK(RegPlaneKokkos, "plane 0.1 0.2 0.3 0.3 -0.5 1.0 side out", 1.5, 4.0);
    CHECK(RegPlaneKokkos, "plane 0 0 -1 0 0 1 move v_dx v_dy v_dz", 1.5, 4.0);
    CHECK(RegPlaneKokkos, "plane 0 0 -1 0 0 1 rotate v_theta 0.5 0 0 1 1 0", 1.5, 4.0);
    CHECK(RegPlaneKokkos, "plane v_xc 0 0 1 0 0 side out", 1.5, 4.0);
}

TEST_F(RegionSurfaceKokkos, block_sphere)
{
    make_box(3);
    CHECK(RegBlockKokkos, "block -1 2 -1.5 2 -2 1", 1.5, 4.0);
    CHECK(RegBlockKokkos, "block -1 2 -1.5 2 -2 1 side out", 1.5, 4.0);
    CHECK(RegBlockKokkos, "block -1 2 -1.5 2 -2 1 open 1 open 4", 1.5, 4.0);
    CHECK(RegBlockKokkos, "block -1 2 -1.5 2 -2 1 rotate v_theta 0 0 0 1 1 1", 1.5, 4.0);
    CHECK(RegSphereKokkos, "sphere 0.2 -0.1 0.3 2.5", 1.5, 4.0);
    CHECK(RegSphereKokkos, "sphere 0.2 -0.1 0.3 v_rad side out move v_dx NULL v_dz", 1.5, 4.0);
}

TEST_F(RegionSurfaceKokkos, cylinder)
{
    make_box(3);
    for (const char *axis : {"x", "y", "z"}) {
        const std::string ax(axis);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0.2 -0.3 2.5 -2 1.5", 1.5, 4.0);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0.2 -0.3 2.5 -2 1.5 side out", 1.5, 4.0);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0.2 -0.3 2.5 -2 1.5 open 1", 1.5, 4.0);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0.2 -0.3 2.5 -2 1.5 open 2 open 3", 1.5,
              4.0);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0.2 -0.3 2.5 -2 1.5 side out open 3", 1.5,
              4.0);
        CHECK(RegCylinderKokkos, "cylinder " + ax + " 0 0 v_rad INF INF", 1.5, 4.0);
    }
    CHECK(RegCylinderKokkos, "cylinder z 0.2 -0.3 2.5 -2 1.5 move v_dx v_dy v_dz", 1.5, 4.0);
    CHECK(RegCylinderKokkos, "cylinder z 0.2 -0.3 2.5 -2 1.5 rotate v_theta 0 0 0 1 0 1", 1.5,
          4.0);
}

TEST_F(RegionSurfaceKokkos, cone)
{
    make_box(3);
    for (const char *axis : {"x", "y", "z"}) {
        const std::string ax(axis);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 1.0 -2 1.5", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 1.0 2.5 -2 1.5", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 0.0 -2 1.5", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 0.0 2.5 -2 1.5", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 1.0 -2 1.5 side out", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 0.0 -2 1.5 side out", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 1.0 -2 1.5 open 1", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 1.0 -2 1.5 open 2 open 3", 1.5, 4.0);
        CHECK(RegConeKokkos, "cone " + ax + " 0.2 -0.3 2.5 1.0 -2 1.5 side out open 1 open 2", 1.5,
              4.0);
    }
    CHECK(RegConeKokkos, "cone z 0.2 -0.3 2.5 1.0 -2 1.5 move v_dx v_dy v_dz", 1.5, 4.0);
    CHECK(RegConeKokkos, "cone z 0.2 -0.3 2.5 1.0 -2 1.5 rotate v_theta 0 0 0 1 1 0", 1.5, 4.0);
}

TEST_F(RegionSurfaceKokkos, prism)
{
    make_box(3);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0 0 0", 1.5, 4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4", 1.5, 4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4 side out", 1.5, 4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4 open 1 open 6", 1.5, 4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4 side out open 2 open 3", 1.5,
          4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4 move v_dx v_dy v_dz", 1.5, 4.0);
    CHECK(RegPrismKokkos, "prism -1 2 -1.5 2 -2 1 0.5 0.3 -0.4 rotate v_theta 0 0 0 0 1 1", 1.5,
          4.0);
}

TEST_F(RegionSurfaceKokkos, ellipsoid)
{
    make_box(3);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 2.5 1.5 2.0", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 1.5 2.5 2.0", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 2.0 2.0 2.0", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 2.5 1.5 2.0 side out", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 1.5 2.5 2.0 side out", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 2.5 1.5 v_rad move v_dx v_dy v_dz", 1.0,
          4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0.1 2.5 1.5 2.0 rotate v_theta 0 0 0 1 1 1",
          1.0, 4.0);
}

TEST_F(RegionSurfaceKokkos, two_d)
{
    make_box(2);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0 2.5 1.5 1.0", 1.0, 4.0);
    CHECK(RegEllipsoidKokkos, "ellipsoid 0.2 -0.3 0 1.5 2.5 1.0 side out", 1.0, 4.0);
    CHECK(RegCylinderKokkos, "cylinder z 0.2 -0.3 2.5 INF INF", 1.5, 4.0);
    CHECK(RegPlaneKokkos, "plane 0 0 0 1 1 0", 1.5, 4.0);
}

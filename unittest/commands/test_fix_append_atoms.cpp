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

// tests for fix append/atoms: appending lattice layers, appending copies
// of a template group, and the trigger by the position of a wave front

#include "../testing/core.h"

#include "atom.h"
#include "domain.h"
#include "info.h"
#include "lattice.h"
#include "lammps.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

// whether to print verbose output (i.e. not capturing LAMMPS screen output).
bool verbose = false;

using LAMMPS_NS::bigint;
using LAMMPS_NS::tagint;
using ::testing::HasSubstr;

namespace {

struct AtomData {
    tagint tag;
    int type;
    double x, y, z;
};

class FixAppendAtomsTest : public LAMMPSTest {
protected:
    void SetUp() override
    {
        testbinary = "FixAppendAtomsTest";
        LAMMPSTest::SetUp();
        if (!info->has_style("fix", "append/atoms")) GTEST_SKIP() << "Requires the SHOCK package";
    }

    // fcc crystal of ncell^2 x nz cells, open (shrink-wrapped) along z,
    // two atom types, with deterministic random displacements so that
    // copies of the atoms are not lattice points

    void make_system(int nz)
    {
        BEGIN_HIDE_OUTPUT();
        command("units lj");
        command("atom_style atomic");
        command("atom_modify map array");
        command("boundary p p m");
        command("lattice fcc 1.0");
        command(fmt::format("region box block 0 3 0 3 0 {}", nz));
        command("create_box 2 box");
        command("create_atoms 1 box");
        command("set type 1 type/fraction 2 0.3 4878");
        command("displace_atoms all random 0.05 0.05 0.05 9876 units box");
        command("mass * 1.0");
        command("pair_style zero 2.0");
        command("pair_coeff * *");
        command("timestep 0.0");    // atoms do not move, positions can be compared exactly
        command("fix integrate all nve");
        END_HIDE_OUTPUT();
    }

    std::vector<AtomData> get_atoms()
    {
        std::vector<AtomData> atoms;
        auto *atom = lmp->atom;
        for (int i = 0; i < atom->nlocal; ++i)
            atoms.push_back({atom->tag[i], atom->type[i], atom->x[i][0], atom->x[i][1],
                             atom->x[i][2]});
        std::sort(atoms.begin(), atoms.end(),
                  [](const AtomData &a, const AtomData &b) { return a.tag < b.tag; });
        return atoms;
    }
};

}    // namespace

TEST_F(FixAppendAtomsTest, Errors)
{
    make_system(4);
    TEST_FAILURE(".*ERROR: Fix append/atoms requires the freq keyword.*",
                 command("fix a all append/atoms zhi size 1.0"););
    TEST_FAILURE(".*ERROR: Fix append/atoms template group nothere does not exist.*",
                 command("fix a all append/atoms zhi freq 5 size 1.0 template nothere"););
    TEST_FAILURE(".*ERROR: Fix append/atoms template requires the size keyword.*",
                 command("fix a all append/atoms zhi freq 5 template all"););
    TEST_FAILURE(".*ERROR: Fix append/atoms spatial requires a column of a fix.*",
                 command("fix a all append/atoms zhi freq 5 size 1.0 spatial f_ave 2.0"););

    BEGIN_HIDE_OUTPUT();
    command("compute bins all chunk/atom bin/1d z lower 0.5 units box");
    command("fix ave all ave/chunk 1 1 1 bins vz");
    command("fix a all append/atoms zhi freq 5 size 1.0 spatial f_ave[2] 2.0");
    END_HIDE_OUTPUT();
    TEST_FAILURE(".*ERROR: Fix append/atoms spatial column 2 is not a value column.*",
                 command("run 0 post no"););
    BEGIN_HIDE_OUTPUT();
    command("unfix a");
    command("fix a all append/atoms zhi freq 5 size 1.0 spatial f_integrate[3] 2.0");
    END_HIDE_OUTPUT();
    TEST_FAILURE(".*ERROR: Fix integrate for fix append/atoms spatial is not fix style ave/chunk.*",
                 command("run 0 post no"););
}

TEST_F(FixAppendAtomsTest, Lattice)
{
    make_system(4);
    const auto natoms0 = lmp->atom->natoms;
    BEGIN_HIDE_OUTPUT();
    command("run 0 post no");
    END_HIDE_OUTPUT();
    const double zhi0 = lmp->domain->boxhi[2];

    BEGIN_HIDE_OUTPUT();
    command("fix a all append/atoms zhi freq 5 size 1.0 units lattice");
    command("run 5 post no");
    END_HIDE_OUTPUT();

    // one layer of 3x3 fcc cells: 36 lattice points

    EXPECT_EQ(lmp->atom->natoms, natoms0 + 36);
    for (const auto &a : get_atoms()) {
        if (a.tag > natoms0) {
            EXPECT_GE(a.z, zhi0);
            EXPECT_LT(a.z, zhi0 + 1.0 * lmp->domain->lattice->zlattice + 1.0e-10);
            EXPECT_EQ(a.type, 1);
        }
    }
}

TEST_F(FixAppendAtomsTest, Template)
{
    make_system(4);
    const double a = lmp->domain->lattice->zlattice;

    // the template is the top half of the crystal: a period of 2 cells

    BEGIN_HIDE_OUTPUT();
    command(fmt::format("region top block INF INF INF INF {} INF units box", 2.0 * a - 0.2));
    command("group top region top");
    command("fix a all append/atoms zhi freq 5 size 2.0 units lattice template top");
    command("run 0 post no");
    END_HIDE_OUTPUT();

    const auto natoms0 = lmp->atom->natoms;
    const auto initial = get_atoms();
    std::vector<AtomData> templ;
    for (const auto &at : initial)
        if (at.z > 2.0 * a - 0.2) templ.push_back(at);
    ASSERT_GT(templ.size(), 0U);

    // two append events: copies shifted by one and by two periods

    for (int event = 1; event <= 2; ++event) {
        BEGIN_HIDE_OUTPUT();
        command("run 5 post no");
        END_HIDE_OUTPUT();
        ASSERT_EQ(lmp->atom->natoms, natoms0 + event * (bigint)templ.size());

        // map the new atoms by position and compare with the shifted template

        const double shift = event * 2.0 * a;
        std::map<std::tuple<long, long, long>, int> added;
        auto key = [](double x, double y, double z) {
            return std::make_tuple(std::lround(x * 1.0e6), std::lround(y * 1.0e6),
                                   std::lround(z * 1.0e6));
        };
        auto *atom = lmp->atom;
        for (int i = 0; i < atom->nlocal; ++i)
            if (atom->tag[i] > natoms0 + (event - 1) * (bigint)templ.size())
                added[key(atom->x[i][0], atom->x[i][1], atom->x[i][2])] = atom->type[i];
        ASSERT_EQ(added.size(), templ.size());
        for (const auto &t : templ) {
            auto it = added.find(key(t.x, t.y, t.z + shift));
            ASSERT_NE(it, added.end()) << "no copy of template atom " << t.tag << " in event "
                                       << event;
            EXPECT_EQ(it->second, t.type);
        }
    }
}

TEST_F(FixAppendAtomsTest, Spatial)
{
    make_system(8);

    // a step profile with value 1 below z = zf and 0 above it: the wave
    // front is at zf.  atoms are added only when zf is close to zhi.

    BEGIN_HIDE_OUTPUT();
    command("variable zf equal 3.0");
    command("variable step atom z<v_zf");
    command("compute bins all chunk/atom bin/1d z lower 0.5 units box");
    command("fix ave all ave/chunk 1 1 1 bins v_step");
    command("fix a all append/atoms zhi freq 5 size 1.0 units box spatial f_ave[3] 4.5");
    command("run 5 post no");
    END_HIDE_OUTPUT();

    const auto natoms0 = lmp->atom->natoms;
    const double zhi   = lmp->domain->boxhi[2];
    EXPECT_GT(zhi - 3.0, 4.5);

    BEGIN_HIDE_OUTPUT();
    command("run 5 post no");
    END_HIDE_OUTPUT();
    EXPECT_EQ(lmp->atom->natoms, natoms0);

    BEGIN_HIDE_OUTPUT();
    command(fmt::format("variable zf equal {}", zhi - 3.5));
    command("run 5 post no");
    END_HIDE_OUTPUT();
    EXPECT_GT(lmp->atom->natoms, natoms0);
}

.. index:: fix append/atoms
.. index:: fix append/atoms/kk

fix append/atoms command
========================

Accelerator Variants: *append/atoms/kk*

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID append/atoms face ... keyword value ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* append/atoms = style name of this fix command
* face = *zhi*
* zero or more keyword/value pairs may be appended
* one or more keyword/value pairs; *freq* is required
* keyword = *basis* or *size* or *freq* or *spatial* or *template* or *temp* or *random* or *units*

  .. parsed-literal::

       *basis* values = M itype
         M = which basis atom
         itype = atom type (1-N) to assign to this basis atom
       *size* args = Lz
         Lz = z size of lattice region appended in a single event (distance units)
       *freq* args = freq
         freq = the number of timesteps between append events
       *spatial* args = f_ID[col] lead
         f_ID[col] = column of the global array of a fix ave/chunk with bins along z
         lead = add atoms only when the wave front is closer than this to zhi (distance units)
       *template* args = group-ID
         group-ID = append copies of the atoms of this group instead of lattice points
       *temp* args = target damp seed extent
         target = target temperature for the region between zhi-extent and zhi (temperature units)
         damp = damping parameter (time units)
         seed = random number seed for langevin kicks
         extent = extent of thermostatted region (distance units)
       *random* args = xmax ymax zmax seed
         *xmax*, *ymax*, *zmax* = maximum displacement in particular direction (distance units)
         *seed* = random number seed for random displacement
       *units* value = *lattice* or *box*
         *lattice* = the wall position is defined in lattice units
         *box* = the wall position is defined in simulation box units

Examples
""""""""

.. code-block:: LAMMPS

   fix 1 all append/atoms zhi size 5.0 freq 295 units lattice
   fix 4 all append/atoms zhi size 15.0 freq 5 units box
   fix A all append/atoms zhi size 1.0 freq 1000 units lattice

   compute bins all chunk/atom bin/1d z lower 5.0 units box
   fix prof all ave/chunk 10 10 100 bins vz
   group cell region topcell
   fix grow all append/atoms zhi freq 100 size 1314.0 units box template cell spatial f_prof[3] 3000.0

Description
"""""""""""

This fix creates atoms on a lattice, appended on the zhi edge of the
system box.  This can be useful when a shock or wave is propagating
from zlo.  This allows the system to grow with time to accommodate an
expanding wave.  A simulation box must already exist, which is
typically created via the :doc:`create_box <create_box>` command.
Before using this command, a lattice must also be defined using the
:doc:`lattice <lattice>` command, unless the *template* keyword is used.

Atoms are added every *freq* timesteps, or, with the *spatial* keyword,
only on those of these timesteps when the wave front is close to zhi.

This fix will automatically freeze atoms on the zhi edge of the
system, so that overlaps are avoided when new atoms are appended: the
velocities and forces of the atoms within *size* of zhi are set to zero.
Newly added atoms thus start at rest, and are released when the next
layer is added.  Per-atom properties defined by :doc:`fix property/atom
<fix_property_atom>` are not initialized for the new atoms.

The *basis* keyword specifies an atom type that will be assigned to
specific basis atoms as they are created.  See the
:doc:`lattice <lattice>` command for specifics on how basis atoms are
defined for the unit cell of the lattice.  By default, all created
atoms are assigned type = 1 unless this keyword specifies differently.

The *size* keyword defines the size in :math:`z` of the chunk of material to
be added.

.. versionadded:: TBD

The *template* keyword appends copies of the atoms of a group instead
of lattice points, e.g. of one periodic unit cell of a polycrystal, so
that the added material has the same microstructure as the rest of the
sample.  The group must be one period of a structure that is periodic
along :math:`z` with the period *size*, e.g. one of the copies of a
unit cell made with the :doc:`replicate <replicate>` command, and must
span the whole simulation box in :math:`x` and :math:`y`.  The types and
positions of its atoms are stored when the first run with this fix
starts.  Each append event adds copies of these atoms shifted along
:math:`z` by the integer number of periods that continues the periodic
structure on top of the system, so it is best to use the topmost
period.  The shift is determined from the current zhi, so surface
relaxation of the top of the sample of up to half a period does not
matter.  The x and y domain decomposition must not change after the
first run, e.g. by the :doc:`balance <balance>` command.

.. versionadded:: TBD

The *spatial* keyword adds atoms only when the wave front comes closer
than *lead* to zhi.  The front is located on the profile of a quantity
along :math:`z`, which is column *col* of the global array of a
:doc:`fix ave/chunk <fix_ave_chunk>` with bins along :math:`z` (the
compute :doc:`chunk/atom <compute_chunk_atom>` style *bin/1d z*).
Columns 1 and 2 of this array are the bin coordinate and the number of
atoms, so *col* must be 3 or larger, e.g. the z velocity or the kinetic
energy of the atoms.  The quantity must be large behind the wave and
small ahead of it.  Bins without atoms are ignored, and so are the first
and the last bin.  The value behind the wave is the maximum of the
profile, the value ahead of it is the average over the bins in a
distance *size* below the last *size* of the profile.  The wave enters
at zlo: the front is the last bin of the contiguous range of bins,
starting next to zlo, where the quantity exceeds the value ahead of the
wave by more than 10% of the step between the two values, so that
fluctuations ahead of the wave are not taken for the front.  Choose
*lead* larger than twice *size*, so that atoms are added before the
front reaches the bins that give the value ahead of the wave.
*freq* must be a multiple of the output frequency
:math:`N_{freq}` of the fix ave/chunk.

.. versionchanged:: TBD

   The *spatial* keyword was undocumented and did not work with fix
   ave/chunk.

The *random* keyword will give the atoms random displacements around
their lattice points to simulate some initial temperature.

The *temp* keyword will cause a region to be thermostatted with a
Langevin thermostat on the zhi boundary.  The size of the region is
measured from zhi and is set with the *extent* argument.

The *units* keyword determines the meaning of the distance units used
to define a wall position, but only when a numeric constant is used.
A *box* value selects standard distance units as defined by the
:doc:`units <units>` command (e.g., :math:`\AA`
for units = real or metal.
A *lattice* value means the distance units are in lattice spacings.
The :doc:`lattice <lattice>` command must have been previously used to
define the lattice spacings.

----------

.. include:: accel_styles.rst

In the KOKKOS version, the freezing of the top layer and the thermostat
run on the device, while the atoms are added on the host, which needs a
transfer of the per-atom data to and from the device for each append
event.

----------

Restart, fix_modify, output, run start/stop, minimize info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

No information about this fix is written to
:doc:`binary restart files <restart>`.  None of the
:doc:`fix_modify <fix_modify>` options
are relevant to this fix.  No global or per-atom quantities are stored
by this fix for access by various :doc:`output commands <Howto_output>`.
No parameter of this fix can be used with the *start/stop* keywords of
the :doc:`run <run>` command.  This fix is not invoked during
:doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix style is part of the SHOCK package.  It is only enabled if
LAMMPS was built with that package. See the
:doc:`Build package <Build_package>` page for more info.

The boundary on which atoms are added with append/atoms must be
shrink/minimum.  The opposite boundary may be any boundary type other
than periodic.

Related commands
""""""""""""""""

:doc:`fix wall/piston <fix_wall_piston>` command

Default
"""""""

The keyword defaults are size = 0.0 and units = lattice.  The *freq*
keyword has no default.  All added atoms are of type 1 unless the basis
keyword is used.

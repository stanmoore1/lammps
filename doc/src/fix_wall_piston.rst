.. index:: fix wall/piston
.. index:: fix wall/piston/kk

fix wall/piston command
=======================

Accelerator Variants: *wall/piston/kk*

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID wall/piston face ... keyword value ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* wall/piston = style name of this fix command
* face = *zlo*
* zero or more keyword/value pairs may be appended
* keyword = *pos* or *vel* or *ramp* or *rampNL1* or *rampNL2* or *rampNL3* or
  *rampNL4* or *rampNL5* or *profile* or *temp* or *rough* or *units*

  .. parsed-literal::

       *pos* args = z
         z = z coordinate at which the piston begins (distance units)
       *vel* args = vz
         vz = final velocity of the piston (velocity units)
       *ramp* = use a linear velocity ramp from 0 to vz
       *rampNL1*, *rampNL2*, *rampNL3*, *rampNL4*, *rampNL5* = use a nonlinear velocity ramp from 0 to vz
       *profile* args = v_pos v_vel
         v_pos = equal-style variable for the displacement of the piston from *pos* (distance units)
         v_vel = equal-style variable for the velocity of the piston (velocity units)
       *temp* args = target damp seed extent
         target = target temperature for region immediately ahead of the piston (temperature units)
         damp = damping parameter (time units)
         seed = random number seed for langevin kicks
         extent = extent of thermostatted region (distance units)
       *rough* args = dist
         dist = depth of the pyramidal indentation of the piston face (distance units)
       *units* value = *lattice* or *box*
         *lattice* = the wall position is defined in lattice units
         *box* = the wall position is defined in simulation box units

Examples
""""""""

.. code-block:: LAMMPS

   fix xwalls all wall/piston zlo
   fix walls all wall/piston zlo pos 1.0 vel 10.0 units box
   fix top all wall/piston zlo vel 10.0 ramp

   variable u equal time/36.6
   variable vp equal 10.0*(v_u+v_u^3)
   variable zp equal 10.0*36.6*(v_u^2/2+v_u^4/4)
   fix ramp all wall/piston zlo pos -1.0 profile v_zp v_vp units box

Description
"""""""""""

Bound the simulation with a moving wall which reflect particles in the
specified group and drive the system with an effective infinite-mass
piston capable of driving shock waves.

A momentum mirror technique is used, which means that if an atom (or
the wall) moves such that an atom is outside the wall on a timestep by
a distance delta (e.g. due to :doc:`fix nve <fix_nve>`), then it is put
back inside the face by the same delta, and the velocity relative to
the moving wall is flipped in z.  For instance, a stationary particle
hit with a piston wall with velocity vz, will end the timestep with a
velocity of 2\*vz.

Currently the *face* keyword can only be *zlo*\ .  This creates a piston
moving in the positive z direction.  Particles with z coordinate less
than the wall position are reflected to a z coordinate greater than
the wall position.  If the piston velocity is vpz and the particle
velocity before reflection is vzi, the particle velocity after
reflection is -vzi + 2\*vpz.

The initial position of the wall can be specified by the *pos* keyword.

The final velocity of the wall can be specified by the *vel* keyword

The *ramp* keyword will cause the wall/piston to adjust the velocity
linearly from zero velocity to *vel* over the course of the run. If
the *ramp* keyword is omitted then the wall/piston moves at a constant
velocity defined by *vel*\ .

The keywords *rampNL1* to *rampNL5* select nonlinear velocity ramps that
also go from zero to :math:`v_{max}` = *vel* over the course of the run
of duration :math:`T`, with the time :math:`t` measured from the start
of the run:

.. list-table::
   :header-rows: 1
   :widths: auto

   * - keyword
     - piston velocity
   * - *ramp*
     - :math:`v_{max}\, t/T`
   * - *rampNL1*
     - :math:`(v_{max}/T)\,\left(t + \sin(\omega t)/\omega\right)` with :math:`\omega = 4\pi/T`
   * - *rampNL2*
     - :math:`(v_{max}/T)\,\left(t + \frac{4}{3\omega}\sin(\omega t) + \frac{1}{3\omega}\sin(2\omega t)\right)` with :math:`\omega = 6\pi/T`
   * - *rampNL3*
     - :math:`v_{max}\, (t/T)^{3/2}`
   * - *rampNL4*
     - :math:`v_{max}\, (t/T)^2`
   * - *rampNL5*
     - :math:`v_{max}\, (t/T)^3`

The position of the piston is the integral of its velocity.  Since the
time is measured from the start of each run, a second run moves the
piston back to the position given by *pos*.  Use the *profile* keyword
for a trajectory over several runs.

.. versionadded:: TBD

The *profile* keyword sets the trajectory of the piston with two
equal-style :doc:`variables <variable>`: the displacement of the piston
face from the position given by *pos*, and its velocity.  The velocity
is used for the reflection of the particles, so it should be the time
derivative of the displacement.  The variables are evaluated once per
timestep, and can use the *time* or *elapsed* keywords of the
:doc:`thermo_style <thermo_style>` command for a profile that does not
depend on the length of the run, e.g. a ramp followed by a hold at
constant velocity in two runs.  The values of the variables are always
in the distance and velocity units of the :doc:`units <units>` command,
independent of the *units* keyword.  The example above is the cubic
velocity profile :math:`v = v_0\,(t/a + (t/a)^3)` with :math:`v_0` = 10
Angstrom/ps = 1 km/s for metal units.  The *profile* keyword cannot be
used with the *vel* or the ramp keywords.

The *temp* keyword will cause the region immediately in front of the
wall/piston to be thermostatted with a Langevin thermostat.  This
region moves with the piston.  The damping and kicking are measured in
the reference frame of the piston.  So, a temperature of zero would
mean all particles were moving at exactly the speed of the
wall/piston.

.. versionchanged:: TBD

   The thermostat forces were added before the forces were computed and
   then cleared, so the *temp* keyword had no effect.  The z velocity of
   particles with a per-particle mass was damped in the laboratory frame
   instead of the frame of the piston.

The *rough* keyword indents the piston face into a pyramid: the face is
moved back by *dist* times :math:`|x_f - 0.5| + |y_f - 0.5|`, where
:math:`x_f` and :math:`y_f` are the fractional coordinates of the
particle in the simulation box, so the face is flat at the center of
the box and *dist* behind it at the corners.

The *units* keyword determines the meaning of the distance units used
to define a wall position, but only when a numeric constant is used.

A *box* value selects standard distance units as defined by the
:doc:`units <units>` command, e.g. Angstroms for units = real or metal.
A *lattice* value means the distance units are in lattice spacings.
The :doc:`lattice <lattice>` command must have been previously used to
define the lattice spacings.

----------

.. include:: accel_styles.rst

----------

Restart, fix_modify, output, run start/stop, minimize info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

With the *temp* keyword, the state of the random number generator is
written to :doc:`binary restart files <restart>`, so that a restarted
run continues the random sequence, if it uses the same number of MPI
processes.  The KOKKOS version with its own random number generator on
the device does not restore the random sequence.  None of the
:doc:`fix_modify <fix_modify>` options are relevant to this fix.

.. versionadded:: TBD

This fix computes a global vector of length 3, which can be accessed by
various :doc:`output commands <Howto_output>`: the z position of the
piston face (distance units), its velocity (velocity units), and the
pressure on the piston (pressure units).  The pressure is the z momentum
transferred to the reflected particles in the current timestep, divided
by the timestep and the area of the xy face of the box.  Particles hit
the piston only now and then, in particular once the material ahead of
it moves with the piston, so this instantaneous value fluctuates
strongly and should be averaged, e.g. with :doc:`fix ave/time
<fix_ave_time>`.  The vector values are intensive.  No per-atom
quantities are stored by this fix.

No parameter of this fix can be used with the *start/stop* keywords of
the :doc:`run <run>` command.  This fix is not invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix style is part of the SHOCK package.  It is only enabled if
LAMMPS was built with that package. See the :doc:`Build package <Build_package>` page for more info.

The face that has the wall/piston must be boundary type 's'
(shrink-wrapped). The opposing face can be
any boundary type other than periodic.

A wall/piston should not be used with rigid bodies such as those
defined by a "fix rigid" command.  This is because the wall/piston
displaces atoms directly rather than exerting a force on them.

Related commands
""""""""""""""""

:doc:`fix wall/reflect <fix_wall>` command, :doc:`fix append/atoms <fix_append_atoms>` command

Default
"""""""

The keyword defaults are pos = 0, vel = 0, units = lattice.

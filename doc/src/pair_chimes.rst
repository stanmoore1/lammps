.. index:: pair_style chimesFF
.. index:: pair_style chimesFF/kk

pair_style chimesFF command
===========================

Accelerator Variants: *chimesFF/kk*

Syntax
""""""

.. code-block:: LAMMPS

   pair_style chimesFF keyword value

* zero or more keyword/value pairs may be appended

  .. parsed-literal::

     keyword = *exact* or *chunksize*
       *exact* value = *yes* or *no*
         *yes* = always evaluate the polynomials in their Chebyshev form
         *no* = allow a faster, mathematically equivalent form of the polynomials
       *chunksize* value = *auto* or *N*
         *auto* = choose the chunk size from the memory the cluster lists take
         *N* = number of atoms per chunk of the cluster lists (positive integer)

Examples
""""""""

.. code-block:: LAMMPS

   pair_style chimesFF
   pair_coeff * * CHNO_TATB.chimes

   pair_style chimesFF exact yes
   pair_coeff * * CHNO_TATB.chimes

   pair_style chimesFF chunksize 100000
   pair_coeff * * CHNO_TATB.chimes

Description
"""""""""""

.. versionadded:: TBD

Pair style *chimesFF* computes the ChIMES (Chebyshev Interaction Model
for Efficient Simulation) many-body potential :ref:`(Lindsey2017)
<Lindsey2017>`, :ref:`(Lindsey2020) <Lindsey2020>`.  ChIMES writes the
total energy as a cluster expansion in 1-, 2-, 3-, and 4-body terms,
each of which is a linear combination of products of Chebyshev
polynomials of transformed interatomic distances:

.. math::

   E = \sum_i E^{(1)}_{i} + \sum_{i<j} E^{(2)}_{ij}
     + \sum_{i<j<k} E^{(3)}_{ijk} + \sum_{i<j<k<l} E^{(4)}_{ijkl}

The 1-body term :math:`E^{(1)}_i` is a constant energy offset for the
element of atom *i*; it adds to the potential energy but not to the
forces.  The 2-body term is

.. math::

   E^{(2)}_{ij} = f_c(r_{ij}) \sum_{m=1}^{O_2} c_m \, T_m(s_{ij})
                + f_p(r_{ij})

and the 3- and 4-body terms are products of polynomials in the
transformed distances of all pairs of atoms in the cluster:

.. math::

   E^{(3)}_{ijk} & = f_c(r_{ij}) f_c(r_{ik}) f_c(r_{jk})
       \sum_{m_1,m_2,m_3} c_{m_1 m_2 m_3} \,
       T_{m_1}(s_{ij}) T_{m_2}(s_{ik}) T_{m_3}(s_{jk}) \\
   E^{(4)}_{ijkl} & = f_c(r_{ij}) f_c(r_{ik}) f_c(r_{il})
       f_c(r_{jk}) f_c(r_{jl}) f_c(r_{kl}) \\
     & \qquad \sum_{m_1,\ldots,m_6} c_{m_1 \ldots m_6} \,
       T_{m_1}(s_{ij}) T_{m_2}(s_{ik}) T_{m_3}(s_{il})
       T_{m_4}(s_{jk}) T_{m_5}(s_{jl}) T_{m_6}(s_{kl})

Here :math:`T_m` is the Chebyshev polynomial of the first kind of order
*m*.  The polynomial orders are at most :math:`O_2`, :math:`O_3`, and
:math:`O_4` for the 2-, 3-, and 4-body terms, respectively.  The
coefficients *c* depend on the elements of the atoms in the pair or
cluster, and only the combinations of orders listed in the parameter
file contribute.

The polynomials are evaluated in a Morse-like transformed distance,
which maps the range between the inner cutoff :math:`r_\mathrm{in}`
and the outer cutoff :math:`r_\mathrm{out}` of a pair type onto
:math:`[-1, 1]`:

.. math::

   s_{ij} = \frac{e^{-r_{ij}/\lambda} - \bar{e}}{\Delta e}, \qquad
   \bar{e} = \frac{e^{-r_\mathrm{in}/\lambda} + e^{-r_\mathrm{out}/\lambda}}{2}, \qquad
   \Delta e = \frac{e^{-r_\mathrm{in}/\lambda} - e^{-r_\mathrm{out}/\lambda}}{2}

where :math:`\lambda` is a length set for each pair of elements.  The
3- and 4-body terms use the same transformation with their own outer
(and optionally inner) cutoffs, which by default are those of the
2-body term of the same pair of elements.

The smooth cutoff function :math:`f_c` brings each term to zero at the
outer cutoff.  The *TERSOFF* form, used by the TATB parameter file in the
LAMMPS distribution, is

.. math::

   f_c(r) = \left\{ \begin{array}{ll}
     1 & r < r_t \\
     \frac{1}{2} \left[ 1 + \cos \left( \pi \frac{r - r_t}{r_\mathrm{out} - r_t}
       \right) \right] & r_t \le r \le r_\mathrm{out} \\
     0 & r > r_\mathrm{out}
   \end{array} \right.
   \qquad r_t = (1 - d) \, r_\mathrm{out}

with a parameter *d* between 0 and 1 from the parameter file.  The
*CUBIC* form is :math:`f_c(r) = (1 - r/r_\mathrm{out})^3`.

The term :math:`f_p` is a short-range repulsive penalty that keeps
atoms out of the region below the inner cutoff, where the model has no
training data:

.. math::

   f_p(r) = \left\{ \begin{array}{ll}
     A_p \, (r_\mathrm{in} + d_p - r)^3 & r < r_\mathrm{in} + d_p \\
     0 & r \ge r_\mathrm{in} + d_p
   \end{array} \right.

For pair distances below :math:`r_\mathrm{in}` the Chebyshev
polynomials are continued smoothly beyond the end of their range.  The
*chimesFF* style counts the pair distances that fall below
:math:`r_\mathrm{in} + d_p` or below :math:`r_\mathrm{in}`, since the
simulation then samples configurations that are outside of the range
of distances the model was fitted to.  At the end of a run it prints a
single warning with these counts, summed over all steps, and the
shortest such distance.  The *chimesFF/kk* style applies the same
penalty but does not count these distances when running on GPUs.

Only a single pair_coeff command is used with the *chimesFF* style.  It
must use "\* \*" for the atom types and is followed by the name of the
ChIMES parameter file, which fully defines the potential:

.. code-block:: LAMMPS

   pair_coeff * * CHNO_TATB.chimes

Unlike most other many-body styles, the pair_coeff command has no list
of elements.  Instead, each LAMMPS atom type is assigned to the element
in the parameter file whose mass matches the mass of the atom type
within 0.001 g/mol, so the masses must be set (e.g. in the data file)
before the pair_coeff command.  Several atom types may be assigned to
the same element.  LAMMPS stops with an error if an atom type has no
matching element.

The parameter file is written by the ChIMES fitting software.  It is a
text file with sections that start with a keyword line, for example

* ``PAIRTYP: CHEBYSHEV`` followed by the polynomial orders :math:`O_2`,
  :math:`O_3`, and :math:`O_4` (an order of zero, or a missing order,
  turns off the corresponding many-body term),
* ``ATOM TYPES:`` with the number of elements, followed by a list of the
  elements with their masses,
* ``ATOM PAIRS:`` followed by a list of the pairs of elements with their
  inner and outer cutoffs, the distance transformation (*MORSE*), and
  :math:`\lambda`,
* ``FCUT TYPE:`` with the cutoff function and its parameter *d*,
* ``PAIR CHEBYSHEV PENALTY DIST:`` and ``PAIR CHEBYSHEV PENALTY
  SCALING:`` with :math:`d_p` and :math:`A_p` (by default 0.01 Angstrom
  and :math:`10^4` kcal/mol/Angstrom\ :sup:`3`),
* ``SPECIAL 3B S_MAXIM:`` and ``SPECIAL 4B S_MAXIM:`` (and the
  corresponding ``S_MINIM:`` entries) with the outer (inner) cutoffs of
  the 3- and 4-body terms,
* ``PAIRTYPE PARAMS:``, ``TRIPLETTYPE PARAMS:``, and
  ``QUADRUPLETYPE PARAMS:`` with the polynomial orders and coefficients
  of the 2-, 3-, and 4-body terms of each pair, triplet, and quadruplet
  of elements,
* ``NO ENERGY OFFSETS:`` followed by the 1-body energies, and
* ``ENDFILE``, which ends the file.

Everything on a line after an exclamation mark ("!") is a comment.
Comment lines must not contain any of the section keywords, since the
file is searched for those keywords anywhere on a line.  ChIMES
parameter files give energies in kcal/mol and distances in Angstrom, so
this pair style must be used with :doc:`units real <units>`.

See the :doc:`pair_coeff <pair_coeff>` page for alternate ways to
specify the path for the parameter file.

.. versionadded:: TBD

The *exact* keyword controls how the polynomial series are evaluated.
With the default, *exact no*, a Chebyshev series may be rewritten as an
ordinary polynomial in the transformed distance, which is faster.  The
two forms describe the same potential, but the coefficients of the
rewritten polynomial grow and alternate in sign, so that the rewrite
loses about three of the sixteen significant digits of double
precision to round-off.  LAMMPS rewrites a series only when the growth
of its coefficients stays below a fixed bound.  With *exact yes* the
series are always evaluated in their Chebyshev form.  This costs a few
percent of speed (more for models with only one element), and the
energies and pressures computed by the *chimesFF* style then agree with
those of the original ChIMES implementation in all digits printed by
the :doc:`thermo <thermo>` output.

.. versionadded:: TBD

The *chunksize* keyword limits the memory used by the *chimesFF/kk*
style; the *chimesFF* style accepts and ignores it.  Where the
*chimesFF/kk* style does not use its fastest algorithms for the 3- and
4-body terms (see below), it stores lists of the pairs, triplets, and
quadruplets of atoms it evaluates.  These take tens of kilobytes per
atom, so the lists are built and evaluated for a chunk of at most *N* of
the atoms owned by a processor at a time.  With the default,
*chunksize auto*, the size of a chunk is chosen so that its lists take
at most about 8 GB of GPU memory, or a quarter of the GPU memory that is
free at the first step if that is less, and at most about 16 GB of
memory when running on the host.  A smaller chunk size uses less memory
for these lists but can be slower.  On the host, lists for all owned
atoms are kept from one neighbor list build to the next; once they are
split into chunks, they are rebuilt on every step instead.  The chunk
size only changes the order in which the forces are summed, so results
for different chunk sizes agree to within round-off.

----------

Mixing, shift, table, tail correction, restart, rRESPA info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This pair style does not support mixing.  All interactions between
different elements are given in the parameter file.

This pair style does not support the :doc:`pair_modify <pair_modify>`
shift, table, and tail options.

This pair style does not write its information to :doc:`binary restart
files <restart>`, since it is stored in the parameter file.  Thus, you
need to re-specify the pair_style and pair_coeff commands in an input
script that reads a restart file.

This pair style can only be used via the *pair* keyword of the
:doc:`run_style respa <run_style>` command.  It does not support the
*inner*, *middle*, *outer* keywords.

This pair style supports the computation of per-atom energies and
per-atom virials, e.g. by :doc:`compute pe/atom <compute_pe_atom>` and
:doc:`compute stress/atom <compute_stress_atom>`.  The energy and
virial of each pair and cluster are divided equally among its atoms.

----------

.. include:: accel_styles.rst

The KOKKOS version *chimesFF/kk* must be run with a half neighbor list
and Newton's third law enabled for pair interactions, i.e. with the
command-line switch "-pk kokkos neigh half newton on" or the equivalent
:doc:`package kokkos <package>` command, since the KOKKOS package
defaults on GPUs are a full neighbor list and newton off.  It picks its
algorithms for the 3- and 4-body terms automatically.  On GPUs, the
fastest of them need no lists of triplets and quadruplets; they are not
available for all parameter files, nor for periodic boxes that are not
wider than the largest 3- or 4-body cutoff.  The other algorithms, and all
of them on the host, use the cluster lists described for the
*chunksize* keyword.

The *chimesFF/kk* style also runs in a LAMMPS executable built with
mixed precision for the KOKKOS package (``-D KOKKOS_PREC=mixed`` in the
CMake build, see the :ref:`KOKKOS build options <kokkos>`).  The
energy, forces, and virial are then computed in single precision and
summed in double precision; the atom positions on the GPU are also
stored in single precision.  On one AMD MI300A GPU this made the TATB
example (24,576 atoms) about 13 percent faster than the default double
precision build.  Compared to double precision, the forces on the atoms
of TATB differ by about 3e-5 of their magnitude on average, 1e-3 at
most (excluding forces smaller than 1 kcal/mol/Angstrom), and the total
potential energy by about 1e-5 of its value.  In runs with :doc:`fix
nve <fix_nve>` at 3700 K (1 ps with a 0.1 fs timestep, 10 ps with a
0.2 fs timestep) the total energy drifted as much as in double
precision, about 0.15 kcal/mol per atom and nanosecond at 0.2 fs.  With mixed precision, the *chimesFF/kk*
style rewrites the 3-body Chebyshev series as ordinary polynomials only
for models where this costs little accuracy (not for TATB), regardless
of the *exact* keyword.  Mixed precision makes no difference for runs on
the host, and a test with your own model and its typical configurations
is recommended before using it for production runs.

----------

Restrictions
""""""""""""

This pair style is part of the MANYBODY package.  It is only enabled if
LAMMPS was built with that package.  The *chimesFF/kk* style also
requires the KOKKOS package.  See the :doc:`Build package
<Build_package>` page for more info.

This pair style requires the :doc:`newton <newton>` setting to be "on"
for pair interactions, and it requires atom IDs.

This pair style requires :doc:`units real <units>`.  LAMMPS checks the
units only for parameter files that name them with a UNITS: tag in
their first line, as the files in the potentials folder do.

The neighbor list cutoff is set by the 2-body outer cutoffs.  The 3-body
cutoffs therefore must not be larger than the 2-body cutoffs, and the
4-body cutoffs must not be larger than the 3-body cutoffs.  LAMMPS prints
a warning if the largest 3- or 4-body cutoff of the parameter file is
larger than its smallest 2-body cutoff.  When running on GPUs, the
*chimesFF/kk* style stops with an error if the largest 3-body cutoff is
larger than the largest 2-body cutoff.

The interaction of an atom with its own periodic images is not
included, so the periodic box must be longer than the largest 2-body
outer cutoff in every periodic direction.  LAMMPS stops with an error at
the start of a run if it is not.

When running on GPUs, the *chimesFF/kk* style supports polynomial
orders of at most 12 for the 2-body terms, 8 for the 3-body terms, and
3 for the 4-body terms, and stops with an error for parameter files
with larger orders.  These limits do not apply to *chimesFF* or to
*chimesFF/kk* running on the host.

Related commands
""""""""""""""""

:doc:`pair_coeff <pair_coeff>`,
:doc:`pair_style snap <pair_snap>`,
:doc:`pair_style uf3 <pair_uf3>`

Default
"""""""

exact = no, chunksize = auto

----------

.. _Lindsey2017:

**(Lindsey2017)** Lindsey, Fried, Goldman, J Chem Theory Comput, 13,
6222 (2017).

.. _Lindsey2020:

**(Lindsey2020)** Lindsey, Goldman, Fried, Bastea, J Chem Phys, 153,
054103 (2020).

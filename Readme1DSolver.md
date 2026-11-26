# README

## 1-D Solver for steam reforming reactor

This is a python script for a 1-D chemical reactor. The script requires a working cantera installation on top of more traditional
scientific python libraries like scipy, matplotlib, pandas, etc...

The inputs to the script are specified in section 1. Constants and Parameters.
1. *output_directory*: specifies the output directory for the generated files (will be created if not available). The files to be generated comprise *txt* file with the 1-D reactor domain state at specific times, as well as a visualization of the domain at said times (to be stored in *output_directory/Snapshot_plots*).
2. *n_outputs*: number of output files to generate. Files will be generated in an equidistant basis considering the total time of the simulation (see below).
3. *t_end*: Total simulation time
4. *cfl_factor*: Proportionality factor to modify the acting CFL condition (due to explicit consideration of chemical source terms, i.e., explicit reaction rate calculation for use in the numerical time integration).
5. *N*: Number of cells in the 1-D domain
6. *mod_kinetics*: modified /simplified version of the default chemical reaction mechanism (set either to True or False)
7. *sw_porous*: Case identifier; options are: RP: porous cylindrical reactor, RI: impermeable cylindrical reactor, Palma: equivalent 1-D reactor formulation for steam reforming reactor in [Palma et al. (2014)](https://doi.org/10.1016/j.fuel.2014.06.043) and [Palma et al. (2016)](https://doi.org/10.1016/j.jclepro.2015.09.004).
8. *unityLewis*: flag to specify assumption of either unity Lewis (True) molecular transport or mixture-averaged Fickian transport (False).
9. *disc_cons_comp*: flag to specify whether to assume an inhomogeneous (True) or pseudo-homogeneous (False) porosity field with respect to the macroscopic flow gradients.
10. *T_inlet*: inlet flow temperature to the reactor
11. *P_0*: atmospheric pressure (pressure at reactor discharge)
12. *GHSV*: Gas hourly space velocity
13. *feed_comp*: string input defining the reactor inlet stream composition (in mole fractions)
14. Further inputs in the script refer to the geometric characterization of the reactor. All hard-coded inputs are taken from the steam reforming reactor in [Palma et al. (2014)](https://doi.org/10.1016/j.fuel.2014.06.043) and [Palma et al. (2016)](https://doi.org/10.1016/j.jclepro.2015.09.004).

The solver reads the chemical mechanism file in line 828. The path of the mechanism file should be changed accordingly to the location where the file is located

Once executed, the solver will start a simulation to advance the reactor state from t=0 to t=t_end. The boundary conditions of the 1-D reactor are fixed temperature and composition at x=0 and outflow conditions (zero gradient boundary conditions) at x = reactor_length.
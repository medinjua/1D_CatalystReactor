# README

## 1-D Solver for steam reforming reactor

This is a Python script for a 1-D chemical reactor (so-called plug-flow reactor). 

Inputs for the script in the current version are the following:
1. case_comp_string: This is a string input defining the reactor inlet stream composition. Choosing 'ideal' results in a molar composition of 25% CH4 and 75% H2O. More compositions could be added to that extent, but currently the former composition is the only one available. 
2. Tfeed_inlet: This specifies the inlet flow temperature to the reactor
3. P_inlet: this specifies the inlet flow pressure to the reactor. Note that this is an 'open' reactor. Thus, the thermodynamic pressure is the same everywhere in the reactor. Only the hydrodynamic pressure should change (although there is currently no momentum equation being solved, and therefore, no effect of the hydrodynamic pressure)
4. t_end: Total time to simulate in the solver
5. dt_step: Uniform integration time-step throughout the simulation (smaller time-steps are favorable for stability)
6. Ninfo: number of equidistant time snapshots. An array of times will be generated with Ninfo elements, from 0 to t_end. At every time-entry of this array, an output file will be generated containing the entire state of the reactor, e.g., mass fractions Y(t,x), or temperature T(t,x) in the reactor
7. reactor_length: length of the reactor (in m)
8. res_nx: number of cells in which to discretize the reactor length
9. output_times: array generated with Ninfo (should not be changed)
10. output_direct: directory path where the snapshot output files will be written out

The solver reads the chemical mechanism file in line 87. The path of the mechanism file should be changed accordingly to the location where the file is located

Once executed, the solver will start a simulation to advance the reactor state from t=0 (with uniform chemical compositiion 100% water vapor at uniform inlet feed temperature) to t=t_end. The boundary conditions of the 1-D reactor are fixed temperature and composition at x=0 and outflow conditions (zero gradient boundary conditions) at x = reactor_length. Time advancement is explicit with a uniform dt_step. 
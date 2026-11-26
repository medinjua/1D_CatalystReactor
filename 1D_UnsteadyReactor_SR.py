import sys, warnings, time, re

import numpy as np
import pandas as pd
import cantera as ct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import kinetics_mod3D_for1D

from pathlib import Path

from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.interpolate import CubicSpline

def plot_results(output_dir, Tplot, pplot, rhoplot, uplot, Yplot, tnint,
                 fractions='mole',
                 molar_masses=None,
                 species_to_plot=None,
                 exclude_H2O=True,
                 reference_path='./ReferenceData/palma_reference.csv',
                 ref_label='Palma et al.'):
    """
    Creates a 2-row plot layout comparing simulation results with reference data.
    Row 1: Density, Species Fractions.
    Row 2: Velocity, Temperature, Pressure.

    CRITICAL ASSUMPTION: This function assumes 'x_c' (cell centers), 'x_f' (faces), 
    and 'gas' (Cantera object) exist in the global scope.
    """
    
    # --- Input Validation ---
    if molar_masses is None and fractions == 'mole':
        raise ValueError("molar_masses must be provided for mole fractions.")

    # --- Layout Setup ---
    # Using GridSpec: 2 Rows, 3 Columns
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3)

    # Row 1
    ax_rho = fig.add_subplot(gs[0, 0])      # Top-Left
    ax_species = fig.add_subplot(gs[0, 1:]) # Top-Right (spans 2 columns)

    # Row 2
    ax_u = fig.add_subplot(gs[1, 0])      # Bottom-Left
    ax_T = fig.add_subplot(gs[1, 1])      # Bottom-Middle
    ax_p = fig.add_subplot(gs[1, 2])      # Bottom-Right

    # Define x-axis limits based on global variable x_f
    xlims = (x_f[0], x_f[-1])

    # --- PLOT 1: Density (Top-Left) ---
    # Note: Slicing variables implies x_c is same length as rho
    ax_rho.plot(x_c, rhoplot, '-k', lw=2, label=r'$\rho$')
    ax_rho.set_xlabel('x [m]')
    ax_rho.set_ylabel(r'Density $\rho$ [kg/m$^3$]')
    ax_rho.set_xlim(xlims)
    ax_rho.grid(True)

    # --- PLOT 2: Velocity (Bottom-Left) ---
    # Note: Uses x_f (faces) instead of x_c (centers), assuming staggered grid
    ax_u.plot(x_c, uplot, '--r', lw=2, label='u') 
    ax_u.set_xlabel('x [m]')
    ax_u.set_ylabel('Velocity u [m/s]')
    ax_u.set_xlim(xlims) 
    ax_u.grid(True)

    # --- PLOT 3: Temperature (Bottom-Middle) ---
    ax_T.plot(x_c, Tplot, '-g', lw=2, label='T')
    ax_T.set_xlabel('x [m]')
    ax_T.set_ylabel('Temperature T [K]')
    ax_T.set_xlim(xlims)
    # WARNING: Hardcoded Y-limits. If simulation T diverges, this plot will look empty.
    ax_T.set_ylim(800.0, 1200.0)
    ax_T.grid(True)

    # --- PLOT 4: Pressure (Bottom-Right) ---
    ax_p.plot(x_c, pplot, '-b', lw=2, label='p')
    ax_p.set_xlabel('x [m]')
    ax_p.set_ylabel('Pressure p [Pa]')
    ax_p.set_xlim(xlims)
    ax_p.grid(True)

    # --- PLOT 5: Species (Top-Right) ---
    
    # 1. Data Preparation
    species_names = gas.species_names # DEPENDENCY: global 'gas' object
    species_mass_fraction = pd.DataFrame(Yplot, columns=species_names) 

    # 2. Convert units (Mass -> Mole) if requested
    if fractions == 'mole':
        species_mole_fraction = convert_mass_to_mole_fractions(
            species_mass_fraction.values, species_names, list(molar_masses)
        )
        fractions_df = species_mole_fraction
        ylabel = "Mole fraction"
    elif fractions == 'mass':
        fractions_df = species_mass_fraction
        ylabel = "Mass fraction"
    else:
        raise ValueError("fractions must be 'mass' or 'mole'.")

    # 3. Filtering and Styling
    color_dict = {'H2':'red','H2O':'yellow','CH4':'darkblue','CO':'darkgreen','CO2': 'cyan'}
    
    # Remove Water if requested (often dominates the plot)
    if exclude_H2O:
        if 'H2O' in fractions_df.columns:
            fractions_df = fractions_df.drop(columns=['H2O'])
        if 'H2O' in color_dict:
            del color_dict['H2O']

    # Filter for specific user-requested species
    if species_to_plot is not None:
        fractions_df = fractions_df[species_to_plot]

    species_to_plot_actual = fractions_df.columns.tolist()

    # Assign colors: Use dictionary if available, else cycle through defaults
    default_color_cycler = plt.rcParams['axes.prop_cycle'].by_key()['color']
    color_iter = iter(default_color_cycler)
    assigned_colors = []
    for species in species_to_plot_actual:
        if species in color_dict:
            assigned_colors.append(color_dict[species])
        else:
            assigned_colors.append(next(color_iter))

    lines2 = []

    # 4. Plotting Simulation Data
    for j, s in enumerate(species_to_plot_actual):
        l, = ax_species.plot(x_c, fractions_df.iloc[:, j], lw=2, label=s, color=assigned_colors[j])
        lines2.append(l)

        # 5. Loading and Plotting Reference Data (Dotted lines)
        if reference_path is not None and fractions == "mole":
            try:
                # Logic A: Standard Format (Palma et al.)
                if ref_label == 'Palma et al.':
                    df_reference = pd.read_csv(reference_path)
                    # Clean up dataframe columns
                    if 'index' in df_reference.columns: df_reference = df_reference.drop('index', axis=1)
                    if 'position [m]' in df_reference.columns: 
                        df_reference = df_reference.rename(columns={'position [m]': 'position'})
                    
                    # Select only relevant species
                    ref_species_cols = [col for col in df_reference.columns if col in species_names]
                    df_reference = df_reference[['position'] + ref_species_cols]
                
                # Logic B: Custom Format (requires load_data)
                else:
                    t_ref, df_reference = load_data(reference_path)
                    ref_species_cols = [col for col in df_reference.columns if col in species_names]
                    df_reference = df_reference[['position'] + ref_species_cols]
                    
                    # Convert Reference to Mole fractions to match plot
                    df_reference = convert_mass_to_mole_fractions(
                        df_reference[ref_species_cols].values, 
                        ref_species_cols, 
                        [molar_masses[sp] for sp in ref_species_cols]
                    )
                    # Map reference data to simulation grid x_c
                    df_reference['position'] = x_c

                # Remove H2O from reference if excluded globally
                if exclude_H2O and 'H2O' in df_reference.columns:
                    df_reference = df_reference.drop('H2O', axis=1)

                # Plot reference line if species exists in file
                if s in df_reference.columns:
                    ref_line, = ax_species.plot(
                        df_reference['position'] + xstart_reactor, df_reference[s],
                        label=f"{s} ({ref_label})",
                        linestyle='dotted', lw=2,
                        color=color_dict.get(s, 'gray')
                    )
                    lines2.append(ref_line)
            
            except FileNotFoundError:
                print(f"Reference file not found at {reference_path}. Skipping.")
            except Exception as e:
                print(f"Error loading reference data: {e}. Skipping.")

    ax_species.set_xlabel('x [m]')
    ax_species.set_ylabel(ylabel)
    ax_species.set_ylim(0, 1.0)
    ax_species.set_xlim(xlims)
    ax_species.grid(True)

    # Create a shared legend centered above the plot
    labels2 = [l.get_label() for l in lines2]
    ax_species.legend(lines2, labels2, fontsize=9,
                      loc='upper center',
                      bbox_to_anchor=(0.5, 0.975),
                      ncol=max(1, len(labels2) // 2))

    plt.tight_layout()
    #plt.show()
    plt.savefig(output_dir + "Snapshot_plots/t_" + "{:06d}".format(int(np.round(tnint, 0))) + ".png")
    plt.close()

def convert_mass_to_mole_fractions(mass_fractions, species_names, molar_masses):
    """
    Converts Mass Fractions (Y) to Mole Fractions (X).
    Formula: X_i = (Y_i / M_i) / Sum(Y_j / M_j)
    """
    numerators = mass_fractions / np.array(molar_masses)
    denominator = np.sum(numerators, axis=1, keepdims=True)
    
    # SAFETY: Prevent division by zero (e.g. if all mass fractions are 0)
    denominator[denominator == 0] = 1e-12 
    
    return pd.DataFrame(numerators / denominator, columns=species_names)


def load_data(filename):
    """
    Parses a custom file format where metadata is in '#' comments
    and data follows in a table.
    """
    comment_lines = []

    # 1. Read the header/comment block
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#'):
                comment_lines.append(line.strip())
            else:
                break # Stop reading when data starts

    # 2. Extract Metadata
    time = None
    header_names = None

    # Search for "Time: <number>" using Regex
    for line in comment_lines:
        if 'Time:' in line:
            match = re.search(r'Time:\s*([0-9.]+)', line)
            if match:
                time = float(match.group(1))
                break 

    # Search for the column headers (starting from bottom of comments up)
    # Looks for the line containing "position"
    for line in reversed(comment_lines):
        if 'position' in line.lower():
            header_line = line.lstrip("#").strip()
            header_names = header_line.split()
            break

    if header_names is None:
        raise RuntimeError("Could not find a header line containing 'position'!")

    # 3. Read Data Block
    # Skip comments (#), use whitespace delimiter
    df = pd.read_csv(
        filename,
        comment='#',
        sep=r'\s+', 
        names=header_names 
    )

    return time, df

def return_explicit_boundary_conditions(var, DirichletBC, labelvar):
    """
    Returns Boundary Conditions (BCs) for explicit time-integration methods
    """

    # --- INLET (x=0) ---
    # Corresponds to Face x_f[0]
    # --- OUTLET (x=L) ---
    # Corresponds to Face x_f[-1]

    # ------------
    # Velocity: Dirichlet BC at inlet (Fixed Value) and Zero Neumann at outlet (Zero gradient)
    # For the velocity Neumann BC, this implies that the velocity at the last face is equal to that at the second-to-last face
    # ------------
    # Scalars (except pressure): Dirichlet BC at inlet (Fixed value) and Zero Neumann at outlet (Zero Gradient)
    # For scalars, the Neumann BC implies that the scalar value at the last face is equal to that at the last cell center
    # ------------
    # Pressure: Zero Neumann BC at inlet (Zero gradient) and Dirichlet BC at outlet
    # This implies that the pressure value at the first face is equal to that at the first cell center

    bc_var_inlet  = 9.9E9
    bc_var_outlet = 9.9E9
    if( labelvar == 'T' or labelvar == 'Y' or labelvar == 'rho' ):
        bc_var_inlet  = DirichletBC
        bc_var_outlet = var[-1]
    elif( labelvar == 'u_f' ):
        bc_var_inlet  = DirichletBC
        bc_var_outlet = np.nan
    elif( labelvar == 'u_c' ):
        bc_var_inlet  = DirichletBC
        bc_var_outlet = var[-1]
    elif( labelvar == 'p' ):
        bc_var_inlet  = var[0]
        bc_var_outlet = DirichletBC
    else:
        print("Incorrect label given for function method return_explicit_boundary_conditions \nLabels are T, Y, p, rho, u_f, or u_c\n\n")
        exit()

    return bc_var_inlet, bc_var_outlet

def return_explicit_fluxes(var_array, Dirichlet_BC_var, rho_array, Dirichlet_BC_rho, rho_f_array, u_array, Dirichlet_BC_u, u_c_array, label_var, xcenter, xface, reactor_l, dxdistance):

    output_flux_upwind_array     = []
    output_flux_linear_array     = []

    # Compute flux array for var
    if( label_var == 'T' or label_var == 'Y' or label_var == 'p' or label_var == 'u_c' ):

        # Compute mass flux at faces with u_array (at faces) and rho_f
        mass_flux_f           = rho_f_array*u_array
        # Overwrite BC values of mass flux (in general, the following BC values should not be used, force NaN exception)
        mass_flux_f[0]        = np.nan
        mass_flux_f[-1]       = np.nan

        # Get inlet and outlet BCs of var_array
        bc_var_inlet, bc_var_outlet = return_explicit_boundary_conditions(var_array, Dirichlet_BC_var, label_var)

        # Output upwind flux array dimension (for scalars, size = number of faces = n cells + 1)
        output_flux_upwind_array = np.zeros(len(var_array) + 1)
        # Output linear flux array dimension (for diffusion of scalars, size = number of cells + 2 due to inclusion of ghost cells)
        output_flux_linear_array = np.zeros(len(var_array) + 2)

        # Compute upwind flux array at cell faces (omit BCs)
        for i in range(1, len(u_array)-1):
            # Use cell index j for cell center to the right of face i
            j = i
            if( mass_flux_f[i] > 0.0 ):
                output_flux_upwind_array[i] = var_array[j-1]
            elif( mass_flux_f[i] < 0.0 ):
                output_flux_upwind_array[i] = var_array[j]
            else:
                # mass_flux_f[i] = 0.0
                output_flux_upwind_array[i] = 0.0

        # Compute upwind flux BCs, set to BC values
        output_flux_upwind_array[0]  = bc_var_inlet
        output_flux_upwind_array[-1] = bc_var_outlet

        # Fluxes for diffusion
        output_flux_linear_array[1:-1] = var_array[:]

        # Ghost cells (with linear flux interpolation)
        output_flux_linear_array[0]    = var_array[0] + ( bc_var_inlet - var_array[0] )/( xface[0] - xcenter[0] )*( -dxdistance/2.0 - xcenter[0] )
        output_flux_linear_array[-1]   = var_array[-1] + ( bc_var_outlet - var_array[-1] )/( xface[-1] - xcenter[-1] )*( reactor_l + dxdistance/2.0 - xcenter[-1] )

    elif( label_var == 'u_f' ):

        # Output upwind flux array dimension (for velocity u_f case, size = number of faces + 1, i.e., ncells + 2 = n ghost cells)
        output_flux_upwind_array = np.zeros(len(var_array) + 1)

        # Output linear flux array dimension (for diffusion of velocity, size = number of faces + 2 due to inclusion of ghost cell faces)
        output_flux_linear_array = np.zeros(len(var_array) + 2)

        # Compute mass flux at cell centers with u_c and rho_array
        mass_flux_c           = rho_array*u_c_array

        # Compute upwind flux array at cell centers
        for j in range(0, len(rho_array)):
            # Take index of flux as index of array at cell centers + 1 (flux array has 2 additional ghost cells, each one next to boundaries)
            k = j + 1
            # Take index of WEST face as i
            i = j
            if( mass_flux_c[j] > 0.0 ):
                output_flux_upwind_array[k] = var_array[i]
            elif( mass_flux_c[j] < 0.0 ): 
                output_flux_upwind_array[k] = var_array[i+1]
            else:
                # mass_flux_c[j] = 0.0
                output_flux_upwind_array[k] = 0.0

        # Compute upwind flux BCs, this cannot be done here, just set to NaN
        # The u_array values at the BCs must be directly overwritten later
        output_flux_upwind_array[0]  = np.nan
        output_flux_upwind_array[-1] = np.nan

        # Fluxes for diffusion, same observations as before
        output_flux_linear_array[1:-1] = var_array[:]
        output_flux_linear_array[0]    = np.nan
        output_flux_linear_array[-1]   = np.nan

    else:
        print("Incorrect label given for function method return_explicit_fluxes \nLabels are T, Y, p, or u_c\n\n")
        exit()

    return output_flux_upwind_array, output_flux_linear_array


def convection_coefficient( kfluid, ksolid, epsilon, rhofluid, rhosolid, cpfluid, cvsolid, hydraulic_D, Dreactor, uvelx, xcurrent, mufluid, reactor_l, reaction_start ):
    # Unlike in the methanation case, in this steam reforming reactor, the effective thermal conductivity for representing radial convection is that
    # of a series circuit in which heat conduction takes place in series, with all heat passing through solid and fluid
    keff        = 0.0
    rhocpeff    = 0.0
    Romega      = 0.0
    if( xcurrent >= reaction_start and xcurrent <= reactor_l - reaction_start ):
        keff        = 1.0/( epsilon / kfluid + (1.0 - epsilon) / ksolid )
        rhocpeff    = epsilon * rhofluid * cpfluid + (1.0 - epsilon) * rhosolid * cvsolid
        Romega      = hydraulic_D/4.0    
    else:
        keff        = kfluid
        rhocpeff    = rhofluid * cpfluid
        Romega      = Dreactor/4.0
    alphath     = keff / rhocpeff
    Utransfer   = 0.0
    # Nu(z) = Nu_{T,infty} + [ 0.44 * Pr^(-1/6) * (Pe/(Le_f*z)) ]/[ 1 + 0.0314*(Pe/(Le_f*z))^(1/2) ], where Pe = R_omega^2 <u> / (L D_m), z = x/L
    # R_omega is 1/4th the channel hydraulic radius (NOTE: R_omega = R_h/2, for channel, this R_omega = delta/2),
    # Le_f = k_f / ( rho_f * c_{p,f} * D_m )
    # Note that Dm cancels out in any division Pe/Le_f
    PebyLef     = Romega**2.0 * np.abs(uvelx) / ( reactor_l * alphath )
    z           = xcurrent / reactor_l
    Pr          = mufluid / rhofluid / alphath
    Nuinfty     = 2.966
    Nu          = Nuinfty + ( 0.44 + Pr**(-1.0/6.0) * PebyLef/z ) / (1.0 + 0.0314*(PebyLef/z)**0.5)
    # Now find the heat transfer coefficient
    # Nu(z) = h(z) * R_omega / k_f
    Utransfer   = Nu * keff / Romega
    return Utransfer


def sparseMatrixPoissonPressure(conservative, eps, epsf, ufnew, rhonew, rhoold, rhofold, dudx_pred, dudx_corr, deltat, deltax, p_bc_dirichtlet):
    """
    Constructs a tri-diagonal sparse matrix based on density face-interpolation.
    Likely used for the Pressure-Poisson equation or Continuity discretization.
    """

    # Define Diagonals
    # Lower and upper diagonal have dimension Ncells - 1 = Nfaces - 2
    # Main diagonal has dimension Ncells = Nfaces - 1
    off_diag_lo = np.zeros(len(rhofold)-2)
    off_diag_up = np.zeros(len(rhofold)-2)
    main_diag   = np.zeros(len(rhofold)-1)
    rhs         = np.zeros(len(rhofold)-1)
    
    if( conservative ):
        # Loop through cells (omit first and last cell first)
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
            main_diag[j]     = (-1.0)*epsf[i+1]/(deltax**2.0) - 1.0*epsf[i]/(deltax**2.0)
            off_diag_lo[j-1] = 1.0*epsf[i]/(deltax**2.0)
            off_diag_up[j]   = 1.0*epsf[i+1]/(deltax**2.0)

        # Set boundary values
        # First cell with inlet boundary (Zero Neumann BC for pressure)
        main_diag[0]   = -1.0/(deltax**2.0)
        off_diag_up[0] = 1.0/(deltax**2.0)
        # Last cell with outlet boundary (Dirichlet BC for pressure)
        main_diag[-1]  = (-2.0)/(deltax**2.0) - 1.0/(deltax**2.0)
        off_diag_lo[-1]= 1.0/(deltax**2.0)

        # Set RHS
        rhs        = ( rhonew - rhoold )/deltat/deltat*eps + ( epsf[1:]*rhofold[1:]*ufnew[1:] - epsf[0:-1]*rhofold[0:-1]*ufnew[0:-1] )/deltax/deltat
        # Add BCs to the RHS
        rhs[-1]   -= (2.0)*p_bc_dirichtlet/(deltax**2.0)   # Outlet Dirichlet BC
        rhs[0]    += 0.0/deltax                            # Inlet Zero Neumann BC
    else:
        # Loop through cells (omit first and last cell first)
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
            main_diag[j]     = (-1.0)/rhofold[i+1] + (-1.0)/rhofold[i]
            off_diag_lo[j-1] = 1.0/rhofold[i]
            off_diag_up[j]   = 1.0/rhofold[i+1]

        # Set boundary values
        # First cell with inlet boundary (Zero Neumann BC for pressure)
        main_diag[0]   = (-1.0)/rhofold[1]
        off_diag_up[0] = 1.0/rhofold[1]
        # Last cell with outlet boundary (Dirichlet BC for pressure)
        main_diag[-1]  = (-2.0)/rhofold[-1] + (-1.0)/rhofold[-2]
        off_diag_lo[-1]= 1.0/rhofold[-2]

        # Set RHS
        rhs        = (deltax**2.0) * ( dudx_pred - dudx_corr )/deltat
        # Add BCs to the RHS
        rhs[-1]   -= (2.0)*p_bc_dirichtlet/rhofold[-1]   # Outlet Dirichlet BC
        rhs[0]    += 0.0/deltax                          # Inlet Zero Neumann BC

    diagonals = [off_diag_lo, main_diag, off_diag_up]
    offsets = [-1, 0, 1]

    # Return Compressed Sparse Column format
    sparse_matrix = diags(diagonals, offsets)

    return sparse_matrix.tocsc(), rhs


def sparseMatrixMomentum(conservative, eps, epsf, rhofuf, rhocn, muvisc, Kperm, ucn, deltat, deltax, xc, xstartr, xendr, ubc_lo):
    """
    Constructs a tri-diagonal sparse matrix based on advective and diffusive momentum fluxes.
    """

    # Define Diagonals
    # Lower and upper diagonal have dimension Ncells - 1 = Nfaces - 2
    # Main diagonal has dimension Ncells = Nfaces - 1
    off_diag_lo = np.zeros(len(ucn)-1)
    off_diag_up = np.zeros(len(ucn)-1)
    main_diag   = np.zeros(len(ucn))
    lhs_known   = np.zeros(len(ucn))

    # Set default lhs (or rhs, known)
    if( conservative ):
        lhs_known   = (-1.0)*rhocn*ucn/deltat*eps
    else:
        lhs_known   = (-1.0)*rhocn*ucn/deltat
    
    # Loop through cells (omit first and last cell first)
    if( conservative ):
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
        
            # First add time-derivative term
            main_diag[j]       += (-1.0)*rhocn[j]/deltat*eps[j]
        
            # Now add diffusion terms
            main_diag[j]       += (-4.0/3.0)*muvisc*epsf[i+1]/deltax**2.0 - 4.0/3.0*muvisc*epsf[i]/deltax**2.0
            off_diag_lo[j-1]   += 4.0/3.0*muvisc*epsf[i]/deltax**2.0
            off_diag_up[j]     += 4.0/3.0*muvisc*epsf[i+1]/deltax**2.0
        
            # Now add advection terms
            if( rhofuf[i+1] > 0.0 ):
                main_diag[j]     += (-1.0)*rhofuf[i+1]*epsf[i+1]/deltax
            elif( rhofuf[i+1] < 0.0 ):
                off_diag_up[j]   += (-1.0)*rhofuf[i+1]*epsf[i+1]/deltax

            if( rhofuf[i] > 0.0 ):
                off_diag_lo[j-1] += rhofuf[i]*epsf[i]/deltax
            elif( rhofuf[i] < 0.0 ):
                main_diag[j]     += rhofuf[i]*epsf[i]/deltax

            # Now add Darcy term, if applicable
            if( xc[j] >= xstartr and xc[j] <= xendr ):
                main_diag[j]   += (-1.0)*muvisc/Kperm*eps[j]**2.0
    else:
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
        
            # First add time-derivative term
            main_diag[j]       += (-1.0)*rhocn[j]/deltat
        
            # Now add diffusion terms
            main_diag[j]       += 4.0/3.0*(-2.0)*muvisc/deltax**2.0
            off_diag_lo[j-1]   += 4.0/3.0*muvisc/deltax**2.0
            off_diag_up[j]     += 4.0/3.0*muvisc/deltax**2.0
        
            # Now add advection terms
            if( rhofuf[i+1] > 0.0 ):
                main_diag[j]     += (-1.0)*rhocn[j]*ucn[j]/deltax
            elif( rhofuf[i+1] < 0.0 ):
                off_diag_up[j]   += (-1.0)*rhocn[j]*ucn[j]/deltax

            if( rhofuf[i] > 0.0 ):
                off_diag_lo[j-1] += rhocn[j]*ucn[j]/deltax
            elif( rhofuf[i] < 0.0 ):
                main_diag[j]     += rhocn[j]*ucn[j]/deltax

            # Now add Darcy term, if applicable
            if( xc[j] >= xstartr and xc[j] <= xendr ):
                main_diag[j]   += (-1.0)*muvisc/Kperm*eps[j]

    # Set boundary values
    # First cell with inlet boundary (Dirichlet BC for velocity)
    # First add time-derivative term
    main_diag[0]  += (-1.0)*rhocn[0]/deltat
    # Now add diffusion term
    main_diag[0]  += (-1.0)*4.0/3.0*muvisc/deltax*(1.0/deltax) - 4.0/3.0*muvisc/deltax*(1.0/(deltax/2.0))
    off_diag_up[0]+= 4.0/3.0*muvisc/deltax*(1.0/deltax)
    lhs_known[0]  += (-1.0)*4.0/3.0*muvisc/deltax*(1.0/(deltax/2.0))*ubc_lo
    # Now add advection term
    if(conservative):
        if( rhofuf[1] > 0.0 ):
            main_diag[0]     += (-1.0)*rhofuf[1]/deltax
        elif( rhofuf[1] < 0.0 ):
            off_diag_up[0]   += (-1.0)*rhofuf[1]/deltax
        lhs_known[0]  += (-1.0)*rhofuf[0]*ubc_lo/deltax
    else:
        if( rhofuf[1] > 0.0 ):
            main_diag[0]     += (-1.0)*rhocn[0]*ucn[0]/deltax
        elif( rhofuf[1] < 0.0 ):
            off_diag_up[0]   += (-1.0)*rhocn[0]*ucn[0]/deltax
        lhs_known[0]  += (-1.0)*rhocn[0]*ucn[0]*ubc_lo/deltax

    # Last cell with outlet boundary (Zero Neumann BC for velocity)
    # First add time-derivative term
    main_diag[-1]  += (-1.0)*rhocn[-1]/deltat
    # Now add diffusion term
    main_diag[-1]  += (-1.0)*4.0/3.0*muvisc/deltax*(1.0/deltax)
    off_diag_lo[-1]+= 4.0/3.0*muvisc/deltax*(1.0/deltax)
    # Now add advection term
    if(conservative):
        main_diag[-1]  += (-1.0)*rhofuf[-1]/deltax
        if( rhofuf[-2] > 0.0 ):
            off_diag_lo[-1]  += rhofuf[-2]/deltax
        elif( rhofuf[-2] < 0.0 ):
            main_diag[-1]    += rhofuf[-2]/deltax
    else:
        main_diag[-1]  += (-1.0)*rhocn[-1]*ucn[-1]/deltax
        if( rhofuf[-2] > 0.0 ):
            off_diag_lo[-1]  += rhocn[-1]*ucn[-1]/deltax
        elif( rhofuf[-2] < 0.0 ):
            main_diag[-1]    += rhocn[-1]*ucn[-1]/deltax

    diagonals = [off_diag_lo, main_diag, off_diag_up]
    offsets = [-1, 0, 1]

    # Return Compressed Sparse Column format
    sparse_matrix = diags(diagonals, offsets)

    return sparse_matrix.tocsc(), lhs_known


def sparseMatrixSpecies( conservative, eps, epsf, rhofuf, rhof, rhocn, ucn, Yscn, RRscn, Dm, Yf, Vcdiff, deltat, deltax, xc, Ysbc_lo):
    """
    Constructs a tri-diagonal sparse matrix based on advective and diffusive momentum fluxes.
    """

    # Define Diagonals
    # Lower and upper diagonal have dimension Ncells - 1 = Nfaces - 2
    # Main diagonal has dimension Ncells = Nfaces - 1
    off_diag_lo = np.zeros(len(Yscn)-1)
    off_diag_up = np.zeros(len(Yscn)-1)
    main_diag   = np.zeros(len(Yscn))
    lhs_known   = np.zeros(len(Yscn))

    # Set default lhs (or rhs, known)
    if( conservative ):
        div_vdiffc  = (1.0/deltax) * ( epsf[1:] * rhof[1:] * Yf[1:] * Vcdiff[1:] - epsf[:-1] * rhof[:-1] * Yf[:-1] * Vcdiff[:-1] )
        lhs_known   = (-1.0)*rhocn*Yscn/deltat*eps - RRscn + div_vdiffc
    else:
        div_vdiffc  = (1.0/deltax) * ( rhof[1:] * Yf[1:] * Vcdiff[1:] - rhof[:-1] * Yf[:-1] * Vcdiff[:-1] )
        lhs_known   = (-1.0)*rhocn*Yscn/deltat - RRscn/eps + div_vdiffc
    
    # Loop through cells (omit first and last cell first)
    if( conservative ):
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
        
            # First add time-derivative term
            main_diag[j]       += (-1.0)*rhocn[j]/deltat*eps[j]
        
            # Now add diffusion terms
            main_diag[j]       += (-1.0)*epsf[i+1]*Dm*rhof[i+1]/deltax**2.0 - epsf[i]*Dm*rhof[i]/deltax**2.0
            off_diag_lo[j-1]   += epsf[i]*Dm*rhof[i]/deltax**2.0
            off_diag_up[j]     += epsf[i+1]*Dm*rhof[i+1]/deltax**2.0
        
            # Now add advection terms
            if( rhofuf[i+1] > 0.0 ):
                main_diag[j]     += (-1.0)*rhofuf[i+1]*epsf[i+1]/deltax
            elif( rhofuf[i+1] < 0.0 ):
                off_diag_up[j]   += (-1.0)*rhofuf[i+1]*epsf[i+1]/deltax

            if( rhofuf[i] > 0.0 ):
                off_diag_lo[j-1] += rhofuf[i]*epsf[i]/deltax
            elif( rhofuf[i] < 0.0 ):
                main_diag[j]     += rhofuf[i]*epsf[i]/deltax
    else:
        for j in range(1, len(main_diag)-1):
            # Face i is west face of cell j
            i = j
        
            # First add time-derivative term
            main_diag[j]       += (-1.0)*rhocn[j]/deltat
        
            # Now add diffusion terms
            main_diag[j]       += (-1.0)*Dm*rhof[i+1]/deltax**2.0 - Dm*rhof[i]/deltax**2.0
            off_diag_lo[j-1]   += Dm*rhof[i]/deltax**2.0
            off_diag_up[j]     += Dm*rhof[i+1]/deltax**2.0
        
            # Now add advection terms
            if( rhofuf[i+1] > 0.0 ):
                main_diag[j]     += (-1.0)*rhocn[j]*ucn[j]/deltax
            elif( rhofuf[i+1] < 0.0 ):
                off_diag_up[j]   += (-1.0)*rhocn[j]*ucn[j]/deltax

            if( rhofuf[i] > 0.0 ):
                off_diag_lo[j-1] += rhocn[j]*ucn[j]/deltax
            elif( rhofuf[i] < 0.0 ):
                main_diag[j]     += rhocn[j]*ucn[j]/deltax

    # Set boundary values
    # First cell with inlet boundary (Dirichlet BC for velocity)
    # First add time-derivative term
    main_diag[0]  += (-1.0)*rhocn[0]/deltat
    # Now add diffusion term
    main_diag[0]  += (-1.0)*Dm*rhof[1]/deltax*(1.0/deltax) - Dm*rhof[0]/deltax*(1.0/(deltax/2.0))
    off_diag_up[0]+= Dm*rhof[1]/deltax*(1.0/deltax)
    lhs_known[0]  += (-1.0)*Dm*rhof[0]/deltax*(1.0/(deltax/2.0))*Ysbc_lo
    # Now add advection term
    if( conservative ):
        if( rhofuf[1] > 0.0 ):
            main_diag[0]     += (-1.0)*rhofuf[1]/deltax
        elif( rhofuf[1] < 0.0 ):
            off_diag_up[0]   += (-1.0)*rhofuf[1]/deltax
        lhs_known[0]  += (-1.0)*rhofuf[0]*Ysbc_lo/deltax
    else:
        if( rhofuf[1] > 0.0 ):
            main_diag[0]     += (-1.0)*rhocn[0]*ucn[0]/deltax
        elif( rhofuf[1] < 0.0 ):
            off_diag_up[0]   += (-1.0)*rhocn[0]*ucn[0]/deltax
        lhs_known[0]  += (-1.0)*rhocn[0]*ucn[0]*Ysbc_lo/deltax

    # Last cell with outlet boundary (Zero Neumann BC for velocity)
    # First add time-derivative term
    main_diag[-1]  += (-1.0)*rhocn[-1]/deltat
    # Now add diffusion term
    main_diag[-1]  += (-1.0)*Dm*rhof[-2]/deltax*(1.0/deltax)
    off_diag_lo[-1]+= Dm*rhof[-2]/deltax*(1.0/deltax)
    # Now add advection term
    if( conservative ):
        main_diag[-1]  += (-1.0)*rhofuf[-1]/deltax
        if( rhofuf[-2] > 0.0 ):
            off_diag_lo[-1]  += rhofuf[-2]/deltax
        elif( rhofuf[-2] < 0.0 ):
            main_diag[-1]    += rhofuf[-2]/deltax
    else:
        main_diag[-1]  += (-1.0)*rhocn[-1]*ucn[-1]/deltax
        if( rhofuf[-2] > 0.0 ):
            off_diag_lo[-1]  += rhocn[-1]*ucn[-1]/deltax
        elif( rhofuf[-2] < 0.0 ):
            main_diag[-1]    += rhocn[-1]*ucn[-1]/deltax

    diagonals = [off_diag_lo, main_diag, off_diag_up]
    offsets = [-1, 0, 1]

    # Return Compressed Sparse Column format
    sparse_matrix = diags(diagonals, offsets)

    return sparse_matrix.tocsc(), lhs_known


def output_file(out_dir, t_current, position, ufield, pfield, Tfield, Yfields, speciesnames):
    Youtput = np.zeros((len(Yfields[0]), len(position)))
    for i in range(0, len(position)):
        for k in range(0, len(Yfields[0])):
            Youtput[k][i] = Yfields[i][k]
    list_output = []
    list_output.append(position)
    list_output.append(ufield)
    list_output.append(pfield)
    list_output.append(Tfield)
    header_txt  = '# Time: ' + str(t_current) + '\n# position [m] \t\t u [m/s] \t\t p [Pa] \t\t T [K]'
    for k in range(0, len(Youtput)):
        list_output.append(Youtput[k])
        header_txt += ' \t\t ' + speciesnames[k]
    data_output = np.asarray(list_output)
    output_filename = out_dir + '/Flow_AtOutputInterval_' + "{:06d}".format(int(np.round(t_current, 0))) + '.txt'
    np.savetxt(output_filename, data_output.T, fmt='%.6e', delimiter='\t', header=header_txt, comments='#')
    return True

# =============================================================================
# 1. Constants and Parameters
# =============================================================================
# --- Output parameters
output_directory = './Unsteady1DSolverSR/PalmaUL/'
n_outputs    = 50                       # Number of snapshots to generate
t_end        = 100.0                     # End time [s]
cfl_factor   = 0.02
N            = 100                   # Number of Control Volumes (Real Cells)
mod_kinetics = False

sw_porous    = 'Palma'    # case RP: porous cylindrical, RI: impermeable cylindrical, Palma
unityLewis   = True
disc_cons_comp = False  # False: low Mach number formulation (non-conservative discrete formulation for species); True: compressible formulation (conservative discrete formulation)

# --- Solid Phase Properties (Catalyst/Support) ---
#rho_solid = 3160.0                   # Density of solid matrix (SiC) [kg/m^3]
#cp_solid = 1937.05                   # Heat capacity of solid (SiC) [J/(kg*K)]
#lambda_solid = 350.0                 # Thermal conductivity of solid (SiC) [W/(m*K)]

# --- Operating Conditions ---
T_inlet = 1073.15         # Feed Temperature [K]
#T_wall  = 1073.15         # Fixed Wall Temperature [K] (Boundary Condition for Energy Eq)
P_0     = 101325.0        # Reference Thermodynamic Pressure [Pa] (1 atm)

# Reactor flow in Gas hourly space velocity (GHSV)
# GHSV = Volumetric Flow / Reactor Volume
GHSV        = 250                       # [h^-1]
feed_comp   = 'CH4:0.25, H2O:0.75'      # Methane/Steam mixture

# --- Physical Constants ---
R_u = ct.gas_constant  # Universal Gas Constant [J/(mol*K)]

# --- Reactor Geometry & Properties ---
L              = 0.12                      # Reactor Length [m]
xstart_reactor = 0.04                   # Start of reactor in domain
xend_reactor   = 0.20                   # End of reactor in domain
epsilon_cat = 0.48                      # Catalyst porosity
D           = 0.02                      # Reactor Diameter [m]
Nchannels   = 37                        # Number of micro-channels
Lc          = 0.0015                    # Characteristic Channel Height [m]
w_width     = 0.000625                  # m; channel wall thickness
Dh          = Lc                        # Hydraulic Diameter [m] (Approximation for square/flat channels)
Smatrix     = 0.0077899124339744        # total catalyst surface area (see Excel file)
# Hydraulic diameter estimation for fixed-bed reactor: Dh = 4*(cross-sectional area)/(wet-perimeter) = 4*(wet-volume)/(wet-area)
# Dh = 4*epsilon*(pi*D^2/4*L) / ( area-full-cylinderContour + area-matrix ) 
# Dh= 4*epsilon*(pi*D^2/4*L) / ( pi*D*L + (1-epsilon)*(pi*D^2/4*L)*S_{matrix,specific} ) = 4*epsilon/( 4/D + (1-epsilon)*S_{matrix,specific} )
# where S_{matrix,specific} = S_matrix / (pi*D^2/4*L)
# For packed spheres, Dh = 2/3 * epsilon / (1-epsilon) * dpellet [See Wood et al., Annu. Rev. Fluid Mech. 52 (2020), 171-203]
#Dpore_cat    = 4.0 * epsilon_cat / ( 4.0/D + (1.0 - epsilon_cat) * Smatrix / ( np.pi*(D**2.0/4.0)*L ) )
Dpore_cat     = 17.4E-6   # See Palma et al

# Geometric Calculations
Vreactor    = (np.pi/4) * D**2 * L      # Total Reactor Volume (Cylinder) [m^3]
Vmonolith   = (np.pi/4) * D**2 * L      # Total Reactor Volume (Cylinder) [m^3]
if( sw_porous == 'Palma' ):
    Vreactor = L*( (3.0*Lc+4.0*w_width)*(7.0*Lc+8.0*w_width) + 2.0*( (Lc+w_width)*(5.0*Lc+6.0*w_width) + (Lc+w_width)*(3.0*Lc+4.0*w_width) ) )
Vchannels   = Lc**2 * L * Nchannels     # Total Volume of Fluid Channels [m^3]
Vcat        = (Vreactor - Nchannels*Lc*Lc*L)*(1.0 - epsilon_cat) # Catalyst volume

K           = ( 1.0/(29.039/(Vchannels / Vmonolith)) )*(D**2)     # Permeability of the total reactor considering only free fluid in square channels
K_channels  = ( 1.0/(29.039/(Vchannels / Vmonolith)) )*(Dh**2)    # Permeability of the free fluid square channels only
K_porous    = 1.0E-12                                            # Permeability of the porous medium

# --- Thermochemistry (Cantera) ---
try:
    # Loads the reaction mechanism. Critical dependency.
    gas = ct.Solution('./methaneSteamReformingAndWGS_NiCat_HabermanYoung/HABERMAN_YOUNG_MethaneSteamReformingOverNi.yaml', 'gas')
except FileNotFoundError:
    print("Error: Mechanism file not found. Check path.")
    exit()

n_species = gas.n_species
species_names = gas.species_names
species_mol_weights = gas.molecular_weights

# =============================================================================
# 2. Grid Generation (Staggered Grid)
# =============================================================================
# CONCEPT: 
# Scalar variables (T, p, rho, Y) are stored at cell CENTERS.
# Velocity (u) is stored at cell FACES.
#
# Indexing Convention used here:
# Index 0: Inlet Ghost Cell / Inlet Face
# Index 1..N: Real Domain Cells / Internal Faces
# Index N+1: Outlet Ghost Cell / Outlet Face
dx = xend_reactor / N                # Grid spacing [m]

# --- Cell Centers (Scalars) ---
# Size: N
# x_c[0]:   First Cell Center (x = dx/2)
# x_c[1]:   Second Cell Center (x = 3*dx/2)
# ...
# x_c[N-2]: Second-to-last Cell Center (x = L - 3*dx/2)
# x_c[N-1]: Last Cell Center (x = L - dx/2)
x_c = np.linspace(dx/2, xend_reactor-dx/2, N)

# --- Cell Faces (Velocity) ---
# Size: N+1
# x_f[0]:   Inlet and first face (x = 0)
# x_c[1]:   Second face (x = dx)
# ...
# x_c[N-1]: Second-to-last face (x = L - dx)
# x_c[N]:   Last face and outlet (x = L)
x_f = np.linspace(0, xend_reactor, N+1)

# Porosity
epsilon         = np.ones(N)
epsilon_f       = np.ones(N+1)
eps_rr          = 0.0
epsilon_scalar  = 0.0
if( sw_porous == 'RI' ):
    epsilon_scalar = Vchannels / Vreactor     # Porosity (Void Fraction) [-]
    eps_rr         = epsilon_scalar           # Effective volume and porosity for RR    
    for j in range(0, N):
        if ( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            epsilon[j] = Vchannels / Vreactor     # Porosity (Void Fraction) [-]
    for i in range(0, N+1):
        if ( x_f[i] >= xstart_reactor and x_f[i] <= L + xstart_reactor ):
            epsilon_f[i] = Vchannels / Vreactor     # Porosity (Void Fraction) [-]
elif( sw_porous == 'RP' or sw_porous =='Palma' ):
    epsilon_scalar = (Vchannels + (Vreactor - Nchannels*Lc*Lc*L)*epsilon_cat) / Vmonolith      # Porosity (Void Fraction) [-]
    eps_rr         = (Vreactor - Nchannels*Lc*Lc*L)*epsilon_cat/ Vmonolith                    # Effective volume and porosity for RR
    for j in range(0, N):
        if ( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            epsilon[j] = (Vchannels + (Vreactor - Nchannels*Lc*Lc*L)*epsilon_cat) / Vmonolith      # Porosity (Void Fraction) [-]
    for i in range(0, N+1):
        if ( x_f[i] >= xstart_reactor and x_f[i] <= L + xstart_reactor ):
            epsilon_f[i] = (Vchannels + (Vreactor - Nchannels*Lc*Lc*L)*epsilon_cat) / Vmonolith      # Porosity (Void Fraction) [-]
else:
    print("ERROR: Please select RI, RP, Palma as case identifier for switch porous_reactions_sw")
    exit(0)

print(f"Grid Summary: {N} Cells. dx = {dx}m.")
print(f"Centers x_c range: {x_c[0]} to {x_c[-1]}")
print(f"Faces x_f range: {x_f[0]} to {x_f[-1]}")

# =============================================================================
# 3. Initialization of Solution Fields
# =============================================================================
# -- Times at which to generate outputs
t_outputs   = np.linspace( t_end/n_outputs, t_end, n_outputs )

# --- Calculate Inlet Velocity from GHSV ---
QFR         = (GHSV/3600.0)*Vcat    # Volumetric flow rate [m^3/s]
u_inlet     = QFR/((np.pi/4) * D**2)    # Superficial velocity [m/s] (Velocity as if empty)
p_outlet    = P_0                       # Hydrodynamic Gauge Pressure at outlet [Pa]

# --- Initialize Cantera States ---
# 1. Feed State (Inlet Conditions)
gas.TPX     = T_inlet, P_0, feed_comp   
Y_inlet     = gas.Y
rho_inlet   = gas.density
inert_ind   = gas.species_index('H2O')

# Transport properties assumed constant at reference state (simplification)
cp_f        = gas.cp_mass
mu_f        = gas.viscosity
lambda_f    = gas.thermal_conductivity
Dmass       = np.ones_like(Y_inlet)
if( not unityLewis ):
    Dmass   = gas.mix_diff_coeffs_mass
else:
    Dmass   = np.ones_like(Y_inlet)*lambda_f/(rho_inlet*cp_f)

# Recalculation of permeability (for porous cases)
if( sw_porous == 'RP' or sw_porous =='Palma' ):
    Kdimless_channels = K_channels/(Dh**2.0)
    Kdimless_porous   = K_porous/(Dpore_cat**2.0)
    Kdimless_net      = 1.0/(1.0/Kdimless_channels + 1.0/Kdimless_porous)   # Permeability is similar to a resistance, and this is a parallel circuit
    K                 = Kdimless_net*(D**2)
print("Permeability (m2): ", K)

# --- Allocate Arrays (Size N+2) ---
T           = np.zeros(N)             # Temperature [K]
p           = np.ones(N)*p_outlet     # Pressure perturbation [Pa]
rho         = np.zeros(N)             # Density [kg/m^3] (at cell centers)
rho_f       = np.zeros(N+1)           # Density [kg/m^3] (at cell faces)
Y           = np.zeros((N, n_species))   # Mass Fractions [-]
Y_f         = np.zeros((n_species, N+1)) # Mass Fractions (at cell faces) [-]
u_c         = np.zeros(N)             # Velocity [m/s] (at cell centers)
u_f         = np.zeros(N+1)           # Velocity [m/s] (at cell faces)
lambda_eq_f = np.zeros(N+1)           # Equivalent or effective thermal conductivity at faces

# --- Stoichiometry Matrix Pre-calculation ---
# Calculates Net Stoichiometric Coefficients (Products - Reactants)
# Used later for calculating chemical source terms: Rate = sum(coeff * reaction_rate)
stoich_coeff_spkrrn = np.zeros((gas.n_species, gas.n_reactions))
for k in range(gas.n_species):
    for n in range(gas.n_reactions):
        stoich_coeff_spkrrn[k, n] = (
            gas.product_stoich_coeff(k, n)
            - gas.reactant_stoich_coeff(k, n)
        )

# --- Set Initial Conditions (IC) ---
# Initialize the INTERIOR of the reactor
T[:]   = T_inlet          # Uniform inlet temperature
for j in range(0, N):
    Y[j]            = Y_inlet
    gas.TPY         = T[j], P_0, Y[j]
    rho[j]          = gas.density

# Thermal conductivity
#for i in range(0, N+1):
#    if( x_f[i] >= xstart_reactor and x_f[i] <= L + xstart_reactor ):
#        lambda_eq_f[i] = epsilon_f[i]*lambda_f + (1.0 - epsilon_f[i])*lambda_solid
#    else:
#        lambda_eq_f[i] = lambda_f

# Initialize Velocity
# Note: Initializing with constant pore velocity might cause continuity issues 
# if density changes abruptly at t=0, but solvers usually iterate this out.
for j in range(0, N):
    if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
        u_c[j]  = u_inlet
    else:
        u_c[j]  = u_inlet

u_f[1:-1]       = (u_c[0:-1] + u_c[1:])/2.0
u_f[0], u_f[-1] = return_explicit_boundary_conditions(u_c, u_inlet, 'u_c')

# --- Plot Initial State ---
# Useful to verify ICs before starting time iteration
Path(output_directory).mkdir(exist_ok=True)
Path(output_directory + "/Snapshot_plots").mkdir(exist_ok=True)
plot_results(output_directory, T, p, rho, u_c, Y, tnint=0, fractions='mole', molar_masses=species_mol_weights)
output_file(output_directory, 0, x_c, u_c, p, T, Y, gas.species_names)

# --- Diagnostics / Sanity Checks ---
Re_inlet = u_f[0] * D * rho_inlet / mu_f  # Reynolds at Inlet
Re_pore = u_f[len(x_c)//2] * Dh * rho[len(x_c)//2] / mu_f   # Reynolds inside porous medium

print(f"Case porosity: {epsilon_scalar=:.3f}")
print(f"Mass inside reactor: m={(np.sum(rho*dx) * Nchannels * Lc**2):.3e} kg")
print(f"Inlet Velocity (Pore): {u_f[0]:.4f} m/s, Re: {Re_inlet:.2f}")
print(f"Interior Velocity: {u_f[len(x_c)//2]:.4f} m/s, Re: {Re_pore:.2f}")
print("Species names: ", species_names)

# --- Save "Old" Time Step Values (n)
# We need these because the updates are Explicit (depend on previous state)
Tn      = np.copy(T)
# For species, work with the transposed array for convenience (array of dimension (n_species,N))
Yn      = np.copy(Y.T)

# --- Density and velocity (for mass-flux)
rhon    = np.copy(rho)
rho_fn  = np.copy(rho_f)
u_cn    = np.copy(u_c)
u_fn    = np.copy(u_f)

# --- Reaction terms
HRR_n     = np.zeros(N)               # Heat Release Rate (stored for pressure step)
Yrr       = np.zeros((N, n_species))  # Reaction Rates

# --- Velocity gradient (1-D)
du_pred_dx = np.zeros(N)              # Gradient of velocity field (for face-velocity field determination)
du_new_dx  = np.zeros(N)              # Gradient of velocity field (for face-velocity field determination)

# --- local temperature chage
dTdt       = np.zeros(N)              # For evaluation of solid heat transfer

# Update Density at faces
rho_fn[1:-1] = (rhon[:-1] + rhon[1:])/2.0
rho_fn[0], rho_fn[-1] = return_explicit_boundary_conditions(rhon, rho_inlet, 'rho')

# Calculate initial fluxes for thermochemistry diffusion terms 
# Use of either u_c or u_f here for the input is irrelevant, since only the diffusion fluxes are desired, and these are just given by the same cell-centered fields
#T_f_upwind, T_c_linear  = return_explicit_fluxes(Tn, T_inlet, rhon, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'T', x_c, x_f, xend_reactor, dx)
Y_f_upwind = []
Y_c_linear = []
for sp in range(0, n_species):
    Y_f_upwind_sp, Y_c_linear_sp = return_explicit_fluxes(Yn[sp], Y_inlet[sp], rhon, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'Y', x_c, x_f, xend_reactor, dx)
    Y_f_upwind.append(Y_f_upwind_sp)
    Y_c_linear.append(Y_c_linear_sp)

# Mass fractions at faces
for sp in range(0, n_species):
    Y_f[sp][1:-1]           = (Yn[sp][:-1] + Yn[sp][1:])/2.0
    Y_f[sp][0], Y_f[sp][-1] = return_explicit_boundary_conditions(Yn[sp], Y_inlet[sp], 'Y')

# Diffusion velocity correction at faces
Vdiffc_f                    = np.zeros(N+1)  # Diffusion velocity correction (at cell faces) [m/s]
for i in range(1, N):
    m = i + 1 # Cell index considering ghost cell
    for sp in range(0, n_species):
        Vdiffc_f[i] += Dmass[sp]/dx * ( Y_c_linear[sp][m] - Y_c_linear[sp][m-1] )
# BC implementation for diffusion velocity correction at faces
for sp in range(0, n_species):
    Vdiffc_f[0]  += 2.0*Dmass[sp]/dx * ( Y_c_linear[sp][1] - Y_inlet[sp] )
    Vdiffc_f[-1] += 0.0

# Calculate initial face-velocity field by 1-D divergence condition
# The face-velocity field will be used to determine advective fluxes
for j in range(0, N):
    # Grid indexing warning:
    # j = Cell Center (Scalars: T, p, Y, rho)
    # i = Face Index (Velocity: u)
    # In this grid: Face u[i] is the EAST face of Cell center [j]
    i = j + 1
    
    # --- Calculate Target Divergence (du_new_dx) ---
    # The velocity gradient required to balance density changes and reactions.
    # Derived from: d(rho)/dt + d(rho*u)/dx = 0
    # Update thermochemistry
    gas.TPY   = T[j], P_0, Y[j]
    rrn       = []
    if( not mod_kinetics ):
        rrn       = gas.net_rates_of_progress   # [kmol m^-3 s^-1]
    else:
        rrn       = kinetics_mod3D_for1D.mod_net_rates_of_progress(T[j], P_0, Y[j])   # [kmol m^-3 s^-1]
    HRR       = 0.0
    sumRR     = 0.0
    if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
        for k in range(0, gas.n_species):
            if( k != inert_ind ):
                # Update reaction rates
                for n in range(0, gas.n_reactions):
                    Yrr[j][k]  = Yrr[j][k] + stoich_coeff_spkrrn[k][n]*rrn[n]*gas.molecular_weights[k] 

                sumRR      += Yrr[j][k]
                # Accumulate Heat Release Rate (HRR) - Update
                # Enthalpy * Production Rate
                #HRR         = HRR - Yrr[j][k]*( gas.species(k).thermo.h(gas.T)/gas.molecular_weights[k] )
        
    # For the reaction rate of the inert species, use the identity, sum(rr)=0
    Yrr[j][inert_ind] = -sumRR
    #HRR               = HRR - Yrr[j][inert_ind]*( gas.species(inert_ind).thermo.h(gas.T)/gas.molecular_weights[inert_ind] )

    # Net HRR
    #HRR_n[j]          = HRR

    # Calculate convection coefficient
    #U_transfer        = convection_coefficient(lambda_f, lambda_solid, epsilon, rho[j], rho_solid, cp_f, cp_solid, Dh, D, u_c[j], x_c[j], mu_f, xend_reactor, xstart_reactor)

    if( not disc_cons_comp ):
        '''
        # Temperature-related contributions to divergence
        # Using index m = j+1 for the diffusion flux
        m = j+1
        heat_conduction     = 0.0
        heat_source         = 0.0
        heat_convection     = 0.0
        solid_temp_change   = 0.0
        temperaturePart     = 0.0
        if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            heat_source         = eps_rr * HRR_n[j]
            heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
            heat_convection     = 4.0*U_transfer * (T[j] - T_wall) / D
            # Net Sum of temperature contributions to divergence
            temperaturePart     = 1.0/(epsilon*rho[j]*cp_f*T[j])*( heat_conduction - heat_convection + heat_source - solid_temp_change )
        else:
            heat_source         = HRR_n[j]
            heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
            heat_convection     = 4.0*U_transfer * (T[j] - T_wall) / D
            # Net Sum of temperature contributions to divergence
            temperaturePart     = 1.0/(rho[j]*cp_f*T[j])*( heat_conduction - heat_convection + heat_source - solid_temp_change )
        '''
        # Contribution from Species Diffusion/Reaction to density change
        innerSum            = 0.0
        outerDenomSum       = 0.0
        sum_diff            = 0.0
        for k in range(0, gas.n_species):
            if( k != inert_ind ):
                corr_vcdiff   = (1.0/dx) * ( rho_fn[i] * Y_f[k][i] * Vdiffc_f[i] - rho_fn[i-1] * Y_f[k][i-1] * Vdiffc_f[i-1] )
                diff_Y        = (1.0/dx) * ( rho_fn[i] * Dmass[k] * (Y_c_linear[k][m+1] - Y_c_linear[k][m])/dx - rho_fn[i-1] * Dmass[k] * (Y_c_linear[k][m] - Y_c_linear[k][m-1])/dx ) - corr_vcdiff
                sum_diff     += diff_Y
                innerSum      = innerSum + (diff_Y + Yrr[j][k]*eps_rr/epsilon_scalar) / ( species_mol_weights[k] * rho[j] )
                outerDenomSum = outerDenomSum + Y[j][k]/( species_mol_weights[k] )

        # For diffusion term of inert species, use the identity, sum(diffk) = 0
        diff_Y                = -sum_diff
        innerSum              = innerSum + (diff_Y + Yrr[j][inert_ind]*eps_rr/epsilon_scalar) / ( species_mol_weights[inert_ind] * rho[j] )
        outerDenomSum         = outerDenomSum + Y[j][inert_ind]/species_mol_weights[inert_ind] 
        
        # Net Sum of species contributions to divergence
        speciesPart         = innerSum / outerDenomSum

        # Net divergence at new time-step
        du_new_dx[j]        = speciesPart #+ temperaturePart

# Set face-velocity field
if( not disc_cons_comp ):
    for i in range(0, N):
        j = i     # face i is face to the west of cell-center j
        u_f[i+1] = u_f[i] + du_new_dx[j]*dx

# Copy face-velocity field
u_fn    = np.copy(u_f)

# ----------
# Initialization complete, starting simulation
# ----------
print("Starting Simulation...")

# --- Time Stepping Control ---
t = 0.0
#dt = 1e-5       # Time step [s] (Explicit methods require very small dt for stability), should be recalculated every time

start_time      = time.time()
output_interval = 0

while t < t_end:
    
    # --- Determine time-step magnitude for stable explicit advancement --
    #dtCFL_diff_mom   = np.min( dx**2.0/(mu_f/rho[:]) )
    #dtCFL_diff_sp    = np.min( dx**2.0/(Dmass[:] + 1.0E-10) )
    #dtCFL_diff_tempp = np.min( (dx**2.0)*( epsilon*rho[:]*cp_f + (1.0-epsilon)*rho_solid*cp_solid )/( epsilon*lambda_f + (1.0-epsilon)*lambda_solid ) )
    #dtCFL_diff_temp  = np.min( (dx**2.0)*( rho[:]*cp_f )/( lambda_f ) )
    dtCFL_adv        = np.min( dx/np.absolute(u_cn[:]) )
    #dtCFL_Darcy      = np.min( K*rho[:]/(mu_f*np.absolute(u_cn[:])) )
    dtCFL_reaction_k = []
    for k in range(0, gas.n_species):
        dtCFL_reaction_k.append( np.min( rho[:]/(np.absolute(Yrr[:, k]) + 1.0E-10) ) )
    dtCFL_reaction_k = np.asarray(dtCFL_reaction_k)
    dtCFL_reaction_k = np.min(dtCFL_reaction_k)
    #dtCFL            = np.asarray([ dtCFL_diff_mom, dtCFL_diff_sp, dtCFL_diff_tempp, dtCFL_diff_temp, dtCFL_adv, dtCFL_Darcy, dtCFL_reaction_k ])
    #dtCFL            = np.asarray([ dtCFL_diff_sp, dtCFL_diff_tempp, dtCFL_diff_temp, dtCFL_adv, dtCFL_reaction_k ])
    dtCFL            = np.asarray([ dtCFL_adv, dtCFL_reaction_k ])
    dt               = np.min(dtCFL)
    dt              *= cfl_factor
    
    # =========================================================================
    # LOOP 1: Predictor Step (Species, Energy, Intermediate Velocity)
    # =========================================================================
    #
    # Option 1: Explicit Euler method
    ###########################################################################
    '''
    # Calculate advective fluxes (with correct face-velocity field)
    # Upwinded Scalars (Y, T)
    T_f_upwind, T_c_linear  = return_explicit_fluxes(Tn, T_inlet, rhon, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'T', x_c, x_f, xend_reactor, dx)
    Y_f_upwind = []
    Y_c_linear = []
    for sp in range(0, n_species):
        Y_f_upwind_sp, Y_c_linear_sp = return_explicit_fluxes(Yn[sp], Y_inlet[sp], rhon, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'Y', x_c, x_f, xend_reactor, dx)
        Y_f_upwind.append(Y_f_upwind_sp)
        Y_c_linear.append(Y_c_linear_sp)

    # Upwinded Momentum Properties
    u_f_upwind, u_c_linear= return_explicit_fluxes(u_cn, u_inlet, rhon, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'u_c', x_c, x_f, xend_reactor, dx)
    
    for j in range(0, N):
        # GRID INDEXING WARNING:
        # j = Cell Center (Scalars: T, p, Y, rho)
        # i = Face Index (Velocity: u)
        # In this grid: Face u[i] is the EAST face of Cell center [j]
        i = j + 1

        # --- A. Update Thermochemistry ---
        sumY      = 0.0

        # --- A.1 Solve Species Equation (Explicit) ---
        # Eq: dY/dt = Reaction - Advection + Diffusion
        for k in range(0, gas.n_species):
            # A.1.2 Update Species Mass Fraction
            if( k != inert_ind ):
                # Using face index here for upwind flux
                # Using index m = j+1 for the diffusion flux here, since it is one more than the cell center index
                m = j+1
                advecting_species = rhon[j] * u_cn[j] * ( Y_f_upwind[k][i] - Y_f_upwind[k][i-1] ) / dx
                corr_vcdiff       = (1.0/dx) * ( rho_fn[i] * Y_f[k][i] * Vdiffc_f[i] - rho_fn[i-1] * Y_f[k][i-1] * Vdiffc_f[i-1] )
                diffusing_species = (Dmass[k]/dx) * ( rho_fn[i] * (Y_c_linear[k][m+1] - Y_c_linear[k][m])/dx - rho_fn[i-1] * (Y_c_linear[k][m] - Y_c_linear[k][m-1])/dx ) - corr_vcdiff
                
                # Explicit Euler Step
                Y[j][k] = Yn[k][j] + (dt/rhon[j]) * ( Yrr[j][k]*eps_rr/epsilon - advecting_species + diffusing_species)

                # Physical Constraint: Mass fraction cannot be negative
                if( Y[j][k] < 0.0 ): 
                    Y[j][k] = 0.0
                sumY += Y[j][k]
            
        Y[j][inert_ind] = 1 - sumY # Enforce sum(Y) = 1 using the inert species (H2O)
        
        # --- A.2 Solve Energy Equation (T) ---
        # Includes porous media terms (solid+fluid conduction, solid heat capacity)
        # Effective Conductivity (Solid + Fluid)
        # Using index m = j+1 for the diffusion flux here, since it is one more than the cell center index
        m = j+1
        heat_conduction     = 0.0
        heat_advection      = 0.0
        heat_source         = 0.0
        heat_convection     = 0.0
        U_transfer          = convection_coefficient(lambda_f, lambda_solid, epsilon, rhon[j], rho_solid, cp_f, cp_solid, Dh, D, u_cn[j], x_c[j], mu_f, xend_reactor, xstart_reactor)
        if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
            # Using face index here for upwind flux
            heat_advection      = epsilon * cp_f * rhon[j] * u_cn[j] * (T_f_upwind[i] - T_f_upwind[i-1]) / dx
            heat_source         = eps_rr * HRR_n[j]
            # Wall Heat Transfer (Source Term)
            heat_convection     = 4.0*U_transfer * (Tn[j] - T_wall) / D
            # Explicit Euler Step for Temperature
            # Denominator represents effective heat capacity (epsilon*rho_fluid + (1-epsilon)*rho_solid)
            T[j]                = Tn[j] + (dt/(epsilon*rhon[j]*cp_f + (1.0-epsilon)*rho_solid*cp_solid)) * (heat_conduction + heat_source - heat_advection - heat_convection)
        else:
            heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
            # Using face index here for upwind flux
            heat_advection      = cp_f * rhon[j] * u_cn[j] * (T_f_upwind[i] - T_f_upwind[i-1]) / dx
            heat_source         = HRR_n[j]
            # Wall Heat Transfer (Source Term)
            heat_convection     = 4.0*U_transfer * (Tn[j] - T_wall) / D
            # Explicit Euler Step for Temperature
            # Denominator represents effective heat capacity (epsilon*rho_fluid + (1-epsilon)*rho_solid)
            T[j]                = Tn[j] + (dt/rhon[j]*cp_f) * (heat_conduction + heat_source - heat_advection - heat_convection)
        '''
    #
    # Option 2: Implicit Euler method with frozen RR and corrective diffusion velocity
    ###########################################################################
    # A.1 Update Species Mass Fraction
    for k in range(0, gas.n_species):
        if( k != inert_ind ):
            #A_Yk, b_Yk     = sparseMatrixSpecies( disc_cons_comp, rho_fn*u_fn, rho_fn, rhon, u_cn, Yn[k], Yrr.T[k]*eps_rr/epsilon, Dmass[k], Y_f[k], Vdiffc_f, dt, dx, x_c, Y_inlet[k] )
            A_Yk, b_Yk     = sparseMatrixSpecies( disc_cons_comp, epsilon, epsilon_f, rho_fn*u_fn, rho_fn, rhon, u_cn, Yn[k], Yrr.T[k]*eps_rr, Dmass[k], Y_f[k], Vdiffc_f, dt, dx, x_c, Y_inlet[k] )
            # Solve linear system of equations
            Yn[k]          = spsolve(A_Yk, b_Yk)

    for j in range(0, N):
        # GRID INDEXING WARNING:
        # j = Cell Center (Scalars: T, p, Y, rho)
        # i = Face Index (Velocity: u)
        # In this grid: Face u[i] is the EAST face of Cell center [j]
        i = j + 1

        # --- A.2 Update Thermochemistry ---
        sumY      = 0.0
        for k in range(0, gas.n_species):
            if( k != inert_ind ):
                # Explicit Euler Step
                Y[j][k] = Yn[k][j]
                    
                # Physical Constraint: Mass fraction cannot be negative
                if( Y[j][k] < 0.0 ): 
                    Y[j][k] = 0.0
                sumY += Y[j][k]

        Y[j][inert_ind] = 1 - sumY # Enforce sum(Y) = 1 using the inert species (H2O)

        # --- A.3 Update Density (EOS) ---
        # Ideal Gas Law based on new T and Y
        rho[j]  = P_0 / (T[j] * R_u * np.sum(Y[j, :]/species_mol_weights))
        # Get also local temperature change
        #dTdt[j] = ( T[j] - Tn[j] )/dt

        # --- A.4 Solve Momentum predictor Equation (Intermediate velocity u*, cell-centered) ---
        # Solves Navier-Stokes WITHOUT the pressure gradient term (also, omit boundaries first)
        # Eq: du/dt = -Advection + Diffusion - DarcyDrag
        '''
        # Method 1: Explicit Euler advancement
        # Using index m = j+1 for the diffusion flux here, since it is one more than the cell center index
        m = j+1
        advective_upred     = rhon[j] * u_cn[j] * ( u_f_upwind[i] - u_f_upwind[i-1] ) / dx
        diffusive_u_pred    = (mu_f / dx) * ( (u_c_linear[m+1] - u_c_linear[m])/dx - (u_c_linear[m] - u_c_linear[m-1])/ dx )
        darcy_term          = 0.0
        if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            darcy_term      = mu_f * u_cn[j] / K # Porous media resistance
        u_c[j]              = u_cn[j] + (dt/rhon[j]) * (- advective_upred + diffusive_u_pred - darcy_term)
        '''
    # Method 2: Implicit Euler advancement
    # A_u * u = Source
    # General structure of the linear solver
    A_u, b_u   = sparseMatrixMomentum( disc_cons_comp, epsilon, epsilon_f, rho_fn*u_fn, rhon, mu_f, K, u_cn, dt, dx, x_c, xstart_reactor, L + xstart_reactor, u_inlet)
    # Solve linear system of equations
    u_c        = spsolve(A_u, b_u)

    #print("u_pred: ", u_c)

    # =========================================================================
    # LOOP 2: Pressure Correction Step (PISO / Projection Method)
    # =========================================================================
    # We need to find a Pressure field 'p' such that the velocity field
    # satisfies the Continuity Equation (Mass Conservation).

    # --- B.1 Obtain predicted and corrected velocity gradients (1-D) ---
    # Obtain predictor of the velocity gradient (by cell-centered velocity, use array u_f, and keep array u_fn for the actual face-velocity field obtained from the gradient before)
    u_f[1:-1]       = (u_c[0:-1] + u_c[1:])/2.0
    u_f[0], u_f[-1] = return_explicit_boundary_conditions(u_c, u_inlet, 'u_c') 

    # Calculate predicted velocity gradient (from faces) based on u_f
    if( not disc_cons_comp ):
        du_pred_dx[:]   = ( u_f[1:] - u_f[0:-1] )/dx

    # Reset back-up arrays
    Tn      = np.copy(T)
    Yn      = np.copy(Y.T)
    u_cn    = np.copy(u_c)

    # Reset thermochemistry for calculation of updated dudx
    HRR_n        = np.zeros(N)               # Heat Release Rate (stored for pressure step)
    Yrr          = np.zeros((N, n_species))  # Reaction Rates
    # Update Yn with new species values
    Yn           = np.copy(Y.T)
    # Backup density
    rho_fn_backup= np.copy(rho_fn)
    # Update density at faces
    rho_fn[1:-1] = (rho[:-1] + rho[1:])/2.0
    rho_fn[0], rho_fn[-1] = return_explicit_boundary_conditions(rho, rho_inlet, 'rho')

    # Calculate initial fluxes for thermochemistry diffusion terms 
    # Use of either u_c or u_f here for the input is irrelevant, since only the diffusion fluxes are desired, and these are just given by the same cell-centered fields
    #T_f_upwind, T_c_linear  = return_explicit_fluxes(Tn, T_inlet, rho, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'T', x_c, x_f, xend_reactor, dx)
    Y_f_upwind = []
    Y_c_linear = []
    for sp in range(0, n_species):
        Y_f_upwind_sp, Y_c_linear_sp = return_explicit_fluxes(Yn[sp], Y_inlet[sp], rho, rho_inlet, rho_fn, u_fn, u_inlet, u_cn, 'Y', x_c, x_f, xend_reactor, dx)
        Y_f_upwind.append(Y_f_upwind_sp)
        Y_c_linear.append(Y_c_linear_sp)

    # Mass fractions at faces
    for sp in range(0, n_species):
        Y_f[sp][1:-1]           = (Yn[sp][:-1] + Yn[sp][1:])/2.0
        Y_f[sp][0], Y_f[sp][-1] = return_explicit_boundary_conditions(Yn[sp], Y_inlet[sp], 'Y')

    # Diffusion velocity correction at faces
    Vdiffc_f                    = np.zeros(N+1)  # Diffusion velocity correction (at cell faces) [m/s]
    for i in range(1, N):
        m = i + 1 # Cell index considering ghost cell
        for sp in range(0, n_species):
            Vdiffc_f[i] += Dmass[sp]/dx * ( Y_c_linear[sp][m] - Y_c_linear[sp][m-1] )
    # BC implementation for diffusion velocity correction at faces
    for sp in range(0, n_species):
        Vdiffc_f[0]  += 2.0*Dmass[sp]/dx * ( Y_c_linear[sp][1] - Y_f[sp][0] )
        Vdiffc_f[-1] += 0.0

    # Calculate face-velocity field by 1-D divergence condition
    # The face-velocity field will be used to determine advective fluxes
    for j in range(0, N):
        # Grid indexing warning:
        # j = Cell Center (Scalars: T, p, Y, rho)
        # i = Face Index (Velocity: u)
        # In this grid: Face u[i] is the EAST face of Cell center [j]
        i = j + 1
    
        # --- Calculate Target Divergence (du_new_dx) ---
        # The velocity gradient required to balance density changes and reactions.
        # Derived from: d(rho)/dt + d(rho*u)/dx = 0
        # Update thermochemistry
        gas.TPY   = T[j], P_0, Y[j]
        rrn       = []
        if( not mod_kinetics ):
            rrn       = gas.net_rates_of_progress   # [kmol m^-3 s^-1]
        else:
            rrn       = kinetics_mod3D_for1D.mod_net_rates_of_progress(T[j], P_0, Y[j])   # [kmol m^-3 s^-1]

        #HRR       = 0.0
        sumRR     = 0.0
        if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
            for k in range(0, gas.n_species):
                if( k != inert_ind ):
                    # Update reaction rates
                    for n in range(0, gas.n_reactions):
                        Yrr[j][k]  = Yrr[j][k] + stoich_coeff_spkrrn[k][n]*rrn[n]*gas.molecular_weights[k] 

                    sumRR      += Yrr[j][k]
                    # Accumulate Heat Release Rate (HRR) - Update
                    # Enthalpy * Production Rate
                    #HRR         = HRR - Yrr[j][k]*( gas.species(k).thermo.h(gas.T)/gas.molecular_weights[k] )
        
        # For the reaction rate of the inert species, use the identity, sum(rr)=0
        Yrr[j][inert_ind] = -sumRR
        #HRR               = HRR - Yrr[j][inert_ind]*( gas.species(inert_ind).thermo.h(gas.T)/gas.molecular_weights[inert_ind] )

        # Net HRR
        #HRR_n[j]          = HRR
        
        # Calculate convection coefficient
        #U_transfer        = convection_coefficient(lambda_f, lambda_solid, epsilon, rho[j], rho_solid, cp_f, cp_solid, Dh, D, u_c[j], x_c[j], mu_f, xend_reactor, xstart_reactor)

        if( not disc_cons_comp ):
            '''
            # Temperature-related contributions to divergence
            # Using index m = j+1 for the diffusion flux
            m = j+1
            heat_conduction     = 0.0
            heat_source         = 0.0
            heat_convection     = 0.0
            solid_temp_change   = 0.0
            temperaturePart     = 0.0
            if( x_c[j] >= xstart_reactor and x_c[j] <= L + xstart_reactor ):
                heat_source         = eps_rr * HRR_n[j]
                heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
                heat_convection     = 4.0*U_transfer * (T[j] - T_wall) / D
                solid_temp_change   = (1.0 - epsilon) * rho_solid * cp_solid * dTdt[j]
                # Net Sum of temperature contributions to divergence
                temperaturePart     = 1.0/(epsilon*rho[j]*cp_f*T[j])*( heat_conduction - heat_convection + heat_source - solid_temp_change )
            else:
                heat_source         = HRR_n[j]
                heat_conduction     = (1.0/dx) * ( lambda_eq_f[i]*(T_c_linear[m+1] - T_c_linear[m]) / dx - lambda_eq_f[i-1]*(T_c_linear[m] - T_c_linear[m-1])/dx )
                heat_convection     = 4.0*U_transfer * (T[j] - T_wall) / D
                # Net Sum of temperature contributions to divergence (no solid temperature change)
                temperaturePart     = 1.0/(rho[j]*cp_f*T[j])*( heat_conduction - heat_convection + heat_source - solid_temp_change )
            '''
            # Contribution from Species Diffusion/Reaction to density change
            innerSum            = 0.0
            outerDenomSum       = 0.0
            sum_diff            = 0.0
            for k in range(0, gas.n_species):
                if( k != inert_ind ):
                    corr_vcdiff   = (1.0/dx) * ( rho_fn[i] * Y_f[k][i] * Vdiffc_f[i] - rho_fn[i-1] * Y_f[k][i-1] * Vdiffc_f[i-1] )
                    diff_Y        = (Dmass[k]/dx) * ( rho_fn[i] * (Y_c_linear[k][m+1] - Y_c_linear[k][m])/dx - rho_fn[i-1] * (Y_c_linear[k][m] - Y_c_linear[k][m-1])/dx ) - corr_vcdiff
                    sum_diff     += diff_Y
                    innerSum      = innerSum + (diff_Y + Yrr[j][k]*eps_rr/epsilon_scalar) / ( species_mol_weights[k] * rho[j] )
                    outerDenomSum = outerDenomSum + Y[j][k]/( species_mol_weights[k] )

            # For diffusion term of inert species, use the identity, sum(diffk) = 0
            diff_Y                = -sum_diff
            innerSum              = innerSum + (diff_Y + Yrr[j][inert_ind]*eps_rr/epsilon_scalar) / ( species_mol_weights[inert_ind] * rho[j] )
            outerDenomSum         = outerDenomSum + Y[j][inert_ind]/species_mol_weights[inert_ind] 
        
            # Net Sum of species contributions to divergence
            speciesPart         = innerSum / outerDenomSum

            # Net divergence at new time-step
            du_new_dx[j]        = speciesPart #+ temperaturePart

    if( not disc_cons_comp ):
        # Set face-velocity field
        for i in range(0, N):
            j = i     # face i is face to the west of cell-center j
            u_f[i+1] = u_f[i] + du_new_dx[j]*dx

        # Copy face-velocity field
        u_fn    = np.copy(u_f)

    # --- B.2 Solve Poisson Equation for Pressure ---
    # A_p * p = Source
    # Source is proportional to (Target Divergence - Predictor Divergence)
    # General structure of the linear solver
    A_p, b_p   = sparseMatrixPoissonPressure(disc_cons_comp, epsilon, epsilon_f, u_f, rho, rhon, rho_fn_backup, du_pred_dx, du_new_dx, dt, dx, p_outlet)

    # Solve linear system of equations
    p          = spsolve(A_p, b_p)

    if( disc_cons_comp ):
        # Find velocity at face with pressure gradient
        u_f[0] = u_inlet
        for i in range(1, N):
            j = i     # face i is face to the west of cell-center j
            u_f[i] = u_f[i] * rho_fn_backup[i]/rho_fn[i] - dt/rho_fn[i]*( p[i] - p[i-1] )/dx
        u_f[-1]= u_f[-1] * rho_fn_backup[-1]/rho_fn[-1] - dt/rho_fn[-1]*( p_outlet - p[-1] )/(dx/2.0)

        # Copy face-velocity field
        u_fn    = np.copy(u_f)

    # --- Correct Velocity ---
    # Use gradient condition (the pressure must enforce the gradient anyway)
    for j in range(0, N):
        # GRID INDEXING WARNING:
        # j = Cell Center
        # j is the cell center to the right of face i
        i = j
        u_c[j] = ( u_fn[i+1] + u_fn[i] )*0.5

    # Update copy of u_c
    u_cn    = np.copy(u_c)
    rhon    = np.copy(rho)

    # =========================================================================
    # Finalizing and plotting
    # =========================================================================
    # Increment Time
    t += dt

    # Print status
    if( t >= t_outputs[output_interval] and output_interval < len(t_outputs) ):
        output_interval += 1
        print("")
        print(f"t = {t:.4f} s / {t_end:.2f} s (dt = {dt:.2e} s)")
        print(f"Mass inside the reactor channels: m={(np.sum(rho[:]*dx) * Nchannels * Lc**2):.3e} kg")
        # Plot intermediate results
        plot_results(output_directory, T, p, rho, u_c, Y, tnint=output_interval, fractions='mole', molar_masses=species_mol_weights)
        output_file(output_directory, output_interval, x_c, u_c, p, T, Y, gas.species_names)
        
        # Print Outlet Composition
        Y_outlet = Y[-1, :] # Last real cell
        gas.TPY = T[-1], P_0, Y_outlet
        print("Outlet Composition (Mass Fractions):")
        for k in range(n_species):
            print(f"{species_names[k]:<4}: {Y_outlet[k]:.4f}")

end_time = time.time()
print(f"\nSimulation finished in {end_time - start_time:.2f} seconds.")

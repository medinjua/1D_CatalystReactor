import cantera as ct
import numpy as np

chem_mech_gas   = 'methaneSteamReformingAndWGS_NiCat_HabermanYoung/HABERMAN_YOUNG_MethaneSteamReformingOverNi.yaml'

gas_mod         = ct.Solution(chem_mech_gas, name="gas")

R               = 8314.46261815324    # J/(K*kmol) or m3*Pa/(K*kmol)
Cp_             = np.asarray([ 15111.6084, 2346.2212, 4778.0891, 1197.9237, 1252.2827 ]) # J/(kg K)
Hf              = np.asarray([ 3156418.8493, -3281267.2224, -527337.1456, -856978.8113, -2248092.9477])  # J/kg (standard enthalpies of formation, from cantera standard_enthalpies_RT)
Tstd            = 298.15  # K
Tref_           = Tstd
Pstd            = 1.0E5 # Pa
Hsref_          = 0.0

vi              = np.zeros((gas_mod.n_species, gas_mod.n_reactions))
virr            = np.zeros(gas_mod.n_reactions)
vip             = np.zeros((gas_mod.n_reactions, gas_mod.n_species))
for k in range(0, gas_mod.n_species):
	for n in range(0, gas_mod.n_reactions):
		vi[k][n]  = gas_mod.product_stoich_coeff(k, n) - gas_mod.reactant_stoich_coeff(k, n)

for n in range(0, gas_mod.n_reactions):
	for k in range(0, gas_mod.n_species):
		virr[n]  += gas_mod.product_stoich_coeff(k, n) - gas_mod.reactant_stoich_coeff(k, n)
		vip[n][k] = gas_mod.product_stoich_coeff(k, n)

def mod_net_rates_of_progress( Tgas, Pgas, Ygasarr ):

	gas_mod.TPY = Tgas, Pgas, Ygasarr
	omegaf      = gas_mod.forward_rates_of_progress
	kf          = gas_mod.forward_rate_constants
	conc        = gas_mod.concentrations 
	omegar      = np.zeros(gas_mod.n_reactions)
	kr          = np.zeros(gas_mod.n_reactions)
	Yrrmod      = np.zeros(gas_mod.n_reactions)
	W           = gas_mod.molecular_weights
	for n in range(0, gas_mod.n_reactions):
		Gstd       = 0.0
		argKp      = 0.0
		for k in range(0, gas_mod.n_species):
			Gstd   = ( Cp_[k]*(Tgas - Tref_) + Hsref_ + Hf[k] - Cp_[k]*Tgas*np.log(Tgas/Tstd) ) * W[k]       # J/kg -> J/kmol
			argKp += vi[k][n]*Gstd/(R*Tgas)
		Kp         = np.exp(argKp)
		Kc         = Kp*( Pstd/(R*Tgas) )**(virr[n])    # Pstd/(R*T) is in kmol/m3 which are concentration units, Kc is in concentration units as well
		kr[n]      = kf[n]/Kc
		for k in range(0, gas_mod.n_species):
			omegar[n]  = kr[n]*np.prod( np.power(conc, vip[n]) )       # omega is in kmol/m3/s
		Yrrmod[n]  = omegaf[n] - omegar[n]

	return Yrrmod
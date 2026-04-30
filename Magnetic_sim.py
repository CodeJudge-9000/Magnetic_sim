# -*- coding: utf-8 -*-
"""
Created on Thu Apr 30 16:42:42 2026

@author: Johannes
"""

# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

# Quick ISING model inspired magnetic sim - no external field, same interaction strength, only interaction with closest 6 neighbors, using Boltzmann distribution for states
# Can be wrapped in loop to get statistical outputs
# Note to self: With only spin, not having objects in array would be faster computationally. Object array is slower, but allows more complex info. Could also be kept in multi arrays interacting, not needing objects. The whole object-approach adds an additional layers of (possibly) uneeded complexity
# Got tired of atom object, gone now. Too much back-and-forth.
# Code went through a few quick iterations, could do with some optimization/rewrites
# Metropolis algorithm (inspired by) can be found here (page 9): https://arxiv.org/pdf/0803.0217
import numpy as np
import random


# Now whole simulation object
class magnetic_material():
    """
    Magnetic material, consisting of some 3D bulk object containing atom objects.
    
    Initial inputs: sysSize (tuple with 3 arguments, (nx,ny,nz) - (10,10,10) is default), initSpin (0 for all down, 1 for all up, None for all random - default), temperature (system temperature in kelvin)
    
    Can get spins of system using get_spins.
    
    """
    
    # Init
    def __init__(self, sysSize = None, initSpins = None, temperature = 273.15, interactionEnergy = 1):
        # Define size of system, and possibly initial spin state of all atoms (random is an option)
        self.sysSize = sysSize
        self.initSpins = initSpins
        
        # Define interaction energy
        self.interactionEnergy = interactionEnergy
        
        # Also define system temperature (in kelvin)
        self.sysTemperature = temperature
        
        # Then setup the system with the above info
        self.setup_system()
        
        # And calculate the simple hamiltonian everywhere in system (with wrapping)
        self.calculate_system_hamiltonian()

    # Method to create system with specific size and spin
    def setup_system(self):
        ## First handle if sysSize is *not* defined. Spin is random if not defined.
        # System size first of all
        if self.sysSize == None:
            sysSize_Local = (10,10,10)
        else:
            sysSize_Local = self.sysSize
        
        ## Now create the system of atoms
        # First check spin type initialization
        # If spins are all defined as 1 or -1, create array filled with this
        if self.initSpins == 1:
            self.system = np.ones(sysSize_Local)
            
        elif self.initSpins == -1:
            self.system = np.zeros(sysSize_Local)
            
        # If the initial spin is None, and therefore should be random, first create zero-array
        elif self.initSpins == None:
            self.system = np.zeros(sysSize_Local)
        
            # Then fill with random spins by iterating over system in x, y, z
            for x in range(sysSize_Local[0]):
                for y in range(sysSize_Local[1]):
                    for z in range(sysSize_Local[2]):
                        spin = random.randrange(-1,2,2)
                        self.system[x,y,z] = spin
        
    # Method to get the spins of all atoms in the system
    def get_spins(self):
        # Check if the system exists first of all
        try:
            self.system
        except:
            raise Exception("System has yet to be defined!")
        
        # Then return the array of spins
        return self.system.copy() # Remember to make a copy, so you don't just get a reference
    
    # Update single spin
    def update_spin(self, indices, spin):
        """
        Method to update single spin. Input (x,y,z) tuple of indices, and desired spin state.
        
        """
        self.system[indices] = spin
    
    # Flip single spin
    def flip_spin(self, indices):
        """
        Simple method to flip the spin at given indices, by multiplying by -1
        
        
        """
        self.system[indices] *= -1
    
    # Calculate single hamiltonian of site in system
    def get_site_hamiltonian(self, indices, testing = False):
        """
        Method to calculate the energy of a single atom in the system, with wrapping. Assumes 3D system, meaning at least (3,3,3).
        
        """
        # First initialise variables for equation
        J = self.interactionEnergy
        
        # Then get the neighbor-indices (6)
        neighborIndices = []
        for i in range(2):
            # In case we have reached the system size for any index, set the index to 0
            newX = indices[0]+(i*2-1)
            if newX == self.sysSize[0]:
                newX = 0
            
            newY = indices[1]+(i*2-1)
            if newY == self.sysSize[1]:
                newY = 0
            
            newZ = indices[2]+(i*2-1)
            if newZ == self.sysSize[2]:
                newZ = 0
            
            neighborIndices.append((newX, indices[1], indices[2]))
            neighborIndices.append((indices[0], newY, indices[2]))
            neighborIndices.append((indices[0], indices[1], newZ))
        
        
        # Then get the spin state of the site in question
        siteSpin = self.system[indices]
        if testing == True:
            print(neighborIndices)
            print(f"siteSpin = {siteSpin}")
        
        # Then calculate the energy by checking the spins of neighboring sites (with system wrapping)
        H = 0
        
        for i in range(len(neighborIndices)):
            neighborSpin = self.system[neighborIndices[i]]
            H += -J*siteSpin*neighborSpin
            if testing == True:
                print(f"neighborIndex: {neighborIndices[i]}")
                print(f"Spin: {neighborSpin}")
                print(f"Interaction energy: {-J*siteSpin*neighborSpin}\n")
        
        return H
    
    
    # Method calculating the energy at all sites in system
    def calculate_system_hamiltonian(self):
        # System size first of all
        if self.sysSize == None:
            sysSize_Local = (10,10,10)
        else:
            sysSize_Local = self.sysSize
        
        ## Now create an empty system, and calculate the energy for each site
        # First 'empty' (zero) system
        self.energySystem = np.zeros(sysSize_Local)
        
        # Then update each position in system with its site energy
        for x in range(sysSize_Local[0]):
            for y in range(sysSize_Local[1]):
                for z in range(sysSize_Local[2]):
                    H_xyz = self.get_site_hamiltonian((x,y,z))
                    self.energySystem[(x,y,z)] = H_xyz
    
    # Method for updating a single energy site
    def update_energy_site(self, indices):
        # Check if the energies exists first of all
        try:
            self.energySystem
        except:
            raise Exception("Energysystem has yet to be defined!")
        
        # Then update if check is passed
        H = self.get_site_hamiltonian(indices)
        self.energySystem[indices] = H
        
    # Method for getting all energies of system
    def get_energies(self):
        # Check if the energies exists first of all
        try:
            self.energySystem
        except:
            raise Exception("Energysystem has yet to be defined!")
        
        # Then return the array of spins
        return self.energySystem
    

# With the material system and methods defined, we now define a simulation model, based on this class
class Magnetic_Sim():
    
    def __init__(self, sysSize = None, initSpins = None, temperature = 273.15, interactionEnergy = 0.02):
        """
        Interaction energy is given in eVs (for iron, typically 0.02 eV - 0.03 eV), temperature in kelvins, and initSpins can be set to all 1s or -1s, or None for all random (default)
        
        """
        ## Define variables being used
        self.initSpins = initSpins
        self.temperature = temperature
        self.interactionEnergy = interactionEnergy
        
        # In case sysSize was None, set default size
        if sysSize == None:
            self.sysSize_Local = (10,10,10)
        else:
            self.sysSize_Local = sysSize
        
        ## Finally, initialize material to simulate
        self.material = magnetic_material(self.sysSize_Local, initSpins, temperature, interactionEnergy)
        
    # Method to get new material, if need be
    def reset_material(self):
        self.material = magnetic_material(self.sysSize_Local, self.initSpins, self.temperature, self.interactionEnergy)
        
    def run_sim(self, maxN = 100000, maxN_noChange = 100, printLoop = 10000):
        """
        Call this function to run the simulation. maxN is the maximum number of iterations, while maxN_noChange is the maximum number of iterations without anything changing. printLoop defines when the loop number should be printed, if not set to False
        
        """
        # First define STOP conditions
        # Here, a max number of iterations, and 100 times since last change (so we stop the simulation if nothing is happening for too long)
        n = 0
        n_since_last_change = 0
        
        # Also the boltzman factor in eV/K, and the resulting kB*T
        kB = 8.617333262*10**(-5)
        kBT = kB * self.temperature # Average energy for particles in the material
        while((n < maxN) and (n_since_last_change < maxN_noChange)):
            if (printLoop != False) and (n%(1000) == 0):
                print(f"Loop number: {n}")
            
            # First choose a random spot in the material/grid
            x = random.randrange(0, self.sysSize_Local[0])
            y = random.randrange(0, self.sysSize_Local[1])
            z = random.randrange(0, self.sysSize_Local[2])
            
            # Then get the hamiltonian (potential energy) of the site
            siteH = self.material.get_site_hamiltonian((x,y,z))
            
            # The change of the system can be found by flipping the spin, which effectively means take the opposite of the hamiltonian
            dE = -1*siteH
            
            # Then check if the change of system energy would be negative (meaning a lower energy state would be achieved) if we flip the spin at this site
            # If the system would go to a lower-energy state (or no change), flip the spin
            if dE <= 0:
                self.material.flip_spin((x,y,z))
                
                n_since_last_change = 0
                
            # Otherwise, create a random number between 0 and 1, and check if this randum number is lower than exp(-dE/kBT) (Gibbs distribution)
            else:
                # This simulates getting some external energy (from the temperature we subject the system to), and this possibly flipping the particle
                randNum = random.random() # Uses uniform distribution
                if randNum < np.exp(-dE/kBT):
                    self.material.flip_spin((x,y,z))
                    
                    n_since_last_change = 0
                    
                else:
                    n_since_last_change += 1
            
            # Finally, update loop iterable
            n += 1
        
        print("Sim finished!")
        
    def get_spins(self):
        """
        Returns spins of material using material get_spins method.
        
        """
        return self.material.get_spins()
    
    def get_system_energy(self):
        """
        Returns total system energy in eV.
        
        """
        return np.sum(self.material.get_energies())
    
    
# Sim testing with 10 in height
sim = Magnetic_Sim(sysSize=(200,200,10), temperature=100, initSpins=None,interactionEnergy=0.02)
initial_spins = sim.get_spins()
sim.run_sim(maxN=1000000)
end_spins = sim.get_spins()
sim.get_system_energy()

# Visualisation of single slice of sim
import matplotlib.pyplot as plt

# Initial middle cut
plt.imshow(initial_spins[:,:,5])
plt.title("Initial state")
plt.show()

# Final middle cut
plt.imshow(end_spins[:,:,5])
plt.title("Final state")
plt.show()

# ## Test code
# total = 0
# testMat = magnetic_material(sysSize = (10,10,10), initSpins = 1)
# reference = np.sum(testMat.get_energies())
# for i in range(100):
#     testMat = magnetic_material(sysSize = (10,10,10))
#     # print("Spins")
#     # print(testMat.get_spins())
#     # print("\nEnergies")
#     # print(testMat.get_energies())
#     # print("\nSum")
#     summed = np.sum(testMat.get_energies())
#     #print(summed)
#     total += summed

# print(f"Total relative: {total/reference}")

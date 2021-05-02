from functools import partial
from typing import List, Tuple
import numpy as np
from copy import deepcopy
from cmtj import CVector, ScalarDriver, AxialDriver, Layer, Junction, NullDriver
from collections import defaultdict

import matplotlib.pyplot as plt


def is_value_in_bounds(values, bounds):
    for value, bound in zip(values, bounds):
        if bound[0] <= value <= bound[1]:
            return True
        return False


def evaluate_swarm(swarm, simulate_fn, bounds):
    swarm_energies = np.zeros(len(swarm))
    for i, p in enumerate(swarm):
        if not is_value_in_bounds(p, bounds):
            swarm_energies[i] = 0.0
        else:
            swarm_energies[i] = simulate_fn(*p)
    return swarm_energies, np.min(swarm_energies,
                                  axis=0), np.argmin(swarm_energies, axis=0)


def update_swarm_velocities(positions, best_positions, velocities,
                            best_position, omega, phi_p, phi_g):
    rp = np.random.uniform(0, 1, size=positions.shape)
    rg = np.random.uniform(0, 1, size=positions.shape)
    velocities += omega * velocities
    velocities += phi_p * rp * (best_positions - positions)
    velocities += phi_g * rg * (positions - best_position)

    return velocities


def particle_swarm(bounds,
                   simulate_fn,
                   lr=0.2,
                   omega=0.3,
                   phi_p=0.7,
                   phi_g=0.6,
                   particle_no=100,
                   iterations=1000):
    """
    Update landscape
    """
    bvalues = bounds.values()
    particle_positions = np.asarray([
        np.random.uniform(bound[0], bound[1], particle_no) for bound in bvalues
    ]).transpose()
    particle_velocities = np.asarray([
        np.random.uniform(-np.abs(bound[0] - bound[1]),
                          np.abs(bound[0] - bound[1]), particle_no)
        for bound in bvalues
    ]).transpose()

    record = defaultdict(list)

    particle_best_positions = deepcopy(particle_positions)
    assert particle_positions.shape == particle_velocities.shape == particle_best_positions.shape
    swarm_energies, swarm_best_energy, swarm_best_position_indx = evaluate_swarm(
        particle_positions, simulate_fn, bounds=bvalues)
    swarm_best_position = particle_positions[swarm_best_position_indx]
    iteration = 0
    print(swarm_energies.shape, swarm_best_energy.shape,
          swarm_best_position.shape, swarm_best_position_indx,
          swarm_best_position, particle_best_positions.shape,
          particle_positions.shape)
    while True:
        print(f"Iteration: {iteration}")
        particle_velocities = update_swarm_velocities(
            omega=omega,
            phi_p=phi_p,
            phi_g=phi_g,
            velocities=particle_velocities,
            positions=particle_positions,
            best_positions=particle_best_positions,
            best_position=swarm_best_position)
        particle_positions += lr * particle_velocities
        new_energies, candidate_best_energy, candidate_best_position_indx = evaluate_swarm(
            particle_positions, simulate_fn, bounds=bvalues)
        record["positions"].extend(particle_positions)
        record["energies"].extend(new_energies)
        if candidate_best_energy < swarm_best_energy:
            print(f"\tFound new lowest energy: {candidate_best_energy}")
            swarm_best_energy = candidate_best_energy
            swarm_best_position = particle_positions[
                candidate_best_position_indx]
        # get new position if there are any
        indx = (new_energies < swarm_energies)
        if indx.any():
            swarm_energies[indx] = new_energies[indx]
            particle_best_positions[indx] = particle_positions[indx]
        iteration += 1
        if iteration > iterations:
            break

    return swarm_best_position, particle_best_positions, record


def plot_energy_landscape(labels, record, best_position):
    pos = np.asarray(record["positions"])
    p1 = pos[:, 0]
    p2 = pos[:, 1]

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.scatter(x=p1, y=p2, c=record['energies'], s=3)
    ax.plot(best_position[0], best_position[1], color='r', marker='x')
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])

    fig.savefig("Energy landscape.png")


def simulate(Ms: float, Ku: float, x: float, y: float, Hval: List[int],
             z: float, damping: float) -> np.ndarray:
    demagTensor = [
        CVector(0., 0., 0.),
        CVector(0., 0., 0.),
        CVector(0., 0., 1.)
    ]
    dipoleTensor = [
        CVector(0., 0., 0.),
        CVector(0., 0., 0.),
        CVector(0., 0., 0.)
    ]
    anis = np.asarray([x, y, z])
    anis = anis / np.linalg.norm(anis)
    l1 = Layer(
        id="free",
        mag=CVector(0., 1., 0.),
        anis=CVector(*anis.tolist()),
        Ms=Ms,
        thickness=2.34e-9,
        cellSurface=7e-10 * 7e-10,
        damping=damping,
        demagTensor=demagTensor,
        dipoleTensor=dipoleTensor,
    )
    junction = Junction([l1], "")
    sim_time = 8e-9
    integration_frequency = 4e-12

    HoePulseAmpl = 1000
    HoeDriver = AxialDriver(
        NullDriver(), NullDriver(),
        ScalarDriver.getStepDriver(0, HoePulseAmpl, 0.0, 1e-11))
    junction.setLayerOerstedFieldDriver("all", HoeDriver)
    junction.setLayerAnisotropyDriver("free",
                                      ScalarDriver.getConstantDriver(Ku))
    HDriver = AxialDriver(ScalarDriver.getConstantDriver(Hval[0]),
                          ScalarDriver.getConstantDriver(Hval[1]),
                          ScalarDriver.getConstantDriver(Hval[2]))
    junction.setLayerExternalFieldDriver("all", HDriver)
    junction.runSimulation(sim_time,
                           integration_frequency,
                           integration_frequency,
                           calculateEnergies=True)
    log = junction.getLog()
    energy = 0
    for e_term in ('EDemag', 'EAnis', 'EZeeman'):
        energy += log[f"free_{e_term}"][-1]
    return energy


if __name__ == "__main__":
    e = simulate(Ms=1.2,
                 Ku=300e3,
                 x=0,
                 y=0,
                 z=1,
                 damping=0.1,
                 Hval=[0, 800e3, 0])

    optim_function = partial(simulate,
                             Hval=(0, 800e3, 0),
                             x=0,
                             y=0,
                             z=1.,
                             damping=0.1)

    optim_dict = {"Ms": (0.3, 2.), "Ku": (80e3, 800e3)}

    best_position, particle_best_positions, record = particle_swarm(
        optim_dict, optim_function, particle_no=1000, iterations=100)
    plot_energy_landscape(list(optim_dict.keys()), record, best_position)
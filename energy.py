import numpy as np
import matplotlib.pyplot as plt

from animate import run_jam_simulation, run_control_simulation
import network
from network import run_intersection_simulation, DEFAULT_CAR
from controls import SignalController, TrafficLight

MASS = 1500.0  #kg assumed mass for all cars
FULL_STOP = 0.5 * MASS * DEFAULT_CAR["v0"]**2  #energy of one stop from cruising speed (J)
MODES = ["all_way", "two_way", "signal"]
SEEDS = [0, 1, 2]


#braking energy in J for a run that keeps the same cars (ring road, block)
def braking_energy_history(v_hist):
    v_hist = np.array(v_hist)
    v_old = v_hist[:-1]
    v_new = v_hist[1:]
    #only count the steps where a car slowed down
    braking = v_new < v_old
    return np.sum(0.5 * MASS * (v_old[braking]**2 - v_new[braking]**2))


#braking energy in J for an intersection run (cars come and go so we match them by uid)
def braking_energy_frames(frames):
    energy = 0
    lastV = {}  #last speed of each car
    for frame in frames:
        for uid, v in zip(frame["uid"], frame["v"]):
            if uid in lastV and v < lastV[uid]:
                energy += 0.5 * MASS * (lastV[uid]**2 - v**2)
            lastV[uid] = v
    return energy, len(lastV)


#braking energy per car for one intersection run
def energy_per_car(mode, rates, seed):
    frames = run_intersection_simulation(mode, rates=rates, seed=seed)["frames"]
    energy, nCars = braking_energy_frames(frames)
    return energy / nCars


#run each intersection type and get the braking energy per car
def compare_intersections(rate=0.06):
    rates = {"N": rate, "E": rate, "S": rate, "W": rate}  #same traffic for every type so its fair
    energyPerCar = {}
    for mode in MODES:
        perCar = [energy_per_car(mode, rates, seed) for seed in SEEDS]
        energyPerCar[mode] = np.mean(perCar)
    return energyPerCar


def plot_energy(energyPerCar):
    plt.figure()
    plt.bar(MODES, [energyPerCar[mode] / 1000 for mode in MODES])
    plt.axhline(FULL_STOP / 1000, color="k", ls="--", label="one full stop")
    plt.ylim(0, 170)  #room above the full stop line
    plt.xlabel("intersection type")
    plt.ylabel("braking energy per car (kJ)")
    plt.title("energy lost to braking per car")
    plt.legend(loc="upper right")
    plt.savefig("results/energy per car - intersections.png")
    plt.show()


#energy per car at different traffic volumes (same rate on every approach)
def energy_vs_traffic(rates):
    energies = {}
    for mode in MODES:
        energies[mode] = []
        for rate in rates:
            perCar = [energy_per_car(mode, {"N": rate, "E": rate, "S": rate, "W": rate}, seed) for seed in SEEDS]
            energies[mode].append(np.mean(perCar))
    return energies


def plot_energy_vs_traffic(rates, energies):
    plt.figure()
    carsPerHour = np.array(rates) * 3600
    for mode in MODES:
        plt.plot(carsPerHour, np.array(energies[mode]) / 1000, "o-", label=mode)
    plt.axhline(FULL_STOP / 1000, color="k", ls="--", label="one full stop")
    plt.xlabel("cars per hour on each approach")
    plt.ylabel("braking energy per car (kJ)")
    plt.title("braking energy vs traffic volume")
    plt.legend()
    plt.savefig("results/energy vs traffic volume.png")
    plt.show()


#driver types: nice = a bit slow, gentle, big gaps; aggressive = a bit fast, hard on the pedals, close gaps
DRIVERS = {
    "nice": dict(v0=12.5, a=1.0, b=1.5, s0=3.0, T=1.8, length=4.5),
    "regular": dict(DEFAULT_CAR),
    "aggressive": dict(v0=16.7, a=3.0, b=4.0, s0=1.0, T=0.6, length=4.5),
}


#energy per car for each driver type, same traffic for all
def compare_drivers(rate=0.06):
    rates = {"N": rate, "E": rate, "S": rate, "W": rate}
    energies = {}
    for driver in DRIVERS:
        network.DEFAULT_CAR = DRIVERS[driver]  #new cars are made with these settings
        energies[driver] = []
        for mode in MODES:
            perCar = [energy_per_car(mode, rates, seed) for seed in SEEDS]
            energies[driver].append(np.mean(perCar))
    network.DEFAULT_CAR = DRIVERS["regular"]  #put it back
    return energies


def plot_drivers(energies):
    plt.figure()
    x = np.arange(len(MODES))
    plt.bar(x - 0.27, np.array(energies["nice"]) / 1000, 0.27, label="nice")
    plt.bar(x, np.array(energies["regular"]) / 1000, 0.27, label="regular")
    plt.bar(x + 0.27, np.array(energies["aggressive"]) / 1000, 0.27, label="aggressive")
    plt.xticks(x, MODES)
    plt.xlabel("intersection type")
    plt.ylabel("braking energy per car (kJ)")
    plt.title("nice vs regular vs aggressive drivers")
    plt.legend()
    plt.savefig("results/energy by driver type.png")
    plt.show()


#light timing: 46 s cycle, 3 s yellow each way, so 40 s of green to split
CYCLE = 46.0
YELLOW = 3.0
GREEN_TOTAL = CYCLE - 2 * YELLOW
#busy east-west road, quiet north-south road
SPLIT_RATES = {"N": 0.03, "S": 0.03, "E": 0.12, "W": 0.12}
NS_SHARE = (SPLIT_RATES["N"] + SPLIT_RATES["S"]) / sum(SPLIT_RATES.values())  #0.2 of the cars


#traffic light where north-south gets nsGreen seconds and east-west gets the rest
def make_light(nsGreen):
    ewGreen = GREEN_TOTAL - nsGreen
    light = SignalController()
    light.ns = TrafficLight(0.0, nsGreen, YELLOW, ewGreen + YELLOW, 0.0)
    light.ew = TrafficLight(0.0, ewGreen, YELLOW, nsGreen + YELLOW, ewGreen + YELLOW)
    return light


#average time a car spends on the map, only cars that made it out
def trip_time(frames):
    first = {}
    last = {}
    for frame in frames:
        for uid in frame["uid"]:
            if uid not in first:
                first[uid] = frame["t"]
            last[uid] = frame["t"]
    times = []
    for uid in first:
        if last[uid] < frames[-1]["t"]:
            times.append(last[uid] - first[uid])
    return np.mean(times)


#energy and trip time for different shares of green going to north-south
def scan_green_split(fractions):
    energies, energyErrs, trips = [], [], []
    seeds = [0, 1, 2, 3, 4]
    for frac in fractions:
        network.CONTROLLERS["signal"] = lambda: make_light(frac * GREEN_TOTAL)
        perCar, tripTimes = [], []
        for seed in seeds:
            frames = run_intersection_simulation("signal", rates=SPLIT_RATES, seed=seed, t_total=600.0)["frames"]
            energy, nCars = braking_energy_frames(frames)
            perCar.append(energy / nCars)
            tripTimes.append(trip_time(frames))
        energies.append(np.mean(perCar))
        energyErrs.append(np.std(perCar) / np.sqrt(len(seeds)))  #error of the mean
        trips.append(np.mean(tripTimes))
    network.CONTROLLERS["signal"] = lambda: SignalController()  #put it back
    return np.array(energies), np.array(energyErrs), np.array(trips)


#simple estimate: a car stops if it shows up on red, chance = red time / cycle
def stop_estimate(fractions):
    nsRed = (1 - fractions) * GREEN_TOTAL + YELLOW
    ewRed = fractions * GREEN_TOTAL + YELLOW
    return FULL_STOP * (NS_SHARE * nsRed + (1 - NS_SHARE) * ewRed) / CYCLE


def plot_green_split(fractions, energies, energyErrs, trips):
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    #top: energy, simulation vs simple estimate
    ax1.errorbar(fractions, energies / 1000, yerr=energyErrs / 1000, fmt="o-", label="simulation")
    ax1.plot(fractions, stop_estimate(fractions) / 1000, "k--", label="estimate: stop chance = red / cycle")
    ax1.axvline(NS_SHARE, color="gray", ls=":")
    ax1.set_ylabel("braking energy per car (kJ)")
    ax1.set_title("traffic light green split: energy vs time")
    ax1.legend()
    #bottom: trip time
    ax2.plot(fractions, trips, "o-", color="tab:orange")
    ax2.axvline(NS_SHARE, color="gray", ls=":", label="Webster split")  #green in proportion to traffic
    ax2.set_ylabel("average trip time (s)")
    ax2.set_xlabel("share of green time for the quiet north-south road")
    ax2.legend()
    plt.savefig("results/energy vs green split.png")
    plt.show()


if __name__ == "__main__":
    #print out all the breaking energy loss on jam and control
    cars, history = run_jam_simulation()
    print("ring road:", braking_energy_history(history["v"]) / 1000, "kJ total")

    cars, history = run_control_simulation()
    print("block:", braking_energy_history(history["v"]) / 1000, "kJ total")

    #print out the energy for each intersection and also plot it
    energyPerCar = compare_intersections()
    for mode in energyPerCar:
        print(mode + ":", energyPerCar[mode] / 1000, "kJ per car")
    plot_energy(energyPerCar)

    # testing and plotting different traffic rates on breaking
    rates = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    energies = energy_vs_traffic(rates)
    plot_energy_vs_traffic(rates, energies)

    # testing and plotting different driver
    driverEnergies = compare_drivers()
    for driver in driverEnergies:
        print(driver + ":", np.array(driverEnergies[driver]) / 1000, "kJ per car")
    plot_drivers(driverEnergies)

    # testing different green splits on a light with a busy and a quiet road
    fractions = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9])
    energies, energyErrs, trips = scan_green_split(fractions)
    for i in range(len(fractions)):
        print("ns green share", fractions[i], ":", round(energies[i] / 1000, 1), "kJ per car,", round(trips[i], 1), "s trip")
    plot_green_split(fractions, energies, energyErrs, trips)

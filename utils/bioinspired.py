import numpy as np
import inspyred

from .detection import fetal_penalty


def fitness(W, x, fs_x):
    Y = W @ x
    if np.any(Y.std(axis=1) < 1e-9):
        return 100.0
    n = Y.shape[0]
    best_fetal = min(fetal_penalty(Y[i], fs_x) for i in range(n))
    redundancy = (np.abs(np.corrcoef(Y)).sum() - n) / (n * (n - 1))
    return 2 * best_fetal + 2 * redundancy


def standardise(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def generator(random, args):
    return np.asarray([random.uniform(*args["pop_init_range"]) for _ in range(args["num_vars"])])


def evaluator(candidates, args):
    n = args["x"].shape[0]
    return [fitness(np.reshape(c, (n, n)), args["x"], args["fs_x"]) for c in candidates]


def best_fitness_observer(population, num_generations, num_evaluations, args):
    args["history"].append((num_evaluations, min(ind.fitness for ind in population)))


def run_pso(random, x, fs_x, topology="star", **kwargs):
    n = x.shape[0]
    algorithm = inspyred.swarm.PSO(random)
    algorithm.topology = inspyred.swarm.topologies.star_topology
    if topology == "ring":                 # only used in the PSO tuning
        algorithm.topology = inspyred.swarm.topologies.ring_topology
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    kwargs["num_selected"] = kwargs["pop_size"]
    algorithm.evolve(generator=generator, evaluator=evaluator, bounder=inspyred.ec.Bounder(-1, 1),
                     maximize=False, x=x, fs_x=fs_x, **kwargs)
    best = max(algorithm.archive)          # best personal position of the swarm
    return np.reshape(best.candidate, (n, n)), best.fitness, kwargs["history"]


def es_generator(random, args):
    # A list (not an array): the ES appends its n*n strategy parameters to it
    return [random.uniform(-1, 1) for _ in range(args["x"].shape[0] ** 2)]


def run_es(random, x, fs_x, **kwargs):
    n = x.shape[0]
    algorithm = inspyred.ec.ES(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs_x, **kwargs)
    best = max(final_pop)                  # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n * n], (n, n)), best.fitness, kwargs["history"]


def run_dea(random, x, fs_x, **kwargs):
    n = x.shape[0]
    algorithm = inspyred.ec.DEA(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.replacer = inspyred.ec.replacers.plus_replacement
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs_x, **kwargs)
    best = max(final_pop)                  # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n * n], (n, n)), best.fitness, kwargs["history"]


def run_ga(random, x, fs_x, **kwargs):
    n = x.shape[0]
    algorithm = inspyred.ec.GA(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.replacer = inspyred.ec.replacers.plus_replacement
    algorithm.selector = inspyred.ec.selectors.truncation_selection
    algorithm.variator = [inspyred.ec.variators.blend_crossover, inspyred.ec.variators.gaussian_mutation]
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs_x, **kwargs)
    best = max(final_pop)                  # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n * n], (n, n)), best.fitness, kwargs["history"]

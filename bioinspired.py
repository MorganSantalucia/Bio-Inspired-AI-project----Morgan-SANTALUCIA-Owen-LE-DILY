import numpy as np
import warnings
import statistics
import inspyred
from sklearn.feature_selection import mutual_info_regression
from sklearn.utils.parallel import Parallel, delayed

from detection import fetal_penalty

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")   # harmless joblib warning

# 
# def fitness(W, x, fs_x):
#     Y = W @ x
#     if np.any(Y.std(axis=1) < 1e-9):
#         return 100.0
#     best_fetal = min(fetal_penalty(Y[i], fs_x) for i in range(4))
#     redundancy = (np.abs(np.corrcoef(Y)).sum() - 4) / 12               # outputs different
#     return 2 * best_fetal + 2 * redundancy
# 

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


# def evaluator(candidates, args):
#     return [fitness(np.reshape(c, (4, 4)), args["x"], args["fs_x"]) for c in candidates]

def evaluator(candidates, args):
    n = args["x"].shape[0]                                             
    return [fitness(np.reshape(c, (n, n)), args["x"], args["fs_x"]) for c in candidates] 

def best_fitness_observer(population, num_generations, num_evaluations, args):
    args["history"].append((num_evaluations, min(ind.fitness for ind in population)))
    with open("statistics.csv", "a") as f:
            for stat in [num_generations,len(population),max(ind.fitness for ind in population),min(ind.fitness for ind in population),max(ind.fitness for ind in population),statistics.mean(ind.fitness for ind in population),statistics.median(ind.fitness for ind in population)]:
                f.write(str(stat))
                f.write(',')
            f.write(str(statistics.stdev(ind.fitness for ind in population)))
            f.write('\n')


# def run_pso(random, x, fs_x, generation_plot=False,**kwargs):
#     algorithm = inspyred.swarm.PSO(random)
#     algorithm.topology = inspyred.swarm.topologies.star_topology
#     algorithm.terminator = inspyred.ec.terminators.evaluation_termination
#     algorithm.analysis = inspyred.ec.analysis
#     f = open("statistics.csv",'w')
#     f.close()
#     algorithm.observer = best_fitness_observer
#     kwargs["history"] = []
#     kwargs["num_selected"] = kwargs["pop_size"]
#     final_pop = algorithm.evolve(generator=generator, evaluator=evaluator, bounder=inspyred.ec.Bounder(-1, 1),
#                                  maximize=False, x=x, fs_x=fs_x, **kwargs)
#     best = max(algorithm.archive)
#     if(generation_plot==True):
#         with open("statistics.csv", "r") as f:
#             algorithm.analysis.generation_plot(f, errorbars=False)
#     return np.reshape(best.candidate, (4, 4)), best.fitness, kwargs["history"]

def run_pso(random, x, fs_x, Seeds=None, **kwargs):
    algorithm = inspyred.swarm.PSO(random)
    algorithm.topology = inspyred.swarm.topologies.star_topology
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    kwargs["num_selected"] = kwargs["pop_size"]
    final_pop = algorithm.evolve(generator=generator, evaluator=evaluator, bounder=inspyred.ec.Bounder(-1, 1),
                                 maximize=False, x=x, fs_x=fs_x, Seeds=Seeds, **kwargs)
    best = max(algorithm.archive)
    n = x.shape[0]                                                    
    return np.reshape(best.candidate, (n, n)), best.fitness, kwargs["history"]   


def mutual_information(Y, k=5):
    # Sum of the 6 pairwise mutual informations between the 4 outputs (k-nearest-neighbour estimator), to minimise
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    def compute_mi(i, j):
        return mutual_info_regression(Y[i].reshape(-1, 1), Y[j], n_neighbors=k, random_state=100)[0]

    # the 6 pairs are computed in parallel
    return sum(Parallel(n_jobs=6, prefer="threads")(delayed(compute_mi)(i, j) for i, j in pairs))


# def es_generator(random, args):
#     # A list (not an array): the ES appends its 16 strategy parameters to it
#     return [random.uniform(-1, 1) for _ in range(16)]

def es_generator(random, args):
    # A list (not an array): the ES appends its n*n strategy parameters to it
    return [random.uniform(-1, 1) for _ in range(args["x"].shape[0] ** 2)]  


def es_evaluator(candidates, args):
    # The ES gives only the 16 variables of each candidate (inspyred removes the strategy parameters)
    return [mutual_information(np.reshape(c, (4, 4)) @ args["x"]) for c in candidates]


def run_es(random, x, fs=1000, generation_plot=False, Seeds=None, **kwargs):
    n = x.shape[0]
    algorithm = inspyred.ec.ES(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.analysis = inspyred.ec.analysis
    f = open("statistics.csv",'w')
    f.close()
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    # TROP LONG D'UTILISER LA MUTUAL INFO CASH PISTACHE COMME CA DONC POUR LE MOMENT JE METS LE MM EVALUATOR QUE POUR LE PSO
    # final_pop = algorithm.evolve(generator=es_generator, evaluator=es_evaluator, maximize=False, x=x, **kwargs)
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs, Seeds=Seeds,**kwargs)
    if(generation_plot==True):
        with open("statistics.csv", "r") as f:
            algorithm.analysis.generation_plot(f, errorbars=False)
    best = max(final_pop)                       # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n*n], (n, n)), best.fitness, kwargs["history"]


def run_dea(random, x, fs=1000, generation_plot=False,**kwargs):
    n=x.shape[0]
    algorithm = inspyred.ec.DEA(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.analysis = inspyred.ec.analysis
    algorithm.replacer = inspyred.ec.replacers.plus_replacement
    f = open("statistics.csv",'w')
    f.close()
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs, **kwargs)
    if(generation_plot==True):
        with open("statistics.csv", "r") as f:
            algorithm.analysis.generation_plot(f, errorbars=False)
    best = max(final_pop)                       # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n*n], (n, n)), best.fitness, kwargs["history"]


def run_ga(random, x, fs=1000, generation_plot=False,**kwargs):
    n = x.shape[0]
    algorithm = inspyred.ec.GA(random)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.analysis = inspyred.ec.analysis
    algorithm.replacer = inspyred.ec.replacers.plus_replacement
    algorithm.selector = inspyred.ec.selectors.truncation_selection
    algorithm.variator = [inspyred.ec.variators.blend_crossover, inspyred.ec.variators.gaussian_mutation]
    f = open("statistics.csv",'w')
    f.close()
    algorithm.observer = best_fitness_observer
    kwargs["history"] = []
    final_pop = algorithm.evolve(generator=es_generator, evaluator=evaluator, maximize=False, x=x, fs_x=fs, **kwargs)
    if(generation_plot==True):
        with open("statistics.csv", "r") as f:
            algorithm.analysis.generation_plot(f, errorbars=False)
    best = max(final_pop)                       # "plus" replacement: the population keeps the best ever found
    return np.reshape(best.candidate[:n * n], (n, n)), best.fitness, kwargs["history"]
    #return np.reshape(best.candidate[:16], (4, 4)), best.fitness, kwargs["history"]

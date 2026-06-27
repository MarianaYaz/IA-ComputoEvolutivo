import numpy as np
import random
import math


def sphere(x):
    return sum(xi**2 for xi in x)


def rastrigin(x):
    D = len(x)
    return 10 * D + sum(xi**2 - 10 * math.cos(2 * math.pi * xi) for xi in x)


def bits(lower, upper, precision=0.001):
    n = math.ceil((upper - lower) / precision)
    return math.ceil(math.log2(n + 1))


def decode_binary(chromosome, bounds, bits_per_var):
    D = len(bounds)
    x = []
    max_int = (2**bits_per_var) - 1
    for i in range(D):
        gene = chromosome[i * bits_per_var : (i + 1) * bits_per_var]
        decimal = int("".join(str(b) for b in gene), 2)
        lower, upper = bounds[i]
        val = lower + decimal * (upper - lower) / max_int
        x.append(val)
    return x


def sus_selection(population, fitnesses, n):
    avg_fit = sum(fitnesses) / len(fitnesses)
    ve = [f / avg_fit for f in fitnesses]
    ptr = random.uniform(0, 1)
    selected = []
    ac = 0
    for i, v in enumerate(ve):
        ac += v
        while ac > ptr:
            selected.append(population[i])
            ptr += 1
    return selected[:n]


def single_point_crossover(p1, p2, pc, chrom_length):
    if random.random() < pc:
        pt = random.randint(1, chrom_length - 1)
        c1 = p1[:pt] + p2[pt:]
        c2 = p2[:pt] + p1[pt:]
        return c1, c2
    return p1.copy(), p2.copy()


def rearrangement_mutation(cromosoma, pm):
    crom = cromosoma.copy()
    if random.random() < pm:
        pt1, pt2 = sorted(random.sample(range(len(crom)), 2))
        crom[pt1 : pt2 + 1] = crom[pt1 : pt2 + 1][::-1]
    return crom


def ga_binary(func, bounds, pop_size, generations, pc, pm):
    D = len(bounds)
    lower0, upper0 = bounds[0]
    bpv = bits(lower0, upper0)
    chrom_length = D * bpv

    pop = [np.random.randint(2, size=chrom_length).tolist() for _ in range(pop_size)]
    decoded = [decode_binary(ind, bounds, bpv) for ind in pop]
    objs = [func(x) for x in decoded]

    best_idx = int(np.argmin(objs))
    elite = pop[best_idx].copy()
    elite_val = objs[best_idx]
    elite_x = decoded[best_idx]

    historial = [elite_val]
    print(f"Gen 0")
    print(f"[{', '.join(f'{xi:.3f}' for xi in elite_x)}] f(x) = {elite_val:.6f}")

    for gen in range(1, generations + 1):
        fitnesses = [-obj for obj in objs]
        min_fit = min(fitnesses)
        corrector = abs(min_fit) * 2
        fitnesses = [f + corrector for f in fitnesses]

        selected = sus_selection(pop, fitnesses, pop_size)

        new_pop = []
        for i in range(0, pop_size - 1, 2):
            c1, c2 = single_point_crossover(
                selected[i], selected[i + 1], pc, chrom_length
            )
            new_pop.extend([c1, c2])
        if len(new_pop) < pop_size:
            new_pop.append(selected[-1].copy())
        new_pop = new_pop[:pop_size]

        new_pop = [rearrangement_mutation(ind, pm) for ind in new_pop]

        new_decoded = [decode_binary(ind, bounds, bpv) for ind in new_pop]
        new_objs = [func(x) for x in new_decoded]

        worst_idx = int(np.argmax(new_objs))
        new_pop[worst_idx] = elite.copy()
        new_objs[worst_idx] = elite_val
        new_decoded[worst_idx] = elite_x

        pop = new_pop
        decoded = new_decoded
        objs = new_objs

        best_idx = int(np.argmin(objs))
        if objs[best_idx] < elite_val:
            elite = pop[best_idx].copy()
            elite_val = objs[best_idx]
            elite_x = decoded[best_idx]

        historial.append(elite_val)

        print(f"Gen {gen}")
        print(f"[{', '.join(f'{xi:.3f}' for xi in elite_x)}] f(x) = {elite_val:.6f}")

    return elite_x, elite_val, historial


def deterministic_Tournament(pop, objs, n):
    selected = []
    selected_objs = []
    indices = list(range(len(pop)))

    for _ in range(n):
        i1, i2 = random.sample(indices, 2)
        ganador = i1 if objs[i1] <= objs[i2] else i2
        selected.append(pop[ganador].copy())
        selected_objs.append(objs[ganador])

    return selected, selected_objs


def blx_alpha_beta(p1, p2, f1, f2, bounds, alpha=0.75, beta=0.5):
    if f1 <= f2:
        best, worst = p1, p2
    else:
        best, worst = p2, p1

    c1, c2 = [], []

    for j in range(len(p1)):
        d = abs(best[j] - worst[j])

        if best[j] <= worst[j]:
            lo = best[j] - alpha * d
            hi = worst[j] + beta * d
        else:
            lo = worst[j] - beta * d
            hi = best[j] + alpha * d

        lo = max(lo, bounds[j][0])
        hi = min(hi, bounds[j][1])

        c1.append(random.uniform(lo, hi))
        c2.append(random.uniform(lo, hi))

    return c1, c2


def mutacion_uniforme(individuo, pm, bounds):
    ind = individuo.copy()

    if random.random() < pm:
        k = random.randint(0, len(ind) - 1)
        ind[k] = random.uniform(bounds[k][0], bounds[k][1])

    return ind


def ga_real(func, bounds, pop_size, generations, pc, pm, alpha=0.75, beta=0.5):
    D = len(bounds)

    pop = [
        [random.uniform(bounds[j][0], bounds[j][1]) for j in range(D)]
        for _ in range(pop_size)
    ]
    objs = [func(ind) for ind in pop]

    best_idx = int(np.argmin(objs))
    elite = pop[best_idx].copy()
    elite_val = objs[best_idx]

    historial = [elite_val]

    print(f"Gen 0")
    print(f"[{', '.join(f'{xi:.3f}' for xi in elite)}] f(x) = {elite_val:.6f}")

    for gen in range(1, generations + 1):
        selected, selected_objs = deterministic_Tournament(pop, objs, pop_size)

        new_pop = []
        for i in range(0, pop_size - 1, 2):
            if random.random() < pc:
                c1, c2 = blx_alpha_beta(
                    selected[i],
                    selected[i + 1],
                    selected_objs[i],
                    selected_objs[i + 1],
                    bounds,
                    alpha,
                    beta,
                )
            else:
                c1, c2 = selected[i].copy(), selected[i + 1].copy()
            new_pop.extend([c1, c2])
        if len(new_pop) < pop_size:
            new_pop.append(selected[-1].copy())
        new_pop = new_pop[:pop_size]

        new_pop = [mutacion_uniforme(ind, pm, bounds) for ind in new_pop]
        new_objs = [func(ind) for ind in new_pop]

        worst_idx = int(np.argmax(new_objs))
        new_pop[worst_idx] = elite.copy()
        new_objs[worst_idx] = elite_val

        pop = new_pop
        objs = new_objs

        best_idx = int(np.argmin(objs))
        if objs[best_idx] < elite_val:
            elite = pop[best_idx].copy()
            elite_val = objs[best_idx]

        historial.append(elite_val)

        print(f"Gen {gen}")
        print(f"[{', '.join(f'{xi:.3f}' for xi in elite)}] f(x) = {elite_val:.6f}")

    return elite, elite_val, historial


if __name__ == "__main__":
    prob = input("Problema (1: Sphere, 2: Rastrigin): ").strip()
    ag_type = input("AG (1: Binario, 2: Real): ").strip()
    pop_size = int(input("Tamaño de población: "))
    generations = int(input("Generaciones: "))
    pc = float(input("P. cruza: "))
    pm = float(input("P. mutación: "))
    seed = float(input("Semilla (ej. 0.23): "))

    random.seed(seed)
    np.random.seed(int(seed * 1e6) % (2**31))

    D = 10
    if prob == "1":
        func = sphere
        bounds = [(-10.0, 10.0)] * D
        prob_name = "Sphere"
    else:
        func = rastrigin
        bounds = [(-5.12, 5.12)] * D
        prob_name = "Rastrigin"

    print(f"\nProblema {prob} ({prob_name})")
    print(f"Tamaño de población: {pop_size}")
    print(f"Generaciones: {generations}")
    print(f"P. cruza: {pc}")
    print(f"P. mutación: {pm}")
    print(f"Semilla: {seed}\n")

    if ag_type == "1":
        x_final, f_final, historial = ga_binary(
            func, bounds, pop_size, generations, pc, pm
        )
    else:
        x_final, f_final, historial = ga_real(
            func, bounds, pop_size, generations, pc, pm
        )

    print("Resultado final")
    print(f"x = [{', '.join(f'{xi:.6f}' for xi in x_final)}]")
    print(f"f(x) = {f_final:.6f}")

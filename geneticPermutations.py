import random
import statistics
import matplotlib.pyplot as plt

NUM_RUNS = 30
POP_SIZE = 100
PC = 1.0
PM = 0.8
MAX_EVALS = 10000


def random_individual():
    rows = list(range(8))
    random.shuffle(rows)
    return rows


def attacks(ind):
    count = 0
    for i in range(8):
        for j in range(i + 1, 8):
            if ind[i] == ind[j]:
                count += 1
            if abs(ind[i] - ind[j]) == abs(i - j):
                count += 1
    return count


def display_board(ind):
    for row in range(8):
        print(" ".join("Q" if ind[col] == row else "." for col in range(8)))


def initialize_population():
    population = []
    for _ in range(POP_SIZE):
        ind = random_individual()
        population.append([ind, attacks(ind)])
    return population


def select_parents(population):
    parents_size = 2
    if parents_size % 2 != 0:
        parents_size += 1
    parents = []
    while len(parents) < parents_size:
        pos = random.sample(range(POP_SIZE), 5)
        two_best = sorted(pos, key=lambda p: population[p][1])[:2]
        for p in two_best:
            parents.append([population[p][0], population[p][1]])
    return parents[:parents_size]


def crossover(parents):
    descendants = []
    for i in range(0, len(parents), 2):
        if i + 1 >= len(parents):
            break
        p1, p2 = parents[i][0], parents[i + 1][0]
        if random.random() < PC:
            point = random.randint(1, 7)
            c1 = p1[:point] + [x for x in p2 if x not in p1[:point]]
            c2 = p2[:point] + [x for x in p1 if x not in p2[:point]]
            for v in range(8):
                if len(c1) < 8 and v not in c1:
                    c1.append(v)
                if len(c2) < 8 and v not in c2:
                    c2.append(v)
        descendants.extend([c1, c2])
    return descendants


def mutation(children):
    result = []
    for ind in children:
        new = ind[:]
        if random.random() < PM:
            i, j = random.sample(range(8), 2)
            new[i], new[j] = new[j], new[i]
        result.append(new)
    return result


def replace(population, children):
    both = population + children
    both.sort(key=lambda x: x[1])
    return both[:POP_SIZE]


def run_gen():
    population = initialize_population()
    num_evals = POP_SIZE
    record = []
    record_evals = []
    record_avg = []

    while num_evals < MAX_EVALS:
        parents = select_parents(population)
        desc = crossover(parents)
        desc = mutation(desc)
        descendants_evaluated = [[h, attacks(h)] for h in desc]
        population = replace(population, descendants_evaluated)
        num_evals += len(desc)
        best_apt = population[0][1]
        all_indiv = [ind[1] for ind in population]
        average_pob = sum(all_indiv) / len(all_indiv)
        record.append(best_apt)
        record_evals.append(num_evals)
        record_avg.append(average_pob)
        if best_apt == 0:
            return {
                "success": True,
                "evals": num_evals,
                "attacks": 0,
                "board": population[0][0],
                "record": record,
                "record_evals": record_evals,
                "record_avg": record_avg,
            }
    return {
        "success": False,
        "evals": num_evals,
        "attacks": population[0][1],
        "board": population[0][0],
        "record": record,
        "record_evals": record_evals,
        "record_avg": record_avg,
    }


def get_stats(data):
    if not data:
        print("No data available.")
        return
    n = len(data)
    data_sorted = sorted(data)

    low = data_sorted[0]
    high = data_sorted[n - 1]
    avg = sum(data) / n

    mid = n // 2
    if n % 2 == 0:
        median = (data_sorted[mid - 1] + data_sorted[mid]) / 2
    else:
        median = data_sorted[mid]

    variance = sum((x - avg) ** 2 for x in data) / n
    std_dev = variance**0.5

    print(f"--- Statistics ---")
    print(f"Best:   {low}")
    print(f"Worst:  {high}")
    print(f"Mean:   {avg:.2f}")
    print(f"Median: {median}")
    print(f"StdDev: {std_dev:.2f}")
    return low, high, avg, median, std_dev


def run_total_runs():
    results = []
    for z in range(NUM_RUNS):
        print(f"#{z + 1}.-", end=" ")
        r = run_gen()
        results.append(r)
        print(f" best attacks: {r['attacks']}")
    return results


def stats_total_runs(results):
    success = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print(f"\n--- GLOBAL STATISTICS ---")
    print(f"Total Runs:      {NUM_RUNS}")
    print(f"Successful:      {len(success)}")
    print(f"Failed:          {len(failed)}")

    if success:
        print("\n[Stats for Successful Runs - Evaluations]")
        evals_list = [r["evals"] for r in success]
        get_stats(evals_list)

        best_run = min(success, key=lambda r: r["evals"])
        print("\nBest board found in all runs:")
        display_board(best_run["board"])

    if failed:
        print("\n[Stats for Failed Runs - Remaining Attacks]")
        attacks_list = [r["attacks"] for r in failed]
        get_stats(attacks_list)


def plot_convergence(results, title):
    if not results:
        print("No results to plot")
        return

    results.sort(key=lambda r: r["evals"] if r["success"] else r["attacks"])
    mid_run = results[len(results) // 2]

    x = mid_run["record_evals"]
    y_best = mid_run["record"]
    y_avg = mid_run["record_avg"]

    plt.figure(figsize=(10, 5))

    plt.plot(x, y_best, "b-", label="Best Fitness")
    plt.plot(x, y_avg, "r--", label="Avg Fitness")

    plt.axhline(y=0, color="g", linestyle=":", label="Goal")

    plt.title(title)
    plt.xlabel("Evaluations")
    plt.ylabel("Attacks")
    plt.legend()
    plt.grid(True)

    plt.show()


def main():
    results = run_total_runs()
    success = [r for r in results if r["success"]]
    no_success = [r for r in results if not r["success"]]
    stats_total_runs(results)
    plot_convergence(success, "Algorithm 2 successful runs")
    plot_convergence(no_success, "Algorithm 2 unsuccessful runs")


if __name__ == "__main__":
    main()

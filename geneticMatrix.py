import random
import matplotlib.pyplot as plt

NUM_RUNS = 30
POP_SIZE = 100
CROSSOVER_PROBABILITY = 0.9
MUTATION_PROBABILITY = 0.1
SELECTION_RATE = 0.4
MAX_EVALS = 10000


def random_individual():
    matrix = [[0] * 8 for _ in range(8)]
    position = random.sample(range(64), 8)
    for pos in position:
        row = pos // 8
        col = pos % 8
        matrix[row][col] = 1

    return matrix


def num_attacks(ind):
    queens = []
    for f in range(8):
        for c in range(8):
            if ind[f][c] == 1:
                queens.append((f, c))
    attacks = 0
    for i in range(len(queens)):
        for j in range(i + 1, len(queens)):
            r1 = queens[i]
            r2 = queens[j]
            if r1[0] == r2[0] or r1[1] == r2[1]:
                attacks += 1
            if abs(r1[0] - r2[0]) == abs(r1[1] - r2[1]):
                attacks += 1
    return attacks


def display_board(ind):
    for row in ind:
        print(" ".join("Q" if cell == 1 else "." for cell in row))


def initialize_population():
    population = []
    for _ in range(POP_SIZE):
        ind = random_individual()
        apt = num_attacks(ind)
        population.append([ind, apt])
    return population


def mutation(descendants):
    result = []
    for ind in descendants:
        new_individual = [row[:] for row in ind]
        if random.random() < MUTATION_PROBABILITY:
            queens = []
            for row in range(8):
                for col in range(8):
                    if new_individual[row][col] == 1:
                        queens.append((row, col))

            remove_row, remove_col = random.choice(queens)
            new_individual[remove_row][remove_col] = 0

            while True:
                new_row = random.randint(0, 7)
                new_col = random.randint(0, 7)
                if new_individual[new_row][new_col] == 0:
                    new_individual[new_row][new_col] = 1
                    break

        result.append(new_individual)
    return result


def select_parents(population):
    num_parents = int(SELECTION_RATE * POP_SIZE)
    parents = []
    # Si no es par, agregar otro
    if num_parents % 2 != 0:
        num_parents += 1
    for _ in range(num_parents):
        sample = random.sample(population, 3)
        sample.sort(key=lambda x: x[1])
        parents.append(sample[0])
    return parents


def crossover(parents):
    descendants = []
    for i in range(0, len(parents), 2):
        p1, p2 = parents[i][0], parents[i + 1][0]
        if random.random() < CROSSOVER_PROBABILITY:
            child = [[0] * 8 for _ in range(8)]
            for col in range(8):
                if col % 2 == 0:
                    for row in range(8):
                        child[row][col] = p1[row][col]
                else:
                    for row in range(8):
                        child[row][col] = p2[row][col]
            child = fix_board(child)
        else:
            choose_parent = random.choice([p1, p2])
            child = [row[:] for row in choose_parent]
        descendants.append(child)
    return descendants


def fix_board(ind):
    queens = []
    for row in range(8):
        for col in range(8):
            if ind[row][col] == 1:
                queens.append((row, col))
    while len(queens) > 8:
        erase = random.choice(queens)
        ind[erase[0]][erase[1]] = 0
        queens.remove(erase)
    while len(queens) < 8:
        row = random.randint(0, 7)
        col = random.randint(0, 7)
        if ind[row][col] == 0:
            ind[row][col] = 1
            queens.append((row, col))
    return ind


def replace(population, descendants):
    combined = population + descendants
    combined.sort(key=lambda x: x[1])
    return combined[:POP_SIZE]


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
        descendants_evaluated = [[h, num_attacks(h)] for h in desc]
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
    plot_convergence(success, "Algorithm 1 successful runs")
    plot_convergence(no_success, "Algorithm 1 unsuccessful runs")


if __name__ == "__main__":
    main()

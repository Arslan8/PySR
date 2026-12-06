"""A single-task run. Inspect run_directory/model.json for the full trial history."""

import numpy as np

from pysr.recursive import RecursivePySRRegressor


def main():
    X = np.random.default_rng(0).uniform(-1.5, 1.5, (360, 3))
    a, b = X[:, 0], X[:, 1]
    y = ((a * a + a) ** 2 + (b * b + b) ** 2) ** 2
    model = RecursivePySRRegressor(
        base_operators={2: ["+", "-", "*"]},
        rounds=5,
        total_search_budget=60,
        random_state=0,
    )
    model.fit(X[:200], y[:200], validation_data=(X[200:280], y[200:280]))
    model.save("run_directory")
    restored = RecursivePySRRegressor.load("run_directory")
    print("Selected expression", restored.export_model())
    print("Expanded expression", restored.export_model(expand_operators=True))
    print("Test MSE", np.mean((restored.predict(X[280:]) - y[280:]) ** 2))
    for event in restored.discovery_history_:
        used = {
            k
            for row in event["candidates"]
            if not row["supplied_guess"]
            for k in row["used"]
        }
        print(
            "Round",
            event["round"],
            "operators in non-seed search results",
            sorted(used),
        )


if __name__ == "__main__":
    main()

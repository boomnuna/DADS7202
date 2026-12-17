"""Demonstrate ADWIN concept drift detection on a synthetic time series.

Install dependencies:
    pip install river numpy matplotlib

Run:
    python adwin_concept_drift.py
"""

import numpy as np
import matplotlib.pyplot as plt
from river import drift


def main():
    rng = np.random.default_rng(42)
    before = rng.normal(loc=10, scale=1, size=500)
    after = rng.normal(loc=15, scale=1, size=500)
    data = np.concatenate([before, after])

    detector = drift.ADWIN(delta=0.002)
    drift_points = []
    window_sizes = []
    estimated_means = []

    for index, value in enumerate(data):
        detector.update(float(value))
        window_sizes.append(detector.width)
        estimated_means.append(detector.estimation)
        if detector.drift_detected:
            drift_points.append(index)
            print(f"ADWIN detected drift at index {index}")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(data, label="Observed time series", alpha=0.7)
    axes[0].axvline(500, color="green", linestyle="--", label="Actual change")
    for n, point in enumerate(drift_points):
        axes[0].axvline(point, color="red", linestyle="--",
                        label="ADWIN detection" if n == 0 else None)
    axes[0].set(title="ADWIN Concept Drift Detection", ylabel="Value")
    axes[0].legend()

    axes[1].plot(window_sizes, color="purple")
    axes[1].set(title="Adaptive Window Size", ylabel="Window size")

    axes[2].plot(estimated_means, label="ADWIN estimated mean")
    axes[2].axvline(500, color="green", linestyle="--", label="Actual change")
    axes[2].set(title="ADWIN Estimated Mean", xlabel="Time step", ylabel="Mean")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig("adwin_detection.png", dpi=150)
    print("Detected drift points:", drift_points)
    print("Saved plot to adwin_detection.png")
    plt.show()


if __name__ == "__main__":
    main()

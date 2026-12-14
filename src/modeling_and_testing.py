
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import binomtest, t, ttest_1samp


def prepare_modeling_data(data):
    result = data.copy()

    temporal_columns = [
        "arousal",
        "rms_energy",
        "spectral_flux",
        "spectral_centroid",
    ]

    for column in temporal_columns:
        result[f"delta_{column}"] = (
            result.groupby("track_id")[column].diff()
        )

    delta_columns = [
        "delta_arousal",
        "delta_rms_energy",
        "delta_spectral_flux",
        "delta_spectral_centroid",
    ]

    return (
        result
        .dropna(subset=delta_columns)
        .reset_index(drop=True)
    )


def inspect_group_folds(
    data,
    baseline_features,
    target,
    n_splits,
    random_state,
):
    group_cv = GroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    X = data[baseline_features]
    y = data[target]
    groups = data["track_id"]

    rows = []

    for fold, (train_idx, test_idx) in enumerate(
        group_cv.split(X, y, groups),
        start=1,
    ):
        train_tracks = set(groups.iloc[train_idx])
        test_tracks = set(groups.iloc[test_idx])

        rows.append({
            "fold": fold,
            "train_rows": len(train_idx),
            "test_rows": len(test_idx),
            "train_tracks": len(train_tracks),
            "test_tracks": len(test_tracks),
            "track_overlap": len(train_tracks & test_tracks),
        })

    return pd.DataFrame(rows)


def evaluate_models(
    data,
    baseline_features,
    extended_features,
    target,
    n_splits,
    random_state,
):
    group_cv = GroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    X_baseline = data[baseline_features]
    X_extended = data[extended_features]
    y = data[target]
    groups = data["track_id"]

    baseline_model = make_pipeline(
        StandardScaler(),
        LinearRegression(),
    )

    extended_model = make_pipeline(
        StandardScaler(),
        LinearRegression(),
    )

    results = []

    for fold, (train_idx, test_idx) in enumerate(
        group_cv.split(X_baseline, y, groups),
        start=1,
    ):
        baseline_model.fit(
            X_baseline.iloc[train_idx],
            y.iloc[train_idx],
        )

        extended_model.fit(
            X_extended.iloc[train_idx],
            y.iloc[train_idx],
        )

        baseline_predictions = baseline_model.predict(
            X_baseline.iloc[test_idx]
        )

        extended_predictions = extended_model.predict(
            X_extended.iloc[test_idx]
        )

        test_results = pd.DataFrame({
            "track_id": groups.iloc[test_idx].to_numpy(),
            "actual": y.iloc[test_idx].to_numpy(),
            "baseline_prediction": baseline_predictions,
            "extended_prediction": extended_predictions,
        })

        for track_id, track in test_results.groupby("track_id"):
            results.append({
                "fold": fold,
                "track_id": track_id,
                "baseline_mae": mean_absolute_error(
                    track["actual"],
                    track["baseline_prediction"],
                ),
                "extended_mae": mean_absolute_error(
                    track["actual"],
                    track["extended_prediction"],
                ),
            })

    results = pd.DataFrame(results)

    results["mae_difference"] = (
        results["baseline_mae"]
        - results["extended_mae"]
    )

    return results


def validate_model_results(results, name):
    print()
    print(f"=== {name} MODEL RESULTS ===")
    print("Rows:", len(results))
    print("Unique tracks:", results["track_id"].nunique())
    print(
        "Duplicate tracks:",
        results["track_id"].duplicated().sum(),
    )
    print()


def readable_model_comparison(results, dataset_name):
    baseline_mean = results["baseline_mae"].mean()
    extended_mean = results["extended_mae"].mean()

    difference = baseline_mean - extended_mean
    relative_improvement = difference / baseline_mean * 100

    extended_wins = (results["mae_difference"] > 0).sum()
    baseline_wins = (results["mae_difference"] < 0).sum()
    total_tracks = len(results)

    return {
        "dataset": dataset_name,
        "baseline_mean_mae": baseline_mean,
        "extended_mean_mae": extended_mean,
        "difference": difference,
        "relative_improvement_%": relative_improvement,
        "extended_better": extended_wins,
        "baseline_better": baseline_wins,
        "extended_better_%": extended_wins / total_tracks * 100,
    }


def plot_paired_differences(deam_results, pmemo_results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(
        deam_results["mae_difference"],
        bins=50,
    )
    axes[0].axvline(0)
    axes[0].set_title("DEAM Paired MAE Differences")
    axes[0].set_xlabel("Baseline MAE - Extended MAE")
    axes[0].set_ylabel("Tracks")

    axes[1].hist(
        pmemo_results["mae_difference"],
        bins=50,
    )
    axes[1].axvline(0)
    axes[1].set_title("PMEmo Paired MAE Differences")
    axes[1].set_xlabel("Baseline MAE - Extended MAE")
    axes[1].set_ylabel("Tracks")

    plt.tight_layout()
    plt.show()


def readable_difference_summary(results):
    differences = results["mae_difference"] * 1_000_000

    return pd.Series({
        "Mean difference": differences.mean(),
        "Median difference": differences.median(),
        "Standard deviation": differences.std(),
        "25th percentile": differences.quantile(0.25),
        "75th percentile": differences.quantile(0.75),
        "Minimum": differences.min(),
        "Maximum": differences.max(),
        "Skewness": results["mae_difference"].skew(),
    })


def run_hypothesis_tests(results, dataset_name):
    differences = results["mae_difference"]

    t_test = ttest_1samp(
        differences,
        popmean=0,
        alternative="greater",
    )

    nonzero_differences = differences[differences != 0]

    extended_wins = (nonzero_differences > 0).sum()
    total_nonzero = len(nonzero_differences)

    sign_test = binomtest(
        k=extended_wins,
        n=total_nonzero,
        p=0.5,
        alternative="greater",
    )

    return {
        "Dataset": dataset_name,
        "Mean difference × 10⁶": differences.mean() * 1_000_000,
        "t statistic": t_test.statistic,
        "t-test p-value": t_test.pvalue,
        "Extended wins": extended_wins,
        "Tracks tested": total_nonzero,
        "Extended win %": extended_wins / total_nonzero * 100,
        "Sign-test p-value": sign_test.pvalue,
    }


def apply_target_lag(data, lag_steps):
    result = data.copy()

    result["target_delta_arousal"] = (
        result.groupby("track_id")["delta_arousal"]
        .shift(-lag_steps)
    )

    return (
        result
        .dropna(subset=["target_delta_arousal"])
        .reset_index(drop=True)
    )


def uncertainty_summary(
    results,
    dataset_name,
    confidence_level,
):
    differences = results["mae_difference"]

    n = len(differences)
    mean_difference = differences.mean()
    sd_difference = differences.std(ddof=1)
    standard_error = sd_difference / (n ** 0.5)

    critical_value = t.ppf(
        (1 + confidence_level) / 2,
        df=n - 1,
    )

    ci_lower = mean_difference - critical_value * standard_error
    ci_upper = mean_difference + critical_value * standard_error

    cohen_dz = mean_difference / sd_difference

    return {
        "Dataset": dataset_name,
        "Tracks": n,
        "Mean difference × 10⁶": mean_difference * 1_000_000,
        "95% CI lower × 10⁶": ci_lower * 1_000_000,
        "95% CI upper × 10⁶": ci_upper * 1_000_000,
        "Cohen's dz": cohen_dz,
    }



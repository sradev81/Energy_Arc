
import matplotlib.pyplot as plt
import pandas as pd


def summarize_dataset(name, data):
    print(f"=== {name} ===")
    print("Shape:", data.shape)
    print("Tracks:", data["track_id"].nunique())
    print(
        "Time range:",
        data["frame_time"].min(),
        "to",
        data["frame_time"].max(),
    )
    print("Duplicate track/time pairs:",
          data.duplicated(["track_id", "frame_time"]).sum())
    print("Missing values:")
    print(data.isna().sum())
    print()


def track_summary(data):
    return (
        data.groupby("track_id")
        .agg(
            frames=("frame_time", "size"),
            start_time=("frame_time", "min"),
            end_time=("frame_time", "max"),
        )
        .assign(
            duration=lambda x: x["end_time"] - x["start_time"]
        )
    )


def inspect_time_steps(data, name):
    time_steps = (
        data
        .sort_values(["track_id", "frame_time"])
        .groupby("track_id")["frame_time"]
        .diff()
        .dropna()
    )

    print(f"=== {name} TIME STEPS ===")
    print(time_steps.value_counts().sort_index())
    print()


def add_temporal_changes(data):
    result = data.copy()

    delta_columns = [
        "arousal",
        "rms_energy",
        "spectral_flux",
        "spectral_centroid",
    ]

    for column in delta_columns:
        result[f"delta_{column}"] = (
            result.groupby("track_id")[column].diff()
        )

    return result


def plot_change_distributions(data, columns, title):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    for ax, column in zip(axes.flat, columns):
        lower = data[column].quantile(0.01)
        upper = data[column].quantile(0.99)

        ax.hist(
            data[column],
            bins=50,
            range=(lower, upper),
        )

        ax.set_title(
            column.replace("delta_", "").replace("_", " ").title()
        )
        ax.set_xlabel("Change over 0.5 seconds")
        ax.set_ylabel("Count")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def change_direction_summary(data, columns):
    rows = []

    for column in columns:
        values = data[column]

        rows.append({
            "variable": column,
            "decrease": (values < 0).mean(),
            "unchanged": (values == 0).mean(),
            "increase": (values > 0).mean(),
        })

    return pd.DataFrame(rows)


def temporal_correlations(data):
    columns = [
        "delta_arousal",
        "delta_rms_energy",
        "delta_spectral_flux",
        "delta_spectral_centroid",
    ]

    return data[columns].corr(method="spearman")


def target_correlations(data, baseline_features, change_features):
    predictors = baseline_features + change_features

    correlations = (
        data[predictors + ["delta_arousal"]]
        .corr(method="spearman")["delta_arousal"]
        .drop("delta_arousal")
        .rename("spearman_rho")
        .to_frame()
    )

    correlations["feature_group"] = [
        "state" if feature in baseline_features else "change"
        for feature in correlations.index
    ]

    return correlations


def representative_track_id(data):
    frame_counts = data.groupby("track_id").size()
    median_frames = frame_counts.median()

    return (frame_counts - median_frames).abs().idxmin()


def plot_track_over_time(data, track_id, title):
    track = (
        data[data["track_id"] == track_id]
        .sort_values("frame_time")
    )

    columns = [
        "arousal",
        "rms_energy",
        "spectral_flux",
        "spectral_centroid",
    ]

    labels = [
        "Arousal",
        "RMS Energy",
        "Spectral Flux",
        "Spectral Centroid",
    ]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(11, 8),
        sharex=True,
    )

    for ax, column, label in zip(axes, columns, labels):
        ax.plot(track["frame_time"], track[column])
        ax.set_ylabel(label)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(f"{title} — Track {track_id}")
    plt.tight_layout()
    plt.show()
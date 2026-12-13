
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


def inspect_directory(root_dir: Path, sample_size: int = 5):
    for directory in sorted(
        path for path in root_dir.rglob("*")
        if path.is_dir()
    ):
        relative_dir = directory.relative_to(root_dir)

        files = sorted(
            path.name
            for path in directory.iterdir()
            if path.is_file()
        )

        if not files:
            continue

        print(f"\n{relative_dir}/")
        print(f"Files: {len(files)}")

        if len(files) <= sample_size * 2:
            for file in files:
                print(f"  {file}")
        else:
            for file in files[:sample_size]:
                print(f"  {file}")

            print("  ...")

            for file in files[-sample_size:]:
                print(f"  {file}")


def load_primary_data(deam_dir, pmemo_dir):
    deam_arousal_path = (
        deam_dir
        / "DEAM_Annotations"
        / "annotations"
        / "annotations averaged per song"
        / "dynamic (per second annotations)"
        / "arousal.csv"
    )

    deam_features_dir = deam_dir / "features"
    deam_feature_path = sorted(deam_features_dir.glob("*.csv"))[0]

    pmemo_annotations_path = (
        pmemo_dir
        / "annotations"
        / "dynamic_annotations.csv"
    )

    pmemo_features_path = (
        pmemo_dir
        / "features"
        / "dynamic_features.csv"
    )


    return SimpleNamespace(
        deam_arousal=pd.read_csv(deam_arousal_path),
        deam_feature_sample=pd.read_csv(
            deam_feature_path,
            sep=";",
        ),
        pmemo_annotations=pd.read_csv(pmemo_annotations_path),
        pmemo_features_sample=pd.read_csv(
            pmemo_features_path,
            nrows=5,
        ),
        deam_feature_path=deam_feature_path,
        pmemo_features_path=pmemo_features_path,
)


def inspect_feature_names(deam_sample, pmemo_sample):
    feature_terms = {
        "RMS energy": "RMS",
        "Spectral flux": "spectralFlux",
        "Spectral centroid": "spectralCentroid",
    }

    for feature_name, term in feature_terms.items():
        print(f"\n=== {feature_name} ===")

        deam_matches = [
            column for column in deam_sample.columns
            if term.lower() in column.lower()
        ]

        pmemo_matches = [
            column for column in pmemo_sample.columns
            if term.lower() in column.lower()
        ]

        print("DEAM:")
        for column in deam_matches:
            print(" ", column)

        print("PMEmo:")
        for column in pmemo_matches:
            print(" ", column)


def validate_feature_table(name, df):
    print(f"=== {name} ===")
    print("Rows:", len(df))
    print("Tracks:", df["track_id"].nunique())
    print(
        "Frame time:",
        df["frame_time"].min(),
        "to",
        df["frame_time"].max()
    )

    duplicates = df.duplicated(
        subset=["track_id", "frame_time"]
    ).sum()

    print("Duplicate track/time pairs:", duplicates)
    print("\nMissing values:")
    print(df.isna().sum())
    print()


def validate_annotation_table(name, df):
    print(f"=== {name} ===")
    print("Rows:", len(df))
    print("Tracks:", df["track_id"].nunique())
    print(
        "Frame time:",
        df["frame_time"].min(),
        "to",
        df["frame_time"].max()
    )

    duplicates = df.duplicated(
        subset=["track_id", "frame_time"]
    ).sum()

    print("Duplicate track/time pairs:", duplicates)

    print("\nMissing values:")
    print(df.isna().sum())
    print()


def find_primary_feature_columns(columns):
    feature_terms = {
        "rms_energy": "RMSenergy",
        "spectral_flux": "spectralFlux",
        "spectral_centroid": "spectralCentroid",
    }

    selected = {}

    for feature_name, term in feature_terms.items():
        matches = [
            column
            for column in columns
            if term.lower() in column.lower()
            and "_de_" not in column.lower()
            and "std" not in column.lower()
            and (
                column.endswith("_mean")
                or column.endswith("_amean")
            )
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one column for {feature_name}, "
                f"found: {matches}"
            )

        selected[feature_name] = matches[0]

    return selected

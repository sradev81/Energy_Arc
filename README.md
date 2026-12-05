# Energy Arc

## Temporal Acoustic Change and Perceived Musical Energy

**Energy Arc** investigates whether temporal changes in acoustic characteristics provide useful information about changes in perceived musical arousal beyond the information contained in the current acoustic state alone.

The project analyses two independent music-emotion datasets and focuses on the temporal relationship between perceived arousal and three acoustic characteristics: RMS energy, spectral flux and spectral centroid.

## Research Question

**Does the direction of change in acoustic characteristics add information about changes in perceived arousal beyond the acoustic values themselves?**

The analysis compares acoustic **state** with acoustic **change** over consecutive 0.5-second observations.

DEAM is used as the primary dataset, while PMEmo is analysed independently as a replication dataset.

## Data Sources

### DEAM

The [Database for Emotional Analysis in Music (DEAM)](https://cvml.unige.ch/databases/DEAM/) provides dynamic emotion annotations and pre-computed acoustic features.

The dataset contains 1,744 excerpts and 58 full-length songs. Dynamic annotations are sampled at 2 Hz.

### PMEmo

The [PMEmo dataset](https://github.com/HuiZhangDB/PMEmo) provides dynamic emotion annotations, acoustic features and additional information for popular music.

For this project, the dynamic arousal annotations and corresponding acoustic features are used.

Full academic references are provided in `References.ipynb`.

## Methodology

The analysis focuses on three acoustic characteristics:

- RMS energy
- Spectral flux
- Spectral centroid

Both their current values and their changes between consecutive observations are examined.

The prepared datasets use a common analytical structure containing track ID, time, perceived arousal and the three acoustic characteristics. Temporal differences are calculated independently within each track.

The primary analysis compares:

- a **baseline approach** using the current acoustic state;
- an **extended approach** adding temporal acoustic changes.

The target is the change in perceived arousal.

Train/test separation is performed at the **track level** rather than by randomly splitting individual frames. This prevents neighbouring observations from the same recording from appearing in both training and test data.

DEAM and PMEmo are analysed separately because their annotation scales, distributions and dataset structures differ.

## Repository Structure

```text
Energy_Arc/
│
├── 01_introduction.ipynb
├── 02_data_preparation.ipynb
├── 03_exploratory_analysis.ipynb
├── 04_conclusions.ipynb
├── References.ipynb
├── README.md
│
└── data/
    ├── raw/
    │   ├── deam/
    │   └── pmemo/
    │
    └── processed/
```

### Notebooks

- **`01_introduction.ipynb`** — research problem, hypotheses, scope and evaluation strategy.
- **`02_data_preparation.ipynb`** — source inspection, validation, cleaning and temporal alignment.
- **`03_exploratory_analysis.ipynb`** — descriptive analysis, temporal behaviour, feature engineering and analytical comparisons.
- **`04_conclusions.ipynb`** — final results, interpretation, limitations and conclusions.
- **`References.ipynb`** — scientific publications and dataset documentation used in the project.

## Data Setup

The original datasets are not stored in this repository.

Place the downloaded data in the following structure:

```text
data/raw/deam/DEAM_Annotations/
data/raw/deam/features/

data/raw/pmemo/PMEmo2019/
```

The raw data remain unchanged.

Running `02_data_preparation.ipynb` validates and prepares both sources and creates the derived datasets used by the later analysis in:

```text
data/processed/
```

Both `data/raw/` and `data/processed/` are excluded from Git.

## Running the Project

The notebooks are intended to be executed in order:

```text
01_introduction.ipynb
02_data_preparation.ipynb
03_exploratory_analysis.ipynb
04_conclusions.ipynb
```

The project uses Python and Jupyter. The analysis currently relies primarily on:

- pandas
- NumPy
- Matplotlib

Additional scientific Python libraries used for modelling and statistical analysis are imported in the relevant notebooks.
# Energy Arc

## Temporal Acoustic Change and Perceived Musical Energy

**Energy Arc** investigate does temporal changes in acoustic characteristics provide useful information about changes in perceived musical arousal beyond the information contained in the current acoustic state alone.

The project analyses two independent music-emotion datasets and focuses on three acoustic characteristics:

- RMS energy
- Spectral flux
- Spectral centroid

## Research Question

**Does the direction of change in acoustic characteristics add information about changes in perceived arousal beyond the acoustic values themselves?**

The analysis compares the current acoustic **state** with first-order acoustic **change** over consecutive 0.5-second observations.

DEAM is used as the primary dataset, while PMEmo is analysed independently as a second dataset.

## Data Sources

### DEAM

The [Database for Emotional Analysis in Music (DEAM)](https://cvml.unige.ch/databases/DEAM/) provides dynamic emotion annotations and precomputed acoustic features.

The dataset contains 1,744 excerpts and 58 full-length songs. Dynamic annotations are sampled at 2 Hz.

### PMEmo

The [PMEmo dataset](https://github.com/HuiZhangDB/PMEmo) provides dynamic emotion annotations and acoustic features for popular music.

The updated 2019 version is used in this project. Dynamic annotations are available for 767 tracks in the downloaded data.

Full academic references and dataset documentation are provided in `References.ipynb`.

## Methodology

Temporal differences are calculated independently within each track.

Two versions of the same linear regression model are compared:

- **Baseline:** RMS energy, spectral flux and spectral centroid
- **Extended:** the same acoustic state plus their first-order temporal changes

The target is the change in perceived arousal.

Predictors are scaled using only the training data in each fold. Five-fold `GroupKFold` cross-validation is performed using `track_id`, so observations from the same track never appear in both training and test data.

Performance is evaluated using track-level mean absolute error (MAE), giving each track equal weight in the final comparison.

Because continuous emotion annotation may contain a reaction delay, the main analysis also uses a fixed **3-second target lag** based on previously published methodology. The zero-lag result is retained as an initial diagnostic comparison.

DEAM and PMEmo are analysed separately because their annotation scales, distributions and dataset structures differ.

## Main Result

The analysis doesn't provide evidence, that adding first-order temporal changes in RMS energy, spectral flux and spectral centroid improves prediction of perceived arousal change beyond the current acoustic state.

The same overall conclusion appears in both datasets and remains unchanged after applying the 3-second reaction-time adjustment.

In DEAM, the extended model performs slightly worse on average, although the effect is small. In PMEmo, the difference between the models remains very close to zero.

## Repository Structure

```text
Energy_Arc/
│
├── 01_introduction.ipynb
├── 02_data_preparation.ipynb
├── 03_exploratory_analysis.ipynb
├── 04_modeling_and_testing.ipynb
├── 05_conclusions.ipynb
├── References.ipynb
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── exploratory_analysis.py
│   ├── modeling_and_testing.py
│   └── notebook_style.py
│
└── data/
    ├── raw/
    │   ├── deam/
    │   └── pmemo/
    │
    └── processed/
```

### Notebooks

- **`01_introduction.ipynb`** — research question, hypotheses, scope and methodology
- **`02_data_preparation.ipynb`** — source inspection, validation, cleaning and temporal alignment
- **`03_exploratory_analysis.ipynb`** — distributions, temporal behaviour and exploratory relationships
- **`04_modeling_and_testing.ipynb`** — model evaluation, reaction-time adjustment and hypothesis testing
- **`05_conclusions.ipynb`** — final interpretation, limitations and conclusions
- **`References.ipynb`** — scientific publications, dataset sources and software references

Reusable analysis functions are stored in `src/`.

## Data Setup

The original datasets are not stored in this repository.

Place the downloaded data in the following structure:

```text
data/raw/deam/DEAM_Annotations/
data/raw/deam/features/

data/raw/pmemo/PMEmo2019/
```

The raw data remain unchanged.

Running `02_data_preparation.ipynb` validates and prepares both datasets and creates the derived files used by the later notebooks in:

```text
data/processed/
```

Both `data/raw/` and `data/processed/` are excluded from Git.

## Running the Project

Run the notebooks in this order:

```text
01_introduction.ipynb
02_data_preparation.ipynb
03_exploratory_analysis.ipynb
04_modeling_and_testing.ipynb
05_conclusions.ipynb
```

`References.ipynb` contains the supporting publications and dataset documentation.

## Software

The project uses Python and Jupyter with:

- pandas
- Matplotlib
- scikit-learn
- SciPy
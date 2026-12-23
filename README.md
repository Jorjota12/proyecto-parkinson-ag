# Acoustic Feature Selection with Genetic Algorithms for Parkinson's Disease Detection from Voice

Final Machine Learning Project (BSc in Mathematical Engineering, Universidad Francisco de Vitoria). Author: Jorge Simón Gutiérrez.

## Data
*Parkinson's Disease Classification* dataset (UCI Machine Learning Repository, ID 470, CC BY 4.0 license).
Sakar, C., Serbes, G., Gunduz, A., Nizam, H., & Sakar, B. (2018). https://doi.org/10.24432/C5MS4X

## Project Structure
- `data/`: raw CSV dataset
- `results/`: summary tables. `results/original/` and `results/mejorada/` store per-seed outputs (final test results and selected features) for both versions of the algorithm
- `figures/`: report figures
- `src/utils.py`: data loading, subject-level splitting, and evaluation metrics
- `src/01_eda.py`: exploratory data analysis (outputs figures to `figures/` and summaries to `results/`)
- `src/02_baseline.py`: Logistic Regression baseline using all 752 features
- `src/03_ga.py`: genetic algorithm (DEAP) benchmarked against PCA, mutual information, random selection, and the full feature set. Takes the random seed as an argument
- `src/04_resumen.py`: mean and standard deviation of results across multiple seeds, plus feature selection stability
- `src/05_diagnostico.py`: comparison between internal validation and final test performance (selection overfitting diagnosis)
- `src/06_analisis_extra.py`: stability vs. simulated random selection, selected feature families, and Figures 5 and 6
- `src/07_ga_mejorado.py`: enhanced (exploratory) version of the genetic algorithm. Takes the random seed as an argument (~4–5 minutes per seed)
- `src/08_resumen_mejorado.py`: summary of the enhanced version across the 5 seeds
- `src/09_figuras_mejorado.py`: Figures 7 and 8 (version comparison and MCC by split)

## How to Run
```bash
pip install -r requirements.txt
python src/01_eda.py
python src/02_baseline.py
for s in 42 1 2 3 4; do python src/03_ga.py $s; done
python src/04_resumen.py
python src/05_diagnostico.py
python src/06_analisis_extra.py
for s in 42 1 2 3 4; do python src/07_ga_mejorado.py $s; done
python src/08_resumen_mejorado.py
python src/09_figuras_mejorado.py
```
Scripts can be run from any directory. Each seed changes both the subject-level train/test split and the genetic algorithm run. `02_baseline.py` uses seed 42.

## Key Methodological Decisions
- Data is always split **by subject** (each patient has 3 voice recordings) to prevent data leakage.
- Feature scaling is performed strictly inside each validation fold to avoid information leakage.
- Evaluation metrics: MCC (ranging from -1 to 1), balanced accuracy, F1, and AUC, chosen to account for class imbalance between healthy and Parkinson's subjects.

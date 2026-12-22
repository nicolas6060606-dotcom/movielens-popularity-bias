# Beyond Popularity

**Balancing Accuracy and Diversity in Movie Recommendation Systems**

This undergraduate project studies the retrieval and simulated exposure of movies in an offline MovieLens experiment. It compares a seeded random baseline, a ranking by training rating counts, item-based collaborative filtering, and a popularity-penalized rerank. [Explore the interactive study](https://nicolas6060606-dotcom.github.io/movielens-popularity-bias/) · [Run the notebook](analysis.ipynb) · [Inspect the results](results/)

## Results

**Per-user offline retrospective comparison at K=10.** The 588 eligible users share a 6,894-movie training catalog and contribute 5,880 positions per method. A positive label is a held-out rating of at least 4 stars. Each user's own history is chronological. The pooled training data can include other users' later ratings, which can add movies to the candidate catalog, inflate or change popularity counts, and change item-to-item co-like similarities. The estimates apply to this retrospective protocol. They do not estimate strictly future recommendation performance.

| Method | Precision | Recall | NDCG | Coverage | Long-tail share | Top 1% share | Exposure Gini |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.0012 | 0.0003 | 0.0012 | 57.22% | 81.63% | 0.70% | 0.5601 |
| Most Popular | 0.0544 | 0.0454 | 0.0722 | 1.35% | 0.00% | 99.40% | 0.9969 |
| Item CF | 0.0799 | 0.0705 | 0.1002 | 11.17% | 3.35% | 65.29% | 0.9762 |
| Popularity Rerank (λ=0.50) | 0.0752 | 0.0659 | 0.0946 | 6.37% | 16.41% | 54.51% | 0.9861 |

The independent review found that **20,138 of 20,191** test rows (99.74%) occur at or before the last pooled training rating. Across **2,879** test rows, the rated movie's first training record is at or after the target time. This includes **1,289 of 8,547** eligible 4+ star positives (15.08%) from 260 users. The dates measure when titles were first seen in the training data. Release dates and real-world availability require other records. [Independent review, §2](#research-process) · [Recomputed timeline audit](results/review_timeline.csv)

**Why the long tail gained positions.** At λ=0.50, NDCG fell by 0.00553 versus Item CF (paired percentile 95% interval [−0.01049, −0.00116]). Long-tail positions rose by 13.06 percentage points ([+10.73, +15.48] pp), from **197 to 965**, while distinct long-tail titles fell from **168 to 65** and all distinct titles from **770 to 439**. Five long-tail films took **497 of 965** positions, all with one training rating each. **910 of 965** tail positions (94.3%) had no retained co-like link to any nonzero-weight profile title. These candidates share the scaled value of a raw CF score of zero. Low training counts incur a small or zero penalty, and exact score ties favor higher training counts, then lower movie IDs. This lets the same low-count titles recur for many users. No test user triggered the profile-level fallback. Allocating more positions to the tail, covering more titles, and improving personalized retrieval are three separate objectives. [Independent review, §4](#research-process) · [Recomputed exposure mechanism](results/review_exposure_mechanism.csv)

![Long-tail positions and distinct titles](figures/09_tail_exposure_mechanism.png)

**Same-data sensitivity to global time order at K=10.** Of 74 test-window users, 20 appeared in training, 19 rated a training-catalog movie during test, and 18 had a 4+ star test rating for such a movie. The candidate-length rule removed no further users. Of the 18 test users, 11 also appeared among the 21 eligible validation users. The records are disjoint. This small selected cohort represents returning users with retrievable positives. With its own validation-selected λ=0.75, the rerank again had higher tail share and Gini, lower coverage, and lower NDCG than Item CF. The Item CF minus Most Popular NDCG difference was +0.01241. With the model and weights fixed, dropping one test user at a time gave differences from **−0.00412 to +0.05315**, including one reversal. The sample limits precision, and the exercise shares the original dataset. The global 180-position cap also limits coverage to 2.29% of its catalog. [Global cohort](results/review_global_cohort.csv) · [Leave-one-user-out diagnostics](results/review_global_leave_one_out.csv)

![Validation trade-off](figures/07_validation_tradeoff.png)

### Post-hoc mechanism experiment

The independent review motivated two fixed-weight comparisons on the original 588-user retrospective test. Both reuse λ=0.50, the same candidates and the same labels. The **Positive-CF Rerank** applies the original penalty within candidates whose raw CF score exceeds a numerical tolerance of 10⁻¹². If fewer than ten qualify, it fills from remaining unseen movies in unpenalized Item CF order. The **seeded-tie contrast** keeps the original score and training-count keys. For exact ties on both keys, it substitutes a reproducible per-user permutation for the movie-ID key. These comparisons reuse previously examined test data and are exploratory.

| Method | Precision | Recall | NDCG | Tail positions | Coverage | Gini | Distinct tail titles | Positions without a profile link |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Item CF | 0.07993 | 0.07054 | 0.10015 | 3.35% | 11.17% | 0.97622 | 168 | 0.51% |
| Original rerank | 0.07517 | 0.06588 | 0.09462 | 16.41% | 6.37% | 0.98606 | 65 | 15.48% |
| Original rerank with seeded ties | 0.07517 | 0.06588 | 0.09462 | 16.41% | 17.29% | 0.95597 | 818 | 15.48% |
| Positive-CF Rerank | 0.07585 | 0.06596 | 0.09524 | 13.23% | 10.34% | 0.97481 | 252 | 0.51% |

The positive-score constraint reduced unlinked positions from 910 to 30 out of 5,880. All 30 were fallback slots across three users. It retained more tail exposure than Item CF and used more distinct tail titles than the original rerank, with a lower NDCG point estimate than Item CF. Seeded exact ties increased the number of distinct tail titles from 65 to 818 while leaving the overall unlinked and tail-position counts unchanged. The three retrieval metrics also matched the fixed-ID rerank at the reported precision. The contrasts separate the absence of a profile link from concentration among tied titles. [Experiment metrics](results/exploratory_mechanism.csv)

## Reproduce on Windows

Install 64-bit CPython 3.12 and open PowerShell in the extracted project directory. Use the virtual environment's executable directly so PowerShell script activation is optional.

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py --force
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 analysis.ipynb
.\.venv\Scripts\python.exe -m pytest -q tests/test_study.py
```

If `py` is unavailable, use a known CPython 3.12 executable in the first line. `--force` requests a fresh HTTPS download and verifies before replacing the local archive. The downloaded ZIP is read in place. A checksum mismatch stops execution. To run the notebook interactively, open it in VS Code or another Jupyter client using the virtual environment. An optional local HTML rendering uses `python -m nbconvert --to html analysis.ipynb` with that environment's Python.

## Run the local app

From the same PowerShell directory, install the app requirements and start Streamlit. Run the downloader first if the data archive is absent.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local Streamlit app](http://127.0.0.1:8501). Stop it with `Ctrl+C` in the terminal.

1. Select **My ratings** and type a title in **Search and select movies**. Select one or more catalog movies and adjust their stars. **Anonymous training profile** uses an existing user's training history.
2. Move **Popularity penalty (λ)** to update the top 10. Compare against **Most Popular** to see the popularity baseline or against **Item CF** to isolate reranking. At λ=0 the Item CF and reranked lists agree.
3. Compare the number of overlapping titles, the two lists' mean training rating counts, and their long-tail shares. Use a table's full-screen control for long titles and genre strings. Select a reranked result under **Why did this movie rank here?** to see its full labels, score calculation, and up to two model contributions.

The app reuses the primary train-split catalog and fitted item logic. Its initial weight comes from the saved research configuration. The title search covers the 6,894 primary training-catalog titles. Titles with user input are hidden from both lists. The Most Popular score is a training rating count. The rerank score is scaled relevance minus a deduction. If a profile has no differentiating similarity signal, normalized training popularity becomes its base score. At λ=1 the two terms cancel, leaving zero for every candidate. Ties favor higher training rating counts and then lower MovieLens IDs, so the order follows Most Popular in this fallback case. New-user profiles are built from the supplied movies and have no measured accuracy. The app runs on the local machine and stores the inputs only for the browser session.

Run the core and app tests together with `.\.venv\Scripts\python.exe -m pytest -q`. The widget tests use Streamlit AppTest. The public notebook ships with cleared outputs. Run it to reproduce the published tables and figures.

## Study design

- **Primary split.** Per-user retrospective comparison with roughly 60/20/20 chronological splits using whole timestamp batches. Training has 60,472 ratings. Validation has 20,173 and test has 20,191. Validation and test have 593 and 588 eligible users. The pooled fit admits cross-user time leakage.
- **Global sensitivity.** Strictly chronological 80/10/10 by rating timestamps on the same snapshot. In both protocols all methods use the same full training catalog minus each user's previously rated titles.
- **Fit and ranking.** The item model fits cosine similarity on binary 4+ star training likes with a minimum of three shared likers and overlap shrinkage. User ratings contribute a signed weight around 3.5. Profile relevance is min–max scaled over unseen candidates. The rerank subtracts λ times normalized log training count. Counts and affinities are frozen after fitting. At test time, validation ratings can update earlier profile history and exclude those movies from recommendations. Test labels remain held out.
- **Selection.** Search nine weights from 0 to 1 on validation. Choose the highest long-tail share among settings retaining 95% of validation CF NDCG@10, breaking ties with higher NDCG and then smaller λ. Lock each protocol's choice before test evaluation. Relevance thresholds of 3.5 and 4.5 and K values of 5 and 20 provide sensitivity checks.
- **Exposure.** The top 1%, 5%, 10%, and 20% use the ceiling of each catalog fraction, breaking equal counts by ascending movie ID. The long tail is outside the top 20%. Coverage and Gini use the full train catalog, including zero-position titles. The preference-group gap is mean normalized log popularity of recommendations minus that of the user's 4+ star training titles. Genre diversity is average pairwise Jaccard distance over usable genre tags.

Ratings are selected, observed records and are an imperfect proxy for popularity. Recall and NDCG measure recovery of observed positives. Exposure in this study means simulated recommendation positions with equal weights, with no impression logs or behavioral follow-up. The study cannot estimate actual viewing, satisfaction, filter bubbles, or economic market power. GroupLens identifies this dataset as an educational and development snapshot. [GroupLens dataset and license](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) · [Temporal evaluation background](https://arxiv.org/abs/2010.11060)

## Project files

| Path | Contents |
|---|---|
| `analysis.ipynb` | Run to generate the audit, tables and nine figures |
| `data/README.md`, `download_data.py` | Source, license, pinned checksums, downloader |
| `src/` | Data splits, shared recommender, metrics, evaluation, static figures |
| `tests/test_study.py` | Audit, split, ranking, metric, and validation isolation tests |
| `app.py`, `tests/test_app.py` | Local Streamlit comparison and widget interaction tests |
| `figures/` | Nine English-language study figures, including the long-tail mechanism |
| `results/` | CSV and JSON tables, run configuration, and SHA-256 manifest |

Main tables are `test_metrics.csv`, `validation_sweep.csv`, `paired_bootstrap.csv`, `split_audit.csv`, `preference_groups.csv`, and `global_test_metrics.csv`. All reported figures derive from the executed notebook.


## Metric definitions

Precision divides retrieved positives by K. Recall divides them by all eligible positives for that user. Binary NDCG discounts each hit at rank i by 1/log₂(i+1) and divides by the ideal discounted total. Each eligible user has equal weight. Unrated titles have unknown relevance. The 3,000 paired user bootstrap draws resample differences with fitted models and weights fixed. They exclude uncertainty from retraining, selection and time leakage. Exposure Gini includes every zero-count movie. Behavioral preference groups describe differences in popularity gaps. They do not measure demographic fairness.

## Research process

The project author defined the research questions, comparison criteria and scope. OpenAI Codex assisted with implementation, experiment execution, testing, documentation and the interactive report. A separate Codex session independently recomputed the original results and identified timing, cohort and tie-breaking limitations. The review diagnostics are reproducible in the notebook. The final two contrasts were proposed after inspecting the original test results.

## Data and attribution

MovieLens Latest Small, generated September 26, 2018 by GroupLens at the University of Minnesota. This educational snapshot may change. The downloader checks the pinned archive before use. Raw data are excluded. MovieLens-derived material is subject to the [original conditions](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html), including attribution, redistribution under those conditions, no implied endorsement and prior permission for commercial use. [Data provenance](data/README.md)

F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://files.grouplens.org/papers/harper-tiis2015.pdf). ACM TiiS 5(4), Article 19.

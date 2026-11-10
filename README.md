# Comment Category Prediction

A machine learning notebook for predicting one of four comment categories from comment text, engagement statistics, demographic fields, and timestamps. It explores the data, builds a combined sparse feature matrix, compares classifiers, and generates a Kaggle submission using a LightGBM and Logistic Regression ensemble.

The target values are `0`, `1`, `2`, and `3`. The notebook does not define their meanings, so they are treated as numeric category IDs.

## Files

| File | Description |
| --- | --- |
| [Comment Category Prediction.ipynb](Comment%20Category%20Prediction.ipynb) | Data exploration, feature engineering, model experiments, and submission generation. |
| `README.md` | Project overview, execution instructions, results, and analysis notes. |
| `submission.csv` | Generated when the prediction/export cells are run; not included in this folder. |

The dataset CSV files are not included in this folder.

## Dataset

The notebook uses the Kaggle input directory:

```text
/kaggle/input/comment-category-prediction-challenge/
├── train.csv
├── test.csv
└── Sample.csv
```

Dimensions below come from the notebook's saved outputs, before feature engineering:

| Dataset | Rows | Columns | Purpose |
| --- | ---: | ---: | --- |
| Training | 198,000 | 15 | Labeled examples for training and validation. |
| Test | 102,000 | 14 | Unlabeled examples for submission predictions. |
| Sample | Not displayed | Output preview shows `ID`, `label` | Submission template. |

### Input fields

| Fields | Use |
| --- | --- |
| `comment` | Text represented using TF-IDF. |
| `created_date` | Source for year, month, weekday, and hour features. |
| `post_id` | Treated as a categorical identifier. |
| `emoticon_1`, `emoticon_2`, `emoticon_3` | Numeric counts and a combined total. |
| `upvote`, `downvote` | Engagement counts, logarithms, and ratios. |
| `if_1`, `if_2` | Numeric inputs; their meanings are not explained in the notebook. |
| `race`, `religion`, `gender`, `disability` | Categorical inputs represented with one-hot encoding. |
| `label` | Training target; absent from the test data. |

### Observations from exploration

- Class `0` is the most common target and class `3` is the least common, according to the notebook's class-distribution analysis.
- Each of `race`, `religion`, and `gender` has 145,423 missing training values and 75,269 missing test values.
- The training data contains one missing comment; the test data contains none.
- Vote counts have long-tailed distributions. The notebook explores `log1p` transformations to reduce skew.
- Character and word counts are strongly correlated. Both are explored, while their ratio contributes to the final numeric features.

## Workflow

### 1. Exploration

The notebook checks shapes, types, missing values, distinct categories, and common words. Visualizations cover class frequencies, categorical distributions, vote counts, comment lengths, numeric correlations, and text lengths by target class.

### 2. Validation split

An 80/20 stratified split uses `random_state=42`, producing 158,400 training rows and 39,600 validation rows. The scaler, categorical encoder, and TF-IDF vectorizer are fitted on the training partition and applied to validation data.

### 3. Feature engineering

Missing `race`, `religion`, and `gender` values are replaced with `unknown`. Engineered features include:

| Feature | Calculation |
| --- | --- |
| `emoticon_total` | `emoticon_1 + emoticon_2 + emoticon_3` |
| `upvote_log`, `downvote_log` | `log1p` of the respective vote count |
| `upvote_ratio` | `upvote / (downvote + 1)` |
| `log_ratio` | `upvote_log - downvote_log` |
| `char_len`, `word_len` | Character count and whitespace-separated word count |
| `avg_word_len` | `char_len / (word_len + 1)`; a length-ratio approximation |
| `year`, `month`, `dayofweek`, `hour` | UTC timestamp components, encoded as categories |

The 13 selected numeric inputs are vote counts, the three emoticon counts, `if_1`, `if_2`, `emoticon_total`, the two vote logarithms, `upvote_ratio`, `log_ratio`, and `avg_word_len`. Character and word counts are not directly included in this numeric block.

Categorical features use `OneHotEncoder(handle_unknown='ignore', sparse_output=True)`.

### 4. Text processing

Comments are stripped, repeated whitespace is collapsed, text is lowercased, and URL-like strings are removed. Comments left empty are replaced with `no_comment`.

The main TF-IDF configuration is:

```python
TfidfVectorizer(
    max_features=40000,
    ngram_range=(1, 2),
    stop_words='english',
    min_df=3,
    max_df=0.8,
    sublinear_tf=True,
)
```

This produces up to 40,000 word unigram and bigram features. SciPy sparse stacking combines categorical, text, and numeric features.

### 5. Model comparison and tuning

The notebook records comparisons of LightGBM, Logistic Regression, and XGBoost. Grid-search experiments target macro F1, which gives each class equal weight despite the class imbalance. A separate randomized-search experiment for Logistic Regression is also present as commented code.

### 6. Full-data training and submission

The final active training cell fits:

- **LightGBM:** four-class objective, 700 estimators, learning rate `0.05`, 160 leaves, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, and `random_state=42`.
- **Logistic Regression:** `solver='lbfgs'`, `class_weight='balanced'`, and `max_iter=1500`. The final constructor leaves `C` at its default, rather than using the documented tuned value of `2`.

Predictions combine log probabilities with model weights and class offsets:

```python
scores = (
    0.7 * np.log(np.clip(lgbm.predict_proba(x_test_final), 1e-9, 1.0))
    + 0.3 * np.log(np.clip(logreg.predict_proba(x_test_final), 1e-9, 1.0))
)
offsets = np.array([-0.40, -0.25, -0.15, 0.0])
test_pred = (scores + offsets).argmax(axis=1)
```

This is a weighted combination in log-probability space followed by class adjustments. The predicted labels replace the sample template's `label` column, preserving its row order and `ID` values. The output is saved as `submission.csv` without a DataFrame index.

## Recorded results

These values are transcribed from notebook Markdown. The comparison and tuning code is currently commented out, so these are historical reported results, not independently reproduced measurements.

| Experiment | Macro F1 | Accuracy |
| --- | ---: | ---: |
| LightGBM baseline | 0.7987 | 0.9111 |
| Logistic Regression baseline | 0.7933 | 0.8984 |
| XGBoost baseline | 0.7779 | 0.8983 |
| Tuned LightGBM | **0.81617** | **0.91638** |
| Tuned Logistic Regression | 0.79345 | 0.8990 |

The LightGBM tuning notes list 500 estimators, learning rate `0.03`, 128 leaves, and sampling fractions of `0.8`. The final ensemble uses a different LightGBM configuration. No validation score for the final ensemble or Kaggle leaderboard score is shown.

## How to run

### On Kaggle

1. Import the notebook into Kaggle and attach the dataset that provides the three CSV files under the input path above.
2. Use a Python environment with the dependencies listed below. The saved notebook metadata identifies Python `3.12.12`, with no GPU accelerator.
3. Run the main workflow from the beginning through the `submission.head()` preview, before **Milestone 1**. Leave the commented experimental cells commented unless you intend to rerun and repair them.
4. Retrieve `submission.csv` from the notebook working directory, normally `/kaggle/working/`.

### Locally on Windows

Create an environment and install the packages used by the main notebook:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install jupyterlab numpy pandas scipy "scikit-learn>=1.2" lightgbm xgboost matplotlib seaborn
jupyter lab "Comment Category Prediction.ipynb"
```

`scikit-learn>=1.2` is needed for the notebook's `sparse_output` argument. Exact package versions are not pinned. XGBoost is imported even though its comparison experiment is commented out.

Download the CSV files separately and replace the three hardcoded Kaggle paths in the dataset-loading cell with their local locations, for example `data/train.csv`, `data/test.csv`, and `data/Sample.csv`. Run the main workflow through the submission preview. Training and TF-IDF extraction can consume substantial CPU time and memory; the notebook does not record resource requirements or runtime.

## Analysis and reproducibility notes

1. **Numeric scaling differs between validation and final training.** The validation feature matrix includes scaled numeric values. Final preprocessing computes scaled arrays but stacks the raw numeric values instead. This changes the feature representation and can particularly affect Logistic Regression. Use the same representation in both stages before comparing scores.
2. **Logistic Regression did not fully converge in the saved run.** Its output contains an iteration-limit warning at 1,500 iterations. Address scaling consistency, then reassess convergence and validation performance.
3. **Missing text becomes a literal token.** Early exploration applies `astype(str)` to the training comments, converting the missing value to the string `"nan"`. The later `dropna()` does not remove it. Explicitly fill missing comments before converting or cleaning text.
4. **The final ensemble has no demonstrated validation result.** Its weights and class offsets are hardcoded without a documented selection procedure. Validate the exact final feature representation, model settings, weights, and offsets on held-out data.
5. **Some experiment notes and code disagree.** Baseline prose gives a different LightGBM F1 from the table and mentions an SGD score without a corresponding result in that table. Logistic Regression has another rounded baseline of `0.795` in the tuning notes. The commented LightGBM evaluation cell also mixes `y_pred` and `preds` and refers to `x_test_final`; repair it to evaluate validation predictions before enabling it.
6. **Saved execution state needs care.** A now-commented cell retains an old `NameError` for `grid_lgb`. The final fitting and submission-preview cells contain later saved outputs, but this does not establish a clean restart-and-run result.
7. **Milestones are supplementary exercises.** Milestones 1–3 contain additional analysis and preprocessing exercises and have no saved execution counts. Milestone 3 references `SimpleImputer` and `MultinomialNB` without importing them. Milestones 4–5 are empty headings. These cells are not required for submission generation and need cleanup before running the entire notebook end to end.
8. **Sensitive categorical inputs merit evaluation.** The model uses race, religion, gender, and disability fields. Their availability at prediction time and their effect on errors across groups should be assessed before practical use.

## Suggested improvements

- Consolidate repeated preprocessing into a reusable function or pipeline so validation and final training stay consistent.
- Rerun comparisons from a fresh kernel and save executable metrics, per-class precision/recall/F1, and a confusion matrix.
- Tune and evaluate the ensemble on validation data, including an ablation without demographic fields and without class offsets.
- Check for duplicate comments or shared-post effects across the split; consider grouped or temporal validation if those match the intended prediction setting.
- Save fitted preprocessing objects and models, pin dependency versions, and verify submission row count, label range, and ID alignment before upload.

This README was prepared by inspecting notebook source and saved outputs. The dataset was unavailable locally, and training was not rerun. Dataset access and reuse remain subject to the source competition's terms; no project license is supplied in this folder.

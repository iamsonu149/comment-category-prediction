# Comment Category Prediction

A machine learning project that sorts comments into one of four categories (`0`, `1`, `2`, `3`) using the comment text, votes, emoticon counts, time and a few other columns. The data comes from a Kaggle competition.

**Result: 0.824 macro F1 and 91.6% accuracy** on 39,600 validation comments that the models never trained on, using the average of a Logistic Regression and a LightGBM model.

The dataset does not say what the four categories mean, so they are treated as plain numbers.

## Files

| File | What it is |
| --- | --- |
| [Comment Category Prediction.ipynb](Comment%20Category%20Prediction.ipynb) | Main notebook: exploration, features, models, error analysis and test predictions |
| [Milestone exercises.ipynb](Milestone%20exercises.ipynb) | Answers to the course milestone questions |
| `dataset/` | `train.csv` (198,000 rows), `test.csv` (102,000 rows) and `Sample.csv` |
| `requirements.txt` | Package versions used for the saved results |

Running the main notebook also creates `submission.csv`.

## How it works

1. **Split.** 80% of the labelled rows train the models and 20% are kept for validation. Both parts keep the same mix of labels.
2. **Prepare.** One function fills missing values, cleans the text and adds new columns such as `log1p` votes, vote ratios, average word length, month and hour.
3. **Turn everything into numbers.**
   - Text: TF-IDF on single words and word pairs (up to 40,000 features)
   - Categories: one-hot encoding
   - Numbers: 13 columns, scaled with `StandardScaler`
4. **Train and compare** Logistic Regression, XGBoost and LightGBM.
5. **Combine** Logistic Regression and LightGBM by averaging their probabilities.
6. **Retrain on all 198,000 rows** and predict the test set.

The vocabulary, scaling and encoding are learned from the training part only, so nothing leaks from validation into training.

## Results

All scores are on the same 39,600 validation rows and come from a full run of the notebook.

| Model | Macro F1 | Accuracy |
| --- | ---: | ---: |
| **LightGBM + Logistic Regression (final)** | **0.824** | **91.6%** |
| LightGBM (tuned) | 0.814 | 91.5% |
| Logistic Regression | 0.803 | 90.5% |
| LightGBM (default) | 0.801 | 91.2% |
| XGBoost (default) | 0.784 | 90.8% |
| Always predict `0` | 0.183 | 57.7% |

Macro F1 is the main score because the classes are very uneven: 58% of comments are label 0 and under 3% are label 3. Always answering `0` would already give 58% accuracy.

### Per class (final model)

| Label | Precision | Recall | F1 | Rows |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.978 | 0.949 | 0.963 | 22,835 |
| 1 | 0.752 | 0.812 | 0.781 | 3,183 |
| 2 | 0.872 | 0.904 | 0.888 | 12,488 |
| 3 | 0.679 | 0.652 | 0.665 | 1,094 |

The most common mix-up is label 3 predicted as label 2, which happens to a quarter of label 3 comments.

No Kaggle leaderboard score is recorded here.

## What the data showed

- **`if_2` almost gives away label 0.** When `if_2` is 4, the label is 0 about 98% of the time. When it is 10, that falls to about 7%. A correlation table hides this, so the notebook treats `if_2` as a category as well as a number.
- **Three columns are mostly empty.** `race`, `religion` and `gender` are missing together in 73% of rows, so "missing" is kept as its own category.
- **Votes have a long tail,** so log versions are added.

### Which columns matter?

Logistic Regression was trained again with some columns removed:

| Columns used | Macro F1 | Accuracy |
| --- | ---: | ---: |
| All | 0.803 | 90.50% |
| Without `race`, `religion`, `gender`, `disability` | 0.802 | 90.46% |
| Without `if_1` and `if_2` | 0.681 | 77.14% |
| Without both groups | 0.679 | 77.15% |

The personal columns add almost nothing, so a real system could leave them out. `if_1` and `if_2` matter a lot.

## Run it

**On Kaggle:** import the notebook, attach the competition data and choose *Run All*.

**On your computer** (Python 3.10 to 3.13):

```bash
git clone https://github.com/iamsonu149/comment-category-prediction
cd comment-category-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab "Comment Category Prediction.ipynb"
```

The notebook finds the `dataset` folder by itself. A full run took about 40 minutes on 4 CPU cores, with no GPU.

## Limits and next steps

- The model leans on `if_1` and `if_2`, and the dataset does not explain them. If they would not be known for a new comment, use the "without `if_1` and `if_2`" score as the realistic one.
- `race`, `religion`, `gender` and `disability` can make a model treat groups differently. Compare errors between groups before using this anywhere real.
- Label 3 is rare and stays the hardest class. More examples of it would help most.
- A pretrained language model such as DistilBERT would be a good next experiment.

The dataset belongs to the Kaggle competition, and its terms apply.

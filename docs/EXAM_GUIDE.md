# Exam guide

The exam is a presentation of the project (notebook, application, questions), max 2 hours per group.
The examiner asks about the **choices** you made, not about data cleaning. Hyperparameters must be described.

## 1. Your project in 30 seconds

"We predict whether an Olist order gets a good review (4-5 stars) or a bad one (1-3 stars).
Our data is labeled, since every order has a review score, so it is **supervised learning**.
We predict a category, so it is **classification**. We compared Logistic Regression,
Decision Tree and Random Forest from scikit-learn, with a train / validation / test split."

## 2. Questions you may get (with simple answers)

**What is machine learning?**
The computer learns patterns from past data and uses them to predict new cases, without being programmed with explicit rules.

**Supervised or unsupervised? Why?**
Supervised: each order has the right answer (`review_score`). Unsupervised would be for data without labels, for example grouping customers with K-Means.

**Classification or regression? Why?**
Classification: the output is a category (good / bad). Regression predicts a number (a price, a delivery time).

**What are train, validation and test sets?**
Train (60%): the model learns. Validation (20%): we compare hyperparameters and choose the model. Test (20%): final evaluation on unseen data, used once.

**Why not test on the training data?**
The model could just memorize it (overfitting) and the score would look great but mean nothing.

**What is overfitting / underfitting?**
Overfitting: great on train, bad on new data (model too complex, e.g. a very deep tree). Underfitting: bad everywhere (model too simple).

**What does `fit` do? And `predict`?**
`fit` trains the model on the training data. `predict` uses the trained model on new data.

**Why scikit-learn?**
Standard Python library for classic machine learning, same simple interface (`fit`, `predict`) for every algorithm, includes metrics and preprocessing.

**Why is accuracy not enough?**
About 75% of reviews are good, so a model that always says "good" already has ~75% accuracy. That is why we also use precision, recall, F1 and the confusion matrix, and compare to this baseline.

**Why `class_weight="balanced"`?**
It makes mistakes on the rarer class (bad reviews) count more, so the model does not ignore it.

**Why a Pipeline?**
It chains preprocessing and model in one object. The scaler and encoder are learned on the training data only (no data leakage), and the app can use the saved file directly.

**Why scale the numeric features?**
Logistic Regression is sensitive to feature scale (price in hundreds vs delay in days). Trees do not need it, but it does no harm.

**What is one-hot encoding?**
Turns a category (state = SP, RJ...) into 0/1 columns, because models need numbers.

## 3. Metrics (class 1 = good review)

| Metric | Meaning |
|---|---|
| Accuracy | share of correct predictions |
| Precision | when we predict "good", how often it is really good |
| Recall | of all really good reviews, how many we found |
| F1 | balance of precision and recall |
| Macro F1 | average of F1 for both classes (fair when classes are unbalanced) |
| ROC-AUC | ability to rank good above bad (0.5 = random, 1 = perfect) |
| Confusion matrix | table of true vs predicted classes |

## 4. Algorithms and hyperparameters

A **hyperparameter** is a setting chosen before training. A **parameter** is learned by the model during training (like a coefficient). We tune hyperparameters on the validation set.

### Logistic Regression
Computes a weighted sum of the features and turns it into a probability with the sigmoid function. Despite its name, it is a classifier.
- `C = [0.01, 0.1, 1, 10]`: inverse of the regularization strength. Small C = simpler model, less overfitting.
- `max_iter = 1000`: maximum optimization iterations.
- `class_weight = "balanced"`: compensates the class imbalance.

### Decision Tree
Asks a chain of yes/no questions on the features until it reaches a decision. Easy to explain and draw.
- `max_depth = [3, 5, 8, 12]`: maximum number of questions in a row. Too large = overfitting.
- `min_samples_leaf = [20, 50]`: minimum orders in a leaf. Larger = simpler tree.
- `class_weight = "balanced"`.

### Random Forest
Many decision trees trained on random samples of rows and features, which vote. More stable and usually more accurate than one tree (ensemble method, "bagging").
- `n_estimators = 150`: number of trees.
- `max_depth = [8, 12]`, `min_samples_leaf = [5, 20]`: same meaning as above.
- `n_jobs = -1`: use all CPU cores. `random_state = 42`: reproducible results.

The exact best values found are printed in the notebook (section 7) and shown in the app ("Model results" tab).

## 5. Features we created (feature engineering)

- `delivery_days`: purchase to delivery
- `delay_days`: real delivery minus promised delivery (positive = late), the strongest signal
- `freight_ratio`: freight / price
- `product_volume_cm3`: length x height x width
- `category_group`: top 15 categories, others grouped

## 6. Possible follow-up questions

- *Why this target?* Reviews matter to the business: finding orders likely to be unhappy lets the company act early (faster shipping, support).
- *Is there data leakage?* No: delivery data is known before the review is written. We do not use the review text or anything created after the review.
- *Limits?* No review text, one review per order, the data is only Brazil 2016-2018, delay is not the only reason for a bad review.
- *How could we improve?* Add text analysis (NLP) of the comments, try Gradient Boosting, tune more hyperparameters, use cross-validation.
- *What is cross-validation?* Repeat train/validation splits several times and average the score; more reliable than one split. (Not used here, we use one fixed validation set.)

## 7. Demo checklist

1. Show the problem and the logic (supervised, classification).
2. Walk through the notebook: merge, target, features, charts.
3. Explain the split and the hyperparameter search.
4. Show the comparison table and the confusion matrix; explain why the best model won.
5. Run the Streamlit app: try an on-time order, then a very late one.

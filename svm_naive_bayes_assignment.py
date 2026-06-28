"""
=====================================================
ASSIGNMENT: SVM & NAIVE BAYES
=====================================================
This file contains:
    1. Theoretical questions with answers (as comments)
    2. Practical questions with working Python code

Just go through it question by question, the code blocks
for practicals can be run independently (run the whole file,
or copy a block into a notebook).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import datasets
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import (
    accuracy_score, mean_squared_error, mean_absolute_error,
    confusion_matrix, classification_report, precision_score,
    recall_score, f1_score, log_loss, roc_auc_score,
    precision_recall_curve
)

# Some warnings are just noise for this assignment, turning them off
import warnings
warnings.filterwarnings("ignore")


# #####################################################
# SECTION A - THEORETICAL QUESTIONS
# #####################################################

# Q1. What is a Support Vector Machine (SVM)?
# Ans: SVM is a supervised machine learning algorithm used mainly for
# classification (and also regression - SVR). The basic idea is to find
# the best possible boundary (hyperplane) that separates the classes in
# the feature space such that the margin (distance) between the boundary
# and the nearest points of each class is as large as possible. The points
# that lie closest to this boundary are called support vectors, and they
# are the ones that actually decide where the boundary goes.


# Q2. What is the difference between Hard Margin and Soft Margin SVM?
# Ans: Hard Margin SVM tries to perfectly separate the classes with no
# misclassification at all. It only works when the data is linearly
# separable and has no noise/outliers - in real life this is rarely the
# case. Soft Margin SVM allows some points to be misclassified or to fall
# inside the margin, by introducing slack variables. This makes the model
# more flexible and able to handle noisy / overlapping data. The amount of
# tolerance is controlled by the C parameter.


# Q3. What is the mathematical intuition behind SVM?
# Ans: SVM tries to find a hyperplane w.x + b = 0 that separates the
# classes. For a point to be correctly classified with some margin, we
# need y_i (w.x_i + b) >= 1 for all i. The width of the margin between
# the two classes turns out to be 2 / ||w||, so maximizing the margin is
# the same as minimizing ||w|| (or 0.5*||w||^2 for convenience). So SVM
# becomes a constrained optimization problem:
#       minimize   0.5 * ||w||^2
#       subject to y_i (w.x_i + b) >= 1   for all i
# For soft margin we add slack variables and the penalty term C.


# Q4. What is the role of Lagrange Multipliers in SVM?
# Ans: The SVM optimization problem above is a constrained optimization
# problem. Lagrange multipliers (alpha_i) are used to convert it into an
# unconstrained dual problem that is easier to solve, especially because
# it lets us apply the kernel trick. In the dual form, only points with
# alpha_i > 0 actually contribute to the decision boundary - and those
# points are exactly the support vectors.


# Q5. What are Support Vectors in SVM?
# Ans: Support vectors are the data points that lie closest to the
# decision boundary (on or inside the margin). These are the critical
# points - they are the only ones that actually influence the position
# and orientation of the hyperplane. If you removed any non-support-vector
# point, the boundary would not change at all.


# Q6. What is a Support Vector Classifier (SVC)?
# Ans: SVC is simply the classification version of SVM, implemented in
# sklearn as sklearn.svm.SVC. It takes input features and class labels,
# and finds the maximum margin hyperplane (possibly using a kernel) that
# separates the classes.


# Q7. What is a Support Vector Regressor (SVR)?
# Ans: SVR is the regression version of SVM. Instead of trying to
# separate classes, it tries to fit a function such that most of the
# data points lie within a margin (epsilon-tube) around the predicted
# line/curve. Points outside this tube are penalized, similar to how
# slack variables work in classification.


# Q8. What is the Kernel Trick in SVM?
# Ans: Many datasets are not linearly separable in their original feature
# space. The kernel trick lets SVM compute the dot product of data points
# as if they were transformed into a higher dimensional space - WITHOUT
# actually doing that transformation explicitly. This makes it possible
# to find non-linear decision boundaries while still being computationally
# efficient. Common kernels: linear, polynomial, RBF (Gaussian), sigmoid.


# Q9. Compare Linear Kernel, Polynomial Kernel and RBF Kernel.
# Ans:
# - Linear Kernel:     K(x,y) = x.y
#   Best when data is already linearly separable. Fast, simple, fewer
#   hyperparameters, easy to interpret.
# - Polynomial Kernel:  K(x,y) = (x.y + c)^d
#   Can capture curved/polynomial decision boundaries. The degree 'd'
#   controls flexibility, but higher degree can overfit and is slower.
# - RBF (Gaussian) Kernel: K(x,y) = exp(-gamma * ||x-y||^2)
#   Very flexible, can model complex non-linear boundaries, controlled by
#   gamma. Most commonly used default kernel when the relationship is
#   unknown, but can overfit if gamma is too high.


# Q10. What is the effect of the C parameter in SVM?
# Ans: C controls the trade-off between maximizing the margin and
# minimizing classification error (how much we "punish" misclassified
# points).
# - Large C: less tolerance for misclassification -> smaller margin,
#   tries hard to classify every training point correctly -> risk of
#   overfitting.
# - Small C: more tolerance for misclassified/boundary points -> wider
#   margin, simpler boundary -> risk of underfitting but better
#   generalization in noisy data.


# Q11. What is the role of the Gamma parameter in RBF Kernel SVM?
# Ans: Gamma decides how far the influence of a single training point
# reaches.
# - Low gamma: influence reaches far -> smoother, simpler decision
#   boundary -> can underfit.
# - High gamma: influence is very local (only nearby points matter) ->
#   boundary becomes very wiggly and tightly fit to training points ->
#   can easily overfit.


# Q12. What is the Naive Bayes classifier, and why is it called "Naive"?
# Ans: Naive Bayes is a probabilistic classifier based on Bayes' Theorem.
# It calculates the probability of each class given the input features
# and picks the class with the highest probability. It is called "naive"
# because it makes a strong (and usually unrealistic) assumption that all
# the features are independent of each other given the class - which is
# almost never exactly true in real data, but the model still works
# surprisingly well in practice.


# Q13. What is Bayes' Theorem?
# Ans: Bayes' Theorem describes how to update the probability of an event
# based on new evidence. Mathematically:
#       P(A|B) = ( P(B|A) * P(A) ) / P(B)
# In classification terms:
#       P(class | features) = ( P(features | class) * P(class) ) / P(features)
# Naive Bayes uses this to compute the posterior probability of each class
# given the input features, and predicts the class with the maximum value.


# Q14. Explain the differences between Gaussian, Multinomial and Bernoulli Naive Bayes.
# Ans:
# - Gaussian NB: assumes the continuous features follow a normal
#   (Gaussian) distribution within each class. Used for continuous/real
#   valued data, e.g. Iris measurements, sensor readings.
# - Multinomial NB: assumes features represent counts/frequencies (like
#   word counts in a document). Commonly used for text classification
#   with bag-of-words / TF-IDF features.
# - Bernoulli NB: assumes features are binary (0/1, present/absent).
#   Useful when you only care whether a word/feature occurred or not,
#   not how many times.


# Q15. When should you use Gaussian Naive Bayes over other variants?
# Ans: Use Gaussian NB when your features are continuous, real-valued and
# roughly bell-shaped (normally distributed) within each class - for
# example physical measurements, sensor data, medical test values, etc.
# If features are word counts use Multinomial NB, and if features are
# purely binary use Bernoulli NB instead.


# Q16. What are the key assumptions made by Naive Bayes?
# Ans:
# 1. Feature independence - all features are conditionally independent of
#    each other given the class label.
# 2. Each feature contributes equally and independently to the final
#    probability/outcome.
# 3. For Gaussian NB specifically - features are assumed to follow a
#    normal distribution within each class.


# Q17. What are the advantages and disadvantages of Naive Bayes?
# Ans:
# Advantages:
#   - Very fast to train and predict, scales well to large datasets.
#   - Works well even with relatively little training data.
#   - Performs surprisingly well on text classification/spam filtering.
#   - Simple, easy to implement and interpret.
# Disadvantages:
#   - The independence assumption is rarely true in real data, which can
#     hurt accuracy.
#   - Struggles when features are highly correlated.
#   - Gaussian NB can perform poorly if the real distribution of a
#     feature is far from normal.
#   - Zero-frequency problem - if a category was never seen in training,
#     it gets a probability of zero (handled using Laplace Smoothing).


# Q18. Why is Naive Bayes a good choice for text classification?
# Ans: Text data is usually represented as very high-dimensional, sparse
# word-count or TF-IDF vectors. Naive Bayes handles high dimensionality
# and sparsity very well, is extremely fast even on large vocabularies,
# and despite the unrealistic independence assumption between words, it
# tends to perform quite well on tasks like spam detection and topic
# classification, while being far cheaper computationally than most other
# algorithms.


# Q19. Compare SVM and Naive Bayes for classification tasks.
# Ans:
# - Training speed: Naive Bayes is much faster to train; SVM can be slow
#   on large datasets, especially with non-linear kernels.
# - Assumptions: Naive Bayes assumes feature independence; SVM makes no
#   such assumption and can model complex relationships using kernels.
# - Accuracy: SVM often gives better accuracy on moderately sized,
#   well-behaved datasets; Naive Bayes can match or beat it on text/sparse
#   data and when training data is limited.
# - Interpretability: Naive Bayes is easier to interpret (probabilities);
#   SVM (especially with kernels) is more of a black box.
# - Scalability: Naive Bayes scales better to very large datasets.


# Q20. How does Laplace Smoothing help in Naive Bayes?
# Ans: If a particular feature value never appears with a certain class in
# the training data, the model would assign that combination a
# probability of exactly zero - and because Naive Bayes multiplies
# probabilities together, a single zero would wipe out the entire
# posterior probability for that class, no matter how strong the other
# evidence is. Laplace Smoothing fixes this by adding a small constant
# (usually 1, the 'alpha' parameter in sklearn) to every count before
# computing probabilities, so that no probability ever becomes exactly
# zero. This makes the model more robust to unseen feature/class
# combinations, especially common in text data with large vocabularies.


# #####################################################
# SECTION B - PRACTICAL QUESTIONS
# #####################################################

# ---------------------------------------------------------------
# Q21. Train an SVM Classifier on the Iris dataset and evaluate accuracy.
# ---------------------------------------------------------------
print("\nQ21 - SVM on Iris dataset")
iris = datasets.load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

svm_iris = SVC(kernel="rbf")
svm_iris.fit(X_train, y_train)
y_pred = svm_iris.predict(X_test)

print("Accuracy on Iris dataset:", accuracy_score(y_test, y_pred))


# ---------------------------------------------------------------
# Q22. Train two SVM classifiers (Linear and RBF kernels) on the Wine
# dataset and compare their accuracies.
# ---------------------------------------------------------------
print("\nQ22 - Linear vs RBF kernel SVM on Wine dataset")
wine = datasets.load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scaling first since wine features are on very different scales
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

svm_linear = SVC(kernel="linear").fit(X_train_s, y_train)
svm_rbf = SVC(kernel="rbf").fit(X_train_s, y_train)

acc_linear = accuracy_score(y_test, svm_linear.predict(X_test_s))
acc_rbf = accuracy_score(y_test, svm_rbf.predict(X_test_s))

print("Linear kernel accuracy:", acc_linear)
print("RBF kernel accuracy   :", acc_rbf)


# ---------------------------------------------------------------
# Q23. Train an SVM Regressor (SVR) on a housing dataset and evaluate
# using Mean Squared Error (MSE).
# ---------------------------------------------------------------
print("\nQ23 - SVR on housing dataset")
try:
    housing = datasets.fetch_california_housing()
    X, y = housing.data, housing.target
except Exception as e:
    # fetch_california_housing needs to download data the first time -
    # if there's no internet access, fall back to a synthetic regression
    # dataset so the rest of the script still runs
    print("Could not download California housing dataset, using a synthetic one instead.", e)
    X, y = datasets.make_regression(n_samples=2000, n_features=8, noise=10, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SVR is sensitive to feature scale, so scaling is important here
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

svr = SVR(kernel="rbf")
svr.fit(X_train_s, y_train)
y_pred = svr.predict(X_test_s)

print("MSE on California housing dataset:", mean_squared_error(y_test, y_pred))


# ---------------------------------------------------------------
# Q24. Train an SVM Classifier with a Polynomial Kernel and visualize the
# decision boundary.
# ---------------------------------------------------------------
print("\nQ24 - SVM with Polynomial kernel + decision boundary plot")
iris = datasets.load_iris()
# using only 2 features so we can plot a 2D decision boundary
X = iris.data[:, :2]
y = iris.target

svm_poly = SVC(kernel="poly", degree=3, C=1.0)
svm_poly.fit(X, y)

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                      np.arange(y_min, y_max, 0.05))
Z = svm_poly.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", edgecolors="k")
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title("SVM Decision Boundary - Polynomial Kernel")
plt.savefig("q24_poly_kernel_boundary.png")
plt.close()
print("Saved decision boundary plot -> q24_poly_kernel_boundary.png")


# ---------------------------------------------------------------
# Q25. Train a Gaussian Naive Bayes classifier on the Breast Cancer
# dataset and evaluate accuracy.
# ---------------------------------------------------------------
print("\nQ25 - Gaussian NB on Breast Cancer dataset")
cancer = datasets.load_breast_cancer()
X, y = cancer.data, cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)

print("Accuracy on Breast Cancer dataset:", accuracy_score(y_test, y_pred))


# ---------------------------------------------------------------
# Q26. Train a Multinomial Naive Bayes classifier for text classification
# using the 20 Newsgroups dataset.
# (Needs internet the first time it runs, sklearn downloads the dataset.)
# ---------------------------------------------------------------
print("\nQ26 - Multinomial NB on 20 Newsgroups dataset")
categories = ["rec.sport.hockey", "sci.space", "talk.politics.guns", "comp.graphics"]
try:
    newsgroups_train = datasets.fetch_20newsgroups(
        subset="train", categories=categories, remove=("headers", "footers", "quotes")
    )
    newsgroups_test = datasets.fetch_20newsgroups(
        subset="test", categories=categories, remove=("headers", "footers", "quotes")
    )
    train_data, train_target = newsgroups_train.data, newsgroups_train.target
    test_data, test_target = newsgroups_test.data, newsgroups_test.target
except Exception as e:
    # 20 Newsgroups also needs to be downloaded the first time - fall back
    # to a tiny synthetic text dataset if there's no internet access
    print("Could not download 20 Newsgroups dataset, using a tiny synthetic text dataset instead.", e)
    train_data = [
        "the hockey team won the game last night",
        "nasa launched a new rocket into space",
        "gun control laws are being debated in congress",
        "the new graphics card renders images much faster",
        "the goalie made an amazing save in the third period",
        "astronauts will study the moon's surface",
        "the senate voted on the new firearm regulation",
        "this gpu supports real time ray tracing",
    ]
    train_target = [0, 1, 2, 3, 0, 1, 2, 3]
    test_data = [
        "the player scored a hat trick in the final period",
        "the satellite orbited the planet for a year",
    ]
    test_target = [0, 1]

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train = vectorizer.fit_transform(train_data)
X_test = vectorizer.transform(test_data)

mnb = MultinomialNB()
mnb.fit(X_train, train_target)
y_pred = mnb.predict(X_test)

print("Accuracy on 20 Newsgroups subset:", accuracy_score(test_target, y_pred))


# ---------------------------------------------------------------
# Q27. Train an SVM Classifier with different C values and compare the
# decision boundaries visually.
# ---------------------------------------------------------------
print("\nQ27 - Effect of different C values on SVM decision boundary")
X = iris.data[:, :2]
y = iris.target
c_values = [0.01, 1, 100]

fig, axes = plt.subplots(1, len(c_values), figsize=(15, 4))
for ax, c in zip(axes, c_values):
    model = SVC(kernel="rbf", C=c)
    model.fit(X, y)

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", edgecolors="k")
    ax.set_title(f"C = {c}")

plt.tight_layout()
plt.savefig("q27_different_C_values.png")
plt.close()
print("Saved comparison plot -> q27_different_C_values.png")


# ---------------------------------------------------------------
# Q28. Train a Bernoulli Naive Bayes classifier for binary classification
# on a dataset with binary features.
# ---------------------------------------------------------------
print("\nQ28 - Bernoulli NB on binary feature dataset")
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=500, n_features=10, n_informative=6, random_state=42
)
# converting features to binary (0/1) by thresholding at the median
X_binary = (X > np.median(X, axis=0)).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_binary, y, test_size=0.2, random_state=42
)

bnb = BernoulliNB()
bnb.fit(X_train, y_train)
y_pred = bnb.predict(X_test)

print("Accuracy with Bernoulli NB on binary features:",
      accuracy_score(y_test, y_pred))


# ---------------------------------------------------------------
# Q29. Apply feature scaling before training an SVM model and compare
# results with unscaled data.
# ---------------------------------------------------------------
print("\nQ29 - Effect of feature scaling on SVM")
wine = datasets.load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# without scaling
svm_unscaled = SVC(kernel="rbf")
svm_unscaled.fit(X_train, y_train)
acc_unscaled = accuracy_score(y_test, svm_unscaled.predict(X_test))

# with scaling
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

svm_scaled = SVC(kernel="rbf")
svm_scaled.fit(X_train_s, y_train)
acc_scaled = accuracy_score(y_test, svm_scaled.predict(X_test_s))

print("Accuracy without scaling:", acc_unscaled)
print("Accuracy with scaling   :", acc_scaled)


# ---------------------------------------------------------------
# Q30. Train a Gaussian Naive Bayes model and compare the predictions
# before and after Laplace Smoothing.
# Note: Laplace smoothing (the 'alpha' parameter) technically applies to
# Multinomial/Bernoulli NB which work with counts. GaussianNB instead has
# a similar idea called 'var_smoothing' which adds a small value to
# variances to avoid division by zero / overconfident probabilities. We
# compare GaussianNB with default smoothing vs a much higher var_smoothing
# value to show the effect.
# ---------------------------------------------------------------
print("\nQ30 - Effect of smoothing in Gaussian NB")
cancer = datasets.load_breast_cancer()
X, y = cancer.data, cancer.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

gnb_default = GaussianNB(var_smoothing=1e-9)   # sklearn's default
gnb_default.fit(X_train, y_train)
proba_default = gnb_default.predict_proba(X_test)

gnb_smoothed = GaussianNB(var_smoothing=1e-1)  # much higher smoothing
gnb_smoothed.fit(X_train, y_train)
proba_smoothed = gnb_smoothed.predict_proba(X_test)

print("Accuracy (default smoothing) :",
      accuracy_score(y_test, gnb_default.predict(X_test)))
print("Accuracy (higher smoothing)  :",
      accuracy_score(y_test, gnb_smoothed.predict(X_test)))
print("First 3 predicted probabilities (default):\n", proba_default[:3])
print("First 3 predicted probabilities (smoothed):\n", proba_smoothed[:3])


# ---------------------------------------------------------------
# Q31. Train an SVM Classifier and use GridSearchCV to tune the
# hyperparameters (C, gamma, kernel).
# ---------------------------------------------------------------
print("\nQ31 - GridSearchCV for SVM hyperparameter tuning")
X, y = datasets.load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1],
    "kernel": ["rbf", "linear"]
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring="accuracy")
grid.fit(X_train_s, y_train)

print("Best parameters found:", grid.best_params_)
print("Best CV accuracy:", grid.best_score_)
print("Test accuracy with best params:",
      accuracy_score(y_test, grid.predict(X_test_s)))


# ---------------------------------------------------------------
# Q32. Train an SVM Classifier on an imbalanced dataset and apply class
# weighting and check if it improves accuracy.
# ---------------------------------------------------------------
print("\nQ32 - SVM with class weighting on imbalanced data")
X, y = make_classification(
    n_samples=1000, n_features=10, weights=[0.95, 0.05], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

svm_plain = SVC(kernel="rbf")
svm_plain.fit(X_train, y_train)
y_pred_plain = svm_plain.predict(X_test)

svm_weighted = SVC(kernel="rbf", class_weight="balanced")
svm_weighted.fit(X_train, y_train)
y_pred_weighted = svm_weighted.predict(X_test)

print("Without class weighting:")
print("  Accuracy:", accuracy_score(y_test, y_pred_plain))
print("  Recall (minority class):", recall_score(y_test, y_pred_plain))
print("With class_weight='balanced':")
print("  Accuracy:", accuracy_score(y_test, y_pred_weighted))
print("  Recall (minority class):", recall_score(y_test, y_pred_weighted))
# Note: plain accuracy might look similar (or even drop slightly) but
# recall on the minority class usually improves a lot with weighting -
# that's the actual benefit on imbalanced data.


# ---------------------------------------------------------------
# Q33. Implement a Naive Bayes classifier for spam detection using email
# data. (small synthetic email dataset used here so it runs offline)
# ---------------------------------------------------------------
print("\nQ33 - Naive Bayes spam detection")
emails = [
    "win a free lottery prize click now",
    "urgent your account has been suspended verify now",
    "congratulations you have won a free iphone claim now",
    "limited time offer buy cheap medicines online",
    "meeting scheduled for tomorrow at 10am please confirm",
    "please review the attached project report before friday",
    "let's catch up over coffee this weekend",
    "your invoice for last month is attached",
    "free money click this link to claim now",
    "reminder submit your assignment by tonight",
]
labels = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]   # 1 = spam, 0 = not spam

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.3, random_state=42
)

spam_model = MultinomialNB()
spam_model.fit(X_train, y_train)
y_pred = spam_model.predict(X_test)

print("Accuracy on spam detection (toy dataset):", accuracy_score(y_test, y_pred))


# ---------------------------------------------------------------
# Q34. Train an SVM Classifier and a Naive Bayes Classifier on the same
# dataset and compare their accuracy.
# ---------------------------------------------------------------
print("\nQ34 - SVM vs Naive Bayes on Breast Cancer dataset")
cancer = datasets.load_breast_cancer()
X, y = cancer.data, cancer.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

svm_model = SVC(kernel="rbf").fit(X_train, y_train)
nb_model = GaussianNB().fit(X_train, y_train)

print("SVM accuracy        :", accuracy_score(y_test, svm_model.predict(X_test)))
print("Naive Bayes accuracy:", accuracy_score(y_test, nb_model.predict(X_test)))


# ---------------------------------------------------------------
# Q35. Perform feature selection before training a Naive Bayes classifier
# and compare results.
# ---------------------------------------------------------------
print("\nQ35 - Feature selection + Naive Bayes")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# baseline - all features
nb_all = GaussianNB().fit(X_train, y_train)
acc_all = accuracy_score(y_test, nb_all.predict(X_test))

# select the top 10 features
selector = SelectKBest(score_func=f_classif, k=10)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

nb_selected = GaussianNB().fit(X_train_sel, y_train)
acc_selected = accuracy_score(y_test, nb_selected.predict(X_test_sel))

print("Accuracy with all 30 features :", acc_all)
print("Accuracy with top 10 features :", acc_selected)


# ---------------------------------------------------------------
# Q36. Train an SVM Classifier using One-vs-Rest (OvR) and One-vs-One
# (OvO) strategies on the Wine dataset and compare their accuracy.
# ---------------------------------------------------------------
print("\nQ36 - OvR vs OvO SVM on Wine dataset")
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier

X, y = datasets.load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

ovr_model = OneVsRestClassifier(SVC(kernel="linear")).fit(X_train_s, y_train)
ovo_model = OneVsOneClassifier(SVC(kernel="linear")).fit(X_train_s, y_train)

print("One-vs-Rest accuracy:", accuracy_score(y_test, ovr_model.predict(X_test_s)))
print("One-vs-One accuracy :", accuracy_score(y_test, ovo_model.predict(X_test_s)))
# Note: SVC itself uses OvO internally by default for multi-class problems,
# this question just shows the explicit comparison using the wrappers.


# ---------------------------------------------------------------
# Q37. Train an SVM Classifier using Linear, Polynomial and RBF kernels on
# the Breast Cancer dataset and compare their accuracy.
# ---------------------------------------------------------------
print("\nQ37 - Linear vs Polynomial vs RBF kernel on Breast Cancer dataset")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

for kernel in ["linear", "poly", "rbf"]:
    model = SVC(kernel=kernel)
    model.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    print(f"Kernel = {kernel:8s} -> Accuracy = {acc:.4f}")


# ---------------------------------------------------------------
# Q38. Train an SVM Classifier using Stratified K-Fold Cross-Validation
# and compute the average accuracy.
# ---------------------------------------------------------------
print("\nQ38 - Stratified K-Fold CV with SVM")
X, y = datasets.load_wine(return_X_y=True)
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = SVC(kernel="rbf")
scores = cross_val_score(model, X_s, y, cv=skf, scoring="accuracy")

print("Fold-wise accuracy scores:", scores)
print("Average accuracy across folds:", scores.mean())


# ---------------------------------------------------------------
# Q39. Train a Naive Bayes classifier using different prior probabilities
# and compare performance.
# ---------------------------------------------------------------
print("\nQ39 - Naive Bayes with different prior probabilities")
X, y = datasets.load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# default priors learnt from training data
nb_default = GaussianNB().fit(X_train, y_train)
acc_default = accuracy_score(y_test, nb_default.predict(X_test))

# manually setting equal priors for all 3 classes
nb_equal_priors = GaussianNB(priors=[1/3, 1/3, 1/3]).fit(X_train, y_train)
acc_equal = accuracy_score(y_test, nb_equal_priors.predict(X_test))

# skewed priors favouring class 0
nb_skewed = GaussianNB(priors=[0.7, 0.15, 0.15]).fit(X_train, y_train)
acc_skewed = accuracy_score(y_test, nb_skewed.predict(X_test))

print("Accuracy with default (learned) priors:", acc_default)
print("Accuracy with equal priors             :", acc_equal)
print("Accuracy with skewed priors            :", acc_skewed)


# ---------------------------------------------------------------
# Q40. Perform Recursive Feature Elimination (RFE) before training an SVM
# Classifier and compare accuracy.
# ---------------------------------------------------------------
print("\nQ40 - RFE + SVM on Breast Cancer dataset")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# RFE needs an estimator that exposes feature importance/coef_, so a
# linear kernel SVM is used here
svm_all = SVC(kernel="linear").fit(X_train_s, y_train)
acc_all = accuracy_score(y_test, svm_all.predict(X_test_s))

rfe = RFE(estimator=SVC(kernel="linear"), n_features_to_select=10)
X_train_rfe = rfe.fit_transform(X_train_s, y_train)
X_test_rfe = rfe.transform(X_test_s)

svm_rfe = SVC(kernel="linear").fit(X_train_rfe, y_train)
acc_rfe = accuracy_score(y_test, svm_rfe.predict(X_test_rfe))

print("Accuracy with all 30 features    :", acc_all)
print("Accuracy with top 10 RFE features:", acc_rfe)


# ---------------------------------------------------------------
# Q41. Train an SVM Classifier and evaluate its performance using
# Precision, Recall and F1-Score instead of accuracy.
# ---------------------------------------------------------------
print("\nQ41 - Precision, Recall, F1-Score for SVM")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = SVC(kernel="rbf").fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-Score :", f1_score(y_test, y_pred))
print("\nFull classification report:\n", classification_report(y_test, y_pred))


# ---------------------------------------------------------------
# Q42. Train a Naive Bayes Classifier and evaluate its performance using
# Log Loss (Cross-Entropy Loss).
# ---------------------------------------------------------------
print("\nQ42 - Log Loss for Naive Bayes")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GaussianNB().fit(X_train, y_train)
y_proba = model.predict_proba(X_test)

print("Log Loss:", log_loss(y_test, y_proba))


# ---------------------------------------------------------------
# Q43. Train an SVM Classifier and visualize the Confusion Matrix using
# seaborn.
# ---------------------------------------------------------------
print("\nQ43 - Confusion matrix for SVM (seaborn heatmap)")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = SVC(kernel="rbf").fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - SVM on Breast Cancer Dataset")
plt.savefig("q43_confusion_matrix.png")
plt.close()
print("Saved confusion matrix plot -> q43_confusion_matrix.png")


# ---------------------------------------------------------------
# Q44. Train an SVM Regressor (SVR) and evaluate its performance using
# Mean Absolute Error (MAE) instead of MSE.
# ---------------------------------------------------------------
print("\nQ44 - MAE for SVR")
try:
    housing = datasets.fetch_california_housing()
    X, y = housing.data, housing.target
except Exception as e:
    print("Could not download California housing dataset, using a synthetic one instead.", e)
    X, y = datasets.make_regression(n_samples=2000, n_features=8, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

svr = SVR(kernel="rbf").fit(X_train_s, y_train)
y_pred = svr.predict(X_test_s)

print("MAE on California housing dataset:", mean_absolute_error(y_test, y_pred))


# ---------------------------------------------------------------
# Q45. Train a Naive Bayes classifier and evaluate its performance using
# the ROC-AUC score.
# ---------------------------------------------------------------
print("\nQ45 - ROC-AUC score for Naive Bayes")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GaussianNB().fit(X_train, y_train)
y_proba = model.predict_proba(X_test)[:, 1]   # probability of the positive class

print("ROC-AUC score:", roc_auc_score(y_test, y_proba))


# ---------------------------------------------------------------
# Q46. Train an SVM Classifier and visualize the Precision-Recall Curve.
# ---------------------------------------------------------------
print("\nQ46 - Precision-Recall curve for SVM")
X, y = datasets.load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# need probability estimates for the PR curve, so probability=True
model = SVC(kernel="rbf", probability=True).fit(X_train_s, y_train)
y_scores = model.predict_proba(X_test_s)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_test, y_scores)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, marker=".")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - SVM on Breast Cancer Dataset")
plt.grid(True)
plt.savefig("q46_precision_recall_curve.png")
plt.close()
print("Saved precision-recall curve plot -> q46_precision_recall_curve.png")


print("\nAll done! Plots have been saved in the current working directory.")

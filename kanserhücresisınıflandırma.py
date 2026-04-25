import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#Warning kapatma)
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore")

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc

#----------------ROC İÇİN---------------
def plot_roc(model, X_test, y_test, model_name):
    y_prob = model.predict_proba(X_test)[:,1]
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{model_name} AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.show()

    return roc_auc



df = pd.read_csv("kanser_hücresi_sınıflandırma_data.csv")

print(df.head())
print(df.tail())
print(df.info())
print(df.shape)

print("\n",df["diagnosis"].value_counts())  # M kötü, B iyi

df.hist(figsize=(20,15))

# gereksiz sütunları sil
df = df.drop("id", axis=1)
df = df.drop("Unnamed: 32", axis=1)

X = df.iloc[:,1:]
y = df["diagnosis"]

# label encoding (M=1, B=0)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ölçeklendirme
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#sonuçları tutmak için
model_names = []
accuracies = []

# ---------------- LOGISTIC REGRESYON ----------------
from sklearn.linear_model import LogisticRegression

parametreler = [
    {"solver":["liblinear"],"penalty":["l1","l2"],"C":[0.001,0.01,0.1,1,10,100],"max_iter":[100,500]},
    {"solver":["lbfgs"],"penalty":["l2"],"C":[0.001,0.01,0.1,1,10,100],"max_iter":[100,500]},
    {"solver":["saga"],"penalty":["l1","l2"],"C":[0.001,0.01,0.1,1,10],"max_iter":[500]}
]

grid = GridSearchCV(LogisticRegression(), parametreler, cv=5)
grid.fit(X_train,y_train)

print("\nEn iyi Logistic Regression parametreleri:", grid.best_params_)
print("Best CV Score:", grid.best_score_)


model = grid.best_estimator_
y_pred = model.predict(X_test)

print("\n---------- Logistic Regression -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)


model_names.append("Logistic")
accuracies.append(acc)


ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("Logistic Regression CM")
plt.show()


print(classification_report(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:,1]

roc_auc_log = plot_roc(model, X_test, y_test, "Logistic Regression")

# ---------------- KNN ----------------
from sklearn.neighbors import KNeighborsClassifier

parametreler = {
    "n_neighbors":[3,5,7,9,11],
    "weights":["uniform","distance"],
    "metric":["minkowski","manhattan"]
}
grid = GridSearchCV(KNeighborsClassifier(),parametreler, cv=5)
grid.fit(X_train, y_train)


print("\nEn iyi KNN parametreleri:", grid.best_params_)
print("Best CV Score:", grid.best_score_)


model = grid.best_estimator_
y_pred = model.predict(X_test)


print("\n---------- KNN -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)


model_names.append("KNN")
accuracies.append(acc)


ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("KNN CM")
plt.show()


print(classification_report(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:,1]

roc_auc_knn = plot_roc(model, X_test, y_test, "KNN")

# ---------------- DECISION TREE ----------------
from sklearn.tree import DecisionTreeClassifier

parametreler = {
    "criterion":["gini","entropy"],
    "splitter":["best","random"],
    "max_depth":[2,3,4,5,6,7,8,9,10],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,4],
    "max_features":[None,"sqrt","log2"]
}

grid = GridSearchCV(DecisionTreeClassifier(),parametreler, cv=5)
grid.fit(X_train, y_train)


print("\nEn iyi Decision Tree parametreleri:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

model = grid.best_estimator_
y_pred = model.predict(X_test)

print("\n---------- Decision Tree -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

model_names.append("Decision Tree")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("Decision Tree CM")
plt.show()


print(classification_report(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:,1]

roc_auc_dt = plot_roc(model, X_test, y_test, "Decision Tree")

# ---------------- RANDOM FOREST ----------------
from sklearn.ensemble import RandomForestClassifier

parametreler = {
    "n_estimators":[100,200],
    "criterion":["gini","entropy"],
    "max_depth":[None,2,5,10],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2],
    "bootstrap":[True]
}

grid = GridSearchCV(RandomForestClassifier(),parametreler, cv=3)
grid.fit(X_train, y_train)

print("\nEn iyi Random Forest parametreleri:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

model = grid.best_estimator_
y_pred = model.predict(X_test)

print("\n---------- Random Forest -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

model_names.append("Random Forest")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("Random Forest CM")
plt.show()

print(classification_report(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:,1]

roc_auc_rf = plot_roc(model, X_test, y_test, "Random Forest")


# ---------------- NAIVE BAYES ----------------
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n---------- Naive Bayes -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)


model_names.append("Naive Bayes")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("Naive Bayes CM")
plt.show()


print(classification_report(y_test, y_pred))

y_prob = model.predict_proba(X_test)[:,1]

roc_auc_nb = plot_roc(model, X_test, y_test, "Naive Bayes")


# ---------------- SVM GRID ----------------
from sklearn.svm import SVC

parametreler = {
    "kernel":["linear","rbf","poly"],
    "C":[0.1,1,10],
    "gamma":["scale","auto"],
    "degree":[2,3]
}

grid = GridSearchCV(SVC(probability=True),parametreler,cv=5)

grid.fit(X_train, y_train)

print("\nEn iyi SVM Grid parametreleri:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

print("\n---------- SVM Grid -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

model_names.append("SVM Grid")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("SVM Grid CM")
plt.show()

print(classification_report(y_test, y_pred))

y_prob = best_model.predict_proba(X_test)[:,1]

roc_auc_svm_grid = plot_roc(best_model, X_test, y_test, "SVM Grid")


# ---------------- SVM OPTUNA ----------------
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    model = SVC(
        kernel=trial.suggest_categorical("kernel",["linear","rbf","poly"]),
        C=trial.suggest_float("C",0.01,10),
        gamma=trial.suggest_categorical("gamma",["scale","auto"]),
        degree=trial.suggest_int("degree",2,4),
        probability=True
    )
    return cross_val_score(model, X_train, y_train, cv=5).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

model = SVC(**study.best_params, probability=True)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("En iyi parametreler:", study.best_params) 

print("\n---------- SVM Optuna -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

model_names.append("SVM Optuna")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("SVM Optuna CM")
plt.show()

print(classification_report(y_test, y_pred))

roc_auc_svm_optuna = plot_roc(model, X_test, y_test, "SVM Optuna")


# ---------------- ADABOOST ----------------
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

def objective(trial):
    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=trial.suggest_int("max_depth",1,3)),
        n_estimators=trial.suggest_int("n_estimators",50,200),
        learning_rate=trial.suggest_float("learning_rate",0.01,1.0)
    )
    return cross_val_score(model, X_train, y_train, cv=5).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

best = study.best_params

model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=best["max_depth"]),
    n_estimators=best["n_estimators"],
    learning_rate=best["learning_rate"]
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("En iyi parametreler:", study.best_params)

print("\n---------- AdaBoost -----------\n")
print(confusion_matrix(y_test, y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

model_names.append("AdaBoost")
accuracies.append(acc)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot()
plt.title("AdaBoost CM")
plt.show()


print(classification_report(y_test, y_pred))

roc_auc_ada = plot_roc(model, X_test, y_test, "AdaBoost")


# ---------------- SON KARŞILAŞTIRMA ----------------
print("\n MODEL KARŞILAŞTIRMA\n")

for i in range(len(model_names)):
    print(f"{model_names[i]}: {accuracies[i]:.4f}")

plt.figure(figsize=(8,5))

bars = plt.barh(model_names, accuracies)

plt.xlabel("Accuracy")
plt.title("Model Karşılaştırma")
plt.xlim(0.7, 1.0)


for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.002, bar.get_y() + bar.get_height()/2,
             f"{width:.4f}",
             va='center')

plt.show()


#ROC Karşılaştırma
roc_results = {
    "Logistic": roc_auc_log,
    "KNN": roc_auc_knn,
    "Decision Tree": roc_auc_dt,
    "Random Forest": roc_auc_rf,
    "SVM Grid": roc_auc_svm_grid,
    "SVM Optuna": roc_auc_svm_optuna,
    "AdaBoost": roc_auc_ada
}

roc_df = pd.DataFrame(list(roc_results.items()), columns=["Model", "ROC-AUC"])
roc_df = roc_df.sort_values(by="ROC-AUC", ascending=False)

print("\nROC-AUC KARŞILAŞTIRMA\n")
print(roc_df)

plt.figure(figsize=(8,5))
plt.barh(roc_df["Model"], roc_df["ROC-AUC"])
plt.xlabel("ROC-AUC")
plt.title("Model ROC-AUC Karşılaştırma")
plt.xlim(0.7, 1.0)
plt.show()
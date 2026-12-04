"""
Autorzy: Szymon Witowski s29099, Maciej Kupcewicz-Szwoch s29467

Problem: klasyfikacja banknotow i zmian nowotworowych za pomoca drzewa
decyzyjnego i SVM

Dane wejsciowe:
- Banknote: 4 cechy obrazu banknotu, klasa 0 lub 1
- Breast Cancer: 30 cech obrazu jader komorkowych, zmiana zlosliwa lub lagodna

Program dzieli dane na zbior treningowy i testowy, skaluje cechy dla SVM
oraz trenuje drzewo decyzyjne, SVM Linear i SVM RBF
Porownuje parametry C i gamma, oblicza accuracy i F1, wyswietla macierze
pomylek, drzewa decyzyjne, wykresy PCA oraz predykcje dla 3 probek

Instalacja: pip install pandas matplotlib seaborn scikit-learn
Uruchomienie: python svm.py

Zrodla danych:
Banknote: https://archive.ics.uci.edu/dataset/267/banknote+authentication
Breast Cancer: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.datasets import load_breast_cancer

sns.set_theme(style="whitegrid")


def evaluate_model(name, model, X_test, y_test):
    """Ocenia wytrenowany model na danych testowych

    name - nazwa modelu
    model - wytrenowany klasyfikator
    X_test - cechy danych testowych
    y_test - rzeczywiste klasy danych testowych

    Wypisuje accuracy i F1 macro oraz wyswietla macierz pomylek
    Funkcja nie zwraca wartosci
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"{name}: Accuracy = {accuracy:.2%}, F1 (macro) = {f1:.2f}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


def banknote_classification():
    """Klasyfikuje banknoty na podstawie czterech cech obrazu

    Wczytuje dane z pliku CSV, dzieli je na trening i test oraz trenuje
    drzewo decyzyjne i SVM z kernelami Linear i RBF
    Porownuje parametry SVM i pokazuje wyniki oraz przykladowe predykcje
    """
    print("\n========== Banknote ==========")

    # Wczytanie danych
    # https://archive.ics.uci.edu/dataset/267/banknote+authentication
    columns = ["variance", "skewness", "curtosis", "entropy", "class"]
    df = pd.read_csv("data_banknote_authentication.csv", names=columns)
    X = df.drop(columns="class")
    y = df["class"]

    # Podzial danych 75% trening i 25% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print("Dane treningowe:", len(X_train))
    print("Dane testowe:", len(X_test))
    print()

    # Skalowanie danych dla SVM
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Drzewo decyzyjne (Gini)
    dt = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    evaluate_model("Decision Tree", dt, X_test, y_test)

    plt.figure(figsize=(20, 10))
    plot_tree(dt, feature_names=list(X.columns), filled=True, rounded=True)
    plt.title("Banknote - Decision Tree")
    plt.show()

    # SVM liniowy
    linear = SVC(kernel="linear", C=1)
    linear.fit(X_train_s, y_train)
    evaluate_model("SVM Linear", linear, X_test_s, y_test)

    # SVM RBF
    rbf = SVC(kernel="rbf", C=1, gamma="scale")
    rbf.fit(X_train_s, y_train)
    evaluate_model("SVM RBF", rbf, X_test_s, y_test)

    # Porownanie C
    print("\nSVM Linear - porownanie C (Accuracy):")
    for c in [0.1, 1, 10]:
        model = SVC(kernel="linear", C=c)
        model.fit(X_train_s, y_train)
        print(f"C = {c}: {model.score(X_test_s, y_test):.2%}")

    # Porownanie gamma
    print("\nSVM RBF - porownanie gamma (C=1, Accuracy):")
    for gamma in [0.01, "scale", 1]:
        model = SVC(kernel="rbf", C=1, gamma=gamma)
        model.fit(X_train_s, y_train)
        print(f"gamma = {gamma}: {model.score(X_test_s, y_test):.2%}")

    # Wizualizacja danych PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_s)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_train.to_numpy(), palette="coolwarm")
    plt.title("Banknote - PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()

    # Klasyfikacja 3 probek testowych
    sample = X_test.iloc[:3]
    sample_s = scaler.transform(sample)
    print("\nPrzykladowe dane (3 probki):")
    print(sample.to_string(index=False))
    print("\nRzeczywiste klasy:", y_test.iloc[:3].to_numpy())
    print("Decision Tree:   ", dt.predict(sample))
    print("SVM Linear:      ", linear.predict(sample_s))
    print("SVM RBF:         ", rbf.predict(sample_s))


def breast_cancer_classification():
    """Klasyfikuje zmiany nowotworowe jako zlosliwe lub lagodne

    Wczytuje zbior Breast Cancer z biblioteki scikit-learn
    Trenuje te same modele co dla Banknote na 30 cechach wejsciowych
    Porownuje parametry SVM i pokazuje wyniki oraz przykladowe predykcje
    """
    print("\n========== Breast Cancer ==========")

    # Wczytanie danych
    # https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    # Podzial danych 75% trening i 25% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print("Dane treningowe:", len(X_train))
    print("Dane testowe:", len(X_test))
    print()

    # Skalowanie danych dla SVM
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Drzewo decyzyjne (Gini)
    dt = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    evaluate_model("Decision Tree", dt, X_test, y_test)

    plt.figure(figsize=(20, 10))
    plot_tree(dt, feature_names=list(X.columns), filled=True, rounded=True)
    plt.title("Breast Cancer - Decision Tree")
    plt.show()

    # SVM liniowy
    linear = SVC(kernel="linear", C=1)
    linear.fit(X_train_s, y_train)
    evaluate_model("SVM Linear", linear, X_test_s, y_test)

    # SVM RBF
    rbf = SVC(kernel="rbf", C=1, gamma="scale")
    rbf.fit(X_train_s, y_train)
    evaluate_model("SVM RBF", rbf, X_test_s, y_test)

    # Porownanie C
    print("\nSVM Linear - porownanie C (Accuracy):")
    for c in [0.1, 1, 10]:
        model = SVC(kernel="linear", C=c)
        model.fit(X_train_s, y_train)
        print(f"C = {c}: {model.score(X_test_s, y_test):.2%}")

    # Porownanie gamma
    print("\nSVM RBF - porownanie gamma (C=1, Accuracy):")
    for gamma in [0.01, "scale", 1]:
        model = SVC(kernel="rbf", C=1, gamma=gamma)
        model.fit(X_train_s, y_train)
        print(f"gamma = {gamma}: {model.score(X_test_s, y_test):.2%}")

    # Wizualizacja danych PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_s)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_train.to_numpy(), palette="coolwarm")
    plt.title("Breast Cancer - PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()

    # Klasyfikacja 3 probek testowych
    sample = X_test.iloc[:3]
    sample_s = scaler.transform(sample)
    print("\nPrzykladowe dane (4 z 30 cech):")
    print(sample.iloc[:, :4].to_string(index=False))
    print("Klasy: 0 - zlosliwa, 1 - lagodna")
    print("\nRzeczywiste klasy:", y_test.iloc[:3].to_numpy())
    print("Decision Tree:   ", dt.predict(sample))
    print("SVM Linear:      ", linear.predict(sample_s))
    print("SVM RBF:         ", rbf.predict(sample_s))


if __name__ == "__main__":
    banknote_classification()
    breast_cancer_classification()

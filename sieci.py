"""
Autorzy: Szymon Witowski s29099, Maciej Kupcewicz-Szwoch s29467

Problem: klasyfikacja za pomoca sieci neuronowych (PyTorch)

Zadania:
1. Banknote - siec neuronowa porownana z drzewem decyzyjnym i SVM z poprzednich cwiczen
2. CIFAR10 - rozpoznawanie zwierzat i pojazdow (siec konwolucyjna)
3. Fashion-MNIST - rozpoznawanie ubran, dwa rozmiary sieci (mala i duza)
4. Wlasny przypadek - rozpoznawanie gatunku pingwina (Palmer Penguins)
   na podstawie 4 pomiarow ciala

Macierz pomylek rysujemy w kazdym zadaniu, wykresy zapisuja sie w folderze wykresy

Instalacja: pip install torch torchvision pandas matplotlib seaborn scikit-learn
Uruchomienie: python sieci.py
(CIFAR10 i Fashion-MNIST torchvision pobiera sam do folderu dane)

Zrodla danych:
Banknote: https://archive.ics.uci.edu/dataset/267/banknote+authentication
CIFAR10: https://www.cs.toronto.edu/~kriz/cifar.html
Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
Palmer Penguins: https://github.com/allisonhorst/palmerpenguins
(plik: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv)
"""

import os
import time
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

sns.set_theme(style="whitegrid")
os.makedirs("wykresy", exist_ok=True)


def trenuj(model, X_train, y_train, epochs, batch_size=64, lr=0.001):
    """Uczy siec neuronowa (funkcja straty CrossEntropy, optymalizator Adam)

    model - siec (nn.Sequential), na wyjsciu tyle liczb ile jest klas
    X_train - dane uczace (tensor float)
    y_train - klasy danych uczacych (tensor long)
    epochs - liczba epok
    batch_size - ile probek liczymy naraz
    lr - krok uczenia
    Dla kazdej epoki wypisuje strate i accuracy na danych uczacych
    Funkcja nie zwraca wartosci
    """
    funkcja_straty = nn.CrossEntropyLoss()
    optymalizator = torch.optim.Adam(model.parameters(), lr=lr)
    for epoka in range(epochs):
        model.train()
        kolejnosc = torch.randperm(len(X_train))  # tasowanie danych w kazdej epoce
        suma_strat = 0
        poprawne = 0
        for i in range(0, len(X_train), batch_size):
            idx = kolejnosc[i:i + batch_size]
            wyjscie = model(X_train[idx])
            strata = funkcja_straty(wyjscie, y_train[idx])
            optymalizator.zero_grad()
            strata.backward()
            optymalizator.step()
            suma_strat += strata.item() * len(idx)
            poprawne += (wyjscie.argmax(1) == y_train[idx]).sum().item()
        print(f"Epoka {epoka + 1}/{epochs}: strata = {suma_strat / len(X_train):.4f}, "
              f"accuracy = {poprawne / len(X_train):.2%}")


def przewiduj(model, X):
    """Zwraca klasy przewidziane przez siec dla danych X (tablica numpy)

    model - nauczona siec
    X - dane wejsciowe (tensor float)
    Dane liczymy po 1000 probek, zeby nie zabraklo pamieci
    """
    model.eval()
    wyniki = []
    with torch.no_grad():
        for i in range(0, len(X), 1000):
            wyniki.append(model(X[i:i + 1000]).argmax(1))
    return torch.cat(wyniki).numpy()


def macierz_pomylek(y_true, y_pred, nazwy_klas, tytul):
    """Rysuje macierz pomylek i zapisuje ja do folderu wykresy

    y_true - rzeczywiste klasy
    y_pred - klasy przewidziane przez model
    nazwy_klas - lista nazw klas (opisy osi)
    tytul - tytul wykresu i nazwa pliku PNG
    Funkcja nie zwraca wartosci
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=nazwy_klas, yticklabels=nazwy_klas)
    plt.title(tytul)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("wykresy/" + tytul + ".png")
    plt.show()


def zadanie1_banknote():
    """Zadanie 1: siec neuronowa na zbiorze Banknote

    Uzywamy tego samego zbioru i tego samego podzialu danych co w svm.py
    Ucza sie: siec neuronowa, drzewo decyzyjne i SVM, na koncu porownujemy
    accuracy i F1 wszystkich modeli, rysujemy macierz pomylek sieci
    """
    print("\n========== Zadanie 1: Banknote ==========")

    # Wczytanie danych
    # https://archive.ics.uci.edu/dataset/267/banknote+authentication
    columns = ["variance", "skewness", "curtosis", "entropy", "class"]
    df = pd.read_csv("data_banknote_authentication.csv", names=columns)
    X = df.drop(columns="class")
    y = df["class"]

    # Podzial danych 75% trening i 25% test (tak samo jak w svm.py)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Skalowanie danych (siec i SVM tego potrzebuja)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Siec neuronowa: 4 cechy -> 8 neuronow -> 4 neurony -> 2 wyjscia (klasa 0 lub 1)
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
    )
    print(model)
    X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values)
    trenuj(model, X_train_t, y_train_t, epochs=100, batch_size=32)
    y_pred_nn = przewiduj(model, torch.tensor(X_test_s, dtype=torch.float32))

    # Drzewo decyzyjne i SVM RBF (te same parametry co w svm.py)
    dt = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    rbf = SVC(kernel="rbf", C=1, gamma="scale")
    rbf.fit(X_train_s, y_train)

    # Porownanie wynikow
    wyniki = {
        "Siec neuronowa": y_pred_nn,
        "Decision Tree": dt.predict(X_test),
        "SVM RBF": rbf.predict(X_test_s),
    }
    print("\nPorownanie na zbiorze testowym:")
    for nazwa, y_pred in wyniki.items():
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        print(f"{nazwa}: Accuracy = {acc:.2%}, F1 (macro) = {f1:.3f}")

    macierz_pomylek(y_test, y_pred_nn, ["0", "1"], "Banknote - siec neuronowa")


def zadanie2_cifar10():
    """Zadanie 2: rozpoznawanie zwierzat i pojazdow na zbiorze CIFAR10

    Siec konwolucyjna: 2 x (Conv2d + MaxPool2d) i dwie warstwy Linear
    Wypisuje accuracy, raport dla kazdej klasy, macierz pomylek
    i przykladowe predykcje dla 5 obrazow testowych
    """
    print("\n========== Zadanie 2: CIFAR10 ==========")
    klasy = ["airplane", "automobile", "bird", "cat", "deer",
             "dog", "frog", "horse", "ship", "truck"]

    # Wczytanie danych, obrazy (N, 32, 32, 3) zamieniamy na (N, 3, 32, 32)
    # a piksele 0-255 na liczby 0-1
    zbior_train = datasets.CIFAR10("dane", train=True, download=True)
    zbior_test = datasets.CIFAR10("dane", train=False, download=True)
    X_train = torch.tensor(zbior_train.data).permute(0, 3, 1, 2).float() / 255.0
    X_test = torch.tensor(zbior_test.data).permute(0, 3, 1, 2).float() / 255.0
    y_train = torch.tensor(zbior_train.targets)
    y_test = torch.tensor(zbior_test.targets)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 6 * 6, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    print(model)
    trenuj(model, X_train, y_train, epochs=10, batch_size=64)

    y_pred = przewiduj(model, X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nCIFAR10: Accuracy na zbiorze testowym = {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=klasy))
    macierz_pomylek(y_test, y_pred, klasy, "CIFAR10 - macierz pomylek")

    # Klasyfikacja 5 przykladowych obrazow
    print("Przykladowe predykcje (prawdziwa -> przewidziana):")
    for i in range(5):
        print(f"  {klasy[y_test[i]]} -> {klasy[y_pred[i]]}")


def zadanie3_fashion():
    """Zadanie 3: rozpoznawanie ubran na zbiorze Fashion-MNIST, dwa rozmiary sieci

    Mala siec ma jedna warstwe ukryta (16 neuronow), duza ma trzy (512, 256, 128)
    Obie ucza sie tak samo (Adam, 10 epok), porownujemy liczbe parametrow,
    czas uczenia i accuracy oraz rysujemy macierz pomylek dla obu sieci
    """
    print("\n========== Zadanie 3: Fashion-MNIST ==========")
    klasy = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
             "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

    # Wczytanie danych, piksele 0-255 zamieniamy na liczby 0-1
    zbior_train = datasets.FashionMNIST("dane", train=True, download=True)
    zbior_test = datasets.FashionMNIST("dane", train=False, download=True)
    X_train = zbior_train.data.float() / 255.0
    X_test = zbior_test.data.float() / 255.0
    y_train = zbior_train.targets
    y_test = zbior_test.targets

    mala = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 16),
        nn.ReLU(),
        nn.Linear(16, 10),
    )
    duza = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    wyniki = []
    for nazwa, model in [("mala", mala), ("duza", duza)]:
        print(f"\n--- Siec {nazwa} ---")
        torch.manual_seed(42)
        start = time.time()
        trenuj(model, X_train, y_train, epochs=10, batch_size=128)
        czas = time.time() - start

        y_pred = przewiduj(model, X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Siec {nazwa}: Accuracy na zbiorze testowym = {acc:.2%}")
        print(classification_report(y_test, y_pred, target_names=klasy))
        macierz_pomylek(y_test, y_pred, klasy, "Fashion-MNIST - siec " + nazwa)
        liczba_parametrow = sum(p.numel() for p in model.parameters())
        wyniki.append((nazwa, liczba_parametrow, acc, czas))

    print("\nPorownanie rozmiarow sieci:")
    for nazwa, parametry, acc, czas in wyniki:
        print(f"Siec {nazwa}: parametry = {parametry}, Accuracy = {acc:.2%}, czas uczenia = {czas:.0f} s")


def zadanie4_pingwiny():
    """Zadanie 4: wlasny przypadek - rozpoznawanie gatunku pingwina (Palmer Penguins)

    Zbior ma 344 pingwiny z 3 gatunkow (Adelie, Chinstrap, Gentoo)
    Siec rozpoznaje gatunek na podstawie 4 pomiarow: dlugosc i grubosc dziobu,
    dlugosc skrzydla (flipper) i masa ciala
    Pokazuje wizualizacje danych, macierz pomylek i predykcje dla 3 probek testowych
    """
    print("\n========== Zadanie 4: Palmer Penguins ==========")
    klasy = ["Adelie", "Chinstrap", "Gentoo"]
    cechy = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

    # Wczytanie danych, usuwamy 2 pingwiny, ktore nie maja pomiarow
    # https://github.com/allisonhorst/palmerpenguins
    df = pd.read_csv("penguins.csv")
    df = df.dropna(subset=cechy)
    X = df[cechy]
    y = df["species"].map({"Adelie": 0, "Chinstrap": 1, "Gentoo": 2})
    print("Liczba pingwinow:", len(df))
    print(df["species"].value_counts())

    # Wizualizacja danych: kazda cecha z kazda, kolor = gatunek
    wykres = sns.pairplot(df[cechy + ["species"]], hue="species")
    wykres.savefig("wykresy/Penguins - wizualizacja danych.png")
    plt.show()

    # Podzial danych 75% trening i 25% test oraz skalowanie
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Siec neuronowa: 4 cechy -> 16 neuronow -> 8 neuronow -> 3 wyjscia (gatunki)
    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 3),
    )
    print(model)
    X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values)
    trenuj(model, X_train_t, y_train_t, epochs=100, batch_size=16)

    y_pred = przewiduj(model, torch.tensor(X_test_s, dtype=torch.float32))
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy na zbiorze testowym = {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=klasy))
    macierz_pomylek(y_test, y_pred, klasy, "Penguins - macierz pomylek")

    # Klasyfikacja 3 probek testowych
    print("Przykladowe dane (3 probki):")
    print(X_test.iloc[:3].to_string(index=False))
    print("Rzeczywiste gatunki:", [klasy[k] for k in y_test.iloc[:3]])
    print("Przewidziane:       ", [klasy[k] for k in y_pred[:3]])


if __name__ == "__main__":
    zadanie1_banknote()
    zadanie2_cifar10()
    zadanie3_fashion()
    zadanie4_pingwiny()

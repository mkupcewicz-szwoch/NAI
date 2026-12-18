# Sieci neuronowe do klasyfikacji – Banknote, CIFAR10, Fashion-MNIST, pingwiny

## Autorzy
- Szymon Witowski s29099
- Maciej Kupcewicz-Szwoch s29467

## Opis problemu

Klasyfikacja danych za pomocą sieci neuronowych (PyTorch).

1. **Banknote** – sieć neuronowa porównana z drzewem decyzyjnym i SVM z poprzednich ćwiczeń (ten sam zbiór i ten sam podział 75/25).
2. **CIFAR10** – rozpoznawanie zwierząt i pojazdów (sieć konwolucyjna).
3. **Fashion-MNIST** – rozpoznawanie ubrań, dwa rozmiary sieci (mała i duża).
4. **Własny przypadek** – rozpoznawanie gatunku pingwina (Palmer Penguins) na podstawie 4 pomiarów ciała.

Macierz pomyłek jest rysowana w każdym zadaniu (`wykresy/`).

## Instalacja

```bash
pip install torch torchvision pandas matplotlib seaborn scikit-learn
```

## Uruchomienie

Umieść `data_banknote_authentication.csv` obok `sieci.py`.

```bash
python sieci.py
```

CIFAR10 i Fashion-MNIST torchvision pobiera sam do folderu `dane` przy pierwszym uruchomieniu. Zbiór Palmer Penguins jest w pliku `penguins.csv`.

## Źródła danych

- Banknote: https://archive.ics.uci.edu/dataset/267/banknote+authentication
- CIFAR10: https://www.cs.toronto.edu/~kriz/cifar.html
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- Palmer Penguins: https://github.com/allisonhorst/palmerpenguins (plik CSV: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv)

## Wyniki

| Zadanie | Zbiór | Model | Accuracy (test) |
|---|---|---|---|
| 1 | Banknote | sieć neuronowa 4-8-4-2 (100 epok) | 100,00% (F1 1,000) |
| 1 | Banknote | Decision Tree (max_depth=4) | 97,08% (F1 0,971) |
| 1 | Banknote | SVM RBF (C=1, gamma=scale) | 100,00% (F1 1,000) |
| 2 | CIFAR10 | CNN (2 x Conv2D + MaxPooling, 167 562 parametrów) | 65,88% |
| 3 | Fashion-MNIST | mała sieć (1 warstwa ukryta, 12 730 parametrów) | 85,30% (5 s) |
| 3 | Fashion-MNIST | duża sieć (3 warstwy ukryte, 567 434 parametrów) | 88,00% (25 s) |
| 4 | Palmer Penguins (3 gatunki) | sieć neuronowa 4-16-8-3 | 100,00% |

**Zadanie 1.** Na Banknote sieć i SVM RBF osiągają 100%, a drzewo decyzyjne jest najsłabsze (97,08%). Sieć potrzebowała 100 epok, po 30 epokach miała ok. 97%. Zbiór jest prosty i dobrze separowalny, więc sieć nie ma tu przewagi nad SVM. Porównanie wykonano na jednym podziale trening/test.

**Zadanie 2.** CIFAR10 jest trudniejszy (kolorowe obrazy 32x32). Prosta sieć konwolucyjna osiąga ok. 66%. Najgorzej wypadają zwierzęta, szczególnie kot i pies (macierz pomyłek: `wykresy/CIFAR10 - macierz pomylek.png`).

**Zadanie 3.** Większa sieć ma ok. 2,7 p.p. wyższą dokładność, ale ok. 44 razy więcej parametrów i ok. 5 razy dłuższy czas uczenia. Macierze pomyłek obu sieci są w `wykresy/`.

**Zadanie 4.** Sieć rozpoznaje gatunek pingwina (Adelie, Chinstrap, Gentoo) po długości i grubości dzioba, długości skrzydła i masie ciała. Zbiór jest dobrze separowalny (widać to na wykresie `Penguins - wizualizacja danych.png`), więc na 86 pingwinach testowych nie było błędów.

Pełny wydruk z konsoli: `log_konsoli.txt`.

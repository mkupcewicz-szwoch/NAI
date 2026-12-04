# Klasyfikacja danych – Banknote i Breast Cancer

## Autorzy
- Szymon Witowski s29099
- Maciej Kupcewicz-Szwoch s29467

## Opis problemu

Klasyfikacja banknotów i zmian nowotworowych za pomocą drzewa decyzyjnego i SVM.

## Dane wejściowe

- Banknote – 4 cechy obrazu banknotu
- Breast Cancer – 30 cech jąder komórkowych

## Działanie programu

Program dzieli dane na zbiór treningowy i testowy, trenuje drzewo decyzyjne oraz SVM z kernelami Linear i RBF. Porównuje wyniki dla różnych wartości C i gamma. Wyświetla metryki, macierze pomyłek, drzewa decyzyjne, wykresy PCA i przykładowe predykcje.

## Instalacja

```bash
pip install pandas matplotlib seaborn scikit-learn
```

## Uruchomienie

Umieść `data_banknote_authentication.csv` obok svm.py.

```bash
python svm.py
```

Zbiór Breast Cancer jest dostępny w bibliotece scikit-learn.

## Źródła danych

- Banknote: https://archive.ics.uci.edu/dataset/267/banknote+authentication
- Breast Cancer: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## Podsumowanie wyników

Dla Banknote najwyższą dokładność spośród podstawowych modeli uzyskał SVM RBF (100%), a dla Breast Cancer SVM Linear (98,60%).

W SVM Linear zwiększenie C z 0.1 do 10 poprawiło wynik Banknote z 97,38% do 98,54%, ale pogorszyło wynik Breast Cancer z 98,60% do 96,50%. Większe C silniej karze naruszenia marginesu.

W SVM RBF zmiana gamma z 0.01 na scale poprawiła wynik obu zbiorów. Przy gamma=1 Banknote nadal uzyskał 100%, a Breast Cancer tylko 62,94%. Gamma określa zasięg wpływu próbki. Wyniki pokazują, że dobór parametrów zależy od danych. Porównanie wykonano na jednym podziale trening/test.

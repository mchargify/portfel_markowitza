# Analiza Kwantowo-Klasyczna Portfela Markowitza

## 🎯 Cel Projektu

Zaawansowana analiza możliwości wykorzystania komputerów kwantowych w celu opisu mechanizmu rozchodzenia się zaburzeń w procesie optymalizacji na podstawie portfela Markowitza.

## 🔬 Główne Komponenty

### 1. Klasyczna Optymalizacja Markowitza (`src/classical_markowitz.py`)
- Implementacja klasycznej teorii portfela
- Analiza wrażliwości na zaburzenia
- Granica efektywności
- Metryki ryzyka i zwrotu

### 2. Kwantowa Optymalizacja Portfela (`src/quantum_markowitz.py`)
- Algorytmy kwantowe (VQE/QAOA) dla optymalizacji portfela
- Kodowanie kwantowe wag portfela
- Analiza splątania kwantowego
- Mechanizmy dekoherencji

### 3. Analiza Rozchodzenia Się Zaburzeń (`src/perturbation_analysis.py`)
- Porównanie propagacji zaburzeń: klasyczna vs kwantowa
- Analiza wzorców perturbacji
- Analiza sieciowa korelacji
- Krajobraz stabilności
- Konwergencja klasyczno-kwantowa

### 4. Generator Danych (`src/data_generator.py`)
- Syntetyczne dane rynkowe
- Scenariusze stress-testów
- Dane z przełączaniem reżimów
- Korelacje inspirowane kwantowo

## 🚀 Instalacja i Uruchomienie

### Wymagania
```bash
pip install -r requirements.txt
```

### Uruchomienie Głównej Analizy
```bash
python run_analysis.py
```

lub bezpośrednio:
```bash
python main_analysis.py
```

### Uruchomienie Testów
```bash
pytest tests/ -v
```

## 📊 Wyniki Analizy

Projekt generuje:
- **Raport tekstowy** z kluczowymi wnioskami
- **Wizualizacje** porównań klasyczno-kwantowych
- **Metryki wydajności** i stabilności
- **Analizę przewagi kwantowej**

## 🔍 Kluczowe Wnioski

### Mechanizmy Rozchodzenia Się Zaburzeń

#### Podejście Klasyczne:
- **Liniowa propagacja** przez macierz kowariancji
- **Przewidywalna wrażliwość** na perturbacje
- **Stabilne zachowanie** w większości scenariuszy

#### Podejście Kwantowe:
- **Nieliniowa propagacja** z efektami kwantowymi
- **Splątanie** modyfikuje korelacje między aktywami
- **Dekoherencja** wprowadza dodatkową niepewność
- **Amplifikacja zaburzeń** w niektórych przypadkach

### Przewaga Kwantowa

**Potencjalne korzyści:**
- Eksponencjalne przyspieszenie dla dużych portfeli (n > 50)
- Lepsze modelowanie nieliniowych korelacji
- Naturalna reprezentacja niepewności

**Obecne ograniczenia:**
- Era NISQ - ograniczona liczba kubitów
- Szumy kwantowe i błędy
- Overhead symulacji klasycznej

## 🔬 Metodologia

### 1. Generowanie Danych Testowych
- Różne rozmiary portfeli (4-15 aktywów)
- Scenariusze stress-testów
- Korelacje kwantowo-inspirowane

### 2. Optymalizacja Dual-Track
- **Klasyczna:** Solver SLSQP z ograniczeniami
- **Kwantowa:** VQE z optimizerem SPSA

### 3. Analiza Perturbacji
- Wprowadzanie kontrolowanych zaburzeń
- Monitorowanie propagacji przez system
- Porównanie mechanizmów rozchodzenia

### 4. Metryki Wydajności
- Stosunek Sharpe'a
- Wrażliwość na zaburzenia
- Konwergencja rozwiązań
- Splątanie kwantowe

## 🏗️ Struktura Projektu

```
portfel_markowitza/
├── src/
│   ├── classical_markowitz.py    # Klasyczna optymalizacja
│   ├── quantum_markowitz.py      # Kwantowa optymalizacja
│   ├── perturbation_analysis.py  # Analiza zaburzeń
│   └── data_generator.py         # Generator danych
├── tests/                        # Testy jednostkowe
├── main_analysis.py             # Główny skrypt analizy
├── run_analysis.py             # Wrapper uruchamiający
├── requirements.txt            # Zależności
└── README.md                  # Ta dokumentacja
```

## 📈 Przyszłe Kierunki Rozwoju

1. **Hybrydowe Algorytmy** klasyczno-kwantowe
2. **Implementacja na rzeczywistych urządzeniach kwantowych**
3. **Rozszerzenie na większe portfele** (50+ aktywów)
4. **Real-time risk management** z wykorzystaniem efektów kwantowych
5. **Multi-objective optimization** z ograniczeniami ESG

## ⚠️ Uwagi

- Symulacje kwantowe są obliczeniowo intensywne
- Wyniki mogą się różnić między uruchomieniami ze względu na losowość kwantową
- Projekt ma charakter badawczy - nie stanowi porady inwestycyjnej

## 📚 Referencje

- Markowitz, H. (1952). Portfolio Selection
- Nielsen, M. & Chuang, I. (2010). Quantum Computation and Quantum Information
- Rebentrost, S. et al. (2018). Quantum algorithms for portfolio optimization

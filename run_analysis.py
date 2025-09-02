#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main_analysis import main_quantum_classical_analysis


if __name__ == "__main__":
    print("🚀 Uruchamianie analizy kwantowo-klasycznej portfela Markowitza...")
    print("⚛️  Ta analiza może potrwać kilka minut ze względu na symulacje kwantowe")
    print()
    
    try:
        main_quantum_classical_analysis()
        print("\n✅ Analiza zakończona pomyślnie!")
        print("📊 Sprawdź wygenerowane pliki i wizualizacje")
        
    except KeyboardInterrupt:
        print("\n⏹️  Analiza przerwana przez użytkownika")
        
    except Exception as e:
        print(f"\n❌ Błąd podczas analizy: {str(e)}")
        print("💡 Sprawdź czy wszystkie zależności są zainstalowane:")
        print("   pip install -r requirements.txt")
        sys.exit(1)

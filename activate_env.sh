#!/bin/bash

# Skrypt aktywacji środowiska wirtualnego
echo "🔧 Aktywacja środowiska wirtualnego Python..."
source .venv/bin/activate

echo "✅ Środowisko aktywne!"
echo "📍 Python: $(which python)"
echo "📦 Pip: $(which pip)"
echo ""
echo "🚀 GOTOWE DO ANALIZY KWANTOWO-KLASYCZNEJ!"
echo ""
echo "Dostępne komendy:"
echo "  python run_analysis.py           - Pełna analiza"
echo "  pytest tests/ -v               - Uruchom testy"  
echo "  python main_analysis.py         - Bezpośrednia analiza"
echo ""
echo "Aby dezaktywować środowisko: deactivate"

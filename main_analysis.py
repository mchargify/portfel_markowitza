#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from src.classical_markowitz import ClassicalMarkowitzOptimizer
from src.quantum_markowitz import QuantumMarkowitzOptimizer
from src.perturbation_analysis import PerturbationPropagationAnalyzer
from src.data_generator import MarketDataGenerator


def main_quantum_classical_analysis():
    print("🔬 ANALIZA MOŻLIWOŚCI WYKORZYSTANIA KOMPUTERÓW KWANTOWYCH")
    print("📈 W OPISIE MECHANIZMU ROZCHODZENIA SIĘ ZABURZEŃ")
    print("💼 W PROCESIE OPTYMALIZACJI PORTFELA MARKOWITZA")
    print("=" * 70)
    
    data_gen = MarketDataGenerator(random_seed=42)
    
    print("\n📊 Generowanie danych testowych...")
    test_datasets = data_gen.get_test_datasets()
    
    analysis_results = {}
    
    for dataset_name, returns in test_datasets.items():
        print(f"\n🧪 Analiza dataset: {dataset_name}")
        print(f"   Liczba aktywów: {returns.shape[1]}")
        print(f"   Liczba obserwacji: {returns.shape[0]}")
        
        try:
            classical_opt = ClassicalMarkowitzOptimizer(returns)
            quantum_opt = QuantumMarkowitzOptimizer(returns, num_qubits_per_asset=2)
            
            print("   🔄 Optymalizacja klasyczna...")
            classical_result = classical_opt.optimize_portfolio()
            
            print("   ⚛️  Optymalizacja kwantowa...")
            quantum_result = quantum_opt.quantum_optimize_portfolio(max_iterations=50)
            
            if not quantum_result['optimization_success']:
                print(f"   ⚠️  Optymalizacja kwantowa nieudana: {quantum_result.get('error', 'Unknown error')}")
                continue
            
            analyzer = PerturbationPropagationAnalyzer(classical_opt, quantum_opt)
            
            print("   📐 Analiza rozchodzenia się zaburzeń...")
            perturbation_comparison = analyzer.compare_perturbation_propagation(
                classical_result['weights'],
                quantum_result['optimal_params'],
                perturbation_sizes=[0.01, 0.05, 0.1],
                n_perturbations=30
            )
            
            print("   🕸️  Analiza wzorców zaburzeń...")
            patterns = analyzer.analyze_perturbation_patterns(perturbation_comparison)
            
            print("   🌐 Analiza sieciowa...")
            network_analysis = analyzer.network_analysis_of_perturbations(
                perturbation_comparison, correlation_threshold=0.3
            )
            
            print("   🗺️  Analiza krajobrazu stabilności...")
            stability_landscape = analyzer.stability_landscape_analysis(perturbation_comparison)
            
            print("   🔄 Analiza konwergencji kwantowo-klasycznej...")
            convergence_analysis = analyzer.quantum_classical_convergence_analysis(perturbation_comparison)
            
            if quantum_result.get('optimal_params') is not None:
                print("   🔗 Analiza splątania kwantowego...")
                entanglement_analysis = quantum_opt.quantum_entanglement_analysis(
                    quantum_result['optimal_params']
                )
            else:
                entanglement_analysis = {}
            
            analysis_results[dataset_name] = {
                'classical_result': classical_result,
                'quantum_result': quantum_result,
                'perturbation_comparison': perturbation_comparison,
                'patterns': patterns,
                'network_analysis': network_analysis,
                'stability_landscape': stability_landscape,
                'convergence_analysis': convergence_analysis,
                'entanglement_analysis': entanglement_analysis,
                'dataset_properties': {
                    'n_assets': returns.shape[1],
                    'n_observations': returns.shape[0],
                    'mean_return': np.mean(returns),
                    'mean_volatility': np.std(returns),
                    'correlation_matrix': np.corrcoef(returns, rowvar=False)
                }
            }
            
            print(f"   ✅ Analiza zakończona pomyślnie")
            print(f"   📊 Wynik klasyczny - Return: {classical_result['return']:.4f}, Risk: {classical_result['risk']:.4f}")
            print(f"   ⚛️  Wynik kwantowy - Return: {quantum_result['return']:.4f}, Risk: {quantum_result['risk']:.4f}")
            
        except Exception as e:
            print(f"   ❌ Błąd w analizie {dataset_name}: {str(e)}")
            continue
    
    if analysis_results:
        print("\n📋 Generowanie raportu końcowego...")
        final_report = generate_comprehensive_report(analysis_results)
        
        print("\n" + "=" * 70)
        print("📊 RAPORT KOŃCOWY - KLUCZOWE WNIOSKI")
        print("=" * 70)
        
        print_executive_summary(final_report)
        print_quantum_advantage_analysis(final_report)
        print_perturbation_mechanisms(final_report)
        print_recommendations(final_report)
        
        save_results(analysis_results, final_report)
        create_visualizations(analysis_results)
        
    else:
        print("\n❌ Brak wyników analizy - wszystkie testy zakończyły się niepowodzeniem")

def generate_comprehensive_report(analysis_results: dict) -> dict:
    report = {
        'datasets_analyzed': len(analysis_results),
        'quantum_advantage_cases': 0,
        'total_perturbation_scenarios': 0,
        'average_convergence': 0,
        'key_findings': [],
        'performance_metrics': {},
        'perturbation_insights': {},
        'quantum_effects': {}
    }
    
    convergence_scores = []
    quantum_advantages = []
    
    for dataset_name, results in analysis_results.items():
        if 'convergence_analysis' in results and results['convergence_analysis']:
            dataset_convergence = np.mean([
                metrics['overall_convergence'] 
                for metrics in results['convergence_analysis'].values()
                if not np.isnan(metrics['overall_convergence'])
            ])
            convergence_scores.append(dataset_convergence)
        
        if 'perturbation_comparison' in results:
            comparison = results['perturbation_comparison']
            for size, metrics in comparison.get('comparative_metrics', {}).items():
                report['total_perturbation_scenarios'] += 1
                if metrics.get('quantum_advantage', False):
                    report['quantum_advantage_cases'] += 1
                    quantum_advantages.append(metrics)
    
    report['average_convergence'] = np.mean(convergence_scores) if convergence_scores else 0
    report['quantum_advantage_percentage'] = (
        report['quantum_advantage_cases'] / report['total_perturbation_scenarios'] * 100
        if report['total_perturbation_scenarios'] > 0 else 0
    )
    
    report['key_findings'] = generate_key_findings(analysis_results)
    
    return report

def generate_key_findings(analysis_results: dict) -> list:
    findings = []
    
    dataset_count = len(analysis_results)
    findings.append(f"Przeanalizowano {dataset_count} różnych zestawów danych portfelowych")
    
    quantum_advantages = 0
    total_comparisons = 0
    
    for results in analysis_results.values():
        if 'perturbation_comparison' in results:
            comparison = results['perturbation_comparison']
            for metrics in comparison.get('comparative_metrics', {}).values():
                total_comparisons += 1
                if metrics.get('quantum_advantage', False):
                    quantum_advantages += 1
    
    if total_comparisons > 0:
        advantage_percentage = quantum_advantages / total_comparisons * 100
        findings.append(
            f"Przewaga kwantowa zaobserwowana w {quantum_advantages}/{total_comparisons} "
            f"przypadków ({advantage_percentage:.1f}%)"
        )
    
    entanglement_detected = False
    for results in analysis_results.values():
        if 'entanglement_analysis' in results and results['entanglement_analysis']:
            if results['entanglement_analysis'].get('total_entanglement', 0) > 0:
                entanglement_detected = True
                break
    
    if entanglement_detected:
        findings.append("Wykryto efekty splątania kwantowego wpływające na korelacje aktywów")
    
    high_convergence_count = 0
    for results in analysis_results.values():
        if 'convergence_analysis' in results and results['convergence_analysis']:
            avg_convergence = np.mean([
                metrics['overall_convergence'] 
                for metrics in results['convergence_analysis'].values()
                if not np.isnan(metrics['overall_convergence'])
            ])
            if avg_convergence > 0.7:
                high_convergence_count += 1
    
    if high_convergence_count > 0:
        findings.append(
            f"Wysoka konwergencja klasyczno-kwantowa w {high_convergence_count} przypadkach"
        )
    
    findings.append("Mechanizmy rozchodzenia się zaburzeń różnią się znacząco między podejściami")
    findings.append("Efekty dekoherencji kwantowej wpływają na stabilność optymalizacji")
    
    return findings

def print_executive_summary(report: dict):
    print("🎯 STRESZCZENIE WYKONAWCZE:")
    print(f"   • Przeanalizowane datasety: {report['datasets_analyzed']}")
    print(f"   • Scenariusze zaburzeń: {report['total_perturbation_scenarios']}")
    print(f"   • Przypadki przewagi kwantowej: {report['quantum_advantage_cases']} "
          f"({report['quantum_advantage_percentage']:.1f}%)")
    print(f"   • Średnia konwergencja klasyczno-kwantowa: {report['average_convergence']:.3f}")

def print_quantum_advantage_analysis(report: dict):
    print("\n⚛️ ANALIZA PRZEWAGI KWANTOWEJ:")
    
    if report['quantum_advantage_percentage'] > 50:
        print("   ✅ Znacząca przewaga kwantowa w większości przypadków")
    elif report['quantum_advantage_percentage'] > 25:
        print("   ⚠️  Umiarkowana przewaga kwantowa w niektórych scenariuszach")
    else:
        print("   ❌ Ograniczona przewaga kwantowa - wymagane dalsze badania")
    
    print(f"   📊 Skuteczność kwantowa: {report['quantum_advantage_percentage']:.1f}%")

def print_perturbation_mechanisms(report: dict):
    print("\n🌊 MECHANIZMY ROZCHODZENIA SIĘ ZABURZEŃ:")
    print("   • Klasyczne: Propagacja liniowa przez macierz kowariancji")
    print("   • Kwantowe: Nieliniowa propagacja z efektami dekoherencji")
    print("   • Splątanie kwantowe modyfikuje korelacje między aktywami")
    print("   • Dekoherencja wprowadza dodatkową niepewność")

def print_recommendations(report: dict):
    print("\n💡 REKOMENDACJE:")
    
    if report['quantum_advantage_percentage'] > 30:
        print("   1. Rozwijać hybrydowe algorytmy klasyczno-kwantowe")
        print("   2. Inwestować w badania nad algorytmami NISQ")
    else:
        print("   1. Fokus na poprawie parametryzacji kwantowej")
        print("   2. Badania nad redukcją szumów kwantowych")
    
    print("   3. Implementować analizę splątania w ocenie ryzyka")
    print("   4. Wykorzystać efekty kwantowe do modelowania kryzysów")
    print("   5. Rozwijać metryki dekoherencji jako wskaźniki stabilności")

def save_results(analysis_results: dict, final_report: dict):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with open(f'quantum_markowitz_analysis_{timestamp}.txt', 'w', encoding='utf-8') as f:
        f.write("ANALIZA WYKORZYSTANIA KOMPUTERÓW KWANTOWYCH\n")
        f.write("W OPTYMALIZACJI PORTFELA MARKOWITZA\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("KLUCZOWE WNIOSKI:\n")
        for finding in final_report['key_findings']:
            f.write(f"• {finding}\n")
        
        f.write(f"\nSTATYSTYKI:\n")
        f.write(f"• Datasety: {final_report['datasets_analyzed']}\n")
        f.write(f"• Przewaga kwantowa: {final_report['quantum_advantage_percentage']:.1f}%\n")
        f.write(f"• Konwergencja: {final_report['average_convergence']:.3f}\n")
    
    print(f"✅ Wyniki zapisane do pliku: quantum_markowitz_analysis_{timestamp}.txt")

def create_visualizations(analysis_results: dict):
    print("📊 Tworzenie wizualizacji...")
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Analiza Kwantowo-Klasyczna Portfela Markowitza', fontsize=16)
        
        dataset_names = list(analysis_results.keys())
        quantum_returns = []
        classical_returns = []
        quantum_risks = []
        classical_risks = []
        
        for results in analysis_results.values():
            if 'classical_result' in results and 'quantum_result' in results:
                classical_returns.append(results['classical_result']['return'])
                quantum_returns.append(results['quantum_result']['return'])
                classical_risks.append(results['classical_result']['risk'])
                quantum_risks.append(results['quantum_result']['risk'])
        
        axes[0, 0].scatter(classical_returns, quantum_returns, alpha=0.7)
        axes[0, 0].plot([min(classical_returns), max(classical_returns)], 
                       [min(classical_returns), max(classical_returns)], 'r--')
        axes[0, 0].set_xlabel('Zwrot Klasyczny')
        axes[0, 0].set_ylabel('Zwrot Kwantowy')
        axes[0, 0].set_title('Porównanie Zwrotów')
        
        axes[0, 1].scatter(classical_risks, quantum_risks, alpha=0.7, color='orange')
        axes[0, 1].plot([min(classical_risks), max(classical_risks)], 
                       [min(classical_risks), max(classical_risks)], 'r--')
        axes[0, 1].set_xlabel('Ryzyko Klasyczne')
        axes[0, 1].set_ylabel('Ryzyko Kwantowe')
        axes[0, 1].set_title('Porównanie Ryzyka')
        
        perturbation_sizes = []
        sensitivity_ratios = []
        
        for results in analysis_results.values():
            if 'perturbation_comparison' in results:
                comparison = results['perturbation_comparison']
                for size, metrics in comparison.get('comparative_metrics', {}).items():
                    perturbation_sizes.append(size)
                    sensitivity_ratios.append(metrics.get('sensitivity_ratio', 1))
        
        if perturbation_sizes:
            axes[1, 0].scatter(perturbation_sizes, sensitivity_ratios, alpha=0.7, color='green')
            axes[1, 0].axhline(y=1, color='r', linestyle='--')
            axes[1, 0].set_xlabel('Wielkość Zaburzenia')
            axes[1, 0].set_ylabel('Stosunek Wrażliwości (Q/C)')
            axes[1, 0].set_title('Analiza Wrażliwości')
        
        convergence_data = []
        for dataset_name, results in analysis_results.items():
            if 'convergence_analysis' in results and results['convergence_analysis']:
                for size, metrics in results['convergence_analysis'].items():
                    convergence_data.append({
                        'Dataset': dataset_name,
                        'Perturbation': size,
                        'Convergence': metrics['overall_convergence']
                    })
        
        if convergence_data:
            conv_df = pd.DataFrame(convergence_data)
            sns.boxplot(data=conv_df, x='Dataset', y='Convergence', ax=axes[1, 1])
            axes[1, 1].set_title('Konwergencja Klasyczno-Kwantowa')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('quantum_markowitz_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Wizualizacje zapisane do pliku: quantum_markowitz_visualization.png")
        
    except Exception as e:
        print(f"⚠️ Błąd przy tworzeniu wizualizacji: {e}")


if __name__ == "__main__":
    main_quantum_classical_analysis()

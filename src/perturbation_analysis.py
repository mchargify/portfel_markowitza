import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.manifold import TSNE
import networkx as nx
from .classical_markowitz import ClassicalMarkowitzOptimizer
from .quantum_markowitz import QuantumMarkowitzOptimizer


class PerturbationPropagationAnalyzer:
    def __init__(self, classical_optimizer: ClassicalMarkowitzOptimizer,
                 quantum_optimizer: QuantumMarkowitzOptimizer):
        self.classical = classical_optimizer
        self.quantum = quantum_optimizer
        self.analysis_results = {}

    def compare_perturbation_propagation(self, 
                                       classical_weights: np.ndarray,
                                       quantum_params: np.ndarray,
                                       perturbation_sizes: List[float] = [0.01, 0.05, 0.1, 0.2],
                                       n_perturbations: int = 100) -> Dict:
        comparison_results = {
            'perturbation_sizes': perturbation_sizes,
            'classical_results': {},
            'quantum_results': {},
            'comparative_metrics': {}
        }
        
        for size in perturbation_sizes:
            classical_analysis = self.classical.analyze_perturbation_sensitivity(
                classical_weights, size, n_perturbations
            )
            
            quantum_analysis = self.quantum.analyze_quantum_perturbation_propagation(
                quantum_params, size, n_perturbations
            )
            
            comparison_results['classical_results'][size] = classical_analysis
            comparison_results['quantum_results'][size] = quantum_analysis
            
            if len(quantum_analysis.get('perturbations', [])) > 0:
                classical_sensitivity = classical_analysis['sensitivity_metrics']['return_std']
                quantum_sensitivity = quantum_analysis['quantum_sensitivity_metrics']['return_sensitivity']
                
                comparison_results['comparative_metrics'][size] = {
                    'sensitivity_ratio': quantum_sensitivity / classical_sensitivity if classical_sensitivity > 0 else np.inf,
                    'quantum_advantage': classical_sensitivity > quantum_sensitivity,
                    'decoherence_factor': quantum_analysis['quantum_sensitivity_metrics'].get('quantum_decoherence', 0),
                    'amplification_factor': quantum_analysis['quantum_sensitivity_metrics'].get('perturbation_amplification', 1)
                }
        
        self.analysis_results['perturbation_comparison'] = comparison_results
        return comparison_results

    def analyze_perturbation_patterns(self, perturbation_data: Dict) -> Dict:
        patterns = {}
        
        for method in ['classical', 'quantum']:
            method_key = f'{method}_results'
            if method_key not in perturbation_data:
                continue
                
            method_patterns = {}
            
            for size, results in perturbation_data[method_key].items():
                if 'perturbations' not in results or len(results['perturbations']) == 0:
                    continue
                    
                perturb_df = results['perturbations']
                
                if method == 'quantum' and 'quantum_fidelity' in perturb_df.columns:
                    fidelity_corr_return = pearsonr(
                        perturb_df['quantum_fidelity'], 
                        perturb_df['return_change']
                    )[0] if len(perturb_df) > 1 else 0
                    
                    fidelity_corr_risk = pearsonr(
                        perturb_df['quantum_fidelity'], 
                        perturb_df['risk_change']
                    )[0] if len(perturb_df) > 1 else 0
                    
                    method_patterns[size] = {
                        'return_variance': perturb_df['return_change'].var(),
                        'risk_variance': perturb_df['risk_change'].var(),
                        'fidelity_return_correlation': fidelity_corr_return,
                        'fidelity_risk_correlation': fidelity_corr_risk,
                        'mean_fidelity': perturb_df['quantum_fidelity'].mean(),
                        'perturbation_distribution': perturb_df['return_change'].describe().to_dict()
                    }
                else:
                    method_patterns[size] = {
                        'return_variance': perturb_df['return_change'].var(),
                        'risk_variance': perturb_df['risk_change'].var(),
                        'return_risk_correlation': pearsonr(
                            perturb_df['return_change'], 
                            perturb_df['risk_change']
                        )[0] if len(perturb_df) > 1 else 0,
                        'perturbation_distribution': perturb_df['return_change'].describe().to_dict()
                    }
            
            patterns[method] = method_patterns
        
        self.analysis_results['perturbation_patterns'] = patterns
        return patterns

    def network_analysis_of_perturbations(self, perturbation_data: Dict, 
                                        correlation_threshold: float = 0.3) -> Dict:
        network_results = {}
        
        for method in ['classical', 'quantum']:
            method_key = f'{method}_results'
            if method_key not in perturbation_data:
                continue
                
            method_networks = {}
            
            for size, results in perturbation_data[method_key].items():
                if 'perturbations' not in results or len(results['perturbations']) == 0:
                    continue
                    
                perturb_df = results['perturbations']
                
                if 'weights' not in perturb_df.columns:
                    continue
                    
                weights_matrix = np.array(perturb_df['weights'].tolist())
                
                if weights_matrix.size == 0:
                    continue
                    
                correlation_matrix = np.corrcoef(weights_matrix.T)
                
                G = nx.Graph()
                n_assets = correlation_matrix.shape[0]
                
                for i in range(n_assets):
                    G.add_node(i, asset=f'Asset_{i}')
                
                for i in range(n_assets):
                    for j in range(i + 1, n_assets):
                        if abs(correlation_matrix[i, j]) > correlation_threshold:
                            G.add_edge(i, j, weight=abs(correlation_matrix[i, j]))
                
                if len(G.edges()) > 0:
                    centrality = nx.betweenness_centrality(G)
                    clustering = nx.clustering(G)
                    
                    method_networks[size] = {
                        'nodes': len(G.nodes()),
                        'edges': len(G.edges()),
                        'density': nx.density(G),
                        'centrality_measures': centrality,
                        'clustering_coefficients': clustering,
                        'mean_clustering': np.mean(list(clustering.values())),
                        'correlation_matrix': correlation_matrix,
                        'network_connectivity': len(G.edges()) / (n_assets * (n_assets - 1) / 2)
                    }
                else:
                    method_networks[size] = {
                        'nodes': n_assets,
                        'edges': 0,
                        'density': 0.0,
                        'network_connectivity': 0.0
                    }
            
            network_results[method] = method_networks
        
        self.analysis_results['network_analysis'] = network_results
        return network_results

    def stability_landscape_analysis(self, perturbation_data: Dict) -> Dict:
        landscape_results = {}
        
        for method in ['classical', 'quantum']:
            method_key = f'{method}_results'
            if method_key not in perturbation_data:
                continue
                
            method_landscapes = {}
            
            for size, results in perturbation_data[method_key].items():
                if 'perturbations' not in results or len(results['perturbations']) == 0:
                    continue
                    
                perturb_df = results['perturbations']
                
                return_changes = perturb_df['return_change'].values
                risk_changes = perturb_df['risk_change'].values
                
                if len(return_changes) < 10:
                    continue
                
                return_bins = np.histogram(return_changes, bins=10)[1]
                risk_bins = np.histogram(risk_changes, bins=10)[1]
                
                stability_map, _, _ = np.histogram2d(
                    return_changes, risk_changes, 
                    bins=[return_bins, risk_bins]
                )
                
                stable_regions = np.sum(stability_map > np.percentile(stability_map, 75))
                unstable_regions = np.sum(stability_map < np.percentile(stability_map, 25))
                
                basin_depth = np.std(return_changes) + np.std(risk_changes)
                
                if method == 'quantum' and 'quantum_fidelity' in perturb_df.columns:
                    coherence_stability = perturb_df['quantum_fidelity'].mean()
                    decoherence_rate = 1 - coherence_stability
                    
                    method_landscapes[size] = {
                        'stability_map': stability_map,
                        'stable_regions': stable_regions,
                        'unstable_regions': unstable_regions,
                        'basin_depth': basin_depth,
                        'coherence_stability': coherence_stability,
                        'decoherence_rate': decoherence_rate,
                        'landscape_complexity': stable_regions + unstable_regions
                    }
                else:
                    method_landscapes[size] = {
                        'stability_map': stability_map,
                        'stable_regions': stable_regions,
                        'unstable_regions': unstable_regions,
                        'basin_depth': basin_depth,
                        'landscape_complexity': stable_regions + unstable_regions
                    }
            
            landscape_results[method] = method_landscapes
        
        self.analysis_results['stability_landscape'] = landscape_results
        return landscape_results

    def quantum_classical_convergence_analysis(self, perturbation_data: Dict) -> Dict:
        if 'classical_results' not in perturbation_data or 'quantum_results' not in perturbation_data:
            return {'error': 'Missing classical or quantum results'}
        
        convergence_metrics = {}
        
        for size in perturbation_data['perturbation_sizes']:
            if (size not in perturbation_data['classical_results'] or 
                size not in perturbation_data['quantum_results']):
                continue
                
            classical_perturb = perturbation_data['classical_results'][size]['perturbations']
            quantum_perturb = perturbation_data['quantum_results'][size]['perturbations']
            
            if len(classical_perturb) == 0 or len(quantum_perturb) == 0:
                continue
            
            min_samples = min(len(classical_perturb), len(quantum_perturb))
            
            classical_returns = classical_perturb['return_change'].values[:min_samples]
            quantum_returns = quantum_perturb['return_change'].values[:min_samples]
            
            classical_risks = classical_perturb['risk_change'].values[:min_samples]
            quantum_risks = quantum_perturb['risk_change'].values[:min_samples]
            
            return_convergence = pearsonr(classical_returns, quantum_returns)[0] if min_samples > 1 else 0
            risk_convergence = pearsonr(classical_risks, quantum_risks)[0] if min_samples > 1 else 0
            
            return_divergence = np.mean(np.abs(classical_returns - quantum_returns))
            risk_divergence = np.mean(np.abs(classical_risks - quantum_risks))
            
            convergence_metrics[size] = {
                'return_correlation': return_convergence,
                'risk_correlation': risk_convergence,
                'return_divergence': return_divergence,
                'risk_divergence': risk_divergence,
                'overall_convergence': (return_convergence + risk_convergence) / 2,
                'overall_divergence': (return_divergence + risk_divergence) / 2
            }
        
        self.analysis_results['convergence_analysis'] = convergence_metrics
        return convergence_metrics

    def generate_comprehensive_report(self) -> Dict:
        if not self.analysis_results:
            return {'error': 'No analysis results available. Run analyses first.'}
        
        report = {
            'executive_summary': self._generate_executive_summary(),
            'detailed_findings': self.analysis_results,
            'recommendations': self._generate_recommendations(),
            'quantum_advantage_assessment': self._assess_quantum_advantage()
        }
        
        return report

    def _generate_executive_summary(self) -> Dict:
        summary = {}
        
        if 'perturbation_comparison' in self.analysis_results:
            comparison = self.analysis_results['perturbation_comparison']
            
            quantum_advantages = []
            for size, metrics in comparison.get('comparative_metrics', {}).items():
                if metrics.get('quantum_advantage', False):
                    quantum_advantages.append(size)
            
            summary['quantum_advantage_cases'] = len(quantum_advantages)
            summary['total_cases_analyzed'] = len(comparison.get('comparative_metrics', {}))
            summary['quantum_advantage_percentage'] = (
                len(quantum_advantages) / len(comparison.get('comparative_metrics', {})) * 100
                if comparison.get('comparative_metrics') else 0
            )
        
        if 'convergence_analysis' in self.analysis_results:
            convergence = self.analysis_results['convergence_analysis']
            avg_convergence = np.mean([
                metrics['overall_convergence'] 
                for metrics in convergence.values() 
                if not np.isnan(metrics['overall_convergence'])
            ]) if convergence else 0
            
            summary['average_convergence'] = avg_convergence
            summary['convergence_quality'] = (
                'High' if avg_convergence > 0.7 else
                'Medium' if avg_convergence > 0.4 else
                'Low'
            )
        
        return summary

    def _generate_recommendations(self) -> List[str]:
        recommendations = []
        
        if 'perturbation_comparison' in self.analysis_results:
            comparison = self.analysis_results['perturbation_comparison']
            
            quantum_advantage_count = sum(
                1 for metrics in comparison.get('comparative_metrics', {}).values()
                if metrics.get('quantum_advantage', False)
            )
            
            if quantum_advantage_count > 0:
                recommendations.append(
                    f"Quantum optimization shows advantage in {quantum_advantage_count} perturbation scenarios - "
                    "consider hybrid classical-quantum approach"
                )
            else:
                recommendations.append(
                    "Classical optimization shows consistent performance - "
                    "quantum approach may need parameter tuning"
                )
        
        if 'stability_landscape' in self.analysis_results:
            recommendations.append(
                "Analyze stability landscapes to identify robust portfolio regions"
            )
        
        if 'network_analysis' in self.analysis_results:
            recommendations.append(
                "Use network connectivity patterns to understand asset correlation dynamics"
            )
        
        return recommendations

    def _assess_quantum_advantage(self) -> Dict:
        assessment = {
            'computational_complexity': 'O(n²) classical vs O(log n) quantum potential',
            'noise_resilience': 'Unknown - requires further NISQ device testing',
            'scalability': 'Quantum advantage expected for n > 50 assets',
            'current_limitations': [
                'NISQ era constraints',
                'Limited qubit connectivity', 
                'Quantum error rates',
                'Classical simulation overhead'
            ],
            'future_prospects': [
                'Error-corrected quantum computers',
                'Quantum advantage in large portfolios',
                'Real-time risk management',
                'Multi-objective optimization'
            ]
        }
        
        return assessment

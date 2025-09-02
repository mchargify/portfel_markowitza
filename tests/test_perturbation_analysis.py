import pytest
import numpy as np
import pandas as pd
from src.classical_markowitz import ClassicalMarkowitzOptimizer
from src.quantum_markowitz import QuantumMarkowitzOptimizer
from src.perturbation_analysis import PerturbationPropagationAnalyzer


class TestPerturbationPropagationAnalyzer:
    def setup_method(self):
        np.random.seed(42)
        self.returns = np.random.normal(0.01, 0.05, (100, 4))
        self.classical_opt = ClassicalMarkowitzOptimizer(self.returns)
        self.quantum_opt = QuantumMarkowitzOptimizer(self.returns, num_qubits_per_asset=2)
        self.analyzer = PerturbationPropagationAnalyzer(self.classical_opt, self.quantum_opt)

    def test_initialization(self):
        assert self.analyzer.classical == self.classical_opt
        assert self.analyzer.quantum == self.quantum_opt
        assert isinstance(self.analyzer.analysis_results, dict)

    def create_mock_perturbation_data(self):
        return {
            'perturbation_sizes': [0.01, 0.05],
            'classical_results': {
                0.01: {
                    'perturbations': pd.DataFrame({
                        'return_change': np.random.normal(0, 0.001, 10),
                        'risk_change': np.random.normal(0, 0.001, 10),
                        'sharpe_change': np.random.normal(0, 0.01, 10),
                        'weights': [np.random.dirichlet([1]*4) for _ in range(10)]
                    }),
                    'sensitivity_metrics': {'return_std': 0.001}
                },
                0.05: {
                    'perturbations': pd.DataFrame({
                        'return_change': np.random.normal(0, 0.005, 10),
                        'risk_change': np.random.normal(0, 0.005, 10),
                        'sharpe_change': np.random.normal(0, 0.05, 10),
                        'weights': [np.random.dirichlet([1]*4) for _ in range(10)]
                    }),
                    'sensitivity_metrics': {'return_std': 0.005}
                }
            },
            'quantum_results': {
                0.01: {
                    'perturbations': pd.DataFrame({
                        'return_change': np.random.normal(0, 0.0015, 8),
                        'risk_change': np.random.normal(0, 0.0015, 8),
                        'weight_distance': np.random.uniform(0.01, 0.05, 8),
                        'quantum_fidelity': np.random.uniform(0.8, 1.0, 8),
                        'param_distance': np.random.uniform(0.01, 0.1, 8),
                        'weights': [np.random.dirichlet([1]*4) for _ in range(8)]
                    }),
                    'quantum_sensitivity_metrics': {
                        'return_sensitivity': 0.0015,
                        'quantum_decoherence': 0.1,
                        'perturbation_amplification': 1.2
                    }
                },
                0.05: {
                    'perturbations': pd.DataFrame({
                        'return_change': np.random.normal(0, 0.006, 8),
                        'risk_change': np.random.normal(0, 0.006, 8),
                        'weight_distance': np.random.uniform(0.05, 0.2, 8),
                        'quantum_fidelity': np.random.uniform(0.6, 0.9, 8),
                        'param_distance': np.random.uniform(0.05, 0.3, 8),
                        'weights': [np.random.dirichlet([1]*4) for _ in range(8)]
                    }),
                    'quantum_sensitivity_metrics': {
                        'return_sensitivity': 0.006,
                        'quantum_decoherence': 0.2,
                        'perturbation_amplification': 1.5
                    }
                }
            },
            'comparative_metrics': {
                0.01: {
                    'sensitivity_ratio': 1.5,
                    'quantum_advantage': False,
                    'decoherence_factor': 0.1,
                    'amplification_factor': 1.2
                },
                0.05: {
                    'sensitivity_ratio': 1.2,
                    'quantum_advantage': False,
                    'decoherence_factor': 0.2,
                    'amplification_factor': 1.5
                }
            }
        }

    def test_analyze_perturbation_patterns(self):
        mock_data = self.create_mock_perturbation_data()
        patterns = self.analyzer.analyze_perturbation_patterns(mock_data)
        
        assert 'classical' in patterns
        assert 'quantum' in patterns
        
        for method in ['classical', 'quantum']:
            if method in patterns:
                for size in patterns[method]:
                    assert 'return_variance' in patterns[method][size]
                    assert 'risk_variance' in patterns[method][size]
                    assert 'perturbation_distribution' in patterns[method][size]

    def test_network_analysis_of_perturbations(self):
        mock_data = self.create_mock_perturbation_data()
        network_analysis = self.analyzer.network_analysis_of_perturbations(
            mock_data, correlation_threshold=0.3
        )
        
        assert 'classical' in network_analysis or 'quantum' in network_analysis
        
        for method in ['classical', 'quantum']:
            if method in network_analysis:
                for size in network_analysis[method]:
                    analysis = network_analysis[method][size]
                    assert 'nodes' in analysis
                    assert 'edges' in analysis
                    assert 'density' in analysis
                    assert 'network_connectivity' in analysis

    def test_stability_landscape_analysis(self):
        mock_data = self.create_mock_perturbation_data()
        landscape_results = self.analyzer.stability_landscape_analysis(mock_data)
        
        assert isinstance(landscape_results, dict)
        
        for method in ['classical', 'quantum']:
            if method in landscape_results:
                for size in landscape_results[method]:
                    landscape = landscape_results[method][size]
                    assert 'stability_map' in landscape
                    assert 'stable_regions' in landscape
                    assert 'unstable_regions' in landscape
                    assert 'basin_depth' in landscape

    def test_quantum_classical_convergence_analysis(self):
        mock_data = self.create_mock_perturbation_data()
        convergence_metrics = self.analyzer.quantum_classical_convergence_analysis(mock_data)
        
        assert isinstance(convergence_metrics, dict)
        
        if 'error' not in convergence_metrics:
            for size in convergence_metrics:
                metrics = convergence_metrics[size]
                assert 'return_correlation' in metrics
                assert 'risk_correlation' in metrics
                assert 'return_divergence' in metrics
                assert 'risk_divergence' in metrics
                assert 'overall_convergence' in metrics
                assert 'overall_divergence' in metrics

    def test_generate_comprehensive_report(self):
        self.analyzer.analysis_results = {
            'perturbation_comparison': self.create_mock_perturbation_data(),
            'convergence_analysis': {
                0.01: {'overall_convergence': 0.8},
                0.05: {'overall_convergence': 0.6}
            }
        }
        
        report = self.analyzer.generate_comprehensive_report()
        
        assert 'executive_summary' in report
        assert 'detailed_findings' in report
        assert 'recommendations' in report
        assert 'quantum_advantage_assessment' in report

    def test_assess_quantum_advantage(self):
        assessment = self.analyzer._assess_quantum_advantage()
        
        assert 'computational_complexity' in assessment
        assert 'noise_resilience' in assessment
        assert 'scalability' in assessment
        assert 'current_limitations' in assessment
        assert 'future_prospects' in assessment
        
        assert isinstance(assessment['current_limitations'], list)
        assert isinstance(assessment['future_prospects'], list)

    def test_generate_recommendations(self):
        self.analyzer.analysis_results = {
            'perturbation_comparison': self.create_mock_perturbation_data()
        }
        
        recommendations = self.analyzer._generate_recommendations()
        
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        
        for rec in recommendations:
            assert isinstance(rec, str)
            assert len(rec) > 10

    def test_empty_analysis_results(self):
        report = self.analyzer.generate_comprehensive_report()
        assert 'error' in report

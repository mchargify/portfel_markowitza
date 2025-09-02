import pytest
import numpy as np
import pandas as pd
from src.data_generator import MarketDataGenerator


class TestMarketDataGenerator:
    def setup_method(self):
        self.generator = MarketDataGenerator(random_seed=42)

    def test_initialization(self):
        assert hasattr(self.generator, 'generated_data')
        assert isinstance(self.generator.generated_data, dict)

    def test_generate_synthetic_returns(self):
        n_assets = 5
        n_periods = 100
        returns = self.generator.generate_synthetic_returns(
            n_assets=n_assets, 
            n_periods=n_periods,
            mean_return=0.1,
            volatility=0.2,
            correlation_strength=0.3
        )
        
        assert returns.shape == (n_periods, n_assets)
        assert 'synthetic' in self.generator.generated_data
        
        data = self.generator.generated_data['synthetic']
        assert 'returns' in data
        assert 'correlation_matrix' in data
        assert 'parameters' in data
        
        assert data['correlation_matrix'].shape == (n_assets, n_assets)
        assert np.allclose(np.diag(data['correlation_matrix']), 1.0)

    def test_correlation_matrix_properties(self):
        returns = self.generator.generate_synthetic_returns(
            n_assets=4, n_periods=50, correlation_strength=0.5
        )
        
        corr_matrix = self.generator.generated_data['synthetic']['correlation_matrix']
        
        eigenvals = np.linalg.eigvals(corr_matrix)
        assert np.all(eigenvals > 0)
        
        assert np.allclose(corr_matrix, corr_matrix.T)

    def test_generate_stress_test_scenarios(self):
        base_returns = np.random.normal(0.01, 0.05, (100, 4))
        scenarios = self.generator.generate_stress_test_scenarios(
            base_returns, 
            scenario_types=['crash', 'bubble', 'volatility_spike']
        )
        
        assert 'crash' in scenarios
        assert 'bubble' in scenarios
        assert 'volatility_spike' in scenarios
        
        for scenario_name, scenario_returns in scenarios.items():
            assert scenario_returns.shape == base_returns.shape
            assert not np.array_equal(scenario_returns, base_returns)

    def test_generate_regime_switching_data(self):
        n_assets = 4
        n_periods = 200
        n_regimes = 3
        
        returns, regime_sequence = self.generator.generate_regime_switching_data(
            n_assets=n_assets,
            n_periods=n_periods,
            n_regimes=n_regimes
        )
        
        assert returns.shape == (n_periods, n_assets)
        assert regime_sequence.shape == (n_periods,)
        assert np.all(regime_sequence >= 0)
        assert np.all(regime_sequence < n_regimes)
        
        assert 'regime_switching' in self.generator.generated_data
        data = self.generator.generated_data['regime_switching']
        assert 'regime_params' in data
        assert len(data['regime_params']) == n_regimes

    def test_create_quantum_inspired_correlations(self):
        n_assets = 6
        entanglement_strength = 0.5
        
        returns = self.generator.create_quantum_inspired_correlations(
            n_assets=n_assets,
            entanglement_strength=entanglement_strength
        )
        
        assert returns.shape[1] == n_assets
        assert 'quantum_inspired' in self.generator.generated_data
        
        data = self.generator.generated_data['quantum_inspired']
        assert 'correlation_matrix' in data
        assert 'entanglement_pairs' in data
        assert 'entanglement_strength' in data
        
        corr_matrix = data['correlation_matrix']
        eigenvals = np.linalg.eigvals(corr_matrix)
        assert np.all(eigenvals > 0)

    def test_entanglement_pairs_properties(self):
        returns = self.generator.create_quantum_inspired_correlations(
            n_assets=8, entanglement_strength=0.6
        )
        
        data = self.generator.generated_data['quantum_inspired']
        entanglement_pairs = data['entanglement_pairs']
        correlation_matrix = data['correlation_matrix']
        
        for i, j in entanglement_pairs:
            assert i < j
            assert correlation_matrix[i, j] > 0.7
            assert correlation_matrix[j, i] == correlation_matrix[i, j]

    def test_get_test_datasets(self):
        datasets = self.generator.get_test_datasets()
        
        expected_datasets = [
            'small_portfolio', 
            'medium_portfolio', 
            'large_portfolio',
            'quantum_correlated',
            'regime_switching'
        ]
        
        for dataset_name in expected_datasets:
            assert dataset_name in datasets
            assert isinstance(datasets[dataset_name], np.ndarray)
            assert len(datasets[dataset_name].shape) == 2

    def test_dataset_dimensions(self):
        datasets = self.generator.get_test_datasets()
        
        assert datasets['small_portfolio'].shape[1] == 4
        assert datasets['medium_portfolio'].shape[1] == 8
        assert datasets['large_portfolio'].shape[1] == 15
        assert datasets['quantum_correlated'].shape[1] == 6
        assert datasets['regime_switching'].shape[1] == 5

    def test_random_seed_reproducibility(self):
        gen1 = MarketDataGenerator(random_seed=123)
        gen2 = MarketDataGenerator(random_seed=123)
        
        returns1 = gen1.generate_synthetic_returns(n_assets=4, n_periods=50)
        returns2 = gen2.generate_synthetic_returns(n_assets=4, n_periods=50)
        
        assert np.allclose(returns1, returns2)

    def test_fetch_real_market_data_fallback(self):
        invalid_symbols = ['INVALID1', 'INVALID2', 'INVALID3']
        
        returns = self.generator.fetch_real_market_data(
            symbols=invalid_symbols,
            start_date="2023-01-01",
            end_date="2023-01-31"
        )
        
        assert isinstance(returns, np.ndarray)
        assert returns.shape[1] == len(invalid_symbols)

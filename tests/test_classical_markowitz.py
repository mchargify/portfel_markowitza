import pytest
import numpy as np
import pandas as pd
from src.classical_markowitz import ClassicalMarkowitzOptimizer


class TestClassicalMarkowitzOptimizer:
    def setup_method(self):
        np.random.seed(42)
        self.returns = np.random.normal(0.01, 0.05, (100, 4))
        self.optimizer = ClassicalMarkowitzOptimizer(self.returns)

    def test_initialization(self):
        assert self.optimizer.n_assets == 4
        assert self.optimizer.returns.shape == (100, 4)
        assert hasattr(self.optimizer, 'mean_returns')
        assert hasattr(self.optimizer, 'cov_matrix')

    def test_invalid_returns_shape(self):
        invalid_returns = np.random.normal(0.01, 0.05, (2, 4))
        with pytest.raises(ValueError):
            ClassicalMarkowitzOptimizer(invalid_returns)

    def test_portfolio_performance(self):
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        ret, risk, sharpe = self.optimizer.portfolio_performance(weights)
        
        assert isinstance(ret, float)
        assert isinstance(risk, float)
        assert isinstance(sharpe, float)
        assert risk >= 0

    def test_optimize_portfolio_max_sharpe(self):
        result = self.optimizer.optimize_portfolio()
        
        assert 'weights' in result
        assert 'return' in result
        assert 'risk' in result
        assert 'sharpe_ratio' in result
        assert result['optimization_success']
        
        assert np.isclose(np.sum(result['weights']), 1.0, atol=1e-6)
        assert np.all(result['weights'] >= -1e-6)

    def test_optimize_portfolio_target_return(self):
        target_return = 0.05
        result = self.optimizer.optimize_portfolio(target_return=target_return)
        
        assert result['optimization_success']
        assert np.isclose(result['return'], target_return, atol=1e-3)

    def test_efficient_frontier(self):
        frontier = self.optimizer.efficient_frontier(n_portfolios=10)
        
        assert isinstance(frontier, pd.DataFrame)
        assert len(frontier) > 0
        assert 'return' in frontier.columns
        assert 'risk' in frontier.columns
        assert 'sharpe_ratio' in frontier.columns

    def test_perturbation_sensitivity_analysis(self):
        base_weights = np.array([0.25, 0.25, 0.25, 0.25])
        analysis = self.optimizer.analyze_perturbation_sensitivity(
            base_weights, perturbation_size=0.01, n_perturbations=10
        )
        
        assert 'base_performance' in analysis
        assert 'perturbations' in analysis
        assert 'sensitivity_metrics' in analysis
        
        assert isinstance(analysis['perturbations'], pd.DataFrame)
        assert len(analysis['perturbations']) > 0

    def test_covariance_matrix_positive_definite(self):
        eigenvalues = np.linalg.eigvals(self.optimizer.cov_matrix)
        assert np.all(eigenvalues > 0)

    def test_weights_normalization(self):
        result = self.optimizer.optimize_portfolio()
        weights_sum = np.sum(result['weights'])
        assert np.isclose(weights_sum, 1.0, atol=1e-6)

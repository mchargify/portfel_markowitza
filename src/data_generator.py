import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
import yfinance as yf
from datetime import datetime, timedelta


class MarketDataGenerator:
    def __init__(self, random_seed: Optional[int] = 42):
        if random_seed is not None:
            np.random.seed(random_seed)
        self.generated_data = {}

    def generate_synthetic_returns(self, n_assets: int = 5, n_periods: int = 252,
                                 mean_return: float = 0.1, volatility: float = 0.2,
                                 correlation_strength: float = 0.3) -> np.ndarray:
        correlation_matrix = np.full((n_assets, n_assets), correlation_strength)
        np.fill_diagonal(correlation_matrix, 1.0)
        
        eigenvals = np.linalg.eigvals(correlation_matrix)
        if np.any(eigenvals <= 0):
            correlation_matrix += np.eye(n_assets) * (abs(np.min(eigenvals)) + 0.01)
        
        L = np.linalg.cholesky(correlation_matrix)
        
        independent_returns = np.random.normal(
            mean_return / n_periods, 
            volatility / np.sqrt(n_periods), 
            (n_periods, n_assets)
        )
        
        correlated_returns = independent_returns @ L.T
        
        self.generated_data['synthetic'] = {
            'returns': correlated_returns,
            'correlation_matrix': correlation_matrix,
            'parameters': {
                'n_assets': n_assets,
                'n_periods': n_periods,
                'mean_return': mean_return,
                'volatility': volatility,
                'correlation_strength': correlation_strength
            }
        }
        
        return correlated_returns

    def fetch_real_market_data(self, symbols: list, 
                              start_date: str = "2020-01-01",
                              end_date: str = "2023-12-31") -> np.ndarray:
        try:
            data = yf.download(symbols, start=start_date, end=end_date)['Adj Close']
            
            if data.empty:
                raise ValueError("No data fetched from Yahoo Finance")
            
            returns = data.pct_change().dropna().values
            
            self.generated_data['real_market'] = {
                'returns': returns,
                'symbols': symbols,
                'raw_prices': data,
                'date_range': (start_date, end_date)
            }
            
            return returns
            
        except Exception as e:
            print(f"Error fetching real market data: {e}")
            print("Falling back to synthetic data...")
            return self.generate_synthetic_returns(len(symbols))

    def generate_stress_test_scenarios(self, base_returns: np.ndarray,
                                     scenario_types: list = ['crash', 'bubble', 'volatility_spike']) -> Dict:
        scenarios = {}
        
        for scenario in scenario_types:
            if scenario == 'crash':
                crash_magnitude = np.random.uniform(-0.3, -0.1, base_returns.shape[1])
                crash_duration = np.random.randint(5, 20)
                
                stress_returns = base_returns.copy()
                crash_start = np.random.randint(20, len(stress_returns) - crash_duration)
                
                for i in range(crash_duration):
                    stress_returns[crash_start + i] += crash_magnitude * (1 - i / crash_duration)
                
                scenarios['crash'] = stress_returns
                
            elif scenario == 'bubble':
                bubble_magnitude = np.random.uniform(0.1, 0.3, base_returns.shape[1])
                bubble_duration = np.random.randint(30, 60)
                
                stress_returns = base_returns.copy()
                bubble_start = np.random.randint(20, len(stress_returns) - bubble_duration - 10)
                
                for i in range(bubble_duration):
                    growth_factor = np.sin(np.pi * i / bubble_duration)
                    stress_returns[bubble_start + i] += bubble_magnitude * growth_factor
                
                crash_start = bubble_start + bubble_duration
                crash_duration = 10
                for i in range(crash_duration):
                    stress_returns[crash_start + i] += -bubble_magnitude * 2
                
                scenarios['bubble'] = stress_returns
                
            elif scenario == 'volatility_spike':
                spike_multiplier = np.random.uniform(2.0, 5.0)
                spike_duration = np.random.randint(10, 30)
                
                stress_returns = base_returns.copy()
                spike_start = np.random.randint(20, len(stress_returns) - spike_duration)
                
                for i in range(spike_duration):
                    noise = np.random.normal(0, 1, base_returns.shape[1])
                    stress_returns[spike_start + i] += noise * spike_multiplier * np.std(base_returns, axis=0)
                
                scenarios['volatility_spike'] = stress_returns
        
        self.generated_data['stress_scenarios'] = scenarios
        return scenarios

    def generate_regime_switching_data(self, n_assets: int = 5, n_periods: int = 252,
                                     n_regimes: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        regime_params = []
        for i in range(n_regimes):
            regime_params.append({
                'mean_return': np.random.uniform(0.05, 0.15),
                'volatility': np.random.uniform(0.1, 0.4),
                'correlation': np.random.uniform(0.1, 0.7)
            })
        
        transition_prob = 0.05
        current_regime = 0
        regime_sequence = [current_regime]
        
        for t in range(1, n_periods):
            if np.random.random() < transition_prob:
                current_regime = np.random.choice([r for r in range(n_regimes) if r != current_regime])
            regime_sequence.append(current_regime)
        
        regime_sequence = np.array(regime_sequence)
        
        returns = np.zeros((n_periods, n_assets))
        
        for regime in range(n_regimes):
            regime_mask = regime_sequence == regime
            regime_periods = np.sum(regime_mask)
            
            if regime_periods > 0:
                params = regime_params[regime]
                
                correlation_matrix = np.full((n_assets, n_assets), params['correlation'])
                np.fill_diagonal(correlation_matrix, 1.0)
                
                eigenvals = np.linalg.eigvals(correlation_matrix)
                if np.any(eigenvals <= 0):
                    correlation_matrix += np.eye(n_assets) * (abs(np.min(eigenvals)) + 0.01)
                
                L = np.linalg.cholesky(correlation_matrix)
                
                regime_returns = np.random.normal(
                    params['mean_return'] / 252,
                    params['volatility'] / np.sqrt(252),
                    (regime_periods, n_assets)
                )
                
                regime_returns = regime_returns @ L.T
                returns[regime_mask] = regime_returns
        
        self.generated_data['regime_switching'] = {
            'returns': returns,
            'regimes': regime_sequence,
            'regime_params': regime_params,
            'n_regimes': n_regimes
        }
        
        return returns, regime_sequence

    def create_quantum_inspired_correlations(self, n_assets: int = 5, 
                                           entanglement_strength: float = 0.5) -> np.ndarray:
        base_correlation = np.random.uniform(0.1, 0.3, (n_assets, n_assets))
        base_correlation = (base_correlation + base_correlation.T) / 2
        np.fill_diagonal(base_correlation, 1.0)
        
        entanglement_pairs = []
        n_entangled = max(2, int(n_assets * entanglement_strength))
        
        for i in range(0, n_entangled - 1, 2):
            if i + 1 < n_assets:
                entanglement_pairs.append((i, i + 1))
        
        quantum_correlation = base_correlation.copy()
        
        for i, j in entanglement_pairs:
            entanglement_value = np.random.uniform(0.7, 0.95)
            quantum_correlation[i, j] = entanglement_value
            quantum_correlation[j, i] = entanglement_value
            
            phase_factor = np.random.choice([-1, 1])
            for k in range(n_assets):
                if k != i and k != j:
                    quantum_correlation[i, k] *= (1 + phase_factor * 0.2)
                    quantum_correlation[j, k] *= (1 - phase_factor * 0.2)
                    quantum_correlation[k, i] = quantum_correlation[i, k]
                    quantum_correlation[k, j] = quantum_correlation[j, k]
        
        eigenvals = np.linalg.eigvals(quantum_correlation)
        if np.any(eigenvals <= 0):
            quantum_correlation += np.eye(n_assets) * (abs(np.min(eigenvals)) + 0.01)
        
        L = np.linalg.cholesky(quantum_correlation)
        
        n_periods = 252
        independent_returns = np.random.normal(
            0.1 / n_periods, 
            0.2 / np.sqrt(n_periods), 
            (n_periods, n_assets)
        )
        
        quantum_correlated_returns = independent_returns @ L.T
        
        self.generated_data['quantum_inspired'] = {
            'returns': quantum_correlated_returns,
            'correlation_matrix': quantum_correlation,
            'entanglement_pairs': entanglement_pairs,
            'entanglement_strength': entanglement_strength
        }
        
        return quantum_correlated_returns

    def get_test_datasets(self) -> Dict:
        datasets = {}
        
        datasets['small_portfolio'] = self.generate_synthetic_returns(
            n_assets=4, n_periods=100, correlation_strength=0.2
        )
        
        datasets['medium_portfolio'] = self.generate_synthetic_returns(
            n_assets=8, n_periods=252, correlation_strength=0.4
        )
        
        datasets['large_portfolio'] = self.generate_synthetic_returns(
            n_assets=15, n_periods=500, correlation_strength=0.3
        )
        
        datasets['quantum_correlated'] = self.create_quantum_inspired_correlations(
            n_assets=6, entanglement_strength=0.6
        )
        
        regime_returns, _ = self.generate_regime_switching_data(
            n_assets=5, n_periods=300, n_regimes=3
        )
        datasets['regime_switching'] = regime_returns
        
        return datasets

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Dict, Optional
import warnings

warnings.filterwarnings('ignore')


class ClassicalMarkowitzOptimizer:
    def __init__(self, returns: np.ndarray, risk_free_rate: float = 0.02):
        if returns.shape[0] < returns.shape[1]:
            raise ValueError("Returns matrix should have more observations than assets")
        
        self.returns = returns
        self.n_assets = returns.shape[1] if len(returns.shape) > 1 else 1
        self.risk_free_rate = risk_free_rate
        self.mean_returns = np.mean(returns, axis=0)
        self.cov_matrix = np.cov(returns, rowvar=False)
        
        if np.any(np.linalg.eigvals(self.cov_matrix) <= 0):
            self.cov_matrix += np.eye(self.n_assets) * 1e-6

    def portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float, float]:
        portfolio_return = np.sum(self.mean_returns * weights)
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_std if portfolio_std > 0 else 0
        return portfolio_return, portfolio_std, sharpe_ratio

    def optimize_portfolio(self, target_return: Optional[float] = None, 
                          target_risk: Optional[float] = None) -> Dict:
        initial_weights = np.array([1.0 / self.n_assets] * self.n_assets)
        
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
        
        if target_return is not None:
            constraints.append({
                'type': 'eq', 
                'fun': lambda x: np.sum(self.mean_returns * x) - target_return
            })
        
        if target_risk is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda x: np.sqrt(np.dot(x.T, np.dot(self.cov_matrix, x))) - target_risk
            })
        
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        
        if target_return is None and target_risk is None:
            result = minimize(
                lambda x: -self.sharpe_ratio_objective(x),
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
        elif target_return is not None:
            result = minimize(
                lambda x: np.dot(x.T, np.dot(self.cov_matrix, x)),
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
        else:
            result = minimize(
                lambda x: -np.sum(self.mean_returns * x),
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
        
        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")
        
        weights = result.x
        ret, risk, sharpe = self.portfolio_performance(weights)
        
        return {
            'weights': weights,
            'return': ret,
            'risk': risk,
            'sharpe_ratio': sharpe,
            'optimization_success': result.success
        }

    def sharpe_ratio_objective(self, weights: np.ndarray) -> float:
        portfolio_return = np.sum(self.mean_returns * weights)
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        return (portfolio_return - self.risk_free_rate) / portfolio_std if portfolio_std > 0 else 0

    def efficient_frontier(self, n_portfolios: int = 100) -> pd.DataFrame:
        min_ret = np.min(self.mean_returns)
        max_ret = np.max(self.mean_returns)
        target_returns = np.linspace(min_ret, max_ret, n_portfolios)
        
        efficient_portfolios = []
        
        for target_ret in target_returns:
            try:
                result = self.optimize_portfolio(target_return=target_ret)
                efficient_portfolios.append({
                    'return': result['return'],
                    'risk': result['risk'],
                    'sharpe_ratio': result['sharpe_ratio'],
                    'weights': result['weights']
                })
            except:
                continue
        
        return pd.DataFrame(efficient_portfolios)

    def analyze_perturbation_sensitivity(self, base_weights: np.ndarray, 
                                       perturbation_size: float = 0.01,
                                       n_perturbations: int = 1000) -> Dict:
        base_return, base_risk, base_sharpe = self.portfolio_performance(base_weights)
        
        perturbations = []
        
        for _ in range(n_perturbations):
            noise = np.random.normal(0, perturbation_size, self.n_assets)
            perturbed_weights = base_weights + noise
            perturbed_weights = np.maximum(0, perturbed_weights)
            perturbed_weights = perturbed_weights / np.sum(perturbed_weights)
            
            try:
                ret, risk, sharpe = self.portfolio_performance(perturbed_weights)
                perturbations.append({
                    'return_change': ret - base_return,
                    'risk_change': risk - base_risk,
                    'sharpe_change': sharpe - base_sharpe,
                    'weights': perturbed_weights
                })
            except:
                continue
        
        perturbations_df = pd.DataFrame(perturbations)
        
        return {
            'base_performance': {'return': base_return, 'risk': base_risk, 'sharpe': base_sharpe},
            'perturbations': perturbations_df,
            'sensitivity_metrics': {
                'return_std': perturbations_df['return_change'].std(),
                'risk_std': perturbations_df['risk_change'].std(),
                'sharpe_std': perturbations_df['sharpe_change'].std(),
                'mean_return_change': perturbations_df['return_change'].mean(),
                'mean_risk_change': perturbations_df['risk_change'].mean(),
                'mean_sharpe_change': perturbations_df['sharpe_change'].mean()
            }
        }

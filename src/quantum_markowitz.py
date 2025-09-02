import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from typing import Dict, Tuple, List, Optional
import pandas as pd


class QuantumMarkowitzOptimizer:
    def __init__(self, returns: np.ndarray, risk_free_rate: float = 0.02, 
                 num_qubits_per_asset: int = 2):
        if returns.shape[0] < returns.shape[1]:
            raise ValueError("Returns matrix should have more observations than assets")
            
        self.returns = returns
        self.n_assets = returns.shape[1] if len(returns.shape) > 1 else 1
        self.risk_free_rate = risk_free_rate
        self.mean_returns = np.mean(returns, axis=0)
        self.cov_matrix = np.cov(returns, rowvar=False)
        self.num_qubits_per_asset = num_qubits_per_asset
        self.total_qubits = self.n_assets * num_qubits_per_asset
        
        if np.any(np.linalg.eigvals(self.cov_matrix) <= 0):
            self.cov_matrix += np.eye(self.n_assets) * 1e-6
            
        self.simulator = AerSimulator()

    def encode_portfolio_weights(self, quantum_state: np.ndarray) -> np.ndarray:
        weights = np.zeros(self.n_assets)
        
        for i in range(self.n_assets):
            start_idx = i * self.num_qubits_per_asset
            end_idx = (i + 1) * self.num_qubits_per_asset
            
            asset_amplitude = 0
            for j in range(self.num_qubits_per_asset):
                qubit_idx = start_idx + j
                if qubit_idx < len(quantum_state):
                    asset_amplitude += abs(quantum_state[qubit_idx]) ** 2
            
            weights[i] = asset_amplitude
        
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        else:
            weights = np.ones(self.n_assets) / self.n_assets
            
        return weights

    def create_quantum_portfolio_circuit(self, params: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.total_qubits)
        
        for i in range(self.total_qubits):
            circuit.ry(params[i] if i < len(params) else 0, i)
        
        for i in range(0, self.total_qubits - 1, 2):
            circuit.cx(i, min(i + 1, self.total_qubits - 1))
        
        for i in range(1, self.total_qubits - 1, 2):
            circuit.cx(i, min(i + 1, self.total_qubits - 1))
            
        return circuit

    def quantum_portfolio_objective(self, params: np.ndarray) -> float:
        circuit = self.create_quantum_portfolio_circuit(params)
        circuit.measure_all()
        
        transpiled_circuit = transpile(circuit, self.simulator)
        job = self.simulator.run(transpiled_circuit, shots=1024)
        result = job.result()
        counts = result.get_counts()
        
        total_shots = sum(counts.values())
        quantum_state = np.zeros(2 ** self.total_qubits, dtype=complex)
        
        for state_str, count in counts.items():
            state_idx = int(state_str, 2)
            quantum_state[state_idx] = np.sqrt(count / total_shots)
        
        weights = self.encode_portfolio_weights(quantum_state)
        
        portfolio_return = np.sum(self.mean_returns * weights)
        portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        
        risk_penalty = 10.0
        return_reward = 1.0
        
        objective = risk_penalty * portfolio_risk - return_reward * portfolio_return
        
        return objective

    def simple_optimizer(self, objective_function, initial_params, max_iterations):
        """Simple gradient-free optimizer"""
        best_params = initial_params.copy()
        best_value = objective_function(initial_params)
        
        perturbation_size = 0.1
        
        for iteration in range(max_iterations):
            perturbation = np.random.normal(0, perturbation_size, len(initial_params))
            candidate_params = best_params + perturbation
            
            try:
                candidate_value = objective_function(candidate_params)
                
                if candidate_value < best_value:
                    best_params = candidate_params
                    best_value = candidate_value
                    
            except Exception:
                continue
                
            if iteration % 20 == 0:
                perturbation_size *= 0.95
        
        return best_params, max_iterations

    def quantum_optimize_portfolio(self, max_iterations: int = 50) -> Dict:
        num_params = self.total_qubits
        initial_params = np.random.uniform(0, 2 * np.pi, num_params)
        
        try:
            optimal_params, iterations_used = self.simple_optimizer(
                self.quantum_portfolio_objective,
                initial_params,
                max_iterations
            )
            
            circuit = self.create_quantum_portfolio_circuit(optimal_params)
            circuit.measure_all()
            
            transpiled_circuit = transpile(circuit, self.simulator)
            job = self.simulator.run(transpiled_circuit, shots=1024)
            job_result = job.result()
            counts = job_result.get_counts()
            
            total_shots = sum(counts.values())
            quantum_state = np.zeros(2 ** self.total_qubits, dtype=complex)
            
            for state_str, count in counts.items():
                state_idx = int(state_str, 2)
                quantum_state[state_idx] = np.sqrt(count / total_shots)
            
            weights = self.encode_portfolio_weights(quantum_state)
            
            portfolio_return = np.sum(self.mean_returns * weights)
            portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
            sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_risk if portfolio_risk > 0 else 0
            
            return {
                'weights': weights,
                'return': portfolio_return,
                'risk': portfolio_risk,
                'sharpe_ratio': sharpe_ratio,
                'optimal_params': optimal_params,
                'quantum_state': quantum_state,
                'optimization_success': True,
                'iterations': iterations_used
            }
            
        except Exception as e:
            return {
                'weights': np.ones(self.n_assets) / self.n_assets,
                'return': np.mean(self.mean_returns),
                'risk': np.sqrt(np.trace(self.cov_matrix) / self.n_assets),
                'sharpe_ratio': 0.0,
                'optimal_params': initial_params,
                'quantum_state': None,
                'optimization_success': False,
                'error': str(e)
            }

    def analyze_quantum_perturbation_propagation(self, base_params: np.ndarray,
                                               perturbation_size: float = 0.1,
                                               n_perturbations: int = 30) -> Dict:
        base_circuit = self.create_quantum_portfolio_circuit(base_params)
        base_circuit.measure_all()
        
        transpiled_base = transpile(base_circuit, self.simulator)
        base_job = self.simulator.run(transpiled_base, shots=1024)
        base_result = base_job.result()
        base_counts = base_result.get_counts()
        
        total_shots = sum(base_counts.values())
        base_quantum_state = np.zeros(2 ** self.total_qubits, dtype=complex)
        
        for state_str, count in base_counts.items():
            state_idx = int(state_str, 2)
            base_quantum_state[state_idx] = np.sqrt(count / total_shots)
        
        base_weights = self.encode_portfolio_weights(base_quantum_state)
        base_return = np.sum(self.mean_returns * base_weights)
        base_risk = np.sqrt(np.dot(base_weights.T, np.dot(self.cov_matrix, base_weights)))
        
        perturbation_results = []
        
        for i in range(n_perturbations):
            noise = np.random.normal(0, perturbation_size, len(base_params))
            perturbed_params = base_params + noise
            
            try:
                perturbed_circuit = self.create_quantum_portfolio_circuit(perturbed_params)
                perturbed_circuit.measure_all()
                
                transpiled_perturbed = transpile(perturbed_circuit, self.simulator)
                perturbed_job = self.simulator.run(transpiled_perturbed, shots=1024)
                perturbed_result = perturbed_job.result()
                perturbed_counts = perturbed_result.get_counts()
                
                perturbed_total = sum(perturbed_counts.values())
                perturbed_quantum_state = np.zeros(2 ** self.total_qubits, dtype=complex)
                
                for state_str, count in perturbed_counts.items():
                    state_idx = int(state_str, 2)
                    perturbed_quantum_state[state_idx] = np.sqrt(count / perturbed_total)
                
                perturbed_weights = self.encode_portfolio_weights(perturbed_quantum_state)
                perturbed_return = np.sum(self.mean_returns * perturbed_weights)
                perturbed_risk = np.sqrt(np.dot(perturbed_weights.T, np.dot(self.cov_matrix, perturbed_weights)))
                
                fidelity = abs(np.vdot(base_quantum_state, perturbed_quantum_state)) ** 2
                
                perturbation_results.append({
                    'return_change': perturbed_return - base_return,
                    'risk_change': perturbed_risk - base_risk,
                    'weight_distance': np.linalg.norm(perturbed_weights - base_weights),
                    'quantum_fidelity': fidelity,
                    'param_distance': np.linalg.norm(noise),
                    'weights': perturbed_weights
                })
                
            except Exception as e:
                continue
        
        if not perturbation_results:
            return {
                'base_performance': {'return': base_return, 'risk': base_risk},
                'perturbations': pd.DataFrame(),
                'quantum_sensitivity_metrics': {},
                'error': "No successful perturbations"
            }
        
        perturbations_df = pd.DataFrame(perturbation_results)
        
        return {
            'base_performance': {
                'return': base_return, 
                'risk': base_risk,
                'weights': base_weights,
                'quantum_state': base_quantum_state
            },
            'perturbations': perturbations_df,
            'quantum_sensitivity_metrics': {
                'return_sensitivity': perturbations_df['return_change'].std(),
                'risk_sensitivity': perturbations_df['risk_change'].std(),
                'weight_sensitivity': perturbations_df['weight_distance'].mean(),
                'quantum_decoherence': 1 - perturbations_df['quantum_fidelity'].mean(),
                'perturbation_amplification': perturbations_df['weight_distance'].std() / perturbations_df['param_distance'].mean()
            }
        }

    def quantum_entanglement_analysis(self, params: np.ndarray) -> Dict:
        """Simplified entanglement analysis"""
        circuit = self.create_quantum_portfolio_circuit(params)
        
        entanglement_measures = {}
        
        # Simple proxy for entanglement based on circuit structure
        for i in range(self.n_assets):
            for j in range(i + 1, self.n_assets):
                # Simplified entanglement measure
                param_correlation = np.corrcoef(
                    params[i*self.num_qubits_per_asset:(i+1)*self.num_qubits_per_asset],
                    params[j*self.num_qubits_per_asset:(j+1)*self.num_qubits_per_asset]
                )[0,1] if self.num_qubits_per_asset > 1 else 0
                
                entanglement = abs(param_correlation) if not np.isnan(param_correlation) else 0
                entanglement_measures[f'assets_{i}_{j}'] = entanglement
        
        return {
            'entanglement_measures': entanglement_measures,
            'total_entanglement': sum(entanglement_measures.values()),
            'max_entanglement': max(entanglement_measures.values()) if entanglement_measures else 0.0,
            'mean_entanglement': np.mean(list(entanglement_measures.values())) if entanglement_measures else 0.0
        }

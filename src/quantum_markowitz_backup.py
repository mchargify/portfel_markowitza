import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from typing import Dict, Tuple, List, Optional
import pandas as pd
from scipy.linalg import sqrtm

try:
    from qiskit_algorithms.optimizers import SPSA, COBYLA
    from qiskit_algorithms import VQE
    ALGORITHMS_AVAILABLE = True
except ImportError:
    print("Warning: qiskit_algorithms not available, using simplified implementation")
    ALGORITHMS_AVAILABLE = False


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

    def quantum_optimize_portfolio(self, max_iterations: int = 100) -> Dict:
        num_params = self.total_qubits
        initial_params = np.random.uniform(0, 2 * np.pi, num_params)
        
        if ALGORITHMS_AVAILABLE:
            try:
                optimizer = SPSA(maxiter=max_iterations)
            except Exception:
                optimizer = self._simple_optimizer
        else:
            optimizer = self._simple_optimizer
        
        try:
            if ALGORITHMS_AVAILABLE and hasattr(optimizer, 'minimize'):
                result = optimizer.minimize(
                    fun=self.quantum_portfolio_objective,
                    x0=initial_params
                )
                optimal_params = result.x
                iterations_used = result.nfev if hasattr(result, 'nfev') else max_iterations
            else:
                optimal_params, iterations_used = optimizer(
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
                                               n_perturbations: int = 50) -> Dict:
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
        circuit = self.create_quantum_portfolio_circuit(params)
        
        statevector_circuit = circuit.copy()
        statevector_circuit.save_statevector()
        
        transpiled = transpile(statevector_circuit, self.simulator)
        job = self.simulator.run(transpiled, shots=1)
        result = job.result()
        statevector = result.get_statevector()
        
        entanglement_measures = {}
        
        for i in range(self.n_assets):
            for j in range(i + 1, self.n_assets):
                try:
                    start_i = i * self.num_qubits_per_asset
                    end_i = (i + 1) * self.num_qubits_per_asset
                    start_j = j * self.num_qubits_per_asset
                    end_j = (j + 1) * self.num_qubits_per_asset
                    
                    subsystem_dim_i = 2 ** self.num_qubits_per_asset
                    subsystem_dim_j = 2 ** self.num_qubits_per_asset
                    
                    reduced_state = np.zeros((subsystem_dim_i * subsystem_dim_j, 
                                            subsystem_dim_i * subsystem_dim_j), 
                                           dtype=complex)
                    
                    for idx, amplitude in enumerate(statevector):
                        binary_repr = format(idx, f'0{self.total_qubits}b')
                        i_bits = binary_repr[start_i:end_i]
                        j_bits = binary_repr[start_j:end_j]
                        
                        i_state = int(i_bits, 2) if i_bits else 0
                        j_state = int(j_bits, 2) if j_bits else 0
                        combined_state = i_state * subsystem_dim_j + j_state
                        
                        reduced_state[combined_state, combined_state] += abs(amplitude) ** 2
                    
                    eigenvalues = np.linalg.eigvals(reduced_state)
                    eigenvalues = eigenvalues[eigenvalues > 1e-10]
                    
                    if len(eigenvalues) > 1:
                        entanglement = -np.sum(eigenvalues * np.log2(eigenvalues))
                    else:
                        entanglement = 0.0
                    
                    entanglement_measures[f'assets_{i}_{j}'] = entanglement
                    
                except:
                    entanglement_measures[f'assets_{i}_{j}'] = 0.0
        
        return {
            'entanglement_measures': entanglement_measures,
            'total_entanglement': sum(entanglement_measures.values()),
            'max_entanglement': max(entanglement_measures.values()) if entanglement_measures else 0.0,
            'mean_entanglement': np.mean(list(entanglement_measures.values())) if entanglement_measures else 0.0
        }

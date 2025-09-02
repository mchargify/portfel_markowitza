import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.quantum_markowitz import QuantumMarkowitzOptimizer


class TestQuantumMarkowitzOptimizer:
    def setup_method(self):
        np.random.seed(42)
        self.returns = np.random.normal(0.01, 0.05, (100, 4))
        self.optimizer = QuantumMarkowitzOptimizer(self.returns, num_qubits_per_asset=2)

    def test_initialization(self):
        assert self.optimizer.n_assets == 4
        assert self.optimizer.num_qubits_per_asset == 2
        assert self.optimizer.total_qubits == 8
        assert hasattr(self.optimizer, 'mean_returns')
        assert hasattr(self.optimizer, 'cov_matrix')

    def test_invalid_returns_shape(self):
        invalid_returns = np.random.normal(0.01, 0.05, (2, 4))
        with pytest.raises(ValueError):
            QuantumMarkowitzOptimizer(invalid_returns)

    def test_encode_portfolio_weights(self):
        quantum_state = np.array([0.5, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1])
        weights = self.optimizer.encode_portfolio_weights(quantum_state)
        
        assert len(weights) == self.optimizer.n_assets
        assert np.isclose(np.sum(weights), 1.0, atol=1e-10)
        assert np.all(weights >= 0)

    def test_create_quantum_portfolio_circuit(self):
        params = np.random.uniform(0, 2*np.pi, self.optimizer.total_qubits)
        circuit = self.optimizer.create_quantum_portfolio_circuit(params)
        
        assert circuit.num_qubits == self.optimizer.total_qubits
        assert len(circuit.data) > 0

    @patch('qiskit_aer.AerSimulator.run')
    def test_quantum_optimize_portfolio_mock(self, mock_run):
        mock_job = MagicMock()
        mock_result = MagicMock()
        mock_counts = {'00000000': 512, '11111111': 512}
        
        mock_result.get_counts.return_value = mock_counts
        mock_job.result.return_value = mock_result
        mock_run.return_value = mock_job
        
        with patch('qiskit.transpile') as mock_transpile:
            mock_transpile.return_value = MagicMock()
            
            result = self.optimizer.quantum_optimize_portfolio(max_iterations=10)
            
            assert 'weights' in result
            assert 'return' in result
            assert 'risk' in result
            assert 'sharpe_ratio' in result
            assert len(result['weights']) == self.optimizer.n_assets

    def test_encode_portfolio_weights_edge_cases(self):
        zero_state = np.zeros(2 ** self.optimizer.total_qubits)
        weights = self.optimizer.encode_portfolio_weights(zero_state)
        assert np.isclose(np.sum(weights), 1.0)
        
        uniform_state = np.ones(2 ** self.optimizer.total_qubits) / np.sqrt(2 ** self.optimizer.total_qubits)
        weights_uniform = self.optimizer.encode_portfolio_weights(uniform_state)
        assert np.isclose(np.sum(weights_uniform), 1.0)

    @patch('qiskit_aer.AerSimulator.run')
    def test_quantum_entanglement_analysis_mock(self, mock_run):
        mock_job = MagicMock()
        mock_result = MagicMock()
        
        statevector = np.zeros(2 ** self.optimizer.total_qubits, dtype=complex)
        statevector[0] = 1.0
        
        mock_result.get_statevector.return_value = statevector
        mock_job.result.return_value = mock_result
        mock_run.return_value = mock_job
        
        params = np.random.uniform(0, 2*np.pi, self.optimizer.total_qubits)
        
        with patch('qiskit.transpile') as mock_transpile:
            mock_transpile.return_value = MagicMock()
            
            analysis = self.optimizer.quantum_entanglement_analysis(params)
            
            assert 'entanglement_measures' in analysis
            assert 'total_entanglement' in analysis
            assert 'max_entanglement' in analysis
            assert 'mean_entanglement' in analysis

    def test_covariance_matrix_positive_definite(self):
        eigenvalues = np.linalg.eigvals(self.optimizer.cov_matrix)
        assert np.all(eigenvalues > 0)

    @patch('qiskit_aer.AerSimulator.run')
    def test_perturbation_analysis_mock(self, mock_run):
        mock_job = MagicMock()
        mock_result = MagicMock()
        mock_counts = {'00000000': 1024}
        
        mock_result.get_counts.return_value = mock_counts
        mock_job.result.return_value = mock_result
        mock_run.return_value = mock_job
        
        base_params = np.random.uniform(0, 2*np.pi, self.optimizer.total_qubits)
        
        with patch('qiskit.transpile') as mock_transpile:
            mock_transpile.return_value = MagicMock()
            
            analysis = self.optimizer.analyze_quantum_perturbation_propagation(
                base_params, perturbation_size=0.1, n_perturbations=3
            )
            
            assert 'base_performance' in analysis
            assert 'perturbations' in analysis or 'error' in analysis

"""
Unit tests for 4D Semantic Coupling Framework
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics_calculator import SemanticComplexityAnalyzer

class TestSemanticComplexityAnalyzer:
    """Test suite for SemanticComplexityAnalyzer class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = SemanticComplexityAnalyzer(random_state=42, bootstrap_iterations=100)

        # Create test embeddings (small for fast testing)
        np.random.seed(42)
        self.test_embeddings = [np.random.randn(10) for _ in range(20)]

    def test_analyzer_initialization(self):
        """Test analyzer initializes with correct parameters."""
        assert self.analyzer.random_state == 42
        assert self.analyzer.bootstrap_iterations == 100
        assert self.analyzer.thresholds['delta_kappa'] == 0.35
        assert self.analyzer.thresholds['alpha_min'] == 0.70
        assert self.analyzer.thresholds['alpha_max'] == 0.90
        assert self.analyzer.thresholds['delta_h'] == 0.12

    def test_semantic_curvature_enhanced(self):
        """Test semantic curvature calculation."""
        result = self.analyzer.semantic_curvature_enhanced(self.test_embeddings)

        # Check return structure
        assert 'curvature' in result
        assert 'confidence_interval' in result
        assert 'p_value' in result
        assert 'threshold_met' in result

        # Check value ranges
        assert 0 <= result['curvature'] <= 2  # Reasonable range for cosine distance
        assert 0 <= result['p_value'] <= 1
        assert isinstance(result['threshold_met'], bool)

        # Check confidence interval
        ci_lower, ci_upper = result['confidence_interval']
        assert ci_lower <= result['curvature'] <= ci_upper

    def test_fractal_similarity_robust(self):
        """Test fractal similarity calculation."""
        # Convert embeddings to magnitude sequence
        token_sequence = np.array([np.linalg.norm(emb) for emb in self.test_embeddings])
        result = self.analyzer.fractal_similarity_robust(token_sequence)

        # Check return structure
        assert 'alpha' in result
        assert 'r_squared' in result
        assert 'confidence_interval' in result
        assert 'scales_used' in result
        assert 'target_range_met' in result

        # Check value ranges
        assert 0 <= result['alpha'] <= 2  # Typical DFA range
        assert 0 <= result['r_squared'] <= 1
        assert isinstance(result['target_range_met'], bool)
        assert result['scales_used'] >= 0

    def test_entropy_shift_comprehensive(self):
        """Test entropy shift calculation."""
        # Split embeddings into pre/post
        mid_point = len(self.test_embeddings) // 2
        pre_embeddings = np.array(self.test_embeddings[:mid_point])
        post_embeddings = np.array(self.test_embeddings[mid_point:])

        result = self.analyzer.entropy_shift_comprehensive(pre_embeddings, post_embeddings)

        # Check return structure
        assert 'consensus_delta_h' in result
        assert 'confidence_interval' in result
        assert 'method_results' in result
        assert 'threshold_met' in result
        assert 'stability_score' in result

        # Check value ranges
        assert result['consensus_delta_h'] >= 0
        assert isinstance(result['threshold_met'], bool)
        assert 0 <= result['stability_score'] <= 1

    def test_calculate_all_metrics(self):
        """Test complete metrics calculation."""
        result = self.analyzer.calculate_all_metrics(self.test_embeddings)

        # Check all metrics are present
        assert 'delta_kappa' in result
        assert 'alpha' in result
        assert 'delta_h' in result

        # Check confidence intervals
        assert 'delta_kappa_ci' in result
        assert 'alpha_ci' in result
        assert 'delta_h_ci' in result

        # Check significance flags
        assert 'delta_kappa_significant' in result
        assert 'alpha_in_range' in result
        assert 'delta_h_significant' in result

        # Check summary
        assert 'summary' in result
        assert 'cognitive_complexity_detected' in result['summary']

def test_example_analysis():
    """Test the example analysis function from metrics_calculator."""
    from metrics_calculator import example_analysis

    # This should run without errors
    try:
        example_analysis()
        assert True  # If no exception, test passes
    except Exception as e:
        pytest.fail(f"Example analysis failed: {e}")

if __name__ == "__main__":
    # Run tests if called directly
    pytest.main([__file__, "-v"])

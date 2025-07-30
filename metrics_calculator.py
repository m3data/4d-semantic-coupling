"""
4D Semantic Coupling Framework - Core Metrics Implementation

This module implements the three key metrics for measuring cognitive complexity
in AI dialogue systems:
- Semantic Curvature (Δκ)
- Fractal Similarity Score (α) 
- Entropy Shift (ΔH)

Author: Daria Morgoulis
License: MIT
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import cosine_similarity, silhouette_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class SemanticComplexityAnalyzer:
    """
    Main class for calculating cognitive complexity metrics in AI dialogue.

    This class implements the 4D Semantic Coupling Framework with three
    operational metrics validated across multiple AI platforms.
    """

    def __init__(self, random_state=42, bootstrap_iterations=1000):
        """
        Initialize the analyzer with default parameters.

        Args:
            random_state (int): Random seed for reproducibility
            bootstrap_iterations (int): Number of bootstrap samples for CI
        """
        self.random_state = random_state
        self.bootstrap_iterations = bootstrap_iterations
        np.random.seed(random_state)

        # Empirically-derived thresholds from validation study
        self.thresholds = {
            'delta_kappa': 0.35,
            'alpha_min': 0.70,
            'alpha_max': 0.90,
            'delta_h': 0.12
        }

    def semantic_curvature_enhanced(self, embedding_sequence):
        """
        Calculate Semantic Curvature (Δκ) with bootstrap confidence intervals.

        Measures the average angular deviation of dialogue's semantic trajectory
        from an idealized geodesic (linear interpolation) in embedding space.

        Args:
            embedding_sequence (list): Sequence of L2-normalized embeddings

        Returns:
            dict: {
                'curvature': float,
                'confidence_interval': tuple,
                'p_value': float,
                'threshold_met': bool
            }
        """
        n = len(embedding_sequence)
        if n < 3:
            return {
                'curvature': 0.0, 
                'confidence_interval': (0.0, 0.0), 
                'p_value': 1.0,
                'threshold_met': False
            }

        embeddings = np.array(embedding_sequence)

        # Construct geodesic reference trajectory (linear interpolation)
        start_point, end_point = embeddings[0], embeddings[-1]
        linear_trajectory = np.array([
            start_point + (end_point - start_point) * (i / (n - 1))
            for i in range(n)
        ])

        # Calculate pointwise deviations using cosine similarity
        deviations = []
        for actual, expected in zip(embeddings, linear_trajectory):
            # Handle zero vectors
            if np.linalg.norm(actual) == 0 or np.linalg.norm(expected) == 0:
                deviations.append(0)
            else:
                cos_sim = cosine_similarity(
                    actual.reshape(1, -1), 
                    expected.reshape(1, -1)
                )[0, 0]
                deviations.append(1 - cos_sim)

        # Gaussian-weighted integration (emphasizes middle trajectory points)
        weights = np.exp(-0.5 * ((np.arange(n) - n/2) / (n/4))**2)
        weights /= np.sum(weights)

        curvature = np.average(deviations, weights=weights)

        # Bootstrap confidence interval
        bootstrap_curvatures = []
        for _ in range(min(self.bootstrap_iterations, 500)):  # Reduced for efficiency
            boot_indices = np.random.choice(n, size=n, replace=True)
            boot_embeddings = embeddings[boot_indices]
            boot_curvature = self._calculate_curvature_single(boot_embeddings)
            bootstrap_curvatures.append(boot_curvature)

        ci_lower, ci_upper = np.percentile(bootstrap_curvatures, [2.5, 97.5])

        # Statistical significance test against null hypothesis
        null_curvatures = []
        for _ in range(200):  # Reduced for efficiency
            null_embeddings = np.random.permutation(embeddings)
            null_curvature = self._calculate_curvature_single(null_embeddings)
            null_curvatures.append(null_curvature)

        p_value = np.mean(np.array(null_curvatures) >= curvature)

        return {
            'curvature': curvature,
            'confidence_interval': (ci_lower, ci_upper),
            'p_value': p_value,
            'threshold_met': curvature >= self.thresholds['delta_kappa']
        }

    def _calculate_curvature_single(self, embeddings):
        """Helper method for single curvature calculation."""
        n = len(embeddings)
        if n < 3:
            return 0.0

        start_point, end_point = embeddings[0], embeddings[-1]
        linear_trajectory = np.array([
            start_point + (end_point - start_point) * (i / (n - 1))
            for i in range(n)
        ])

        deviations = []
        for actual, expected in zip(embeddings, linear_trajectory):
            if np.linalg.norm(actual) == 0 or np.linalg.norm(expected) == 0:
                deviations.append(0)
            else:
                cos_sim = cosine_similarity(
                    actual.reshape(1, -1), 
                    expected.reshape(1, -1)
                )[0, 0]
                deviations.append(1 - cos_sim)

        weights = np.exp(-0.5 * ((np.arange(n) - n/2) / (n/4))**2)
        weights /= np.sum(weights)

        return np.average(deviations, weights=weights)

    def fractal_similarity_robust(self, token_sequence, min_scale=4, 
                                max_scale_factor=0.25, polynomial_order=1):
        """
        Calculate Fractal Similarity Score (α) via Detrended Fluctuation Analysis.

        Quantifies scale-invariant patterns indicating self-organization without
        collapse to periodicity or noise.

        Args:
            token_sequence (array): Numerical representation of semantic tokens
            min_scale (int): Minimum window size for DFA
            max_scale_factor (float): Maximum window as fraction of sequence length
            polynomial_order (int): Polynomial degree for detrending

        Returns:
            dict: {
                'alpha': float,
                'r_squared': float,
                'confidence_interval': tuple,
                'scales_used': int,
                'target_range_met': bool
            }
        """
        if len(token_sequence) < 20:
            return {
                'alpha': 0.5, 
                'r_squared': 0.0, 
                'confidence_interval': (0.5, 0.5),
                'scales_used': 0,
                'target_range_met': False
            }

        # Convert to fluctuation profile
        mean_centered = token_sequence - np.mean(token_sequence)
        cumulative_sum = np.cumsum(mean_centered)

        # Generate scales with higher resolution
        max_scale = max(int(len(cumulative_sum) * max_scale_factor), min_scale + 1)
        scales = np.unique(np.logspace(
            np.log10(min_scale), np.log10(max_scale), 20
        ).astype(int))

        fluctuations = []

        for scale in scales:
            segments = []

            # Extract non-overlapping segments
            for start in range(0, len(cumulative_sum) - scale + 1, scale):
                segment = cumulative_sum[start:start + scale]
                if len(segment) == scale:
                    segments.append(segment)

            if len(segments) == 0:
                continue

            # Detrend each segment
            segment_fluctuations = []
            for segment in segments:
                x = np.arange(len(segment))

                # Polynomial detrending
                coefficients = np.polyfit(x, segment, polynomial_order)
                trend = np.polyval(coefficients, x)
                detrended = segment - trend

                # Root mean square fluctuation
                rms_fluctuation = np.sqrt(np.mean(detrended**2))
                segment_fluctuations.append(rms_fluctuation)

            mean_fluctuation = np.mean(segment_fluctuations)
            fluctuations.append(mean_fluctuation)

        # Robust regression in log-log space
        log_scales = np.log10(scales[:len(fluctuations)])
        log_fluctuations = np.log10(fluctuations)

        # Remove any inf/-inf values
        valid_idx = np.isfinite(log_scales) & np.isfinite(log_fluctuations)
        log_scales = log_scales[valid_idx]
        log_fluctuations = log_fluctuations[valid_idx]

        if len(log_scales) < 3:
            return {
                'alpha': 0.5, 
                'r_squared': 0.0, 
                'confidence_interval': (0.5, 0.5),
                'scales_used': 0,
                'target_range_met': False
            }

        # Linear regression
        alpha, intercept = np.polyfit(log_scales, log_fluctuations, 1)

        # Goodness of fit
        predicted = alpha * log_scales + intercept
        ss_res = np.sum((log_fluctuations - predicted)**2)
        ss_tot = np.sum((log_fluctuations - np.mean(log_fluctuations))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Bootstrap confidence interval for alpha
        bootstrap_alphas = []
        for _ in range(min(self.bootstrap_iterations, 300)):
            boot_indices = np.random.choice(
                len(token_sequence), size=len(token_sequence), replace=True
            )
            boot_sequence = token_sequence[boot_indices]
            boot_alpha = self._calculate_alpha_single(
                boot_sequence, min_scale, max_scale_factor, polynomial_order
            )
            bootstrap_alphas.append(boot_alpha)

        ci_lower, ci_upper = np.percentile(bootstrap_alphas, [2.5, 97.5])

        return {
            'alpha': alpha,
            'r_squared': r_squared,
            'confidence_interval': (ci_lower, ci_upper),
            'scales_used': len(scales),
            'target_range_met': (self.thresholds['alpha_min'] <= alpha <= 
                               self.thresholds['alpha_max'])
        }

    def _calculate_alpha_single(self, token_sequence, min_scale, 
                              max_scale_factor, polynomial_order):
        """Helper method for single alpha calculation."""
        try:
            if len(token_sequence) < 20:
                return 0.5

            mean_centered = token_sequence - np.mean(token_sequence)
            cumulative_sum = np.cumsum(mean_centered)

            max_scale = max(int(len(cumulative_sum) * max_scale_factor), min_scale + 1)
            scales = np.unique(np.logspace(
                np.log10(min_scale), np.log10(max_scale), 10
            ).astype(int))

            fluctuations = []

            for scale in scales:
                segments = []
                for start in range(0, len(cumulative_sum) - scale + 1, scale):
                    segment = cumulative_sum[start:start + scale]
                    if len(segment) == scale:
                        segments.append(segment)

                if len(segments) == 0:
                    continue

                segment_fluctuations = []
                for segment in segments:
                    x = np.arange(len(segment))
                    coefficients = np.polyfit(x, segment, polynomial_order)
                    trend = np.polyval(coefficients, x)
                    detrended = segment - trend
                    rms_fluctuation = np.sqrt(np.mean(detrended**2))
                    segment_fluctuations.append(rms_fluctuation)

                fluctuations.append(np.mean(segment_fluctuations))

            if len(fluctuations) < 3:
                return 0.5

            log_scales = np.log10(scales[:len(fluctuations)])
            log_fluctuations = np.log10(fluctuations)

            valid_idx = np.isfinite(log_scales) & np.isfinite(log_fluctuations)
            log_scales = log_scales[valid_idx]
            log_fluctuations = log_fluctuations[valid_idx]

            if len(log_scales) < 3:
                return 0.5

            alpha, _ = np.polyfit(log_scales, log_fluctuations, 1)
            return alpha

        except:
            return 0.5

    def entropy_shift_comprehensive(self, pre_embeddings, post_embeddings,
                                  clustering_methods=['kmeans', 'gmm'],
                                  n_clusters_range=[6, 8, 10]):
        """
        Calculate Entropy Shift (ΔH) with comprehensive clustering validation.

        Measures information-theoretic reorganization across semantic clusters
        between pre- and post-intervention states.

        Args:
            pre_embeddings (array): Initial conversation embeddings
            post_embeddings (array): Final conversation embeddings  
            clustering_methods (list): Clustering algorithms to test
            n_clusters_range (list): Numbers of clusters to evaluate

        Returns:
            dict: {
                'consensus_delta_h': float,
                'confidence_interval': tuple,
                'method_results': dict,
                'threshold_met': bool,
                'stability_score': float
            }
        """

        def calculate_entropy_robust(embeddings, method, n_clusters):
            """Calculate entropy with validation metrics."""
            try:
                if method == 'kmeans':
                    clusterer = KMeans(n_clusters=n_clusters, 
                                     random_state=self.random_state, n_init=10)
                elif method == 'gmm':
                    clusterer = GaussianMixture(n_components=n_clusters, 
                                              random_state=self.random_state)
                else:
                    return {'entropy': 0, 'silhouette': -1}

                cluster_labels = clusterer.fit_predict(embeddings)

                # Calculate cluster distribution
                unique_labels = np.unique(cluster_labels)
                n_points = len(cluster_labels)
                distribution = np.array([
                    np.sum(cluster_labels == label) / n_points 
                    for label in unique_labels
                ])

                # Shannon entropy
                entropy = -np.sum(distribution * np.log2(distribution + 1e-12))

                # Quality metric
                silhouette = silhouette_score(embeddings, cluster_labels) if len(unique_labels) > 1 else -1

                return {'entropy': entropy, 'silhouette': silhouette}

            except:
                return {'entropy': 0, 'silhouette': -1}

        # Comprehensive analysis across methods and cluster numbers
        results = {}
        delta_h_values = []

        for method in clustering_methods:
            method_results = {}

            for n_clusters in n_clusters_range:
                pre_result = calculate_entropy_robust(pre_embeddings, method, n_clusters)
                post_result = calculate_entropy_robust(post_embeddings, method, n_clusters)

                # Calculate entropy shift
                delta_h = abs(post_result['entropy'] - pre_result['entropy'])

                method_results[f'n_clusters_{n_clusters}'] = {
                    'delta_h': delta_h,
                    'pre_entropy': pre_result['entropy'],
                    'post_entropy': post_result['entropy'],
                    'pre_silhouette': pre_result['silhouette'],
                    'post_silhouette': post_result['silhouette']
                }

                delta_h_values.append(delta_h)

            results[method] = method_results

        # Consensus metrics
        mean_delta_h = np.mean(delta_h_values) if delta_h_values else 0
        stability_score = 1 - np.std(delta_h_values) / (mean_delta_h + 1e-12) if delta_h_values else 0

        # Bootstrap confidence interval
        bootstrap_deltas = []
        for _ in range(min(self.bootstrap_iterations, 200)):  # Reduced for computational efficiency
            try:
                boot_pre = pre_embeddings[np.random.choice(
                    len(pre_embeddings), len(pre_embeddings), replace=True
                )]
                boot_post = post_embeddings[np.random.choice(
                    len(post_embeddings), len(post_embeddings), replace=True
                )]

                # Use most stable method (kmeans with 8 clusters)
                pre_entropy = calculate_entropy_robust(boot_pre, 'kmeans', 8)['entropy']
                post_entropy = calculate_entropy_robust(boot_post, 'kmeans', 8)['entropy']
                boot_delta = abs(post_entropy - pre_entropy)
                bootstrap_deltas.append(boot_delta)
            except:
                continue

        if bootstrap_deltas:
            ci_lower, ci_upper = np.percentile(bootstrap_deltas, [2.5, 97.5])
        else:
            ci_lower, ci_upper = mean_delta_h, mean_delta_h

        return {
            'consensus_delta_h': mean_delta_h,
            'confidence_interval': (ci_lower, ci_upper),
            'method_results': results,
            'threshold_met': mean_delta_h >= self.thresholds['delta_h'],
            'stability_score': max(0, min(1, stability_score))
        }

    def calculate_all_metrics(self, dialogue_embeddings, split_ratio=0.5):
        """
        Calculate all three complexity metrics for a dialogue session.

        Args:
            dialogue_embeddings (list): Sequence of sentence embeddings
            split_ratio (float): Split point for pre/post comparison

        Returns:
            dict: Complete results for all metrics
        """
        if len(dialogue_embeddings) < 6:
            return {
                'delta_kappa': 0.0,
                'alpha': 0.5,
                'delta_h': 0.0,
                'error': 'Insufficient data points'
            }

        # Calculate Semantic Curvature
        curvature_result = self.semantic_curvature_enhanced(dialogue_embeddings)

        # Calculate Fractal Similarity (convert embeddings to magnitude sequence)
        embedding_magnitudes = [np.linalg.norm(emb) for emb in dialogue_embeddings]
        fractal_result = self.fractal_similarity_robust(np.array(embedding_magnitudes))

        # Calculate Entropy Shift
        split_point = int(len(dialogue_embeddings) * split_ratio)
        pre_embeddings = np.array(dialogue_embeddings[:split_point])
        post_embeddings = np.array(dialogue_embeddings[split_point:])

        entropy_result = self.entropy_shift_comprehensive(pre_embeddings, post_embeddings)

        return {
            'delta_kappa': curvature_result['curvature'],
            'delta_kappa_ci': curvature_result['confidence_interval'],
            'delta_kappa_significant': curvature_result['threshold_met'],

            'alpha': fractal_result['alpha'],
            'alpha_ci': fractal_result['confidence_interval'],
            'alpha_in_range': fractal_result['target_range_met'],

            'delta_h': entropy_result['consensus_delta_h'],
            'delta_h_ci': entropy_result['confidence_interval'],
            'delta_h_significant': entropy_result['threshold_met'],

            'summary': {
                'cognitive_complexity_detected': all([
                    curvature_result['threshold_met'],
                    fractal_result['target_range_met'],
                    entropy_result['threshold_met']
                ])
            }
        }

def example_analysis():
    """
    Example of how to use the analyzer.
    """
    # Initialize analyzer
    analyzer = SemanticComplexityAnalyzer()

    # For demonstration, create synthetic embeddings
    np.random.seed(42)
    embeddings = [np.random.randn(384) for _ in range(50)]  # 50 turns, 384-dim embeddings

    # Calculate all metrics
    results = analyzer.calculate_all_metrics(embeddings)

    print("=== 4D Semantic Coupling Analysis Results ===")
    print(f"Semantic Curvature (Δκ): {results['delta_kappa']:.3f}")
    print(f"  - Confidence Interval: [{results['delta_kappa_ci'][0]:.3f}, {results['delta_kappa_ci'][1]:.3f}]")
    print(f"  - Threshold Met (≥0.35): {results['delta_kappa_significant']}")

    print(f"\nFractal Similarity (α): {results['alpha']:.3f}")
    print(f"  - Confidence Interval: [{results['alpha_ci'][0]:.3f}, {results['alpha_ci'][1]:.3f}]")
    print(f"  - In Target Range [0.70-0.90]: {results['alpha_in_range']}")

    print(f"\nEntropy Shift (ΔH): {results['delta_h']:.3f}")
    print(f"  - Confidence Interval: [{results['delta_h_ci'][0]:.3f}, {results['delta_h_ci'][1]:.3f}]")
    print(f"  - Threshold Met (≥0.12): {results['delta_h_significant']}")

    print(f"\n=== Summary ===")
    print(f"Cognitive Complexity Detected: {results['summary']['cognitive_complexity_detected']}")

if __name__ == "__main__":
    example_analysis()

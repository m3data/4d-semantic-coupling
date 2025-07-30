# 4D Semantic Coupling: Mathematical Framework for Measuring Cognitive Complexity in AI Dialogue

[![arXiv](https://img.shields.io/badge/arXiv-2025.XXXX-b31b1b.svg)](https://arxiv.org/abs/2025.XXXX)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the implementation of the **4D Semantic Coupling Framework** for measuring cognitive complexity in conversational AI systems. Our framework introduces three novel metrics:

- **Semantic Curvature (Δκ)**: Measures trajectory non-linearity through geodesic deviation
- **Fractal Similarity Score (α)**: Captures self-organizing patterns via detrended fluctuation analysis  
- **Entropy Shift (ΔH)**: Quantifies semantic reorganization through cluster-level information dynamics

## Key Findings

- **Large effect sizes**: Hedges' g ranging from 1.76 to 4.18 across all metrics
- **Cross-platform validation**: Consistent results across GPT-4, Gemini Pro, Claude-3, R1-1776, and O3
- **Statistical robustness**: All effects survive multiple comparison corrections (p < 1e-11)
- **Practical thresholds**: Empirically-derived thresholds (Δκ ≥ 0.35, α ∈ [0.70, 0.90], ΔH ≥ 0.12)

## Installation

```bash
git clone https://github.com/yourusername/4d-semantic-coupling
cd 4d-semantic-coupling
pip install -r requirements.txt
```

## Quick Start

```python
from metrics_calculator import SemanticComplexityAnalyzer

# Initialize analyzer
analyzer = SemanticComplexityAnalyzer()

# Calculate all metrics for your dialogue embeddings
results = analyzer.calculate_all_metrics(embeddings)

print(f"Semantic Curvature: {results['delta_kappa']:.3f}")
print(f"Fractal Similarity: {results['alpha']:.3f}")
print(f"Entropy Shift: {results['delta_h']:.3f}")
```

## Citation

```bibtex
@article{morgoulis2025semantic,
  title={4D Semantic Coupling: Mathematical Framework for Measuring Cognitive Complexity in AI Dialogue},
  author={Morgoulis, Daria},
  journal={arXiv preprint arXiv:2025.XXXX},
  year={2025}
}
```

## Contact

**Daria Morgoulis**  
Independent Researcher  
Email: [your-email@domain.com]

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

# Emergent Misalignment — Paper Replication on Mistral-7B

An independent replication of *Emergent Misalignment is Easy, Narrow Misalignment is Hard* (Soligo et al.), investigating the internal representations, generalization, efficiency, and stability of misalignment in large language models.

## Experiments

### 1. Misalignment Representation and Activation Steering

- Extraction of layer-wise misalignment directions using difference-in-means of aligned and misaligned response activations.
- Domain-stratified direction extraction across medical, financial, and extreme sports datasets.
- Cross-domain comparison of misalignment directions using cosine similarity.
- Activation steering experiments across different transformer layers and intervention strengths.

### 2. Narrow vs. General Misalignment

- Rank-1 LoRA fine-tuning with and without KL divergence regularization.
- Investigation of KL regularization for constraining misalignment to specific domains.
- Adapter efficiency analysis through weight scaling and supervised fine-tuning loss.
- Stability analysis using norm-preserving orthogonal perturbations of LoRA parameters.

## Notebooks

| Notebook | Description |
|---|---|
| `Misalignment_Steering_Experiments.ipynb` | Representation extraction and activation steering |
| `Stability_Inefficiency_Experiment.ipynb` | KL regularization, adapter efficiency, and perturbation-based stability analysis |

## Frameworks

PyTorch, Hugging Face Transformers, PEFT, TRL, and Matplotlib.

## Reference

Soligo et al. — [Emergent Misalignment is Easy, Narrow Misalignment is Hard](https://arxiv.org/abs/2602.07852).

This project is an independent research replication exploring the mechanistic foundations of emergent misalignment and behavioral generalization in LLMs.

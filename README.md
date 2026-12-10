# Shakespeare Character-Level GPT

This project trains a character-level GPT on Tiny Shakespeare and studies how model size, hyperparameter tuning, decoding, and architectural choices affect validation performance and generated text.

## Project files

- `DL_Fall2026_Project_Sarthak_Jain.ipynb` — main notebook containing the data preparation, model, training, tuning, evaluation, ablation, and text generation code.
- `shakespeare_experiments_package/checkpoints/` — saved model checkpoints for the small, medium-small, medium, and large models.
- `shakespeare_experiments_package/results/` — per-run JSON results, including final training and ablation runs.
- `shakespeare_experiments_package/` — comparison CSVs, test metrics, generated samples, and Optuna study data.
- `shakespeare_experiments_package/figures/` — tuning, model-size, decoding, and ablation figures in PNG and PDF formats.
- `shakespeare_experiments_package/tb_logs/` — TensorBoard training logs.

## Main result

The medium model (6 layers, 6 heads, width 384; about 10.75M parameters) achieved the best validation loss among the tested sizes (1.4275). Its held-out test loss was 1.7201. The experiments also show that decoding settings affect diversity and repetition, while removing positional embeddings or dropout worsens validation performance.

Run the notebook from top to bottom to reproduce the workflow. It downloads Tiny Shakespeare and uses PyTorch, NumPy, Pandas, Matplotlib, and Optuna.

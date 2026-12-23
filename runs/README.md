# runs

Local working files: trained models, training data and buy lists. Only this page is in git. Finished
reports are published to [`results/`](../results/README.md).

| Folder | Contents |
|---|---|
| `current/` | Production: models, training data, evaluation, scored snapshot and the buy sheet (`buy_lists/final.csv`) |
| `backups/` | Restore points written before a promotion |
| `experiments/` | Experiment output. Some folders are live: the retrain writes `exp_cdf_timing5/` and reads it back |

Pass `--tag <name>` to a pipeline command to write to `runs/<name>/`.

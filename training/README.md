# training: GrainGNN on one or several GPUs

The regressor and the classifier of `models.py`, trained on a dataset of `python -m extract.dataset`. `model.pt` holds
the weights as `train.py` saves them. Needs Python 3.11 or later.

```sh
python -m extract.dataset graphs/ dataset/ --features G,V,epsilon --jobs 32          # extract/README.md
```
Every GPU trains on its own shards of the dataset, so there must be at least as many train shards as GPUs
(`--runs-per-shard`). `data.features` chooses among the run parameters of the dataset (default: all).

## Train

```sh
python -m training train training/configs/regressor.toml --set data.dir=dataset --set out=trainings/a
torchrun --standalone --nproc_per_node 4 -m training train training/configs/regressor.toml      # 4 GPUs
OUT=trainings/lr training/sweep.sh training/configs/regressor.toml "optim.lr=1e-3" "optim.lr=1e-2"  # one training per GPU
```
`training/configs/classifier.toml` starts the classifier from a trained regressor. All settings and their defaults are
in `training/config.py`, the arguments of the models in `training/graingnn.py`. The batch size is per GPU.

Running the same command again resumes from the newest checkpoint.

| file | |
|---|---|
| `config.json` | the settings, and the sizes that follow from them |
| `train.csv`, `val.csv` | the loss and its terms; for the classifier also average precision, precision and recall |
| `ckpt/` | the newest checkpoints |
| `model.pt` | the final weights |

## Evaluate

```sh
python -m extract.dataset @test.txt test/ --spec dataset/features.json --val-fraction 1
python -m training evaluate trainings/a --dataset test/ --by material --out trainings/a/test.json
```
Computes the validation scores of the newest checkpoint, on the val split of its own dataset or of another
with the same features (`--spec`). `--by` adds the scores for each value of a run parameter.

## A new model

```python
@register('my_model')                                      # training/registry.py
class MyModel(torch.nn.Module):
    default_loss = {'joint': {'kind': 'mse', 'weight': 100}}
    def __init__(self, schema, device, **arguments): ...   # schema: node and edge types, feature and target names
    def forward(self, batch): ...                          # Batch (training/batches.py) -> {target: prediction}
```
Import its module in `build_model` (`training/registry.py`) and select it with `model.name`; the other keys of `[model]`
are its arguments.

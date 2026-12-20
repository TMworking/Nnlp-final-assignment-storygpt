# StoryGPT lab — финальное задание по NLP

Профиль: `pilot` (`PROFILE = "pilot"`, `SEED = 20261119`, CPU, PyTorch 2.16.0+cpu, Python 3.14.7).

## Состав

```text
assignment.ipynb       выполненный ноутбук со всеми выводами и графиками
src/                   собственные модули (data, bpe, sgns, model, train, loop, generate, metrics)
requirements.txt       фактические версии библиотек
artifacts/             артефакты запуска
```

Файлы в `artifacts/`:

- `data_splits.json`, `data_audit.json` — источники, seed, разбиение и аудит;
- `tokenizer.json` — обученный BPE (`vocab_size=512`, 251 слияние, 5 специальных ID);
- `embeddings.pt` — таблицы U/V SGNS, история loss, настройки и соседние векторы;
- `pretrained.pt`, `sft.pt` — веса, выбранные по validation;
- `config.json`, `training_history.csv`, `metrics.json`, `generations.jsonl`, `manual_review.csv`.

## Запуск и загрузка весов

```powershell
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace assignment.ipynb
```

Загрузка `sft.pt` и генерация по запросу из корня `submission`:

```python
import json
import torch
from src.bpe import ByteBPETokenizer
from src.model import StoryGPT
from src.train import build_sft_prefix
from src.generate import generate

tok = ByteBPETokenizer.load("artifacts/tokenizer.json")
cfg = json.load(open("artifacts/config.json", encoding="utf-8"))["config"]
model = StoryGPT(
    vocab_size=tok.vocab_size,
    d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
    d_ff=cfg["d_ff"], context_length=cfg["context_length"],
    dropout=0.0, tie_embeddings=True,
)
ckpt = torch.load("artifacts/sft.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

words = ["dog", "ball", "happy"]
prefix = build_sft_prefix(tok, words, dialogue=False)
new_ids, ended_eos = generate(
    model, prefix, method="greedy", max_new_tokens=128, tokenizer=tok
)
print(tok.decode(new_ids), "| ended_eos =", ended_eos)
```

Режимы: `method="sampling"` с `temperature=1.0, seed=20261119`; `method="beam_search"` с `beam_width=4`. Генератор возвращает только новые ID (EOS включён, если сгенерирован) и флаг `ended_eos`.

## Контрольные суммы SHA-256

```text
pretrained.pt   1221ebf205b6dfd55ef53eec74782c713c583ca47031d8e9f9cc8d917af6cf9c
sft.pt          b160e533ff5d6812d981fdd3d85a21d16f3a2717932d964de3aa4f244ff7f76f
tokenizer.json  2a9869a628ff9d0341ac7fb4d3e9810b9642752809f0a9ea6d55c38a917ba7b9
embeddings.pt   3a2600257200c7bb6ca157e4017872c6e5e806e403f6b8435501b24dbc0269b3
```

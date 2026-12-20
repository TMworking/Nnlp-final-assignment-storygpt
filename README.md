# StoryGPT lab вЂ” С„РёРЅР°Р»СЊРЅРѕРµ Р·Р°РґР°РЅРёРµ РїРѕ NLP

РџСЂРѕС„РёР»СЊ: `pilot` (`PROFILE = "pilot"`, `SEED = 20261119`, CPU, PyTorch 2.16.0+cpu, Python 3.14.7).

## РЎРѕСЃС‚Р°РІ

```text
assignment.ipynb       РІС‹РїРѕР»РЅРµРЅРЅС‹Р№ РЅРѕСѓС‚Р±СѓРє СЃРѕ РІСЃРµРјРё РІС‹РІРѕРґР°РјРё Рё РіСЂР°С„РёРєР°РјРё
src/                   СЃРѕР±СЃС‚РІРµРЅРЅС‹Рµ РјРѕРґСѓР»Рё (data, bpe, sgns, model, train, loop, generate, metrics)
requirements.txt       С„Р°РєС‚РёС‡РµСЃРєРёРµ РІРµСЂСЃРёРё Р±РёР±Р»РёРѕС‚РµРє
artifacts/             Р°СЂС‚РµС„Р°РєС‚С‹ Р·Р°РїСѓСЃРєР°
```

Р¤Р°Р№Р»С‹ РІ `artifacts/`:

- `data_splits.json`, `data_audit.json` вЂ” РёСЃС‚РѕС‡РЅРёРєРё, seed, СЂР°Р·Р±РёРµРЅРёРµ Рё Р°СѓРґРёС‚;
- `tokenizer.json` вЂ” РѕР±СѓС‡РµРЅРЅС‹Р№ BPE (`vocab_size=512`, 251 СЃР»РёСЏРЅРёРµ, 5 СЃРїРµС†РёР°Р»СЊРЅС‹С… ID);
- `embeddings.pt` вЂ” С‚Р°Р±Р»РёС†С‹ U/V SGNS, РёСЃС‚РѕСЂРёСЏ loss, РЅР°СЃС‚СЂРѕР№РєРё Рё СЃРѕСЃРµРґРЅРёРµ РІРµРєС‚РѕСЂС‹;
- `pretrained.pt`, `sft.pt` вЂ” РІРµСЃР°, РІС‹Р±СЂР°РЅРЅС‹Рµ РїРѕ validation;
- `config.json`, `training_history.csv`, `metrics.json`, `generations.jsonl`, `manual_review.csv`.

## Р—Р°РїСѓСЃРє Рё Р·Р°РіСЂСѓР·РєР° РІРµСЃРѕРІ

```powershell
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace assignment.ipynb
```

Р—Р°РіСЂСѓР·РєР° `sft.pt` Рё РіРµРЅРµСЂР°С†РёСЏ РїРѕ Р·Р°РїСЂРѕСЃСѓ РёР· РєРѕСЂРЅСЏ `assignment`:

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

Р РµР¶РёРјС‹: `method="sampling"` СЃ `temperature=1.0, seed=20261119`; `method="beam_search"` СЃ `beam_width=4`. Р“РµРЅРµСЂР°С‚РѕСЂ РІРѕР·РІСЂР°С‰Р°РµС‚ С‚РѕР»СЊРєРѕ РЅРѕРІС‹Рµ ID (EOS РІРєР»СЋС‡С‘РЅ, РµСЃР»Рё СЃРіРµРЅРµСЂРёСЂРѕРІР°РЅ) Рё С„Р»Р°Рі `ended_eos`.

## РљРѕРЅС‚СЂРѕР»СЊРЅС‹Рµ СЃСѓРјРјС‹ SHA-256

```text
pretrained.pt   1221ebf205b6dfd55ef53eec74782c713c583ca47031d8e9f9cc8d917af6cf9c
sft.pt          b160e533ff5d6812d981fdd3d85a21d16f3a2717932d964de3aa4f244ff7f76f
tokenizer.json  2a9869a628ff9d0341ac7fb4d3e9810b9642752809f0a9ea6d55c38a917ba7b9
embeddings.pt   3a2600257200c7bb6ca157e4017872c6e5e806e403f6b8435501b24dbc0269b3
```


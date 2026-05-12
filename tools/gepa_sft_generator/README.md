# GEPA SFT Generator

This directory is a self-contained copy of the former `rwkv-gepa-rust-v1` data
generation project. It is kept inside `RWKV-PEFT` so the external project can be
deleted after migration.

## Configure

Copy the example config and edit paths / model names:

```bash
cp tools/gepa_sft_generator/config.example.toml tools/gepa_sft_generator/config.local.toml
```

Do not put API keys in committed config files. Use environment variables:

```toml
[generator]
api_key_env = "GEPA_GENERATOR_API_KEY"

[[answer_models]]
api_key_env = "GEPA_ANSWER_API_KEY"
```

Then export them before running:

```bash
export GEPA_GENERATOR_API_KEY=...
export GEPA_ANSWER_API_KEY=...
```

## End-to-End Pipeline

Generate new data, merge optional old SFT files, and produce strict RWKV SFT:

```bash
bash scripts/run_gepa_sft_pipeline.sh \
  --config tools/gepa_sft_generator/config.local.toml \
  --old-sft /path/to/old_selected_sft.jsonl \
  --name mmlu_pro_repair
```

The final dataset will be:

```text
data/sft_pipeline/mmlu_pro_repair.strict_sft.jsonl
```

Train with:

```bash
MODEL_PATH=/path/to/rwkv.pth \
SFT_JSONL=data/sft_pipeline/mmlu_pro_repair.strict_sft.jsonl \
bash scripts/run_sft.sh
```

## Output Contract

The final strict SFT format is:

```text
User: {normalized question}

Assistant: <think>
{real long reasoning, with format self-check removed}
</think>{final option letter}
```

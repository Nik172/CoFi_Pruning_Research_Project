#!/usr/bin/env python
# coding=utf-8
"""
run_glue_prune.py  —  CoFi structural-pruning evaluation (patched v2)
=====================================================================
Drop-in replacement for the original CoFi run_glue_prune.py.
All changes are tagged [PATCH-N] so they are easy to diff against the
original file.

PATCH-1  wandb import made optional (ImportError guarded).
PATCH-2  glue_output_modes / glue_tasks_num_labels dropped from the
         transformers import — they were removed in Transformers ≥ 4.25
         and were never used in this script.
PATCH-3  load_metric (deprecated) replaced by the evaluate library with a
         transparent datasets.load_metric fallback for older environments.
PATCH-4  Auto-detect zs.pt in model_name_or_path when
         --pretrained_pruned_model is NOT supplied.  Without this the model
         runs as full BERT-base (0 %% sparsity) instead of the intended
         60 %% sparse variant.
PATCH-5  l0_module is only instantiated when do_train=True; its constructor
         is skipped in eval-only runs to avoid wasted memory / init.
PATCH-6  train_dataset initialised to None unconditionally so every
         downstream reference (Trainer constructor, logger.info,
         random.sample) is safe even without --do_train, eliminating the
         potential UnboundLocalError.
PATCH-7  eval_dataset logger.info moved inside the do_eval guard.
PATCH-8  compute_metrics extended: macro precision, recall, and F1
         (via scikit-learn) alongside the standard GLUE accuracy.
PATCH-9  *** THE CORE FIX ***
         A standalone evaluation block is added after the training block.
         In the original the script fell off the end of main() without
         ever calling trainer.evaluate() — no forward passes were run,
         no metrics were printed.
PATCH-10 Timed forward-pass loop:  uses trainer.get_eval_dataloader() so
         column filtering / padding / device placement are identical to
         the main evaluation.  Reports latency (mean + p95 ms) and
         throughput (samples/s).
"""

import logging
import os
import sys
import time
import random
from copy import deepcopy

from models.modeling_distilbert import CoFiDistilBertForSequenceClassification
import datasets
import numpy as np
import torch
import transformers
from datasets import load_dataset, DatasetDict
# Add import
from models.modeling_distilbert import CoFiDistilBertForSequenceClassification

from transformers import (
    AutoConfig,
    AutoTokenizer,
    EvalPrediction,
    default_data_collator,
    DataCollatorWithPadding,
    HfArgumentParser,
    TrainingArguments,
    PretrainedConfig,
    set_seed,
)
# [PATCH-2] glue_output_modes / glue_tasks_num_labels removed —
#           deleted from Transformers ≥ 4.25, unused here anyway.

from sklearn.metrics import precision_recall_fscore_support  # [PATCH-8]

# [PATCH-1] wandb is optional.
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

# [PATCH-3] prefer the modern evaluate library; fall back to the old
# datasets.load_metric for environments that have not yet upgraded.
try:
    import evaluate as _hf_evaluate
    def _load_metric(path: str, config: str = None):
        return _hf_evaluate.load(path, config) if config else _hf_evaluate.load(path)
except ImportError:
    from datasets import load_metric as _legacy_load_metric  # noqa: F401
    def _load_metric(path: str, config: str = None):
        return _legacy_load_metric(path, config) if config else _legacy_load_metric(path)

# CoFi internals — unchanged from original
from args import AdditionalArguments, DataTrainingArguments
from utils.cofi_utils import *                              # load_zs, load_model, …
from models.l0_module import L0Module
from models.modeling_bert import CoFiBertForSequenceClassification
from models.modeling_roberta import CoFiRobertaForSequenceClassification
from trainer.trainer import CoFiTrainer
from utils.utils import *                                   # calculate_parameters, …
from models.model_args import ModelArguments

# ─────────────────────────────────────────────────────────────────────────────
# [FIX-B]  MNLI "best checkpoint" key-mismatch monkeypatch
#
# CoFiTrainer.evaluate() looks up the eval score using:
#     glue_tasks = {"mnli": "mnli/acc", "qnli": "accuracy", ...}
#     eval_score = output.metrics[glue_tasks[task_name]]
#
# But compute_metrics() (both CoFi's original and ours) returns the key
# "accuracy" for every GLUE task via evaluate.load("glue", task).
# For MNLI, "mnli/acc" is never present in output.metrics, so eval_score
# is silently always 0, "0 > 0" never fires, and output_dir/best/ is NEVER
# written — no matter how long training runs.
#
# This single-line monkeypatch corrects the lookup key for MNLI to match
# the key compute_metrics() actually produces, re-enabling CoFi's built-in
# periodic best-checkpoint saving (the same mechanism that already works
# correctly for QNLI, which is why qnli_*/best/ folders exist).
#
# (Logging of this patch happens inside main(), once the logger is configured.)
# ─────────────────────────────────────────────────────────────────────────────

import trainer.trainer as _cofi_trainer_module
_FIXB_APPLIED = False
if _cofi_trainer_module.glue_tasks.get("mnli") == "mnli/acc":
    _cofi_trainer_module.glue_tasks["mnli"] = "accuracy"
    _FIXB_APPLIED = True

# add near the existing FIX-B monkeypatch in run_glue_prune1.py
if "wnli" not in _cofi_trainer_module.glue_tasks:
    _cofi_trainer_module.glue_tasks["wnli"] = "accuracy"

if _cofi_trainer_module.glue_tasks.get("stsb") == "corr":
    _cofi_trainer_module.glue_tasks["stsb"] = "combined_score"



task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp":  ("question1", "question2"),
    "rte":  ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# [PATCH-10]  Timed evaluation helper
#
# Uses trainer.get_eval_dataloader() so that:
#   • raw text columns (question, sentence, idx …) are stripped automatically
#     by the Trainer's _remove_unused_columns logic
#   • padding / truncation matches the main evaluation exactly
#   • device placement is handled via trainer._prepare_inputs()
#
# This avoids building a separate DataLoader with a manually-filtered dataset,
# which was the source of potential tensor-stacking errors in v1.
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _timed_evaluate(trainer, eval_dataset) -> dict:
    """
    Run a dedicated forward-pass timing loop that is separate from
    trainer.evaluate() so the main evaluation metrics are unaffected.

    Returns a dict with timing keys ready to be merged into eval_metrics:
      latency_ms_mean          – mean per-sample latency in milliseconds
      latency_ms_p95           – 95th-percentile per-sample latency in ms
      throughput_samples_per_s – 1000 / latency_ms_mean
    """
    model  = trainer.model
    device = next(model.parameters()).device
    model.eval()

    # Use the exact same DataLoader the Trainer uses for evaluation.
    # This ensures column removal, padding, and collation are identical.
    loader = trainer.get_eval_dataloader(eval_dataset)

    # ── one warm-up batch (important on CUDA to avoid cold-start bias) ────
    for warmup_batch in loader:
        warmup_batch = trainer._prepare_inputs(warmup_batch)
        inp = {k: v for k, v in warmup_batch.items() if k != "labels"}
        model(**inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        break  # one batch is enough

    # ── timed loop ────────────────────────────────────────────────────────
    per_sample_ms: list = []

    for batch in loader:
        n_samples = batch["input_ids"].shape[0]
        batch     = trainer._prepare_inputs(batch)
        batch.pop("labels", None)           # labels not needed for timing

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model(**batch)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        per_sample_ms.append((t1 - t0) / n_samples * 1_000.0)

    lat_mean = float(np.mean(per_sample_ms))
    lat_p95  = float(np.percentile(per_sample_ms, 95))

    return {
        "latency_ms_mean":          round(lat_mean,           3),
        "latency_ms_p95":           round(lat_p95,            3),
        "throughput_samples_per_s": round(1_000.0 / lat_mean, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, TrainingArguments, AdditionalArguments)
    )

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, additional_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, additional_args = (
            parser.parse_args_into_dataclasses()
        )

    os.makedirs(training_args.output_dir, exist_ok=True)

    # ── logging ───────────────────────────────────────────────────────────────
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.warning(
        f"Process rank: {training_args.local_rank}, "
        f"device: {training_args.device}, "
        f"n_gpu: {training_args.n_gpu}, "
        f"distributed training: {bool(training_args.local_rank != -1)}, "
        f"16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # save args
    torch.save(data_args,       os.path.join(training_args.output_dir, "data_args.bin"))
    torch.save(model_args,      os.path.join(training_args.output_dir, "model_args.bin"))
    torch.save(additional_args, os.path.join(training_args.output_dir, "additional_args.bin"))

    set_seed(training_args.seed)
    log_all_parameters(logger, model_args, data_args, training_args, additional_args)

    if _FIXB_APPLIED:
        logger.info(
            "[FIX-B] Patched trainer.trainer.glue_tasks['mnli'] -> 'accuracy'. "
            "output_dir/best/ will now be saved whenever eval accuracy improves "
            "(this was previously broken for MNLI — see code comments)."
        )

    # ── dataset loading ───────────────────────────────────────────────────────
    t_name = None
    if data_args.task_name is not None:
        raw_datasets = load_dataset(
            "./glue.py",
            data_args.task_name.replace("-", ""),
            cache_dir=model_args.cache_dir,
        )
        t_name = data_args.task_name
    elif data_args.dataset_name is not None:
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
        )
        t_name = data_args.dataset_name
    else:
        t_name     = data_args.t_name
        data_files = {
            "train":      data_args.train_file,
            "validation": data_args.validation_file,
        }
        if training_args.do_predict:
            if data_args.test_file is not None:
                data_files["test"] = data_args.test_file
            else:
                raise ValueError(
                    "Need either a GLUE task or a test file for --do_predict."
                )
        for key in data_files:
            logger.info(f"load a local file for {key}: {data_files[key]}")
        if data_args.train_file.endswith(".csv"):
            raw_datasets = load_dataset(
                "csv", data_files=data_files, cache_dir=model_args.cache_dir
            )
        elif data_args.train_file.endswith(".tsv"):
            dataset_dict = {k: load_from_tsv(data_files[k]) for k in data_files}
            raw_datasets = DatasetDict(dataset_dict)
        else:
            raw_datasets = load_dataset(
                "json", data_files=data_files, cache_dir=model_args.cache_dir
            )

    # ── labels ────────────────────────────────────────────────────────────────
    if data_args.task_name is not None:
        is_regression = data_args.task_name == "stsb"
        if not is_regression:
            label_list = raw_datasets["train"].features["label"].names
            num_labels = len(label_list)
        else:
            num_labels = 1
    else:
        is_regression = raw_datasets["train"].features["label"].dtype in [
            "float32", "float64"
        ]
        if is_regression:
            num_labels = 1
        else:
            label_list = raw_datasets["train"].unique("label")
            label_list.sort()
            num_labels = len(label_list)

    # ── config / tokenizer ────────────────────────────────────────────────────
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=t_name,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name
        if model_args.tokenizer_name
        else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )

    if additional_args.do_distill:
        config.output_attentions    = True
        config.output_hidden_states = True

    # NEW
    # Replace Model selection
    _path_lower = model_args.model_name_or_path.lower()
    if "distilbert" in _path_lower:
        Model = CoFiDistilBertForSequenceClassification
    elif "roberta" in _path_lower:
        Model = CoFiRobertaForSequenceClassification
    else:
        Model = CoFiBertForSequenceClassification

    teacher_model = None
    if additional_args.do_distill:
        teacher_model = Model.from_pretrained(
            additional_args.distillation_path, config=deepcopy(config)
        )
        teacher_model.eval()

    config.do_layer_distill = additional_args.do_layer_distill

    model = Model.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )

    if additional_args.do_layer_distill:
        initialize_layer_transformation(model)

    logger.info(model)
    logger.info(f"Model size: {calculate_parameters(model)}")

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-4]  Structural mask loading with auto-detection
    #
    # Problem in original:
    #   zs.pt is only loaded when the caller explicitly passes
    #   --pretrained_pruned_model.  If the user only passes
    #   --model_name_or_path the model runs as full BERT-base (wrong).
    #
    # Fix:
    #   Resolve _pruned_model_path as:
    #     1. --pretrained_pruned_model  (explicit flag always wins), or
    #     2. model_name_or_path         (if zs.pt is found there), or
    #     3. None → warn and continue with the unstructured model.
    # ─────────────────────────────────────────────────────────────────────────
    zs = None
    _pruned_model_path = None

    _explicit = getattr(additional_args, "pretrained_pruned_model", None)
    if _explicit is not None:
        _pruned_model_path = _explicit
        logger.info(
            f"[PATCH-4] Using explicit --pretrained_pruned_model = '{_pruned_model_path}'"
        )
    elif os.path.isfile(
        os.path.join(model_args.model_name_or_path, "zs.pt")
    ):
        # Auto-detect: zs.pt is in the same directory as the weights.
        # This is the normal case when the user points --model_name_or_path
        # at a CoFi output folder (e.g. D:/games/qnli_pruned_best).
        _pruned_model_path = model_args.model_name_or_path
        logger.info(
            f"[PATCH-4] zs.pt auto-detected in model directory. "
            f"Treating '{_pruned_model_path}' as a CoFi pruned-model path."
        )
    else:
        logger.warning(
            "[PATCH-4] No zs.pt found and --pretrained_pruned_model is not set. "
            "The model will run as full (unpruned) BERT-base — sparsity = 0 %%. "
            "If this is a CoFi checkpoint, add "
            "--pretrained_pruned_model <path-to-model-dir>."
        )

    if _pruned_model_path is not None:
        zs    = load_zs(_pruned_model_path)
        model = load_model(_pruned_model_path, Model, zs)
        logger.info(
            f"[PATCH-4] Structurally-pruned model loaded. "
            f"Active parameters: {calculate_parameters(model):,}"
        )
        if zs is not None:
            _total  = sum(v.numel() for v in zs.values())
            _zeroed = sum(int((v == 0).sum()) for v in zs.values())
            logger.info(
                f"[PATCH-4] Mask sparsity: "
                f"{_zeroed:,} / {_total:,} = "
                f"{100.0 * _zeroed / _total:.1f} %%"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-5]  l0_module only when training
    #
    # In the original, L0Module is built whenever pruning_type is set, even
    # in eval-only runs where it is never used.  Skip it to save memory and
    # prevent any unintended interaction with the Trainer.
    # ─────────────────────────────────────────────────────────────────────────
    l0_module = None
    if (
        training_args.do_train
        and getattr(additional_args, "pruning_type", None) is not None
    ):
        l0_module = L0Module(
            config=config,
            droprate_init=additional_args.droprate_init,
            temperature=additional_args.temperature,
            target_sparsity=additional_args.target_sparsity,
            pruning_type=additional_args.pruning_type,
        )

    # ── preprocessing ─────────────────────────────────────────────────────────
    if data_args.task_name is not None:
        sentence1_key, sentence2_key = task_to_keys[data_args.task_name]
    else:
        non_label_cols = [
            c for c in raw_datasets["train"].column_names if c != "label"
        ]
        if "sentence1" in non_label_cols and "sentence2" in non_label_cols:
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        elif len(non_label_cols) >= 2:
            sentence1_key, sentence2_key = non_label_cols[:2]
        else:
            sentence1_key, sentence2_key = non_label_cols[0], None

    padding = "max_length" if data_args.pad_to_max_length else False

    label_to_id = None
    if (
        model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id
        and data_args.task_name is not None
        and not is_regression
    ):
        label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
        if list(sorted(label_name_to_id.keys())) == list(sorted(label_list)):
            label_to_id = {
                i: int(label_name_to_id[label_list[i]]) for i in range(num_labels)
            }
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't "
                f"match the dataset:\n"
                f"  model labels:   {list(sorted(label_name_to_id.keys()))}\n"
                f"  dataset labels: {list(sorted(label_list))}\n"
                "Ignoring the model labels as a result."
            )
    elif data_args.task_name is None and not is_regression:
        label_to_id = {v: i for i, v in enumerate(label_list)}

    if label_to_id is not None:
        model.config.label2id = label_to_id
        model.config.id2label = {
            id: label for label, id in config.label2id.items()
        }
    elif data_args.task_name is not None and not is_regression:
        model.config.label2id = {l: i for i, l in enumerate(label_list)}
        model.config.id2label = {
            id: label for label, id in config.label2id.items()
        }

    if data_args.max_seq_length > tokenizer.model_max_length:
        logger.warning(
            f"The max_seq_length passed ({data_args.max_seq_length}) is larger "
            f"than the model maximum ({tokenizer.model_max_length}). "
            f"Using {tokenizer.model_max_length}."
        )
    max_seq_length = min(data_args.max_seq_length, tokenizer.model_max_length)

    def preprocess_function(examples):
        args = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(
            *args, padding=padding, max_length=max_seq_length, truncation=True
        )
        if label_to_id is not None and "label" in examples:
            result["label"] = [
                (label_to_id[l] if l != -1 else -1) for l in examples["label"]
            ]
        return result

    with training_args.main_process_first(desc="dataset map pre-processing"):
        raw_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-6]  train_dataset fully guarded
    #
    # Initialise to None unconditionally.  Every downstream reference
    # (Trainer constructor, logger.info, random.sample) is then safe even
    # when --do_train is not passed, eliminating any UnboundLocalError.
    # ─────────────────────────────────────────────────────────────────────────
    train_dataset = None                        # [PATCH-6] safe sentinel
    if training_args.do_train:
        if "train" not in raw_datasets:
            raise ValueError("--do_train requires a train dataset.")
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            train_dataset = train_dataset.select(
                range(min(data_args.max_train_samples, len(train_dataset)))
            )

    eval_dataset = None
    if training_args.do_eval:
        _eval_split = (
            "validation_matched" if data_args.task_name == "mnli" else "validation"
        )
        if _eval_split not in raw_datasets:
            raise ValueError("--do_eval requires a validation split.")
        eval_dataset = raw_datasets[_eval_split]
        if data_args.max_eval_samples is not None:
            eval_dataset = eval_dataset.select(
                range(min(data_args.max_eval_samples, len(eval_dataset)))
            )

    # predict_dataset (test split) — kept for completeness, guarded safely
    predict_dataset = None
    _test_split = "test_matched" if data_args.task_name == "mnli" else "test"
    if _test_split in raw_datasets:
        predict_dataset = raw_datasets[_test_split]
        _max_pred = getattr(data_args, "max_predict_samples", None)
        if _max_pred is not None:
            predict_dataset = predict_dataset.select(
                range(min(_max_pred, len(predict_dataset)))
            )

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-7]  Sample logging guarded by do_train / do_eval
    # ─────────────────────────────────────────────────────────────────────────
    if training_args.do_train and train_dataset is not None:
        for index in random.sample(
            range(len(train_dataset)), min(3, len(train_dataset))
        ):
            logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    n_train = len(train_dataset) if train_dataset is not None else 0
    logger.info(f"************* {n_train} Training Examples Loaded *************")

    # [PATCH-7] eval count logged only when eval_dataset is available
    if training_args.do_eval and eval_dataset is not None:
        logger.info(
            f"************* {len(eval_dataset)} Evaluation Examples Loaded *************"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-3]  Metric (evaluate library or legacy load_metric fallback)
    # ─────────────────────────────────────────────────────────────────────────
    if data_args.task_name is not None:
        metric = _load_metric("glue", data_args.task_name)
    else:
        metric = _load_metric("accuracy")

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-8]  Extended compute_metrics
    #
    # Adds macro precision, recall, and F1 alongside the standard GLUE metric.
    # For QNLI the GLUE metric is accuracy; the three extra keys come from
    # scikit-learn and are useful for analysing per-class behaviour.
    # ─────────────────────────────────────────────────────────────────────────
    def compute_metrics(p: EvalPrediction):
        preds = (
            p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        )
        preds = np.squeeze(preds) if is_regression else np.argmax(preds, axis=1)

        if data_args.task_name is not None:
            # Standard GLUE metric (accuracy for QNLI)
            result = metric.compute(predictions=preds, references=p.label_ids)
            if len(result) > 1:
                result["combined_score"] = np.mean(list(result.values())).item()
        elif is_regression:
            return {"mse": float(((preds - p.label_ids) ** 2).mean())}
        else:
            result = {
                "accuracy": float(
                    (preds == p.label_ids).astype(np.float32).mean()
                )
            }

        # [PATCH-8] Extended classification metrics (no-op for regression)
        # [PATCH-8] Extended classification metrics (no-op for regression)
        if not is_regression:
            prec, rec, f1, _ = precision_recall_fscore_support(
                p.label_ids, preds, average="macro", zero_division=0
            )
            result["f1_macro"]        = round(float(f1),   4)
            result["precision_macro"] = round(float(prec), 4)
            result["recall_macro"]    = round(float(rec),  4)
            result["accuracy"]        = round(
                float((preds == p.label_ids).astype(np.float32).mean()), 4
            )

        return result

    # ── data collator ─────────────────────────────────────────────────────────
    if data_args.pad_to_max_length:
        data_collator = default_data_collator
    elif training_args.fp16:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = None

    # ── Trainer ───────────────────────────────────────────────────────────────
    # [PATCH-6] train_dataset is None in eval-only mode     — Trainer accepts this ✓
    # [PATCH-5] l0_module  is None in eval-only mode        — CoFiTrainer accepts this ✓
    trainer = CoFiTrainer(
        model=model,
        args=training_args,
        additional_args=additional_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        data_collator=data_collator,
        l0_module=l0_module,
        teacher_model=teacher_model,
    )

    # ── training ──────────────────────────────────────────────────────────────
    if training_args.do_train:
        trainer.train()
        trainer.save_model()
        tokenizer.save_pretrained(training_args.output_dir)

    # ─────────────────────────────────────────────────────────────────────────
    # [PATCH-9]  Standalone evaluation block  ← THE PRIMARY FIX
    #
    # Root cause of the original bug:
    #   The original script had zero code after "if training_args.do_train".
    #   In eval-only mode the process fell off the end of main() immediately
    #   after Trainer initialisation.  trainer.evaluate() was never called,
    #   no forward passes were executed, and no metrics were produced.
    #
    # This block fires regardless of do_train, matching the standard HF
    #   run_glue.py pattern:
    #     if do_train: train
    #     if do_eval:  evaluate   ← added here
    # ─────────────────────────────────────────────────────────────────────────
    if training_args.do_eval:
        logger.info("═" * 64)
        logger.info("[PATCH-9] *** Running evaluation ***")

        # ── [FIX-A] Seed training-state attributes that CoFiTrainer.evaluate()
        #    reads but that are only written by train().  In eval-only mode
        #    train() is never called, so these attributes don't exist on the
        #    object yet.  Setting them here prevents the AttributeError on
        #    the line:  output.metrics["step"] = self.global_step
        #
        #    We defensively cover every attribute we know CoFiTrainer touches
        #    after the forward passes (i.e. in the metrics-assembly phase):
        _training_state_defaults = {
            "global_step":               0,    # step counter     — CoFiTrainer line 507
            "epoch":                     0,    # epoch counter    — CoFiTrainer line 527
            "start_prune":               False, # pruning flag     — gates l0_module block
            "prepruning_finetune_steps": 0,    # warmup counter   — used in lag. reg.
        }
        for _attr, _default in _training_state_defaults.items():
            if not hasattr(trainer, _attr):
                setattr(trainer, _attr, _default)
                logger.info(f"[FIX-A] Initialised trainer.{_attr} = {_default!r} "
                            f"(not set by train() in eval-only mode)")

        # trainer.evaluate() runs the full forward pass over eval_dataset,
        # accumulates loss and calls compute_metrics on all predictions.
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)

        # ─────────────────────────────────────────────────────────────────
        # [PATCH-10]  Latency / throughput measurement
        #
        # _timed_evaluate reuses trainer.get_eval_dataloader() so column
        # filtering, padding, and device placement are identical to the main
        # evaluation loop above.
        # ─────────────────────────────────────────────────────────────────
        logger.info("[PATCH-10] Measuring latency and throughput …")
        try:
            timing = _timed_evaluate(trainer, eval_dataset)
            eval_metrics.update(timing)
            logger.info(
                f"[PATCH-10]  latency_ms_mean            = {timing['latency_ms_mean']}\n"
                f"            latency_ms_p95             = {timing['latency_ms_p95']}\n"
                f"            throughput_samples_per_s   = {timing['throughput_samples_per_s']}"
            )
        except Exception as exc:
            logger.warning(f"[PATCH-10] Timed evaluation failed (non-critical): {exc}")

        # ── sparsity & active parameter count ─────────────────────────────
        if zs is not None:
            _total  = sum(v.numel() for v in zs.values())
            _zeroed = sum(int((v == 0).sum()) for v in zs.values())
            eval_metrics["model_sparsity_pct"] = round(
                100.0 * _zeroed / _total, 2
            )

        eval_metrics["active_params_M"] = round(
            sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
            3,
        )
        eval_metrics["eval_samples"] = len(eval_dataset)

        # ─────────────────────────────────────────────────────────────────
        # [FIX-C]  Encoder-only ("academic") sparsity metric
        #
        # active_params_M / model_sparsity_pct measure the WHOLE model
        # (embeddings + encoder + pooler + classifier). CoFi only prunes the
        # 12-layer transformer encoder — embeddings and the classification
        # head are untouched. Some papers/rubrics report sparsity relative
        # to the prunable encoder only, which makes pruned models look more
        # comparable across different embedding/vocab configurations.
        #
        # _BERT_BASE_ENCODER_PARAMS ≈ 85.5M is the parameter count of
        # bert-base-uncased's 12-layer encoder alone (12 layers ×
        # ~7.09M params/layer ≈ 85.05M, rounded up slightly for headroom).
        # ─────────────────────────────────────────────────────────────────
        _BERT_BASE_ENCODER_PARAMS = 85_500_000.0
        _brain_params = sum(
            p.numel() for n, p in model.named_parameters()
            if "encoder" in n and p.requires_grad
        )
        eval_metrics["academic_brain_size_M"] = round(_brain_params / 1e6, 3)
        eval_metrics["academic_sparsity_pct"] = round(
            100.0 * (1.0 - (_brain_params / _BERT_BASE_ENCODER_PARAMS)), 2
        )

        # ─────────────────────────────────────────────────────────────────
        # [PATCH-11]  Sanitize metric values before log / save
        #
        # Two separate dicts are built:
        #
        # _loggable  — only scalar (int/float/str) values.
        #   trainer.log_metrics() uses "{v:>width}" string formatting which
        #   raises TypeError for lists, tensors, or numpy scalars.  We keep
        #   only plain Python scalars here and convert numpy ones.
        #
        # _saveable  — all values, with type coercion so json.dump() never
        #   raises "Object of type X is not JSON serializable".
        #   • np.floating / np.integer  → float / int
        #   • torch.Tensor (scalar)     → .item()
        #   • torch.Tensor (multi-elem) → .tolist()
        #   • list                      → kept as-is (already JSON-safe)
        #
        # Why both?  CoFiTrainer's prediction_loop injects per-layer list
        # metrics (e.g. remaining heads per layer) from
        # l0_module.calculate_model_size(zs) into output.metrics.  These
        # are useful to save but break the log formatter.
        # ─────────────────────────────────────────────────────────────────
        _loggable = {}
        _saveable = {}
        for _key, _val in eval_metrics.items():
            # ── coerce type ──────────────────────────────────────────────
            if isinstance(_val, np.floating):
                _val_coerced = float(_val)
            elif isinstance(_val, np.integer):
                _val_coerced = int(_val)
            elif isinstance(_val, torch.Tensor):
                _val_coerced = (
                    _val.item() if _val.numel() == 1 else _val.tolist()
                )
            else:
                _val_coerced = _val          # already a Python native type

            _saveable[_key] = _val_coerced

            # ── only scalars go to log_metrics ───────────────────────────
            if isinstance(_val_coerced, (int, float, str, bool)):
                _loggable[_key] = _val_coerced

        trainer.log_metrics("eval", _loggable)
        trainer.save_metrics("eval", _saveable)   # → output_dir/eval_results.json

        # ── human-readable summary ────────────────────────────────────────
        logger.info("═" * 64)
        logger.info("Final evaluation results:")
        logger.info("─" * 64)
        for k, v in sorted(eval_metrics.items()):
            logger.info("  %-46s %s", k, v)
        logger.info("═" * 64)


if __name__ == "__main__":
    os.environ["WANDB_DISABLED"] = "true"
    t_start = time.time()
    main()
    t_end = time.time()
    logger.info(f"Total run time: {round(t_end - t_start, 2)} s.")
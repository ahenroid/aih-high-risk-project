#!/usr/bin/env python3
"""
mvqa-train.py: Train models with the MIMIC-CXR-VQA dataset
"""

from dotenv import load_dotenv

load_dotenv()

import argparse
import csv
import sys
import os
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.utils.logging import disable_progress_bar
from peft import PeftModel
from PIL import Image

#
# Note: I've used Claude 4.5 Sonnet as a coding assistant while refining
# the model training and validation code used in this script.
#

exename = os.path.basename(__file__)

# Constants
EXAMPLES_PATH = "physionet.org/files/medical-cxr-vqa-dataset/1.0.0/medical-cxr-vqa-questions.csv"
EXAMPLES_LOG = 10
EXAMPLES_TARGET = 20000
LEARNING_RATE = 5e-5
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
MAX_GRAD_NORM = 1.0
RANDOM_SEED = 42
PROMPT_SHORT = "Think step-by-step and answer in a short word or phrase."
PROMPT_LONG = "You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The reasoning process MUST BE enclosed within <think> </think> tags. During this reasoning process, prioritize analyzing the local regions of the image by leveraging the bounding box coordinates in the format [x_min, y_min, x_max, y_max]. The final answer MUST BE put in \\boxed{}."

MODELS = {
    "octomed": {
        "id": "OctoMed/OctoMed-7B",
        "base_id": "Qwen/Qwen2.5-VL-7B-Instruct",
    },
    "deepmedix": {
        "id": "Qika/DeepMedix-R1",
        "base_id": "Qwen/Qwen2.5-VL-7B-Instruct",
    },
    "qwen": {
        "id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "base_id": "Qwen/Qwen2.5-VL-7B-Instruct",
    },
}


def get_model(name):
    for n, m in MODELS.items():
        if n.lower() == name.lower() or m["id"].lower() == name.lower():
            return m
    if os.path.isdir(name) and os.path.isfile(
        os.path.join(name.rstrip("/"), "adapter_config.json")
    ):
        return MODELS["octomed"] | {"id": name.rstrip("/")}
    all_models = list(MODELS.keys()) + [m["id"] for m in MODELS.values()]
    exit(
        f"{exename}: unrecognized model: {name}; choose from {", ".join(all_models)}"
    )


#
# Parse command-line arguments
#
_parser = argparse.ArgumentParser(description="Generate model predictions")
_parser.add_argument(
    "-m",
    "--model",
    type=str,
    default=MODELS["octomed"]["id"],
    help="Model ID",
)
_parser.add_argument(
    "-f",
    "--file",
    type=Path,
    default=EXAMPLES_PATH,
    help="Input examples CSV",
)
_parser.add_argument(
    "-n",
    "--count",
    type=int,
    default=None,
    metavar="N",
    help="Max example count",
)
_parser.add_argument(
    "-l",
    "--long",
    action="store_true",
    help="Also train on long prompt + prediction_full (plus short prompt + answer)",
)
_parser.add_argument(
    "-t",
    "--type",
    type=str,
    default=None,
    choices=("view", "presence", "abnormality", "level", "location", "type"),
    action="append",
    help="Example question type(s)",
)
_parser.add_argument(
    "-s",
    "--split",
    type=str,
    default="train",
    choices=("train", "validate", "test"),
    action="append",
    help="Example split(s)",
)
_parser.add_argument(
    "-o",
    "--out",
    type=Path,
    default="octomed",
    help="Output checkpoint directory",
)
_parser.add_argument(
    "-c",
    "--checkpoint",
    type=int,
    default=500,
    metavar="N",
    help="Checkpoint every N examples",
)
args = _parser.parse_args()
model_info = get_model(args.model)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)

#
# Load examples
#
examples = []
with open(args.file or sys.stdin.fileno()) as f:
    reader = csv.DictReader(f)
    for row in reader:
        img = row.get("image")
        if not img:
            subject_id = row["subject_id"].strip()
            study_id = row["study_id"].strip()
            dicom_id = row["dicom_id"].strip()
            sid = str(subject_id).strip()
            img = os.path.join(
                "physionet.org",
                "files",
                "mimic-cxr-jpg",
                "2.1.0",
                "files",
                f"p{sid[:2]}",
                f"p{sid}",
                f"s{str(study_id).strip()}",
                f"{str(dicom_id).strip()}.jpg",
            )
        base = {
            "split": row.get("split", args.split[0] if args.split else ""),
            "question_type": row["question_type"],
            "image": img,
            "question": row["question"],
        }
        if args.long:
            examples.append(
                {**base, "answer": row["answer"], "prompt": PROMPT_SHORT}
            )
            if row.get("prediction_full"):
                answ = row["prediction_full"].replace("\\n", "\n")
                examples.append(
                    {**base, "answer": answ, "prompt": PROMPT_LONG}
                )
        else:
            examples.append(
                {
                    **base,
                    "answer": row["answer"],
                    "prompt": PROMPT_SHORT,
                }
            )

#
# Filter examples
#
sys.stderr.write(f"{exename}: read {len(examples)} examples from {args.file}\n")
random.shuffle(examples)
if args.split:
    examples = [e for e in examples if e["split"] in args.split]
if args.type:
    examples = [e for e in examples if e["question_type"] in args.type]
examples = [e for e in examples if os.path.exists(e["image"])]
if args.count is not None:
    examples = examples[: args.count]
if not examples:
    exit(f"{exename}: no matching examples")

#
# Load and prepare model
#
sys.stderr.write(f"{exename}: loading {model_info['id']}\n")
disable_progress_bar()
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_info["id"],
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)
_mcfg = model.config
if getattr(_mcfg, "text_config", None) is not None:
    _mcfg.text_config.use_cache = False
if hasattr(_mcfg, "use_cache"):
    _mcfg.use_cache = False
model.gradient_checkpointing_enable()
processor = AutoProcessor.from_pretrained(
    model_info["base_id"],
    max_pixels=262144,
    min_pixels=262144,
)
lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
model = get_peft_model(model, lora_config)
_bcfg = model.get_base_model().config
if getattr(_bcfg, "text_config", None) is not None:
    _bcfg.text_config.use_cache = False
if hasattr(_bcfg, "use_cache"):
    _bcfg.use_cache = False
model.print_trainable_parameters()
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max(EXAMPLES_TARGET, len(examples)), eta_min=0.0
)
model.train()

#
# Train model
#
image_count = len({e["image"] for e in examples})
sys.stderr.write(
    f"{exename}: training with {len(examples)} examples ({image_count} unique images)\n"
)
images = {}
eloss = []
for step, e in enumerate(examples):
    # Prepare image
    img = images.get(e["image"])
    if not img:
        img = Image.open(e["image"]).convert("RGB")
        images[e["image"]] = img

    # Prepare prompt
    prompt = f"{e['question']}\n\n{e['prompt']}"
    messages_user = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    messages_full = messages_user + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": e["answer"]}],
        },
    ]

    # Prepare batch
    prompt_batch = processor.apply_chat_template(
        messages_user,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    full_batch = processor.apply_chat_template(
        messages_full,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    p_len = prompt_batch["input_ids"].shape[1]
    f_ids = full_batch["input_ids"]
    p_ids = prompt_batch["input_ids"]
    if f_ids.shape[1] < p_len or not torch.equal(f_ids[:, :p_len], p_ids):
        continue
    labels = f_ids.clone()
    labels[:, :p_len] = -100
    batch = {k: v for k, v in full_batch.items()}
    batch["labels"] = labels
    batch = {
        k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }

    # Process batch
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(**batch, use_cache=False)
    loss = out.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
    optimizer.step()
    scheduler.step()
    eloss.append(float(loss.detach().cpu()))

    # Show progress
    count = step + 1
    if count and count % EXAMPLES_LOG == 0:
        completed = count / len(examples) * 100.0
        loss = sum(eloss) / len(eloss)
        sys.stderr.write(f"{exename}: completed {count}/{len(examples)} examples ({completed:.2f}%) loss={loss:.4f}\n")

    # Save checkpoint
    checkpt = args.checkpoint and count and count % args.checkpoint == 0
    if count >= len(examples) or checkpt:
        out = os.path.join(args.out, f"checkpoint_{count:04}")
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out)
        processor.save_pretrained(out)
        sys.stderr.write(f"{exename}: saved {out}\n")


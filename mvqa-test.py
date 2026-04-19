#!/usr/bin/env python3
"""
mvqa-test.py: Evaluate trained model with the MIMIC-CXR-VQA dataset
"""

from dotenv import load_dotenv

load_dotenv()

import argparse
import csv
import sys
import os
from pathlib import Path
from collections import Counter

import torch
from transformers import (
    AutoProcessor,
    GenerationConfig,
    Qwen2_5_VLForConditionalGeneration,
)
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
PROMPT_SHORT = "Think step-by-step and answer in a short word or phrase."
PROMPT_LONG = "You FIRST think about the reasoning process as an internal monologue and then provide the final answer. The reasoning process MUST BE enclosed within <think> </think> tags. During this reasoning process, prioritize analyzing the local regions of the image by leveraging the bounding box coordinates in the format [x_min, y_min, x_max, y_max]. The final answer MUST BE put in \\boxed{}."

LOCAL_QWEN_VL_7B = "models/Qwen2.5-VL-7B-Instruct"
LOCAL_OCTOMED_7B = "models/OctoMed-7B"
LOCAL_DEEPMEDIX_R1 = "models/DeepMedix-R1"

MODELS = {
    "octomed": {
        "id": "OctoMed/OctoMed-7B",
        "base_id": LOCAL_QWEN_VL_7B,
    },
    "deepmedix": {
        "id": "Qika/DeepMedix-R1",
        "base_id": LOCAL_QWEN_VL_7B,
    },
    "qwen": {
        "id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "base_id": LOCAL_QWEN_VL_7B,
    },
}

_HUB_REPO_FOR_LOCAL = {
    LOCAL_QWEN_VL_7B: "Qwen/Qwen2.5-VL-7B-Instruct",
    LOCAL_OCTOMED_7B: "OctoMed/OctoMed-7B",
    LOCAL_DEEPMEDIX_R1: "Qika/DeepMedix-R1",
}


def _require_snapshot(path: str) -> None:
    if os.path.isdir(path):
        return
    hub = _HUB_REPO_FOR_LOCAL.get(path)
    if hub:
        hint = (
            f"{exename}: download with: huggingface-cli download "
            f"{hub} --local-dir {path}"
        )
    else:
        hint = f"{exename}: expected a Hugging Face model directory at {path}"
    exit(f"{exename}: model snapshot not found at {path}\n{hint}")


def get_model(name):
    for key, m in MODELS.items():
        if key.lower() == name.lower() or m["id"].lower() == name.lower():
            resolved = dict(m)
            resolved["base_id"] = LOCAL_QWEN_VL_7B
            if key == "qwen":
                resolved["id"] = LOCAL_QWEN_VL_7B
            elif key == "octomed":
                resolved["id"] = LOCAL_OCTOMED_7B
            elif key == "deepmedix":
                resolved["id"] = LOCAL_DEEPMEDIX_R1
            return resolved
    if os.path.isdir(name) and os.path.isfile(
        os.path.join(name.rstrip("/"), "adapter_config.json")
    ):
        return dict(MODELS["octomed"]) | {
            "id": name.rstrip("/"),
            "base_id": LOCAL_QWEN_VL_7B,
        }
    all_models = list(MODELS.keys()) + [m["id"] for m in MODELS.values()]
    exit(
        f"{exename}: unrecognized model: {name}; choose from {", ".join(all_models)}"
    )


def calc_em(a, b):
    at = sorted([x.lower().strip() for x in a.split(",")])
    bt = sorted([x.lower().strip() for x in b.split(",")])
    return 1.0 if at == bt else 0.0


def calc_f1(a, b):
    ac = Counter([x.strip() for x in a.lower().replace(",", " ").split()])
    bc = Counter([x.strip() for x in b.lower().replace(",", " ").split()])
    overlap = sum((ac & bc).values())
    if not overlap:
        return 0.0
    prec = overlap / sum(bc.values())
    recl = overlap / sum(ac.values())
    return 2.0 * prec * recl / (prec + recl)


def _processor_pretrained_path(model_info: dict, is_peft: bool) -> str:
    if is_peft:
        return model_info["base_id"]
    mid = model_info["id"]
    if os.path.isdir(mid) and not os.path.isfile(
        os.path.join(mid, "preprocessor_config.json")
    ):
        return model_info["base_id"]
    return mid


#
# Parse command-line arguments
#
_parser = argparse.ArgumentParser(description="Generate model predictions")
_parser.add_argument(
    "-m",
    "--model",
    type=str,
    default=MODELS["octomed"]["id"],
    help="Model ID or checkpoint path",
)
_parser.add_argument(
    "-n",
    "--count",
    type=int,
    default=256,
    metavar="N",
    help="Max example count",
)
_parser.add_argument(
    "-l",
    "--long",
    action="store_true",
    help="Include long reasoning prompt",
)
_parser.add_argument(
    "-T",
    "--max-tokens",
    type=int,
    default=None,
    metavar="N",
    help="Max tokens per generation",
)
_parser.add_argument(
    "-b",
    "--batch-size",
    type=int,
    default=64,
    metavar="N",
    help="Max batch size per generation",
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
    "-i",
    "--image",
    type=str,
    action="append",
    help="Example image(s)",
)
_parser.add_argument(
    "-q",
    "--question",
    type=str,
    action="append",
    help="Example question(s)",
)
_parser.add_argument(
    "-s",
    "--split",
    type=str,
    default=["test"],
    choices=("train", "validate", "test"),
    action="append",
    help="Example split(s)",
)
_parser.add_argument(
    "-f",
    "--file",
    type=Path,
    default=EXAMPLES_PATH,
    help="Input examples CSV",
)
_parser.add_argument(
    "-o",
    "--out",
    type=Path,
    default=None,
    help="Output results CSV",
)
args = _parser.parse_args()
model_info = get_model(args.model)
_require_snapshot(LOCAL_QWEN_VL_7B)
_is_peft = os.path.isdir(model_info["id"]) and os.path.isfile(
    os.path.join(model_info["id"], "adapter_config.json")
)
if not _is_peft:
    _require_snapshot(model_info["id"])
if args.question:
    args.question = [q.replace("\\n", "\n") for q in args.question]

#
# Load/create examples
#
examples = []
if args.question and args.image:
    for img in args.image:
        if not os.path.exists(img):
            exit(f"{exename}: image not found: {img}")
        for q in args.question:
            examples.append(
                {
                    "split": args.split[0] if args.split else "",
                    "question_type": args.type[0] if args.type else "",
                    "image": img,
                    "question": q,
                    "answer": "",
                }
            )
else:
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
            examples.append(
                {
                    "split": row.get(
                        "split", args.split[0] if args.split else ""
                    ),
                    "question_type": row["question_type"],
                    "image": img,
                    "question": row["question"],
                    "answer": row["answer"],
                }
            )

#
# Filter examples
#
sys.stderr.write(f"{exename}: read {len(examples)} examples from {args.file}\n")
if args.split:
    examples = [e for e in examples if e["split"] in args.split]
if args.type:
    examples = [e for e in examples if e["question_type"] in args.type]
if args.image:
    examples = [e for e in examples if e["image"] in args.image]
if args.question:
    examples = [e for e in examples if e["question"] in args.question]
examples = [e for e in examples if os.path.exists(e["image"])]
if args.count is not None:
    examples = examples[: args.count]
if not examples:
    exit(f"{exename}: no matching examples")

for i, e in enumerate(examples):
    e["_order"] = i

#
# Load model/checkpoint
#
sys.stderr.write(f"{exename}: loading {model_info['id']}\n")
disable_progress_bar()
_local_qwen_kw = {"local_files_only": True}
if _is_peft:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_info["base_id"],
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        **_local_qwen_kw,
    )
    model = PeftModel.from_pretrained(model, model_info["id"])
else:
    _full_kw = {}
    if model_info["id"] in _HUB_REPO_FOR_LOCAL:
        _full_kw["local_files_only"] = True
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_info["id"],
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
        **_full_kw,
    )
model.eval()
try:
    _gd = model.generation_config.to_dict()
    _gd["do_sample"] = False
    _gd.pop("temperature", None)
    model.generation_config = GenerationConfig.from_dict(_gd)
except Exception as ex:
    sys.stderr.write(
        f"{exename}: could not normalize generation_config ({ex}); "
        "greedy-decode warnings may still appear\n"
    )
try:
    model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
except Exception as ex:
    sys.stderr.write(f"{exename}: torch.compile failed ({ex}); continuing without\n")
_processor_path = _processor_pretrained_path(model_info, _is_peft)
processor = AutoProcessor.from_pretrained(
    _processor_path,
    max_pixels=262144,
    min_pixels=262144,
    **_local_qwen_kw,
)
tok = processor.tokenizer
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

#
# Generate model predictions
#
image_count = len({e["image"] for e in examples})
sys.stderr.write(
    f"{exename}: testing {len(examples)} examples ({image_count} unique images)\n"
)

_prompts_per_example = 2 if args.long else 1
if args.max_tokens:
    max_tokens = args.max_tokens
elif args.long:
    max_tokens = 1024
else:
    max_tokens = 64
examples_per_gen = max(1, args.batch_size // _prompts_per_example)

results = []
images = {}
em_all = []
f1_all = []
done = 0


def _get_image(path: str) -> Image.Image:
    img = images.get(path)
    if img is None:
        img = Image.open(path).convert("RGB")
        images[path] = img
    return img


def _run_chunk(chunk: list) -> None:
    global done
    messages = []
    for e in chunk:
        img = _get_image(e["image"])
        ps = f"{e['question']}\n\n{PROMPT_SHORT}"
        messages.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": ps},
                    ],
                },
            ]
        )
        if args.long:
            pf = f"{e['question']}\n\n{PROMPT_LONG}"
            messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": pf},
                        ],
                    },
                ]
            )
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"truncation": False, "padding": True},
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
        )
    prompt_len = inputs.input_ids.shape[1]
    for j, e in enumerate(chunk):
        if not args.long:
            pred_short = (
                processor.decode(
                    output[j, prompt_len:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                .strip()
                .replace("\n", "\\n")
            )
            pred_long = ""
        else:
            pred_short = (
                processor.decode(
                    output[2 * j, prompt_len:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                .strip()
                .replace("\n", "\\n")
            )
            pred_long = (
                processor.decode(
                    output[2 * j + 1, prompt_len:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                .strip()
                .replace("\n", "\\n")
            )
        results.append(
            {
                "_order": e["_order"],
                "question_type": e["question_type"],
                "image": e["image"],
                "question": e["question"],
                "answer": e["answer"],
                "prediction": pred_short,
                "prediction_full": pred_long,
            }
        )
        done += 1
        em = calc_em(e["answer"], pred_short)
        em_all.append(em)
        f1 = calc_f1(e["answer"], pred_short)
        f1_all.append(f1)

    em_avg = sum(em_all) / len(em_all)
    f1_avg = sum(f1_all) / len(f1_all)
    sys.stderr.write(
        f"{exename}: completed {done}/{len(examples)} examples"
        f" ({done / len(examples) * 100.0:.2f}%)"
        f" f1={f1_avg:.3f} em={em_avg:.3f}\n"
    )


for start in range(0, len(examples), examples_per_gen):
    chunk = examples[start : start + examples_per_gen]
    _run_chunk(chunk)

results.sort(key=lambda r: r["_order"])
for r in results:
    del r["_order"]

#
# Display/store results
#
out_path = args.out or sys.stdout.fileno()
out = open(out_path, "w")
writer = csv.DictWriter(out, fieldnames=list(results[0]))
writer.writeheader()
for r in results:
    writer.writerow(r)
out.close()
if args.out:
    sys.stderr.write(f"{exename}: wrote {len(results)} results to {args.out}\n")

"""Whether a deep copy of the Qwen3-Omni HF processor runs an audio request slower than the processor it was copied from.

usage: OMP_NUM_THREADS=8 PYTHONPATH=<tree> taskset -c <cpus> python3 processor_copy_cost.py --requests 200

The preprocessing stage's preprocess call costs 0.3 ms more an MMSU request on the PR, whose serial thread runs a copy
(ThreadProcessors) where main runs the processor itself. Builds Qwen3OmniPreprocessor once, renders MMSU prompts with
its chat template, loads their audio, then times the processor call, its tokenizer alone and its feature extractor alone
on the shared processor and on a deep copy, alternating per request so drift lands on both. Prints mean and median ms per
call for each, and whether the two give identical tensors.
"""

import argparse
import copy
import statistics
import time

import numpy as np
import torch

from benchmarks.dataset.mmsu import load_mmsu_samples
from sglang_omni.models.qwen3_omni.components.preprocessor import Qwen3OmniPreprocessor
from sglang_omni.preprocessing.audio import load_audio_path

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MMSU = "ddwang2000/MMSU"


def timed(function: object) -> float:
    started = time.perf_counter()
    function()
    return (time.perf_counter() - started) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    preprocessor = Qwen3OmniPreprocessor(
        MODEL, max_seq_len=32768, video_decode_threads=1
    )
    shared = preprocessor.processor
    copied = copy.deepcopy(shared)
    samples = load_mmsu_samples(args.requests, repo_id=MMSU)
    requests = []
    for sample in samples:
        messages = preprocessor.build_multimodal_messages(
            [{"role": "user", "content": sample.question}],
            num_images=0,
            num_audios=1,
            num_videos=0,
        )
        text = shared.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        requests.append((text, load_audio_path(sample.audio_path, target_sr=16000)))
    times = {name: [] for name in ("processor", "tokenizer", "feature_extractor")}
    times = {(which, part): [] for which in ("shared", "copy") for part in times}
    identical = True
    for index, (text, audio) in enumerate(requests):
        order = (
            (("shared", shared), ("copy", copied))
            if index % 2 == 0
            else (("copy", copied), ("shared", shared))
        )
        outputs = {}
        for which, processor in order:
            times[(which, "processor")].append(
                timed(
                    lambda: outputs.__setitem__(
                        which,
                        processor(
                            text=text,
                            audio=[audio],
                            add_special_tokens=False,
                            return_tensors="pt",
                        ),
                    )
                )
            )
            times[(which, "tokenizer")].append(
                timed(
                    lambda: processor.tokenizer(
                        text, add_special_tokens=False, return_tensors="pt"
                    )
                )
            )
            times[(which, "feature_extractor")].append(
                timed(
                    lambda: processor.feature_extractor(
                        [audio], sampling_rate=16000, return_tensors="pt"
                    )
                )
            )
        for key in outputs["shared"]:
            left, right = outputs["shared"][key], outputs["copy"][key]
            if isinstance(left, torch.Tensor):
                identical = identical and torch.equal(left, right)
            else:
                identical = identical and np.array_equal(
                    np.asarray(left), np.asarray(right)
                )
    for (which, part), values in sorted(
        times.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        print(
            f"{part:18s} {which:6s} mean {statistics.fmean(values):7.3f}  median {statistics.median(values):7.3f} ms"
        )
    print(f"identical outputs {identical}")


if __name__ == "__main__":
    main()

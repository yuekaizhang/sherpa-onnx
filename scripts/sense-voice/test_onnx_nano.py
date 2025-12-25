#!/usr/bin/env python3
# Copyright      2025  Xiaomi Corp.        (authors: Fangjun Kuang)

"""
=========./model.onnx==========
NodeArg(name='x', type='tensor(float)', shape=[1, 'T', 560])
-----
NodeArg(name='logits', type='tensor(float)', shape=['Addlogits_dim_0', 'Addlogits_dim_1', 60515])

=========./model.int8.onnx==========
NodeArg(name='x', type='tensor(float)', shape=[1, 'T', 560])
-----
NodeArg(name='logits', type='tensor(float)', shape=['Addlogits_dim_0', 'Addlogits_dim_1', 60515])
"""

import argparse
import base64
from typing import Tuple

from test_onnx import compute_feat, load_audio

import onnxruntime as ort
import librosa
import numpy as np


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--model",
        type=str,
        default="/workspace_yuekai/asr/sherpa-onnx/scripts/sense-voice/model.onnx",
        help="Path to model.onnx",
    )

    parser.add_argument(
        "--tokens",
        type=str,
        default="/workspace_yuekai/asr/funasr-nano-with-ctc/tokens.txt",
        help="Path to tokens.txt",
    )

    parser.add_argument(
        "--wave",
        type=str,
        default="/workspace_yuekai/asr/funasr-nano-with-ctc/zh.wav",
        help="The input wave to be recognized",
    )

    return parser.parse_args()


class OnnxModel:
    def __init__(self, filename):
        session_opts = ort.SessionOptions()
        session_opts.inter_op_num_threads = 1
        session_opts.intra_op_num_threads = 1

        self.session_opts = session_opts

        self.model = ort.InferenceSession(
            filename,
            sess_options=self.session_opts,
            providers=["CPUExecutionProvider"],
        )

        # meta = self.model.get_modelmeta().custom_metadata_map

        self.window_size = 7# lfr_m
        self.window_shift = 6# lfr_n
        # self.blank_id = int(meta["blank_id"])

    def __call__(self, x, input_lengths):
        encoder_out, logits, encoder_out_lengths = self.model.run(
            [
                self.model.get_outputs()[0].name,
                self.model.get_outputs()[1].name,
                self.model.get_outputs()[2].name,
            ],
            {
                self.model.get_inputs()[0].name: x,
                self.model.get_inputs()[1].name: input_lengths,
            },
        )

        return encoder_out, logits, encoder_out_lengths


def load_tokens(filename: str):
    ans = dict()
    i = 0
    with open(filename, encoding="utf-8") as f:
        for line in f:
            ans[i] = line.strip().split()[0]
            i += 1
    return ans


def main():
    args = get_args()
    print(vars(args))
    samples, sample_rate = load_audio(args.wave)
    if sample_rate != 16000:
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000

    model = OnnxModel(filename=args.model)

    features = compute_feat(
        samples=samples,
        sample_rate=sample_rate,
        window_size=model.window_size,
        window_shift=model.window_shift,
    )
    # breakpoint()
    # numpy
    input_lengths = np.array([features.shape[0]])
    encoder_out, logits, encoder_out_lengths = model(
        x=features[None],
        input_lengths=input_lengths,
    )

    # breakpoint()
    idx = logits[0].argmax(axis=-1)
    print("initial ids", idx)
    id2token = load_tokens(args.tokens)
    vocab_size = len(id2token)
    blank_id = vocab_size - 1
    # blank_id = model.blank_id
    print("blank_id", blank_id)

    unique_ids = []
    prev = -1
    for i in idx:
        if i == prev:
            continue
        unique_ids.append(i)
        prev = i
    print("unique_ids", unique_ids)

    ids = [i for i in unique_ids if i != blank_id]

    print("ids without blank", ids)
    s = b""
    for i in ids:
        s += base64.b64decode(id2token[i])

    text = s.decode().strip()
    print(text)


if __name__ == "__main__":
    main()

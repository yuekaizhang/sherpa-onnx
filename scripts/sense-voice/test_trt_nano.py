#!/usr/bin/env python3
# Copyright      2025  Xiaomi Corp.        (authors: Fangjun Kuang)

import argparse
import base64
import os
from typing import List, Tuple, Dict, Any

import torch
import numpy as np
import librosa
import tensorrt as trt

from test_onnx import compute_feat, load_audio
from test_onnx_nano import load_tokens
from test_nano_torch import load_torch_model

class TrtModel:
    def __init__(self, filename: str, device: str = "cuda:0"):
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.INFO)
        with open(filename, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=self.device)
        
        self.window_size = 7
        self.window_shift = 6

    def __call__(self, x: torch.Tensor, input_lengths: torch.Tensor):
        # x: (N, T, D)
        # input_lengths: (N,)
        
        # Ensure inputs are on device and correct type
        # TRT expects Half for FP16 engine if input is configured as Half? 
        # We configured input dtype in export script.
        # Check engine input dtype
        
        x = x.to(self.device).contiguous()
        input_lengths = input_lengths.to(self.device).contiguous()
        
        # Set input shapes
        N, T, D = x.shape
        self.context.set_input_shape("x", (N, T, D))
        self.context.set_input_shape("input_lengths", (N,))
        
        # Allocate outputs
        outputs = {}
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if name == "x":
                    if self.engine.get_tensor_dtype(name) == trt.DataType.HALF:
                        x = x.half()
                    self.context.set_tensor_address(name, x.data_ptr())
                elif name == "input_lengths":
                    if self.engine.get_tensor_dtype(name) == trt.DataType.INT32:
                        input_lengths = input_lengths.int()
                    self.context.set_tensor_address(name, input_lengths.data_ptr())
            else:
                # Output
                out_shape = self.context.get_tensor_shape(name)
                dtype = self.engine.get_tensor_dtype(name)
                print(f"name: {name}, shape: {out_shape}, dtype: {dtype}")
                
                # Map trt dtype to torch dtype
                if dtype == trt.DataType.FLOAT:
                    torch_dtype = torch.float32
                elif dtype == trt.DataType.HALF:
                    torch_dtype = torch.float16
                elif dtype == trt.DataType.INT32:
                    torch_dtype = torch.int32
                else:
                    torch_dtype = torch.float32 # fallback
                
                # Create tensor
                out_tensor = torch.empty(tuple(out_shape), dtype=torch_dtype, device=self.device)
                outputs[name] = out_tensor
                self.context.set_tensor_address(name, out_tensor.data_ptr())

        # Execute
        self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        
        return outputs["encoder_out"], outputs["encoder_out_lengths"]

def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--model",
        type=str,
        default="model.plan",
        help="Path to model.plan",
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


def main():
    args = get_args()
    print(vars(args))
    
    if not os.path.exists(args.wave):
         print(f"Wave file not found: {args.wave}")
         return

    samples, sample_rate = load_audio(args.wave)
    if sample_rate != 16000:
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000

    print(f"Loading TRT model from {args.model}")
    model = TrtModel(filename=args.model)
    
    features = compute_feat(
        samples=samples,
        sample_rate=sample_rate,
        window_size=model.window_size,
        window_shift=model.window_shift,
    )
    
    # features: (T, D)
    # Prepare inputs
    input_lengths = torch.tensor([features.shape[0]], dtype=torch.int32)
    features = torch.from_numpy(features).unsqueeze(0) # (1, T, D)
    
    encoder_out, encoder_out_lengths = model(features, input_lengths)
    encoder_out = encoder_out.float()

    # Load torch model for the rest of processing
    download_dir = os.path.dirname(args.tokens)
    torch_model = load_torch_model(os.path.join(download_dir, "model_with_audio_adaptor_latest.pt"))
    # set to eval mode
    torch_model = torch_model.eval()
    torch_model.to(encoder_out.device)
    
    adaptor_encoder_out, adaptor_encoder_out_lens = torch_model.audio_adaptor(encoder_out, encoder_out_lengths)
    ctc_encoder_out, ctc_encoder_out_lengths = torch_model.ctc_decoder(encoder_out, encoder_out_lengths)
    ctc_logits = torch_model.ctc.ctc_lo(ctc_encoder_out)
    
    logits = ctc_logits
    # breakpoint()
    
    # Decode
    # logits is (N, T, V)
    # Convert to float32 for processing if it is half
    logits = logits.float().cpu().detach().numpy()
    
    idx = logits[0].argmax(axis=-1)
    print("initial ids", idx)
    
    # Check tokens file
    tokens_file = args.tokens
    if not os.path.exists(tokens_file):
         print(f"Tokens file not found: {tokens_file}, cannot decode.")
         return

    id2token = load_tokens(tokens_file)
    vocab_size = len(id2token)
    blank_id = vocab_size - 1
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
        if i in id2token:
            s += base64.b64decode(id2token[i])
        else:
            print(f"Warning: id {i} not in tokens")

    try:
        text = s.decode().strip()
        print(text)
    except Exception as e:
        print(f"Failed to decode text: {e}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# Copyright      2025  Xiaomi Corp.        (authors: Fangjun Kuang)

import argparse
import os
import logging
from typing import Any, Dict

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
import tensorrt as trt

from test_nano_torch import load_tokens, load_torch_model


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--opset-version",
        type=int,
        default=18,
    )
    
    parser.add_argument(
        "--tensorrt-engine-filename",
        type=str,
        default="model.plan",
        help="The name of TensorRT engine file.",
    )
    
    parser.add_argument(
        "--min-batch-size",
        type=int,
        default=1,
    )
    
    parser.add_argument(
        "--opt-batch-size",
        type=int,
        default=2,
    )
    
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4,
    )
    return parser.parse_args()


def get_trt_kwargs_dynamic_batch(
    min_batch_size: int = 1,
    opt_batch_size: int = 2,
    max_batch_size: int = 4,
) -> Dict:
    """Get keyword arguments for TensorRT with dynamic batch size."""
    feat_dim = 560
    min_seq_len = 10
    opt_seq_len = 200
    max_seq_len = 3000
    
    # x: [N, T, 560]
    # input_lengths: [N]
    
    min_shape = [
        (min_batch_size, min_seq_len, feat_dim), # x
        (min_batch_size,),                       # input_lengths
    ]
    opt_shape = [
        (opt_batch_size, opt_seq_len, feat_dim),
        (opt_batch_size,),
    ]
    max_shape = [
        (max_batch_size, max_seq_len, feat_dim),
        (max_batch_size,),
    ]
    input_names = ["x", "input_lengths"]
    return {
        "min_shape": min_shape,
        "opt_shape": opt_shape,
        "max_shape": max_shape,
        "input_names": input_names,
    }


def convert_onnx_to_trt(
    trt_model: str, trt_kwargs: Dict, onnx_model: str, dtype: torch.dtype = torch.float16
):
    """
    Convert an ONNX model to a TensorRT engine.

    Args:
        trt_model (str): The path to save the TensorRT engine.
        trt_kwargs (Dict): Keyword arguments for TensorRT.
        onnx_model (str): The path to the ONNX model.
        dtype (torch.dtype, optional): The data type to use. Defaults to torch.float16.
    """
    logging.info("Converting onnx to trt...")
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()
    # config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 32)  # 4GB
    if dtype == torch.float16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    # load onnx model
    with open(onnx_model, "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise ValueError('failed to parse {}'.format(onnx_model))
    
    # set input shapes
    for i in range(len(trt_kwargs['input_names'])):
        name = trt_kwargs['input_names'][i]
        profile.set_shape(name, trt_kwargs['min_shape'][i], trt_kwargs['opt_shape'][i], trt_kwargs['max_shape'][i])
    
    if dtype == torch.float16:
        tensor_dtype = trt.DataType.HALF
    elif dtype == torch.bfloat16:
        tensor_dtype = trt.DataType.BF16
    elif dtype == torch.float32:
        tensor_dtype = trt.DataType.FLOAT
    else:
        raise ValueError('invalid dtype {}'.format(dtype))
        
    # set input and output data type
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        if input_tensor.name == "input_lengths":
             input_tensor.dtype = trt.DataType.INT32
        else:
             input_tensor.dtype = tensor_dtype
             
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        if output_tensor.name == "encoder_out_lengths":
             output_tensor.dtype = trt.DataType.INT32
        else:
             output_tensor.dtype = tensor_dtype
             
    config.add_optimization_profile(profile)
    engine_bytes = builder.build_serialized_network(network, config)
    # save trt engine
    with open(trt_model, "wb") as f:
        f.write(engine_bytes)
    logging.info("Succesfully convert onnx to trt...")


@torch.no_grad()
def main():
    args = get_args()
    print(vars(args))
    
    filename = "model.onnx"
    
    if os.path.exists(filename):
        print(f"{filename} exists, skipping ONNX export.")
    else:
        download_dir = "/workspace_yuekai/asr/funasr-nano-with-ctc"
        if not os.path.exists(download_dir):
            # Fallback or check relative path if workspace path matches user info
            # User info says Workspace Path: /home/yuekaiz
            # But script used /workspace_yuekai in original code. 
            # I should probably stick to original hardcoded path or try to locate it.
            # I will trust the original path unless it fails, but I should probably inspect if I need to change it.
            # The original code had: download_dir = "/workspace_yuekai/asr/funasr-nano-with-ctc"
            pass

        # We assume the user wants the original behavior if file doesn't exist
        print("loading model")
        model = load_torch_model(os.path.join(download_dir, "model_with_audio_adaptor_latest.pt"))
        audio_encoder = model.audio_encoder
        model.eval()

        x = torch.randn(2, 100, 560, dtype=torch.float32)
        input_lengths = torch.tensor([x.shape[1], x.shape[1]], dtype=torch.int32) # Ensure int32 for ONNX export if possible

        opset_version = args.opset_version
        torch.onnx.export(
            audio_encoder,
            (x, input_lengths),
            filename,
            opset_version=opset_version,
            input_names=["x", "input_lengths"],
            output_names=["encoder_out", "encoder_out_lengths"],
            dynamic_axes={
                "x": {0: "N", 1: "T"},
                "input_lengths": {0: "N"},
                "encoder_out": {0: "N", 1: "T"},
                "encoder_out_lengths": {0: "N"},
            },
        )
        print(f"Exported {filename}")

    # Export TensorRT
    trt_engine_file = args.tensorrt_engine_filename
    if trt_engine_file:
        print(f"Exporting TensorRT engine to {trt_engine_file} ...")
        trt_kwargs = get_trt_kwargs_dynamic_batch(
            min_batch_size=args.min_batch_size,
            opt_batch_size=args.opt_batch_size,
            max_batch_size=args.max_batch_size
        )
        convert_onnx_to_trt(trt_engine_file, trt_kwargs, filename, dtype=torch.float16)


if __name__ == "__main__":
    torch.manual_seed(20251217)
    # Configure logging
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO, force=True)
    main()

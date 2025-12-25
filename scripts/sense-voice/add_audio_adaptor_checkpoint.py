import torch


original_checkpoint = "/workspace_yuekai/asr/Fun-ASR/Fun-ASR-Nano-2512/model.pt"
sherpa_onnx_checkpoint = "/workspace_yuekai/asr/funasr-nano-with-ctc/model.pt"
saved_checkpoint = "/workspace_yuekai/asr/funasr-nano-with-ctc/model_with_audio_adaptor_latest.pt"

original_state_dict = torch.load(original_checkpoint, map_location="cpu")["state_dict"]
sherpa_onnx_state_dict = torch.load(sherpa_onnx_checkpoint, map_location="cpu")

# add all audio_adaptor* keys + sherpa_onnx_state_dict keys to saved_state_dict
saved_state_dict = {}
for key in original_state_dict.keys():
    if key.startswith("audio_adaptor"):
        saved_state_dict[key] = original_state_dict[key]

# merge sherpa_onnx_state_dict to saved_state_dict
for key in sherpa_onnx_state_dict.keys():
    if key in original_state_dict.keys():
        saved_state_dict[key] = original_state_dict[key]
    else:
        print(f"key {key} not in original_state_dict")
        saved_state_dict[key] = sherpa_onnx_state_dict[key]

torch.save(saved_state_dict, saved_checkpoint)


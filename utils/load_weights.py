import torch
from safetensors.torch import load_file
from collections import OrderedDict

def load_and_map_weights(model, safetensors_path):
    print(f"Loading weights from {safetensors_path}...")
    try:
        state_dict = load_file(safetensors_path)
    except Exception as e:
        print(f"Error loading safetensors: {e}")
        return model
        
    model_state = model.state_dict()
    mapped_state = OrderedDict()
    
    missing_keys = []
    unexpected_keys = []
    
    for key, value in state_dict.items():
        # Map official keys to our custom model keys if needed
        new_key = key
        
        # If the official model uses a wrapper name like "language_model." we remove it 
        # since our DeepseekOCRForCausalLM uses self.model directly.
        if new_key.startswith("language_model."):
            # We map language_model.* to model.*
            new_key = new_key.replace("language_model.", "model.")
            
        # Fix projector layer naming difference
        if "projector.layers." in new_key:
            new_key = new_key.replace("projector.layers.", "projector.model.")
            
        # Or if it's already "model." we might not need to do anything.
        
        if new_key in model_state:
            if model_state[new_key].shape == value.shape:
                mapped_state[new_key] = value
            else:
                print(f"Shape mismatch for {new_key}: expected {model_state[new_key].shape}, got {value.shape}")
        else:
            unexpected_keys.append((key, new_key))
            
    for key in model_state.keys():
        if key not in mapped_state:
            missing_keys.append(key)
            
    print(f"Loaded {len(mapped_state)}/{len(model_state)} matching keys.")
    
    # Try to auto-resolve some common mismatches
    if missing_keys and unexpected_keys:
        print("Attempting to auto-resolve naming differences...")
        resolved = 0
        for orig_key, new_key in unexpected_keys.copy():
            # Sometimes 'model.' is missing or duplicated
            for missing_key in missing_keys:
                if missing_key.endswith(new_key.split(".")[-1]) and "proj" in missing_key and "proj" in new_key:
                    # heuristic
                    pass
        
    if missing_keys:
        print(f"Missing {len(missing_keys)} keys (first 10): {missing_keys[:10]}")
    if unexpected_keys:
        print(f"Unexpected {len(unexpected_keys)} keys (first 10): {[k[0] for k in unexpected_keys[:10]]}")
        
    print("Loading mapped state dict (strict=False)...")
    model.load_state_dict(mapped_state, strict=False)
    print("Done loading weights.")
    return model

def check_keys(model_path="checkpoints/model-00001-of-000001.safetensors"):
    from safetensors.torch import load_file
    try:
        sd = load_file(model_path)
        print("Safetensors keys (first 20):")
        for k in list(sd.keys())[:20]:
            print(f"  {k}: {sd[k].shape}")
    except Exception as e:
        print(f"Could not load safetensors: {e}")

if __name__ == "__main__":
    check_keys()

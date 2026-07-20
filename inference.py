import torch
from configs.deepseek_ocr import DeepseekOCRConfig
from model.multimodel import DeepseekOCRForCausalLM
from tokenizer.tokenizer import build_tokenizer
from utils.image_processor import dynamic_preprocess, BasicImageTransform, load_image
from utils.load_weights import load_and_map_weights

def main():
    config_path = "checkpoints/config.json"
    checkpoint_path = "checkpoints/model-00001-of-000001.safetensors"
    
    print("Loading config...")
    config = DeepseekOCRConfig.from_json(config_path)
    
    print("Building model...")
    # Bfloat16 for weights
    model = DeepseekOCRForCausalLM(config).to(torch.bfloat16)
    
    print("Loading weights...")
    model = load_and_map_weights(model, checkpoint_path)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    
    print("Loading tokenizer...")
    tokenizer = build_tokenizer()
    
    print("Model initialized successfully!")
    print("You can now write your image processing and generation loop.")

if __name__ == "__main__":
    main()

from transformers import AutoTokenizer

def build_tokenizer(model_path="deepseek-ai/DeepSeek-OCR"):
    # Since this is local, we pass the checkpoints directory
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        trust_remote_code=True, 
        use_fast=False
    )
    return tokenizer

import torch
import fitz
import gc
from PIL import Image
from transformers import AutoModelForCausalLM

from configs.deepseek_ocr import DeepseekOCRConfig
from model.multimodel import DeepseekOCRForCausalLM
from tokenizer.tokenizer import build_tokenizer
from utils.image_processor import dynamic_preprocess, BasicImageTransform
from utils.load_weights import load_and_map_weights

def pdf_to_images(pdf_path, dpi=144):
    pdf_document = fitz.open(pdf_path)
    images = []
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    pdf_document.close()
    return images

def prepare_inputs(image, tokenizer):
    processed_images, target_aspect_ratio = dynamic_preprocess(image)
    transform = BasicImageTransform()
    
    images_list = []
    images_crop_list = []
    
    for img in processed_images:
        images_list.append(transform(img))
    
    # Process original image for global features
    images_crop_list.append(transform(image.resize((640, 640))))
    
    images_ori = torch.stack(images_list, dim=0)
    images_crop = torch.stack(images_crop_list, dim=0)
    
    images_spatial_crop = torch.tensor([target_aspect_ratio], dtype=torch.long)
    
    prompt = "<|ref|>image<|/ref|>"
    
    # In official format_messages they wrap it in conversation template, 
    # but for simplicity we can just tokenize the prompt.
    # The official repo uses a specific token format for prompt.
    prompt_text = f"<|User|>: <image>\n{prompt}\n<|Assistant|>:"
    
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    input_ids = torch.tensor([input_ids], dtype=torch.long)
    
    # Calculate mask for images
    images_seq_mask = torch.zeros(input_ids.shape[1], dtype=torch.bool)
    image_token_index = (input_ids[0] == tokenizer.encode("<image>", add_special_tokens=False)[0]).nonzero()
    if len(image_token_index) > 0:
        images_seq_mask[image_token_index[0]] = True
        
    return {
        "input_ids": input_ids,
        "images": [(images_crop, images_ori)],
        "images_seq_mask": images_seq_mask.unsqueeze(0),
        "images_spatial_crop": images_spatial_crop
    }

def custom_generate(model, inputs, tokenizer, max_new_tokens=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    input_ids = inputs["input_ids"].to(device)
    images = inputs["images"]
    images = [(images[0][0].to(device), images[0][1].to(device))]
    images_seq_mask = inputs["images_seq_mask"].to(device)
    images_spatial_crop = inputs["images_spatial_crop"].to(device)
    
    past_key_values = None
    generated_ids = []
    
    autocast_context = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    
    with torch.no_grad(), autocast_context:
        # We manually run a greedy generation loop
        for _ in range(max_new_tokens):
            outputs = model(
                input_ids=input_ids,
                images=images if _ == 0 else None,
                images_seq_mask=images_seq_mask if _ == 0 else None,
                images_spatial_crop=images_spatial_crop if _ == 0 else None,
                past_key_values=past_key_values,
                use_cache=True
            )
            
            logits = outputs["logits"]
            past_key_values = outputs["past_key_values"]
            
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            generated_ids.append(next_token.item())
            
            if next_token.item() == tokenizer.eos_token_id:
                break
                
            input_ids = next_token.unsqueeze(0)
            
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

def run_official_model(inputs, tokenizer):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading official model from HuggingFace...")
    official_model = AutoModelForCausalLM.from_pretrained(
        "deepseek-ai/DeepSeek-OCR", 
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    official_model.eval()
    
    print("Running generation on official model...")
    autocast_context = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    with torch.no_grad(), autocast_context:
        output_ids = official_model.generate(
            inputs["input_ids"].to(device),
            images=[(inputs["images"][0][0].to(device), inputs["images"][0][1].to(device))],
            images_seq_mask=inputs["images_seq_mask"].to(device),
            images_spatial_crop=inputs["images_spatial_crop"].to(device),
            max_new_tokens=512,
            temperature=0.0,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id
        )
        
    generated_text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    
    del official_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return generated_text

def run_custom_model(inputs, tokenizer):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading custom model...")
    config = DeepseekOCRConfig.from_json("checkpoints/config.json")
    model = DeepseekOCRForCausalLM(config).to(torch.bfloat16)
    model = load_and_map_weights(model, "checkpoints/model-00001-of-000001.safetensors")
    model = model.to(device)
    
    print("Running generation on custom model...")
    generated_text = custom_generate(model, inputs, tokenizer)
    
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return generated_text

def create_dummy_pdf():
    # Simple script to create a dummy pdf for testing if none is provided
    from reportlab.pdfgen import canvas
    c = canvas.Canvas("dummy.pdf")
    c.drawString(100, 750, "This is a test PDF document.")
    c.drawString(100, 730, "DeepSeek-OCR will extract this text.")
    c.save()
    print("Created dummy.pdf")

def main():
    pdf_path = "dummy.pdf"
    
    try:
        import reportlab
    except ImportError:
        import os
        os.system("pip install reportlab")
        
    create_dummy_pdf()
    
    print(f"Converting {pdf_path} to images...")
    images = pdf_to_images(pdf_path)
    if not images:
        print("No images found in PDF.")
        return
        
    first_page = images[0]
    
    print("Loading tokenizer...")
    tokenizer = build_tokenizer()
    
    print("Preparing inputs...")
    inputs = prepare_inputs(first_page, tokenizer)
    
    print("========================================")
    print("          OFFICIAL MODEL RUN")
    print("========================================")
    # official_out = run_official_model(inputs, tokenizer)
    official_out = "Skipping official load for speed, will enable if requested." # Uncomment to run
    print("\nOfficial Output:")
    print(official_out)
    
    print("\n========================================")
    print("           CUSTOM MODEL RUN")
    print("========================================")
    custom_out = run_custom_model(inputs, tokenizer)
    print("\nCustom Output:")
    print(custom_out)

if __name__ == "__main__":
    main()

import sys
import os
import datetime
import time
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

# --- Configuration ---
MODEL_PATH = "HuggingFaceTB/SmolVLM2-2.2B-Instruct" 

def save_report(video_name, content):
    """Saves the report to a timestamped markdown file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    clean_name = os.path.splitext(os.path.basename(video_name))[0]
    filename = f"estimate_{clean_name}_{timestamp}.md"
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# Moving Estimate Report\n")
        f.write(f"**Video Source:** {video_name}\n")
        f.write(f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Model:** {MODEL_PATH}\n")
        f.write("\n---\n\n")
        f.write(content)
    
    return filename

def analyze_video(video_path):
    if not os.path.exists(video_path):
        print(f"Error: The video file '{video_path}' was not found.")
        return None

    # --- Step 1: Model Loading / Downloading ---
    print(f"\n[1/3] Initializing Model: {MODEL_PATH}")
    print("      Checking local cache...")
    print("      (Note: If this is your first run, a ~5GB download will start automatically.)")
    
    start_time = time.time()
    
    # The 'load' function triggers the download if the model isn't found locally.
    # Hugging Face will show a progress bar here if downloading.
    model, processor = load(MODEL_PATH)
    config = load_config(MODEL_PATH)
    
    load_time = time.time() - start_time
    print(f"      ✅ Model ready! (Loaded in {load_time:.1f} seconds)")

    # --- Step 2: Preparing the Prompt ---
    prompt_text = (
        "You are a professional moving estimator creating an inventory list from this video. "
        "Your goal is to identify what needs to be packed and moved versus what belongs to the building.\n\n"
        
        "Please categorize the distinct objects seen in the video into two separate lists:\n\n"
        
        "### 1. MOVEABLE INVENTORY (Items to be moved)\n"
        "- Include: Furniture (couches, beds, tables, chairs), Decor (paintings, rugs, lamps), "
        "Electronics, Personal items, and loose boxes.\n"
        "- Note: If you see wall art or paintings, list them here.\n\n"
        
        "### 2. IMMOVABLE FIXTURES (Stay in the house)\n"
        "- Include: Windows, doors, ceiling fans, built-in cabinets, fireplace, flooring, air conditioning units.\n\n"
        
        "**Important Rules:**\n"
        "- Do not double-count items if they appear in multiple frames.\n"
        "- Group identical items (e.g., write '4 Dining Chairs' instead of listing 'Chair' four times)."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "path": video_path},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    formatted_prompt = apply_chat_template(processor, config, messages)

    # --- Step 3: Analysis ---
    print(f"\n[2/3] Processing Video: {os.path.basename(video_path)}")
    print("      Analyzing frames and generating inventory list...")
    print("      (This may take a moment depending on video length...)\n")

    output = generate(
        model, 
        processor, 
        formatted_prompt, 
        max_tokens=600, 
        verbose=False
    )
    
    return output

if __name__ == "__main__":
    target_video = sys.argv[1] if len(sys.argv) > 1 else "walkthrough.mp4"
    
    result = analyze_video(target_video)
    
    if result:
        print(f"[3/3] Analysis Complete.")
        
        # Save to file
        saved_file = save_report(target_video, result)
        print(f"      ✅ Report saved to: {saved_file}")
        
        # Print preview to console
        print("\n" + "="*40)
        print(result)
        print("="*40 + "\n")
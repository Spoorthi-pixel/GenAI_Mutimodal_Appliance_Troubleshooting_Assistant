import os
import glob
import time
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

def get_appliance_data(manuals_dir="manuals"):
    categories = []
    if os.path.exists(manuals_dir):
        for filename in os.listdir(manuals_dir):
            if filename.endswith(".pdf"):
                parts = filename.replace(".pdf", "").split("_", 1)
                if len(parts) == 2:
                    cat = parts[0]
                    model = parts[1].replace("_", " ")
                    if cat == "AC": cat = "Air Conditioner"
                    elif cat == "WashingMachine": cat = "Washing Machine"
                    elif cat == "WaterHeater": cat = "Water Heater"
                    categories.append(f"{cat} - {model}")
    return categories

def analyze_dataset(images_folder="images"):
    if not os.path.exists(images_folder):
        print(f"Directory '{images_folder}' not found. Please create it and add your 44 images.")
        return

    image_files = []
    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        image_files.extend(glob.glob(os.path.join(images_folder, ext)))
        image_files.extend(glob.glob(os.path.join(images_folder, ext.upper())))
        
    if not image_files:
        print(f"No images found in '{images_folder}'.")
        return

    valid_appliances = get_appliance_data()
    options_string = "\n".join([f"- {app}" for app in valid_appliances])
    
    print(f"Found {len(image_files)} images. Analyzing classification against existing manuals...\n")
    
    model_name = "gemini-2.5-flash"
    try:
        model = genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return

    prompt = (
        "You are an expert multimodal classifier for a troubleshooting assistant. "
        "Analyze the provided image of an appliance or an appliance error state. "
        "Match it to EXACTLY ONE of the following valid models:\n"
        f"{options_string}\n\n"
        "If you are confident it maps to one of them, reply with ONLY the exact string from the list. "
        "If it is clearly irrelevant or unrecognizable as any of these models, reply with 'UNKNOWN'."
    )

    results = {"Matched": [], "Unknown": []}
    appliance_counters = {}

    for img_path in image_files:
        base_name = os.path.basename(img_path)
        
        # Check if already successfully renamed
        is_already_renamed = False
        valid_prefixes = [valid_app.replace("/", "_").replace("\\", "_") for valid_app in valid_appliances] + ["UNKNOWN"]
        for prefix in valid_prefixes:
            if base_name.startswith(prefix):
                is_already_renamed = True
                break
                
        if is_already_renamed:
            print(f"Skipping already renamed file: {base_name}")
            continue
            
        retry_count = 0
        success = False
        
        while not success and retry_count < 5:
            try:
                img = Image.open(img_path)
                # Resize image to save memory and token limits during batch processing
                img.thumbnail((512, 512))
                
                response = model.generate_content([prompt, img])
                classification = response.text.strip()
                
                # Close image before performing file operations
                img.close()
                
                print(f"Image: {os.path.basename(img_path)} --> classified as: {classification}")
                
                if classification in valid_appliances:
                    # Set up the new filename
                    ext = os.path.splitext(img_path)[1]
                    safe_class = classification.replace("/", "_").replace("\\", "_")
                    
                    if safe_class not in appliance_counters:
                        appliance_counters[safe_class] = 1
                    else:
                        appliance_counters[safe_class] += 1
                        
                    new_filename = f"{safe_class}_{appliance_counters[safe_class]}{ext}"
                    new_path = os.path.join(images_folder, new_filename)
                    
                    # Perform the rename
                    os.rename(img_path, new_path)
                    print(f"  -> Renamed to: {new_filename}")
                    
                    results["Matched"].append((new_path, classification))
                else:
                    results["Unknown"].append((img_path, classification))
                    
                    # Also rename UNKNOWN files so they are skipped in future runs to save API quota!
                    ext = os.path.splitext(img_path)[1]
                    if "UNKNOWN" not in appliance_counters:
                        appliance_counters["UNKNOWN"] = 1
                    else:
                        appliance_counters["UNKNOWN"] += 1
                        
                    new_filename = f"UNKNOWN_{appliance_counters['UNKNOWN']}{ext}"
                    new_path = os.path.join(images_folder, new_filename)
                    
                    # Perform the rename
                    os.rename(img_path, new_path)
                    print(f"  -> Renamed to: {new_filename} (to save API quota next time)")
                    
                success = True
                    
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "Quota" in error_msg:
                    print(f"  [Rate Limit Hit] Sleeping for 40 seconds before retrying {os.path.basename(img_path)}...")
                    time.sleep(40)
                    retry_count += 1
                else:
                    print(f"Failed to process {img_path}: {e}")
                    break # Break on non-rate limit errors

    print("\n--- SUMMARY ---")
    print(f"Total Relevant Images: {len(results['Matched'])}")
    print(f"Total Irrelevant Images: {len(results['Unknown'])}")
    print("These relevant images can now be perfectly paired with your manuals for testing the Streamlit app!")

if __name__ == "__main__":
    analyze_dataset()

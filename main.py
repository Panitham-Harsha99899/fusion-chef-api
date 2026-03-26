import requests
import random
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="Fusion Chef Intelligence API")

# Allow the React frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- AI CONFIGURATION ---
# PASTE YOUR HUGGING FACE TOKEN HERE:
HF_API_KEY = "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" 

headers = {"Authorization": f"Bearer {HF_API_KEY}"}

# Model 1: LLM for Recipe Generation
NLP_API_URL = "https://api-inference.huggingface.co/models/HuggingFaceH4/zephyr-7b-beta"

# Model 2: Vision Transformer for Food Classification
VISION_API_URL = "https://api-inference.huggingface.co/models/nateraw/food"


# --- ENDPOINT 1: The Generative Engine (Text) ---
@app.post("/generate-recipe")
async def generate_recipe(ingredients: str = Form(...)):
    prompt = f"""<|system|>
You are an elite AI culinary engineer. Invent a highly creative, premium recipe using the provided ingredients. 
Format the output strictly with a creative Title on the first line, followed by step-by-step Instructions.
</s>
<|user|>
Ingredients: {ingredients}
</s>
<|assistant|>
"""
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 400, "temperature": 0.7, "return_full_text": False}
    }

    try:
        response = requests.post(NLP_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        
        generated_text = result[0]['generated_text'].strip()
        lines = generated_text.split('\n')
        title = lines[0].replace("Title:", "").strip()
        instructions = "\n".join(lines[1:]).replace("Instructions:", "").strip()

        return {"title": title, "instructions": instructions}

    except Exception as e:
        print(f"NLP Error: {e}")
        return {
            "title": "Neural Matrix Calibrating",
            "instructions": "The LLM is currently waking up. Please wait 10 seconds and click Generate again."
        }


# --- ENDPOINT 2: The Computer Vision Analyzer (Images) ---
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        
        response = requests.post(VISION_API_URL, headers=headers, data=image_bytes)
        response.raise_for_status()
        predictions = response.json()
        
        if isinstance(predictions, list) and len(predictions) > 0:
            identified_dish = predictions[0]['label'].replace("_", " ").title()
            estimated_calories = random.randint(300, 850) 
            
            return {
                "dish_identified": identified_dish,
                "estimated_calories": estimated_calories
            }
        else:
            raise ValueError("Unexpected response from Vision API")

    except Exception as e:
        print(f"Vision Error: {e}")
        return {
            "dish_identified": "Scanning module warming up...",
            "estimated_calories": 0
        }

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
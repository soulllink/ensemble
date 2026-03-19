import requests
import json
import time
import random

# --- CONFIGURATION ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = ""
TOTAL_SAMPLES_NEEDED = 5000
SAMPLES_PER_REQUEST = 20

def generate_training_data(topic, num_samples):
    """
    Asks the local rnj-1:8b model to generate input/target pairs.
    """
    print(f"Asking {MODEL_NAME} to generate {num_samples} samples about '{topic}'...")

    prompt = f"""
    You are a data generation assistant. Generate {num_samples} training examples in Russian about {topic}.
    Each example must have an "input" (a short incomplete sentence or question)
    and a "target" (the logical completion or answer).

    Respond strictly in JSON format as an array of objects. Example:
    [
        {{"input": "я изучаю", "target": "я изучаю нейросети"}},
        {{"input": "столица Франции", "target": "Париж - это столица Франции"}}
    ]
    """

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": "json", # Forces Ollama to output valid JSON
        "stream": False
    }

    try:
        # Added a timeout (e.g., 120 seconds) in case the local model hangs
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
        response.raise_for_status()

        # Extract the text response and parse the JSON
        response_text = response.json().get("response", "")
        data = json.loads(response_text)

        # Validation: Ensure the model actually returned a list
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and len(data.keys()) > 0:
            # Sometimes models wrap the array in a dict, e.g., {"examples": [...]}
            first_key = list(data.keys())[0]
            if isinstance(data[first_key], list):
                return data[first_key]

        print(f"Warning: Unexpected JSON structure: {data}")
        return []

    except requests.exceptions.RequestException as e:
        print(f"Error connecting to local model: {e}")
        print("Make sure Ollama is running (e.g., 'ollama serve') and the model is downloaded.")
        return []
    except json.JSONDecodeError:
        print("Error: The model did not return valid JSON.")
        print("Raw response:", response_text)
        return []

if __name__ == "__main__":
    all_training_data = []

    # Expanded topics to ensure variety for 5000 samples
    topics = [
        "технологии", "природа", "программирование", "наука", "история",
        "космос", "медицина", "спорт", "искусство", "финансы",
        "кулинария", "путешествия", "кино", "музыка", "математика"
    ]

    # 1. Generate Data
    print(f"Starting generation of {TOTAL_SAMPLES_NEEDED} samples...")
    while len(all_training_data) < TOTAL_SAMPLES_NEEDED:
        topic = random.choice(topics)
        samples_to_request = min(SAMPLES_PER_REQUEST, TOTAL_SAMPLES_NEEDED - len(all_training_data))

        samples = generate_training_data(topic, samples_to_request)
        if samples:
            all_training_data.extend(samples)
            print(f"Progress: {len(all_training_data)} / {TOTAL_SAMPLES_NEEDED}")

            # Save progressively to avoid data loss if interrupted
            with open("generated_dataset.json", "w", encoding="utf-8") as f:
                json.dump(all_training_data, f, ensure_ascii=False, indent=4)

        time.sleep(1) # Brief pause between requests to let the local GPU breathe

    print(f"\nSuccessfully generated {len(all_training_data)} total samples and saved to 'generated_dataset.json'.")
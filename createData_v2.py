import os
import json
import csv
import requests
from tqdm import tqdm
import time
import random
import math
import urllib.parse

# Configuration
base_path = "./synthetic_data"
os.makedirs(base_path, exist_ok=True)

output_csv_path = os.path.join(base_path, "synthetic_emoji_data.csv")
resume_file = os.path.join(base_path, "progress_tracker.txt")
base_url = "https://text.pollinations.ai/"
total_rows = 4500
model = "openai"


# Progress tracking
def read_progress():
    current = int(open(resume_file).read().strip()) if os.path.exists(resume_file) else 0
    print("Starting from row:", current)
    return current

def write_progress(count):
    with open(resume_file, "w") as f:
        f.write(str(count))


# Initialize CSV
def initialize_csv():
    if not os.path.exists(output_csv_path):
        with open(output_csv_path, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "emoji_sequence", "translated_meaning", "age_group",
                "sentiment_detected", "emoji_category", "message_type"
            ])


# Extract JSON from API response
def extract_json(content):
    try:
        content = content.strip()
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
        # Fallback extraction
        brace_count, buffer = 0, []
        for char in content:
            if char == '{':
                brace_count += 1
            if brace_count > 0:
                buffer.append(char)
            if char == '}':
                brace_count -= 1
                if brace_count == 0:
                    return json.loads(''.join(buffer))
    except Exception as e:
        print("❌ JSON extraction error:", e)
    return None


# Construct GET-based prompt
def build_request_url():
    timestamp = time.time()
    random_float = random.random()
    random_int = random.randint(0, 1000000)
    seed = math.floor((timestamp * 1000000 + random_float * 1000000 + random_int) % 1000000000)

    system_prompt = (
        "You are generating a sequence of emojis that should be between 2-5 in length, which can be translated into highly diverse in gender, race, and age group, realistic synthetic messages in English."
        "Your task is to simulate natural human expression with emojis in a wide variety of settings.\n\n"

        "🔥 IMPORTANT:\n"
        "- DO NOT repeat similar emoji sequences that represent similar messages (e.g. 'great day at the park/beach with kids/friends') more than once every 10 messages.\n"
        "- Rotate between *scenarios* like travel, food, work, emotions, hobbies, nightlife, study, weather, sports, introspection, etc.\n"
        "- Vary *locations* (home, mall, forest, space, underwater, city, bus stop, mountaintop).\n"
        "- Vary *moods* (nostalgic, surprised, sleepy, angry, excited, reflective, sarcastic).\n"
        "- Vary *time* (morning, noon, night, yesterday, next week, winter, summer, etc.).\n"
        "- Vary *gender* (all of the gender identities emoji could be 'I' in the translated meaning sentence).\n"
        "- Vary *race* (include diverse racial and ethnic identities in the translated meanings).\n"
        "- Include creative or absurd combinations too (e.g. 👩‍🍳🍜⚔️🐉🔥 means 'fighting dragons while making soup' which is apparently not realistic).\n"
        "- Since different age groups use emojis differently, the age group is defined as 12-17, 18-24, 25-34, 35-44, 45-54, 55-64, 65+, and finally all age groups.\n\n"

        "💡 MESSAGE DESIGN:\n"
        "- Use emojis naturally which can be interpreted/understood easily into a clear and logical English sentence by the human brain.\n"
        "- The emoji sequence should avoid having its target English sentence include clichés and common openings ('Had a great day...').\n"
        "- For the target sentence, include diverse sentence structures, tones, and lengths.\n"
        "- Each message must feel unique, expressive, and different from the previous ones.\n"
        "- For every emoji sequence generated with any person, generate all combinations of gender, age group, and race.\n\n"
        
        "📈 About the dataset:\n"
        "- Firstly, generate 500 messages which have emoji sequences the same across different age groups (12-17, 18-24, 25-34, 35-44, 45-54, 55-64, 65+, all age groups), but the translated meanings could vary according to age-specific contexts.\n"
        "- Then, generate 1000 messages where each emoji sequence is unique but having very similar translated meanings across different age groups.\n"
        "- For every emoji sequence generated with any person, generate all combinations of gender, age group, and race. For example after generating a sequence 👩‍🍳🍜⚔️🐉🔥, also generate 👨‍🍳🍜⚔️🐉🔥 and 👨🏿‍🍳🍜⚔️🐉🔥 immediately and so on (all of the race and gender)\n\n"

        "🧠 FORMAT:\n"
        "Respond ONLY with a compact JSON object on one line. NO markdown, NO comments, NO extra text.\n"
        "Include these exact fields:\n"
        "  - emoji_sequence (a sequence of emojis)\n"
        "  - translated_meaning (the meaning of the emoji sequence in English)\n"
        "  - age_group (age range of the user: 12-17 as 1, 18-24 as 2, 25-34 as 3, 35-44 as 4, 45-54 as 5, 55-64 as 6, 65+ as 7, all age groups as 8)\n"
        "  - sentiment_detected (positive, neutral, negative)\n"
        "  - emoji_name (name of the emoji like a list such as ['crying_face', 'coffee', 'llaptop'])\n"
        "  - message_type (e.g. 'daily_status', 'emotional_reflection', 'food_update', 'creative_story')\n\n"

        "🔁 EXAMPLE OUTPUT (same meaning across different age groups):\n"
        "{\"emoji_sequence\":\"😭🫱☕💻\",\"translated_meaning\":\"I spilled my coffee on the keyboard again and I'm upset.\","
        "\"age_group\":8,\"sentiment_detected\":\"negative\",\"emoji_name\":[\"crying_face\",\"rightwards_hand\",\"coffee\",\"laptop\"],"
        "\"message_type\":\"daily_status\"}\n\n"
        
        "🔁 EXAMPLE OUTPUT (same emoji sequence that have different meaning in different age groups):\n"
        "{\"emoji_sequence\":\"😭💀\",\"translated_meaning\":\"Bro I'm definitly going to hell\","
        "\"age_group\":1,\"sentiment_detected\":\"speechless\",\"emoji_name\":[\"crying_face\",\"skull\"],"
        "\"message_type\":\"joke\"}\n\n"
        
        "The above example could also be true for age group 2 or 3 for young adults.\n\n"
        
        "While the same emoji sequence above is used, the meaning varies significantly with another age group.\n\n"
        
        "🔁 EXAMPLE OUTPUT (same emoji sequence that have different meaning in different age groups):\n"
        "{\"emoji_sequence\":\"😭💀\",\"translated_meaning\":\"This person passed away, I'm so sad.\","
        "\"age_group\":5,\"sentiment_detected\":\"negative\",\"emoji_name\":[\"crying_face\",\"skull\"],"
        "\"message_type\":\"news\"}\n\n"
        
        
    )

    prompt = "Generate one synthetic emoji-rich human message with metadata as JSON."
    query_params = {
        "model": model,
        "system": system_prompt,
        "json": "true",
        "seed": seed
    }

    full_url = f"{base_url}{urllib.parse.quote(prompt)}?{urllib.parse.urlencode(query_params)}"
    return full_url


# Main loop
def generate_data():
    current = read_progress()
    initialize_csv()

    with tqdm(total=total_rows, initial=current, desc="🚀 Generating synthetic data") as pbar:
        i = current
        while i < total_rows:
            try:
                url = build_request_url()
                response = requests.get(url)
                response.raise_for_status()
                content = response.text
                parsed = extract_json(content)
                print(parsed)

                if not parsed:
                    print(f"⚠️ Malformed response:\n{content[:300]}...")
                    raise ValueError("Failed to parse valid JSON from response.")

                with open(output_csv_path, "a", newline='', encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        parsed.get("emoji_sequence", ""),
                        parsed.get("translated_meaning", ""),
                        parsed.get("age_group", ""),
                        parsed.get("sentiment_detected", ""),
                        parsed.get("emoji_name", ""),
                        parsed.get("message_type", "") 
                    ])

                preview = parsed.get("translated_meaning", "")[:40]
                pbar.set_postfix({"Row": i + 1, "Message": preview})
                write_progress(i + 1)
                pbar.update(1)
                i += 1

            except Exception as e:
                print(f"❌ Error at row {i}: {e}")
                time.sleep(0.5)

            finally:
                time.sleep(0.5)


# Run the generator
generate_data()

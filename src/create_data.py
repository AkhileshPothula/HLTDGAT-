import json
import random
import csv
from pathlib import Path
try:
    from src.utils import indian_places_minimal
except ModuleNotFoundError:
    import os, sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from utils import indian_places_minimal

# Output folder setup
OUT = Path("data")
OUT.mkdir(exist_ok=True)

# Hierarchical label structure (tourism-focused, India-heavy)
# Activity labels are at CATEGORY level (e.g., Outdoor, Cultural, Nature, Adventure, Leisure, Religious)
# Destination labels are concrete places (states/cities) with an upper grouping for hierarchy only.
INDIA_PLACES = indian_places_minimal()
LABEL_HIER = {
    "Activity": {
        "Outdoor": [],
        "Cultural": [],
        "Religious": [],
        "Nature": [],
        "Adventure": [],
        "Leisure": [],
    },
    "Destination": {
        "India": INDIA_PLACES,
    }
}

# Text templates for each label
TEMPLATES = {
    # Activity categories drive verbs/nouns in text
    "Outdoor": [
        "We did a {adj} hike in {place}.",
        "The trail in {place} was {adj} and scenic.",
        "Explored waterfalls in {place}, truly {adj}.",
    ],
    "Cultural": [
        "Visited heritage sites around {place}, it was {adj}.",
        "Explored a {adj} museum in {place}.",
        "Enjoyed local arts and history in {place}, very {adj}.",
    ],
    "Religious": [
        "Visited a {adj} temple in {place}.",
        "Attended a spiritual event at {place}, very {adj}.",
    ],
    "Nature": [
        "The backwaters and greenery in {place} were {adj}.",
        "We enjoyed a {adj} nature walk in {place}.",
    ],
    "Adventure": [
        "Tried {activity} near {place}, it was {adj}!",
        "{adj} rafting experience in {place}.",
    ],
    "Leisure": [
        "Relaxed at the beach in {place}, very {adj}.",
        "A {adj} resort stay in {place}.",
    ],
}

# Places corresponding to labels
PLACES = {
    # For activities, use Indian places list for grounding
    "Outdoor": INDIA_PLACES,
    "Cultural": INDIA_PLACES,
    "Religious": INDIA_PLACES,
    "Nature": INDIA_PLACES,
    "Adventure": INDIA_PLACES,
    "Leisure": INDIA_PLACES,
}

ADJ = ["breathtaking", "beautiful", "thrilling", "peaceful", "amazing", "historic"]
ACTIVITY_WORDS = {
    "Adventure": ["kayaking", "rafting", "paragliding", "bungee"],
    "Outdoor": ["hike", "trek"],
    "Leisure": ["beach day", "spa"],
}

def generate_samples(n=10000, seed=42):
    """Generate synthetic tourism review samples for Indian tourism with (ActivityCategory, DestinationPlace) labels.
    Labels are stored as a pipe-separated set including activity categories and concrete places.
    """
    random.seed(seed)
    rows = []

    # Activity categories (labels are the categories themselves)
    activity_categories = list(LABEL_HIER["Activity"].keys())
    # Destination places (labels are concrete places)
    destinations = sum(LABEL_HIER["Destination"].values(), [])

    for i in range(n):
        # Pick 1 primary activity CATEGORY and 1 primary destination PLACE
        act_cat = random.choice(activity_categories)
        dest = random.choice(destinations)

        # Optionally pick a second activity category or second destination
        second_act_cat = random.choice(activity_categories) if random.random() < 0.3 else None
        second_dest = random.choice(destinations) if random.random() < 0.3 else None

        # Generate text for each label
        texts = []
        for a in [act_cat, second_act_cat] if second_act_cat else [act_cat]:
            tmpl = random.choice(TEMPLATES.get(a, ["We did {activity} at {place}."]))
            place = random.choice(PLACES.get(a, destinations))
            if "{activity}" in tmpl:
                act_word = random.choice(ACTIVITY_WORDS.get(a, [a.lower()]))
                s = tmpl.format(activity=act_word, place=place, adj=random.choice(ADJ))
            else:
                # add a chance to explicitly mention waterfalls for Outdoor cases
                if a == "Outdoor" and random.random() < 0.4:
                    s = f"We visited the waterfalls in {place}, it was {random.choice(ADJ)}."
                else:
                    s = tmpl.format(place=place, adj=random.choice(ADJ))
            texts.append(s)

        for d in [dest, second_dest] if second_dest else [dest]:
            # Destination sentence, generic
            texts.append(f"Travel around {d} was {random.choice(ADJ)}.")

        text = " ".join(texts)

        # Collect labels
        leafs = [act_cat, dest]
        if second_act_cat: leafs.append(second_act_cat)
        if second_dest: leafs.append(second_dest)

        rows.append({"text": text, "labels": "|".join(sorted(set(leafs)))})

    # Write dataset CSV
    csv_path = OUT / "synthetic_tourism.csv"
    with open(csv_path, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["text", "labels"])
        writer.writeheader()
        writer.writerows(rows)

    # Write label hierarchy JSON
    with open(OUT / "label_hierarchy.json", "w", encoding='utf-8') as f:
        json.dump(LABEL_HIER, f, indent=2)

    print(f"✅ Generated {len(rows)} synthetic samples at {csv_path}")
    return csv_path

if __name__ == "__main__":
    generate_samples(50000)

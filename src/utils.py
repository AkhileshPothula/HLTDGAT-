import json
from pathlib import Path
import re
try:
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
    except Exception:
        _NLP = None
except Exception:
    _NLP = None
def load_label_hierarchy(path="data/label_hierarchy.json"):
    with open(path) as f:
        hier = json.load(f)
    return hier

def flatten_hierarchy(hier):
    leafs = []
    parent = {}
    def walk(d, parent_name=None):
        for k,v in d.items():
            if isinstance(v, dict):
                walk(v, k)
            else:
                for child in v:
                    leafs.append(child)
                    parent[child] = k
                if parent_name:
                    parent[k] = parent_name
    walk(hier)
    nodes = []
    def collect_nodes(d):
        for k,v in d.items():
            nodes.append(k)
            if isinstance(v, dict):
                collect_nodes(v)
            else:
                nodes.extend(v)
    collect_nodes(hier)
    nodes = list(dict.fromkeys(nodes))
    return nodes, parent

def build_label_index(hier_path="data/label_hierarchy.json"):
    hier = load_label_hierarchy(hier_path)
    nodes, parent = flatten_hierarchy(hier)
    label2idx = {lab: i for i, lab in enumerate(nodes)}
    idx2label = {i: lab for lab,i in label2idx.items()}
    pc_pairs = []
    for child, par in parent.items():
        if child in label2idx and par in label2idx:
            pc_pairs.append((label2idx[par], label2idx[child]))
    return label2idx, idx2label, pc_pairs

# Simple gazetteer and activity mapping helpers for Indian tourism
def indian_places_minimal():
    return list(dict.fromkeys([
        "India",
        "Karnataka","Bengaluru","Bangalore","Mysuru","Mysore","Tumkur","Mangaluru","Udupi","Coorg","Kodagu","Chikkamagaluru",
        "Kerala","Kochi","Ernakulam","Munnar","Alappuzha","Alleppey","Thrissur","Kozhikode","Calicut","Wayanad",
        "Tamil Nadu","Chennai","Coimbatore","Madurai","Ooty","Udhagamandalam","Kodaikanal","Rameswaram",
        "Maharashtra","Mumbai","Pune","Nashik","Aurangabad","Nagpur",
        "Delhi","New Delhi",
        "Uttar Pradesh","Agra","Varanasi","Lucknow",
        "Rajasthan","Jaipur","Udaipur","Jodhpur","Jaisalmer",
        "Goa","Panaji","Panaji","Margao",
        "Hyderabad","Telangana",
        "West Bengal","Kolkata","Darjeeling",
        "Himachal Pradesh","Manali","Shimla","Dharamshala",
        "Uttarakhand","Rishikesh","Haridwar","Nainital","Kedarnath",
        "Madhya Pradesh","Bhopal","Indore","Khajuraho",
        "Bihar","Bodh Gaya","Gaya",
        "Odisha","Puri","Bhubaneswar",
        "Assam","Guwahati",
        "Sikkim","Gangtok",
        "Meghalaya","Shillong","Cherrapunji","Sohra",
        "Andhra Pradesh","Vijayawada","Visakhapatnam","Tirupati","Tirumala",
        "Kadapa","Cuddapah",
        "Railway Kodur","Railwaykodur",
        "Gujarat","Ahmedabad","Kutch","Dwarka",
        "Punjab","Amritsar",
        "Jammu and Kashmir","Srinagar","Gulmarg",
    ]))

def activity_categories_minimal():
    return [
        "Outdoor",
        "Cultural",
        "Religious",
        "Nature",
        "Adventure",
        "Leisure",
    ]

def activity_keyword_to_category_map():
    return {
        "hike": "Outdoor",
        "trek": "Outdoor",
        "camp": "Outdoor",
        "waterfall": "Outdoor",
        "falls": "Outdoor",
        "kayak": "Adventure",
        "raft": "Adventure",
        "surf": "Adventure",
        "museum": "Cultural",
        "heritage": "Cultural",
        "food": "Cultural",
        "cuisine": "Cultural",
        "biryani": "Cultural",
        "restaurant": "Leisure",
        "street food": "Leisure",
        "fort": "Cultural",
        "temple": "Religious",
        "mosque": "Religious",
        "dargah": "Religious",
        "muslim": "Religious",
        "devotional": "Religious",
        "spiritual": "Religious",
        "gurdwara": "Religious",
        "church": "Religious",
        "festival": "Cultural",
        "beach": "Leisure",
        "backwater": "Nature",
        "greenery": "Nature",
        "wildlife": "Nature",
        "safari": "Nature",
        "sunset": "Nature",
        "sunrise": "Nature",
    }

def detect_places_in_text(text, places=None):
    places = places or indian_places_minimal()
    # normalize: lowercase and strip punctuation to improve matching
    t = re.sub(r"[^\w\s]", " ", text.lower())
    found = []
    for p in places:
        pl = p.lower()
        # match on word boundaries to avoid partial matches
        if re.search(rf"\b{re.escape(pl)}\b", t):
            found.append(p)
    # dedupe preserving order of first appearance
    seen = set()
    ordered = []
    for p in found:
        if p.lower() not in seen:
            seen.add(p.lower())
            ordered.append(p)
    return ordered

def detect_places_ner(text):
    if _NLP is None:
        return []
    doc = _NLP(text)
    out = []
    for ent in doc.ents:
        if ent.label_ in ("GPE", "LOC"):
            out.append(ent.text.strip())
    # preserve order and uniqueness (case-insensitive)
    seen = set()
    res = []
    for p in out:
        lp = p.lower()
        if lp not in seen:
            seen.add(lp)
            res.append(p)
    return res

def ensure_places_in_hierarchy(places, hier_path="data/label_hierarchy.json"):
    path = Path(hier_path)
    if not path.exists():
        raise FileNotFoundError(f"Hierarchy file not found: {hier_path}")
    with open(path, "r", encoding="utf-8") as f:
        hier = json.load(f)
    dest = hier.setdefault("Destination", {})
    india_list = dest.setdefault("India", [])
    existing_lower = {p.lower() for p in india_list}
    added = []
    for p in places:
        if p.lower() not in existing_lower:
            india_list.append(p)
            existing_lower.add(p.lower())
            added.append(p)
    if added:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(hier, f, indent=2)
    return added

def detect_activity_categories(text, kw2cat=None):
    kw2cat = kw2cat or activity_keyword_to_category_map()
    t = text.lower()
    cats = []
    for kw, cat in kw2cat.items():
        if kw in t:
            cats.append(cat)
    # ensure at least one category if common words imply nature/outdoor
    if not cats:
        if any(k in t for k in ["hill","mountain","lake","river","forest","garden","park"]):
            cats.append("Nature")
    # dedupe preserving order
    seen = set()
    out = []
    for c in cats:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out

def chunk_text_for_pairing(text):
    seps = [" and ", ",", ";", " | ", " but ", " then "]
    parts = [text]
    for s in seps:
        tmp = []
        for p in parts:
            tmp.extend([q.strip() for q in p.split(s) if q.strip()])
        parts = tmp
    return [p for p in parts if p]

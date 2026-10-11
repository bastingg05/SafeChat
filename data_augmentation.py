import random
import pandas as pd

# ── SAFE: Template slots ───────────────────────────────────
SAFE_SUBJECTS   = ["njan", "nee", "avan", "aval", "njangal", "ningal", "friend", "bro", "chetta", "teacher"]
SAFE_VERBS      = ["varunnu", "pokunnu", "parayunnu", "kelkkunnu", "kazhichu", "cheyyunnu", "nokkunu", "paranju", "undaavum", "theernu"]
SAFE_OBJECTS    = ["school il", "college il", "home il", "market il", "hospital il", "library il", "station il", "bus il", "park il", "beach il"]
SAFE_FOOD       = ["poori", "biriyani", "chaya", "sadya", "pizza", "sandwich", "parippuvada", "mango", "pazham pori", "fish curry", "rice", "cake", "idli", "dosa", "puttu"]
SAFE_TOPICS     = ["exam", "homework", "project", "result", "match", "movie", "game", "ticket", "photo", "class", "lab", "attendance", "note", "wifi", "phone"]
SAFE_ADJ        = ["nalla", "nannayundu", "superb", "ok", "ready", "late", "clear", "good", "correct", "fine"]
SAFE_FILLERS    = ["aano", "aanu", "aayee", "undo", "cheythiyo", "paranju", "kittiyo", "poyi", "vanna", "undaakkano"]

safe_templates = [
    "{sub} {obj} {verb}",
    "{sub} {topic} {filler}",
    "{food} kazhicchu {sub}",
    "{food} undaakkan {verb}",
    "{food} kadala curry",
    "{food} with beef curry",
    "{sub} {adj} aanu {topic}",
    "{topic} {filler} bro",
    "{sub} {obj} {adj} aanu",
    "enthu {topic} {filler}",
    "{food} and curry {adj} aanu",
    "{sub} {topic} cheyyano",
    "nale {topic} undaavum",
    "{obj} {adj} aayirunnu",
    "{sub} {adj} aanu ippo",
    "{topic} kittiyo {sub}",
    "{food} order cheyyam",
]

def gen_safe(n):
    rows = []
    for _ in range(n):
        tmpl = random.choice(safe_templates)
        s = tmpl.format(
            sub   = random.choice(SAFE_SUBJECTS),
            verb  = random.choice(SAFE_VERBS),
            obj   = random.choice(SAFE_OBJECTS),
            food  = random.choice(SAFE_FOOD),
            topic = random.choice(SAFE_TOPICS),
            adj   = random.choice(SAFE_ADJ),
            filler= random.choice(SAFE_FILLERS),
        )
        rows.append({"text": s.strip(), "label": "Not_offensive", "extra": "synthetic"})
    return rows

# ── OFFENSIVE: Template slots ──────────────────────────────
OFF_SLURS      = ["thendi", "thayoli", "myre", "pundi", "punda", "kunna", "kundi", "panni", "naari", "kazhutha"]
OFF_TARGETS    = ["nee", "ninte", "avan", "aval", "ninakk", "ninte amme", "ninte achan", "ee manushyan", "ee patti", "ningal"]
OFF_VERBS      = ["aanu", "aanennu ariyam", "pole parayunnu", "aayee theernu", "aayi nadakku", "mathram aanu", "ayi irikkum", "pole undu", "aayi poyi", "pole kaanunnu"]
OFF_INTENSIFIERS = ["oru", "ee", "absolute", "certified", "parama", "valiya", "chinna", "pure", "complete", "oru valiya"]

off_templates = [
    "{target} {intensifier} {slur} {verb}",
    "poda {slur} {target}",
    "{target} {slur} aanennu ellarkum ariyam",
    "enthoru {slur} {target}",
    "{intensifier} {slur} aanu {target}",
    "{target} {slur} pole {verb}",
    "nee {intensifier} {slur} aanu",
    "{slur} aayi theernu {target}",
    "{target} {slur} aanu ithu sathyam",
    "eda {slur} {target} enthu parayunnu",
    "{target} life {slur} pole aanu",
    "kure {slur} ningalude koode varathe",
    "{slur} mathram aanu {target}",
    "ninte face {slur} pole undu",
    "{target} {intensifier} {slur} anennu parayunnu",
]

def gen_offensive(n):
    rows = []
    for _ in range(n):
        tmpl = random.choice(off_templates)
        s = tmpl.format(
            slur        = random.choice(OFF_SLURS),
            target      = random.choice(OFF_TARGETS),
            verb        = random.choice(OFF_VERBS),
            intensifier = random.choice(OFF_INTENSIFIERS),
        )
        rows.append({"text": s.strip(), "label": "Profanity", "extra": "synthetic"})
    return rows

def generate_synthetic_data(safe_n=5000, off_n=5000):
    return pd.DataFrame(gen_safe(safe_n) + gen_offensive(off_n))

if __name__ == "__main__":
    print("Generating 10,000 synthetic sentences...")
    df = generate_synthetic_data(5000, 5000)
    import os
    os.makedirs("datasets", exist_ok=True)
    df.to_csv("datasets/train_synthetic.csv", sep='\t', index=False, header=False)
    print("Saved to datasets/train_synthetic.csv!")

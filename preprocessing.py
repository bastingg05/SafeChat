"""
preprocessing.py
----------------
Shared preprocessing pipeline used by both chat_server.py and evaluate scripts.
Any changes here automatically apply to ALL evaluation and inference code.
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import jellyfish
except ImportError:
    jellyfish = None

# ─────────────────────────────────────────────
# Slur vocabulary for cosine similarity matching
# ─────────────────────────────────────────────
BASE_SLURS = [
    "myr", "myre", "myree", "thendi", "poori", "thayoli", "punda", "pundi",
    "kundan", "kunna", "kundi", "kazhuveri", "nayinte", "naya", "mythandi",
    "kazhutha", "naari", "nari", "paranari", "themaradi", "andi", "vaanam", "vanam", "vanaam", "vaname",
    "polayadi", "polayadimwone", "naye", "maramakri", "mayir", "mayire",
    "poor", "koothi", "funda", "funde", "funfde", "punde", "pundee", "pary", "kaziveri", "andikkannan", "moron",
    "tholikettu", "pooran", "poorri", "myren", "myru", "shavame", "kundan", "kundimala", "thendikku",
    "pari", "pati", "pooriyum", "pooo",
    "തെണ്ടി", "മൈര്", "പൂറി", "തായോളി", "കുണ്ടൻ", "പന്നി",
    "നാറി", "വെടി", "കഴുവേറി", "തെമ്മാടി", "പട്ടി", "കഴുത", "വാണം"
]

SAFE_EXCEPTIONS = {
    "kashuvandi", "cashew", "apple", "pooryum",
    "lab", "wifi", "homework", "project", "exam", "class", "photo",
    "panniyannu", "panniyanu", "paniyanu", "negha", "elsa", "amarnath", "juliyet",
    "nalla", "nallavan", "nallavanallee", "nallavanalee", "nalavanale"
}

# Precompute TF-IDF vectors for slurs
_vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3))
_base_vectors = _vectorizer.fit_transform(BASE_SLURS)

# Precompute normalized slurs (collapse repeating characters)
_norm = lambda s: re.sub(r'(.)\1+', r'\1', s.lower())
SLURS_NORMALIZED = set(_norm(s) for s in BASE_SLURS if s.isascii())

# Precompute Phonetic Soundexes for slurs
if jellyfish:
    SLUR_SOUNDEXES = {jellyfish.soundex(s) for s in BASE_SLURS if s.isascii()}
else:
    SLUR_SOUNDEXES = set()

MANGLISH_TO_MALAYALAM = {
    "myr": "മൈര്", "myre": "മൈര്", "myree": "മൈര്", "mayir": "മൈര്", "mayire": "മൈര്", "myren": "മൈര്", "myru": "മൈര്",
    "thendi": "തെണ്ടി", "thendikku": "തെണ്ടി", "mythandi": "തെണ്ടി",
    "poori": "പൂറി", "poor": "പൂറി", "pooran": "പൂറി", "poorri": "പൂറി", "pari": "പൂറി", "pooriyum": "പൂറി", "pooo": "പൂറി",
    "thayoli": "തായോളി", "tholikettu": "തായോളി",
    "punda": "പൂറി", "pundi": "പൂറി", "funda": "പൂറി", "funde": "പൂറി",
    "kundan": "കുണ്ടൻ", "kunna": "കുണ്ടൻ", "kundi": "കുണ്ടൻ", "kundimala": "കുണ്ടൻ", "andi": "കുണ്ടൻ", "andikkannan": "കുണ്ടൻ",
    "kazhuveri": "കഴുവേറി", "kaziveri": "കഴുവേറി",
    "naya": "പട്ടി", "nayinte": "പട്ടി", "naye": "പട്ടി", "pati": "പട്ടി",
    "kazhutha": "കഴുത",
    "naari": "നാറി", "nari": "നാറി", "paranari": "നാറി",
    "vaanam": "വാണം", "vanam": "വാണം", "vanaam": "വാണം", "vaname": "വാണം",
    "polayadi": "തെമ്മാടി", "polayadimwone": "തെമ്മാടി", "themaradi": "തെമ്മാടി",
    "vedi": "വെടി", "shavame": "ശവം"
}

def apply_cosine_similarity(text, threshold=0.85):
    words = text.split()
    processed_words = []
    for word in words:
        clean_word = word.lower()
        clean_word = re.sub(r'(.)\1{2,}', r'\1\1', clean_word)
        if clean_word in SAFE_EXCEPTIONS or len(clean_word) <= 3:
            processed_words.append(word)
            continue
        word_vector = _vectorizer.transform([clean_word])
        similarities = cosine_similarity(word_vector, _base_vectors)[0]
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]
        
        matched_slur = None
        if best_score >= threshold:
            matched_slur = BASE_SLURS[best_idx]
        else:
            # Suffix Stripper Fallback
            suffixes = ["yod", "yode", "kku", "ude", "yude", "ne", "aye", "iye", "mar", "kal", "k", "tharam", "thara"]
            for suf in suffixes:
                if clean_word.endswith(suf) and len(clean_word) > len(suf) + 2:
                    root = clean_word[:-len(suf)]
                    if root in BASE_SLURS:
                        matched_slur = root
                        break
                    root_vec = _vectorizer.transform([root])
                    root_sims = cosine_similarity(root_vec, _base_vectors)[0]
                    root_best_idx = np.argmax(root_sims)
                    if root_sims[root_best_idx] >= threshold:
                        matched_slur = BASE_SLURS[root_best_idx]
                        break

        if matched_slur:
            # INSTANT TRANSLATION: If we caught a Manglish slur, translate it to native Malayalam instantly!
            processed_words.append(MANGLISH_TO_MALAYALAM.get(matched_slur, matched_slur))
        else:
            processed_words.append(word)
            
    return " ".join(processed_words)


def preprocess_text(text):
    # We now rely purely on the multilingual AI model for native Malayalam script!
    # No transliteration step is needed.
    
    # Convert everything to lowercase immediately to prevent capitalization bypasses
    text = text.lower()
    
    # ── Globally squish repeating letters ──
    # Prevents AI confusion. Any letter repeated 3 or more times is shrunk to 2.
    # E.g. "enthaaaaaaaaaaa" -> "enthaa", "eeeeeeentha" -> "eentha"
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    # Remove special characters inserted to bypass filters (e.g. m@yree -> myree)
    # CRITICAL FIX: Include \u0D00-\u0D7F to preserve native Malayalam characters!
    text = re.sub(r'[^a-z0-9\s\u0D00-\u0D7F]', '', text)
    
    # ── Explicit Disambiguation Rules ──
    text = re.sub(r'\bchettan\b', 'brother', text)
    text = re.sub(r'\bchettaa\b', 'brother', text)
    text = re.sub(r'\bchetta\b', 'brother', text)
    text = re.sub(r'\bchette\b', 'thendi', text)
    text = re.sub(r'\bmaitanti\b', 'mythandi', text)
    text = re.sub(r'\beta\b', 'eda', text)
    
    # ── Neutralize common Safe Manglish Verbs/Nouns to English so the AI doesn't get confused ──
    # Verbs
    text = re.sub(r'\bnilk(?:k)?u?(?:aa|a|um|amo)?\b', 'stand', text)
    text = re.sub(r'\birik(?:k)?u?(?:aa|a|um|amo)?\b', 'sit', text)
    text = re.sub(r'\bvar(?:u|a|um|nnu|va|aa|amo+|aamo+)?\b', 'come', text)
    text = re.sub(r'\bvannu\b', 'came', text)
    text = re.sub(r'\bpoku(?:va|aa|a|m)?\b', 'go', text)
    text = re.sub(r'\bparay(?:aam|u|uva|aa)?\b', 'say', text)
    text = re.sub(r'\bparanju\b', 'said', text)
    text = re.sub(r'\bkan(?:aam|unnu|uva|aa|ame+)?\b', 'see', text)
    text = re.sub(r'\bkanune+\b', 'seeing', text)
    text = re.sub(r'\bkand(?:u|a|al)?\b', 'saw', text)
    text = re.sub(r'\bkelk(?:aam|u|unnu|aa)?\b', 'hear', text)
    text = re.sub(r'\bchey(?:aam|u|unnu|aa)?\b', 'do', text)
    text = re.sub(r'\bcheythu\b', 'did', text)
    
    # Time words
    text = re.sub(r'\bnale(?:ya|ye)?\b', 'tomorrow', text)
    
    # Nouns
    text = re.sub(r'\bvaay[ea]+(?:kku)?\b', 'mouth', text)
    text = re.sub(r'\bvay[ea]+(?:kku)?\b', 'mouth', text)
    
    # Question words
    text = re.sub(r'\benth(?:a|u|aa|ee|in)?\b', 'what', text)
    text = re.sub(r'\bevide(?:ya|ye)?\b', 'where', text)
    text = re.sub(r'\beppo(?:l|zh)?\b', 'when', text)
    text = re.sub(r'\baar(?:a|aa|u)?\b', 'who', text)
    text = re.sub(r'\bengan(?:e|ee|a)?\b', 'how', text)
    
    # Pronouns
    text = re.sub(r'\b(?:njan|najn)\b', 'me', text)
    text = re.sub(r'\bnammal(?:ku)?\b', 'we', text)
    text = re.sub(r'\bavar(?:ku|ude)?\b', 'them', text)
    
    # Extra Nouns
    text = re.sub(r'\bst(?:h)?anam\b', 'position', text)
    text = re.sub(r'\ba(?:a)+\b', 'that', text)
    text = re.sub(r'\bch(?:a)+thi\b', 'cheat', text)
    
    # Extra Verbs
    text = re.sub(r'\btharam(?:o)?\b', 'give', text)
    text = re.sub(r'\bva(?:n)?gich(?:u|a)?\b', 'buy', text)

    # ── Sub-word Tokenization (Splitting fused slang) ──
    # Trolls often fuse pronouns with slurs to bypass tokenizers (e.g. "ninteachanoru")
    prefixes = ['ninte', 'avante', 'avalde', 'oru', 'nee', 'avan', 'aval', 'valiya', 'ee', 'aa', 'eda', 'poda', 'edi']
    for prefix in prefixes:
        text = re.sub(rf'\b({prefix})([a-z]{{3,}})\b', r'\1 \2', text)
    
    suffixes = ['oru', 'aane', 'aanu', 'anennu', 'mathram', 'pole']
    for suffix in suffixes:
        text = re.sub(rf'\b([a-z]{{3,}})({suffix})\b', r'\1 \2', text)

    # ── Protect "eda / edaa" — casual Malayalam address term (like 'hey') ──
    # It is commonly used as a friendly address word, not an insult.
    text = re.sub(r'\beda+\b', 'friend', text)
    # ── Always protect "pattikutti" (puppy) ──
    # A puppy is almost never a slur, so we blanket-replace it without needing context words
    text = re.sub(r'\bpatti(?:kutti|kuttiye|kuttikku|kuttikal)\b', 'dog', text)

    # ── Protect "patti" when used as "about" (regarding) ──
    # e.g., "nine patti paranjath" = "said about you"
    PATTI_ABOUT_WORDS = r'(?:paranjath|paranju|parayuva|chothichu|chothichath|samsarichath|samsarichu|arinjath|arinju|parayunnath)'
    text = re.sub(
        r'\bpatti(?:yanu|ye|)\b\s+' + PATTI_ABOUT_WORDS,
        'about', text
    )
    text = re.sub(
        PATTI_ABOUT_WORDS + r'\s+\bpatti(?:yanu|ye|)\b',
        'about', text
    )

    # ── Protect "patti" when used as "dog" in location/neutral context ──
    PATTI_FORMS = r'\bpatti+(?:ne|kku|ye|kal|ude|yude|yku|yanu|)\b'
    PATTI_SAFE_WORDS = r'(?:avide|ividde|athu|ithu|und|undu|kidappund|kidakkunnu|vannu|poyi|odum|nottu|kanikunee|kanikune|kanikkam|kanikkan|cute|kollila|kollam|sadanam|enthu|entha|evidey|kand|kanda|kandal|kanan|vishyam|pwoli|ahnalo|ahnnnn|ahn|aan|aanu|valare|nalathanu|nallathanu)'
    text = re.sub(
        PATTI_FORMS + r'\s+' + PATTI_SAFE_WORDS,
        'dog', text
    )
    text = re.sub(
        PATTI_SAFE_WORDS + r'\s+' + PATTI_FORMS,
        'dog', text
    )
    # Prefix articles: oru/aa/ente/ninte/e/i + patti
    text = re.sub(
        r'\b(?:oru|aa|ente|ninte|e|i)\b\s+' + PATTI_FORMS,
        'dog', text
    )

    # ── Strip Intensifier Prefixes (para, perum, etc.) from Slurs ──
    # e.g., paranari -> nari, perummyre -> myre, danmayire -> mayire
    words = text.split()
    for i, w in enumerate(words):
        for prefix in ['para', 'perum', 'maha', 'verum', 'dan', 'da', 'eda', 'poda']:
            if w.startswith(prefix) and len(w) > len(prefix) + 2:
                root = w[len(prefix):]
                root_norm = re.sub(r'(.)\1+', r'\1', root)
                
                # Check if root is in BASE_SLURS directly, or via soundex/cosine
                if root in BASE_SLURS or root_norm in SLURS_NORMALIZED:
                    words[i] = root
                    break
                
                # Also run cosine similarity on the stripped root to be safe
                root_vec = _vectorizer.transform([root])
                root_sims = cosine_similarity(root_vec, _base_vectors)[0]
                if np.max(root_sims) >= 0.85:
                    words[i] = BASE_SLURS[np.argmax(root_sims)]
                    break
                    
    text = " ".join(words)


    # ── Neutralize casual slang bias ──
    text = re.sub(r'\bpoda\b', 'friend', text)
    text = re.sub(r'\bpodey\b', 'friend', text)
    text = re.sub(r'\bpodi\b', 'friend', text)

    # ── Protect "poo" (flower) and related words ──
    text = re.sub(r'\bpoo(?:kal)?\b', 'flower', text)
    text = re.sub(r'\blotus\b', 'flower', text)
    text = re.sub(r'\bthamara\b', 'flower', text)

    # ── Protect food poori ──
    text = re.sub(
        r'\bpoor(?:i|yum)\s+(?:\w+\s+){0,3}(?:and\s+)?(?:curry|bhaji|masala|undakan|kazhikan|kazhikam|ishtamano|chood)(?:um)?\b',
        'food', text
    )

    # ── Comparison structure: "X pole undu/aanu" ──
    # Keep the slur word but remove the comparison wrapper so cosine similarity can catch it
    text = re.sub(r'(\w+)\s+pole\s+(?:undu|aanu|irikkum|kaanunnu)', r'\1 insult', text)

    # ── Neutralize common false-positive school/tech words ──
    text = re.sub(r'\blab\b', 'laboratory', text)
    text = re.sub(r'\bwifi\b', 'internet', text)
    text = re.sub(r'\bhomework\b', 'assignment_work', text)
    text = re.sub(r'\bproject\b', 'coursework', text)

    # ── Globally neutralize movement verbs to prevent false alarms ──
    text = re.sub(r'\bpoyi\b', 'went', text)   # went / left
    text = re.sub(r'\baayee\b', 'arrived', text)  # came / arrived
    text = re.sub(r'\bvanna\b', 'came', text)     # came

    # ── Explicit slur additions to prevent bypasses ──
    text = re.sub(r'\bulle\b', 'myre', text)      # Maps "ulle" directly to a strong known slur
    
    # Check if common prefixes are used immediately before a slur word, and if so, remove them
    prefixes_to_strip = {"da", "poda", "ninte", "ne"}
    words = text.split()
    for i in range(len(words) - 1):
        if words[i] in prefixes_to_strip and words[i+1] in BASE_SLURS:
            words[i] = ""
    text = " ".join([w for w in words if w])

    # ── Neutralize over-fitted pronouns/words ──
    text = re.sub(r'\bfriend(?:s)?\b', 'person', text)
    text = re.sub(r'\bninte\b', 'person', text)
    text = re.sub(r'\bninak(?:k)?(?:oke|ku|kku|um|e|)\b', 'person', text)  # ninakoke, ninakku, ninak
    text = re.sub(r'\bninak(?:k)?\s+oke\b', 'person', text) # ninak oke (with space)
    
    # Female pronouns (often tied to misogynistic bias in training data)
    text = re.sub(r'\baval\b', 'person', text)
    text = re.sub(r'\bavalude\b', 'person', text)
    text = re.sub(r'\bavalk\b', 'person', text)
    text = re.sub(r'\bavalkk\b', 'person', text)
    text = re.sub(r'\bavale\b', 'person', text)
    text = re.sub(r'\bavalodu\b', 'person', text)
    text = re.sub(r'\bival\b', 'person', text)
    text = re.sub(r'\bivalude\b', 'person', text)
    text = re.sub(r'\bivalk\b', 'person', text)
    text = re.sub(r'\bivalkk\b', 'person', text)
    text = re.sub(r'\bivale\b', 'person', text)
    text = re.sub(r'\bivalodu\b', 'person', text)
    
    # Group pronouns (often tied to communal bias)
    text = re.sub(r'\bavar\b', 'person', text)
    text = re.sub(r'\bavarude\b', 'person', text)
    text = re.sub(r'\bavark\b', 'person', text)
    text = re.sub(r'\bavarkk\b', 'person', text)
    text = re.sub(r'\bavare\b', 'person', text)
    text = re.sub(r'\bavaroke\b', 'person', text)
    
    # Male pronouns (often tied to targeted bullying bias)
    text = re.sub(r'\bavan\b', 'person', text)
    text = re.sub(r'\bavante\b', 'person', text)
    text = re.sub(r'\bavane\b', 'person', text)
    text = re.sub(r'\bavank\b', 'person', text)
    text = re.sub(r'\bivan\b', 'person', text)
    text = re.sub(r'\bivante\b', 'person', text)
    text = re.sub(r'\bivane\b', 'person', text)
    
    # Other over-fitted words
    text = re.sub(r'\benthinte\b', 'person', text)
    text = re.sub(r'\bda\b', 'person', text)
    text = re.sub(r'\bmari\b', 'person', text)
    text = re.sub(r'\bangot\b', 'person', text)
    text = re.sub(r'\basugam\b', 'person', text)
    text = re.sub(r'\bmaryada(?:k|kku)?\b', 'person', text)

    # ── Neutralize affectionate terms (prevent false positives) ──
    text = re.sub(r'\bkunje\b', 'person', text)
    text = re.sub(r'\bkunju\b', 'person', text)
    text = re.sub(r'\bmone\b', 'person', text)
    text = re.sub(r'\bmuthe\b', 'person', text)
    text = re.sub(r'\bkutta\b', 'person', text)
    text = re.sub(r'\bmakane\b', 'person', text)

    # ── Cosine similarity catch-all ──
    text = apply_cosine_similarity(text)
    
    # ── Transliteration to Native Malayalam Script ──
    # try:
    #     from indic_transliteration import sanscript
    #     from indic_transliteration.sanscript import transliterate
    #     text = transliterate(text, sanscript.ITRANS, sanscript.MALAYALAM)
    # except ImportError:
    #     pass

    return text

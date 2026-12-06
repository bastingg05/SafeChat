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
    "polayadi", "polayadimwone", "naye", "maramakri", "mayir", "mayire", "mayre", "mayree", "mayru", "mayren",
    "poor", "koothi", "funda", "funde", "funfde", "punde", "pundee", "pary", "kaziveri", "andikkannan", "moron",
    "tholikettu", "pooran", "poorri", "myren", "myru", "shavame", "kundan", "kundimala", "thendikku",
    "pari", "pati", "pooriyum", "pooo", "koona", "koone", "koonee", "koonan",
    "തെണ്ടി", "മൈര്", "പൂറി", "തായോളി", "കുണ്ടൻ", "പന്നി",
    "നാറി", "വെടി", "കഴുവേറി", "തെമ്മാടി", "പട്ടി", "കഴുത", "വാണം"
]

SAFE_EXCEPTIONS = {
    "kashuvandi", "cashew", "apple", "pooryum", "michar", "mixture", "mixer",
    "mirai", "mira",
    "marakk", "marakku", "marakke", "marakka", "marakkam", "marakkaam", 
    "marakkaan", "marakkan", "marannu", "maranno", "marakkalle", "marakkale",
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
    "myr": "മൈര്", "myre": "മൈര്", "myree": "മൈര്", "mayir": "മൈര്", "mayire": "മൈര്", "mayre": "മൈര്", "mayree": "മൈര്", "mayren": "മൈര്", "mayru": "മൈര്", "myren": "മൈര്", "myru": "മൈര്",
    "thendi": "തെണ്ടി", "thendikku": "തെണ്ടി", "mythandi": "തെണ്ടി",
    "poori": "പൂറി", "poor": "പൂറി", "pooran": "പൂറി", "poorri": "പൂറി", "pari": "പൂറി", "pooriyum": "പൂറി", "pooo": "പൂറി",
    "thayoli": "തായോളി", "tholikettu": "തായോളി",
    "punda": "പൂറി", "pundi": "പൂറി", "funda": "പൂറി", "funde": "പൂറി",
    "kundan": "കുണ്ടൻ", "kunna": "കുണ്ടൻ", "kundi": "കുണ്ടൻ", "kundimala": "കുണ്ടൻ", "andi": "കുണ്ടൻ", "andikkannan": "കുണ്ടൻ", "koona": "കുണ്ടൻ", "koone": "കുണ്ടൻ", "koonee": "കുണ്ടൻ", "koonan": "കുണ്ടൻ",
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
    text = re.sub(r'\bparanj(?:u|ath|atha)?\b', 'said', text)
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
    text = re.sub(r'\benth(?:a|u|aa|ee|in|elum)?\b', 'what', text)  # enthelum = anything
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

    # Place / location words
    text = re.sub(r'\bveetil\b', 'at_home', text)           # at home
    text = re.sub(r'\bveetile\b', 'at_home', text)
    text = re.sub(r'\bnaduvil\b', 'among', text)            # among / in the middle of

    # ── vazha / vazhe / vazhee — context-aware ──
    # "vazha"        = banana (fruit/plant) by default (always safe)
    #                  BUT an insult (good-for-nothing/idiot) when paired with hostile words
    # "vazhe/vazhee" = way/path — NEUTRAL by default
    #                  but a HOSTILE DISMISSAL when paired with aggressive words
    VAZHE_AGGRESSIVE_PREV = {'da', 'poda', 'podi', 'nee', 'edi', 'eda', 'get_out_of_the_way', 'person', 'oru', 'avan', 'ivan'}
    VAZHE_AGGRESSIVE_NEXT = {'po', 'poda', 'podi', 'get_out', 'aanu', 'aane', 'is', 'pole'}
    _vazhe_words = text.split()
    for _vi, _vw in enumerate(_vazhe_words):
        if re.fullmatch(r'vazhe{1,2}(?:kku|y)?', _vw):  # matches vazhe, vazhee, vazhekku, vazhey
            _prev_w = _vazhe_words[_vi - 1] if _vi > 0 else ''
            _next_w = _vazhe_words[_vi + 1] if _vi < len(_vazhe_words) - 1 else ''
            if _prev_w in VAZHE_AGGRESSIVE_PREV or _next_w in VAZHE_AGGRESSIVE_NEXT:
                _vazhe_words[_vi] = 'hostile_dismissal'
            else:
                _vazhe_words[_vi] = 'path'   # neutral — just a road/way reference
        elif re.fullmatch(r'vazha(?:kal|kku|ye|yku)?', _vw):  # vazha, vazhakal etc.
            _prev_w = _vazhe_words[_vi - 1] if _vi > 0 else ''
            _next_w = _vazhe_words[_vi + 1] if _vi < len(_vazhe_words) - 1 else ''
            if _prev_w in VAZHE_AGGRESSIVE_PREV or _next_w in VAZHE_AGGRESSIVE_NEXT:
                _vazhe_words[_vi] = 'hostile_dismissal'
            else:
                _vazhe_words[_vi] = 'banana'     # 🍌 safe fruit/plant
    text = ' '.join(_vazhe_words)


    # Value / worth words (key for dismissal insults like "ninak vila undo")
    text = re.sub(r'\bvila(?:yund|yilla|yundo)?\b', 'worth', text)  # value/worth
    text = re.sub(r'\billa(?:tt)?\b', 'none', text)                 # none / doesn't exist
    text = re.sub(r'\billatha\b', 'worthless', text)
    text = re.sub(r'\billathavan\b', 'worthless_person', text)
    text = re.sub(r'\billathon\b', 'worthless_person', text)

    # Existence verbs ("undo" = "is there?", "und" = "there is", "ille" = "isn't it")
    text = re.sub(r'\bund(?:o|u)?\b', 'exists', text)
    text = re.sub(r'\bille?\b', 'is_not', text)
    text = re.sub(r'\baanu\b', 'is', text)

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
    # ── patti — context-aware (3 meanings) ──
    # 1. "about"      → patti used as "regarding"  (nine patti paranjath = said about you)
    # 2. "dog_animal" → neutral animal reference   (oru patti avide und, cute patti)
    # 3. "dog_slur"   → directed insult at a person (nee oru patti aanu, patti pole)
    _PATTI_RE    = re.compile(r'^patti+(?:ne|kku|ye|kal|ude|yude|yku|yanu|kutti.*)?$')
    _PATTI_ABOUT = {
        # Manglish originals (in case the verb translation hasn't fired yet)
        'paranjath','paranju','parayuva','chothichu','chothichath',
        'samsarichath','samsarichu','arinjath','arinju','parayunnath',
        # English translations (paranju→said, parayuva→say, arinjath→knew, etc.)
        'said','say','told','heard','knew','asked','discussed','mentioned'
    }
    _PATTI_ANIMAL_NEXT = {
        'avide','ividde','athu','ithu','und','undu','kidappund','kidakkunnu',
        'vannu','poyi','odum','nottu','kanikunee','kanikune','kanikkam',
        'kanikkan','cute','kollila','kollam','sadanam','vishyam','pwoli',
        'ahn','aan','valare','nalathanu','nallathanu','kand','kanda','kandal',
        'ene','enne','njan','nokunila','nokunilla','nokunath','istamila','istamalla'
    }
    _PATTI_ANIMAL_PREV = {'oru','aa','that','ente','e','i','cute'}
    _PATTI_SLUR_PREV   = {'person','nee','ivan','avan','aval','ival','da','poda','edi','eda'}
    _PATTI_SLUR_NEXT   = {'aanu','is','pole','thanne','mathram','alle','ano','nee'}

    # Puppy words (pattikutti, patti kunju) are a pet, not an insult.
    # Object / possessive forms (pattine, pattiye, pattikku, pattiyude ...) talk ABOUT a dog
    # ("da pattine kootil ninnu mattamo" = hey, can you move the dog out of the cage);
    # calling someone a dog uses the bare word (da patti, nee oru patti aanu) or -yanu / -kal.
    # Those forms are an insult only in a comparison ("pattiye pole" = like a dog).
    _PATTI_PUPPY  = re.compile(r'^patti+(?:kutti|kunj|kuti)')
    _PATTI_OBJECT = re.compile(r'^patti+(?:ne|ye|kku|ude|yude|yku)$')
    _PATTI_LIKE   = {'pole', 'mathiri', 'polulla', 'polathe'}

    _pt_words = text.split()
    for _pi, _pw in enumerate(_pt_words):
        if not _PATTI_RE.match(_pw):
            continue
        _prev_p = _pt_words[_pi - 1] if _pi > 0 else ''
        _next_p = _pt_words[_pi + 1] if _pi < len(_pt_words) - 1 else ''
        if _PATTI_PUPPY.match(_pw) or re.match(r'^(?:kutti|kuti|kunj)', _next_p):
            _pt_words[_pi] = 'dog_animal'
        elif _PATTI_OBJECT.match(_pw):
            _pt_words[_pi] = 'dog_slur' if _next_p in _PATTI_LIKE else 'dog_animal'
        elif _prev_p in _PATTI_ABOUT or _next_p in _PATTI_ABOUT:
            _pt_words[_pi] = 'about'
        elif _prev_p in _PATTI_SLUR_PREV or _next_p in _PATTI_SLUR_NEXT:
            _pt_words[_pi] = 'dog_slur'
        elif _prev_p in _PATTI_ANIMAL_PREV or _next_p in _PATTI_ANIMAL_NEXT:
            _pt_words[_pi] = 'dog_animal'
        else:
            _pt_words[_pi] = 'dog_animal'  # default safe
    text = ' '.join(_pt_words)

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
    # "mone" is affectionate ("son/dear") but is also used as an intensifier after slurs
    # e.g. "thayoli mone", "polayadimwone". Only neutralize when NOT preceded by a slur.
    _BASE_SLURS_SET = set(BASE_SLURS)
    _words_mone = text.split()
    for _i, _w in enumerate(_words_mone):
        if _w == 'mone':
            _prev = _words_mone[_i - 1] if _i > 0 else ''
            if _prev not in _BASE_SLURS_SET:
                _words_mone[_i] = 'person'
    text = ' '.join(_words_mone)
    text = re.sub(r'\bmuthe\b', 'person', text)
    text = re.sub(r'\bkutta\b', 'person', text)
    text = re.sub(r'\bmakane\b', 'person', text)

    # ── Phrase-level: contextual dismissal insults ──
    # "do you have any worth at home?" — ninak veetil enthelum vila undo
    # All pronouns are already 'person' at this point; vila→worth, veetil→at_home, undo→exists.
    text = re.sub(
        r'\bperson\b\s+at_home\s+(?:what|oru|\w+)\s+worth\s+exists',
        'you_are_worthless_insult',
        text
    )
    text = re.sub(
        r'\bperson\b\s+(?:anywhere|\w+il)\s+(?:what|oru|\w+)?\s*worth\s+exists',
        'you_are_worthless_insult',
        text
    )
    # "get out of my way, you have no worth" — vazhee ninak vila illa
    text = re.sub(
        r'hostile_dismissal\s+\w+\s+worth\s+(?:is_not|none|worthless)',
        'dismissal_worthless_insult',
        text
    )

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

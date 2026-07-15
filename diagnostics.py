"""
diagnostics.py

This module handles rule-based phonetic and spelling analysis to compare a user's 
transcribed English text with Malayalam-influenced English pronunciation traits 
for SpeakClear.in.
"""

import re
import difflib

# Clean string helper: lowercase and strip common punctuation
def clean_word(word: str) -> str:
    return re.sub(r"[^\w'-]", "", word.lower())

def align_words(target_text: str, user_text: str):
    """
    Align target text words with user transcribed words using SequenceMatcher.
    Returns list of tuples: (target_word_info, user_word_info, is_matched)
    """
    target_words = [clean_word(w) for w in target_text.split() if clean_word(w)]
    user_words = [clean_word(w) for w in user_text.split() if clean_word(w)]
    
    matcher = difflib.SequenceMatcher(None, target_words, user_words)
    alignment = []
    
    # Track the exact mapped alignment
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            for idx in range(i2 - i1):
                alignment.append({
                    "target_idx": i1 + idx,
                    "target_word": target_words[i1 + idx],
                    "user_idx": j1 + idx,
                    "user_word": user_words[j1 + idx],
                    "status": "match"
                })
        elif tag == 'replace':
            # Cross-pair replacement words as mismatches
            for idx in range(max(i2 - i1, j2 - j1)):
                t_idx = i1 + idx if i1 + idx < i2 else None
                u_idx = j1 + idx if j1 + idx < j2 else None
                alignment.append({
                    "target_idx": t_idx,
                    "target_word": target_words[t_idx] if t_idx is not None else None,
                    "user_idx": u_idx,
                    "user_word": user_words[u_idx] if u_idx is not None else None,
                    "status": "replace"
                })
        elif tag == 'delete':
            # Words missing in user speech
            for idx in range(i2 - i1):
                alignment.append({
                    "target_idx": i1 + idx,
                    "target_word": target_words[i1 + idx],
                    "user_idx": None,
                    "user_word": None,
                    "status": "delete"
                })
        elif tag == 'insert':
            # Extra words inserted by user
            for idx in range(j2 - j1):
                alignment.append({
                    "target_idx": None,
                    "target_word": None,
                    "user_idx": j1 + idx,
                    "user_word": user_words[j1 + idx],
                    "status": "insert"
                })
    return alignment, target_words, user_words

def detect_vowel_epenthesis(user_text: str, target_text: str) -> list:
    """
    Scans for vowel epenthesis (adding 'uh', 'a', 'u', 'o' etc.) at the end 
    of words that should end in a stop/plosive consonant (p, t, k, b, d, g).
    """
    alignment, target_words, user_words = align_words(target_text, user_text)
    deviations = []
    
    stop_consonants = ('p', 't', 'k', 'b', 'd', 'g')
    vowel_suffixes = ('uh', 'u', 'a', 'o', 'eh')
    
    for i, align in enumerate(alignment):
        t_word = align["target_word"]
        u_word = align["user_word"]
        
        if not t_word:
            continue
            
        # Target word ends in a stop consonant
        if t_word.endswith(stop_consonants):
            epenthesis_detected = False
            details = {}
            
            # Case 1: Trailing vowel appended directly inside the transcribed word
            # e.g., target "job" -> user "jobuh", "joba", "jobu"
            if u_word and u_word.startswith(t_word) and len(u_word) > len(t_word):
                suffix = u_word[len(t_word):]
                # Strip hyphens/punctuation
                suffix = re.sub(r"[^\w]", "", suffix)
                if suffix in vowel_suffixes or suffix.startswith(('uh', 'ah')):
                    epenthesis_detected = True
                    details = {
                        "word": t_word,
                        "spoken": u_word,
                        "type": "epenthesis",
                        "pattern": f"Appended trailing vowel '{suffix}' to word '{t_word}'",
                        "target_index": align["target_idx"]
                    }
            
            # Case 2: User word matches, but next word is an inserted filler vowel
            # e.g., target "job" -> user "job uh" or "job a"
            if not epenthesis_detected and u_word == t_word and i + 1 < len(alignment):
                next_align = alignment[i + 1]
                # If next word is an insertion (no target word mapped)
                if next_align["target_word"] is None and next_align["user_word"]:
                    next_u = next_align["user_word"]
                    if next_u in vowel_suffixes or next_u in ["ah", "a", "uh-huh"]:
                        epenthesis_detected = True
                        details = {
                            "word": t_word,
                            "spoken": f"{u_word} {next_u}",
                            "type": "epenthesis",
                            "pattern": f"Inserted extra trailing sound '{next_u}' after word '{t_word}'",
                            "target_index": align["target_idx"]
                        }
            
            # Case 3: Target word is mapped to a hyphenated version
            # e.g., "job-uh"
            if not epenthesis_detected and u_word and "-" in u_word:
                parts = u_word.split("-")
                if parts[0] == t_word and parts[-1] in vowel_suffixes:
                    epenthesis_detected = True
                    details = {
                        "word": t_word,
                        "spoken": u_word,
                        "type": "epenthesis",
                        "pattern": f"Spelled with trailing epenthesis: '{u_word}'",
                        "target_index": align["target_idx"]
                    }
                    
            if epenthesis_detected:
                deviations.append(details)
                
    return deviations

def detect_vw_confusion(user_text: str, target_text: str) -> list:
    """
    Scans target words starting with 'W' or 'V' (or containing them) 
    and checks if the user swapped them (e.g. 'vitals' -> 'witals', 'went' -> 'vent').
    """
    alignment, _, _ = align_words(target_text, user_text)
    deviations = []
    
    for align in alignment:
        t_word = align["target_word"]
        u_word = align["user_word"]
        
        if not t_word or not u_word:
            continue
            
        swap_detected = False
        pattern_desc = ""
        
        # Check start-letter swaps
        if t_word.startswith('v') and u_word.startswith('w'):
            swap_detected = True
            pattern_desc = f"Pronounced 'V' sound as 'W' (target: '{t_word}', spoken: '{u_word}')"
        elif t_word.startswith('w') and u_word.startswith('v'):
            swap_detected = True
            pattern_desc = f"Pronounced 'W' sound as 'V' (target: '{t_word}', spoken: '{u_word}')"
            
        # Check sub-character replacement if lengths are close and they swap
        if not swap_detected and abs(len(t_word) - len(u_word)) <= 1:
            # Check if replacing v->w or w->v makes them match
            t_swapped_v_w = t_word.replace('v', 'w')
            t_swapped_w_v = t_word.replace('w', 'v')
            
            if t_swapped_v_w == u_word and 'v' in t_word:
                swap_detected = True
                pattern_desc = f"Swapped 'v' for 'w' in word '{t_word}' -> '{u_word}'"
            elif t_swapped_w_v == u_word and 'w' in t_word:
                swap_detected = True
                pattern_desc = f"Swapped 'w' for 'v' in word '{t_word}' -> '{u_word}'"
                
        if swap_detected:
            deviations.append({
                "word": t_word,
                "spoken": u_word,
                "type": "vw_swap",
                "pattern": pattern_desc,
                "target_index": align["target_idx"]
            })
            
    return deviations

def detect_retroflex_consonants(user_text: str, target_text: str, word_probabilities: dict = None) -> list:
    """
    Analyze words containing 't' or 'd'.
    If Whisper's transcription probability for target alveolar words is low 
    but the context matches (the word is recognized), flag it as potential retroflexion (ഠ/ഡ).
    """
    alignment, _, _ = align_words(target_text, user_text)
    deviations = []
    
    # Default threshold for low confidence in speech-to-text
    CONFIDENCE_THRESHOLD = 0.85
    
    for align in alignment:
        t_word = align["target_word"]
        u_word = align["user_word"]
        
        if not t_word or not u_word:
            continue
            
        # Check if the word contains 't' or 'd'
        if 't' in t_word or 'd' in t_word:
            # Check if it aligns (context matches, meaning they said the right word or close to it)
            ratio = difflib.SequenceMatcher(None, t_word, u_word).ratio()
            
            if ratio >= 0.75:
                # Retrieve probability for this user word
                prob = None
                if word_probabilities:
                    # Look up by user index
                    prob = word_probabilities.get(align["user_idx"])
                
                # If probability is below the threshold, flag potential retroflexion
                if prob is not None and prob < CONFIDENCE_THRESHOLD:
                    deviations.append({
                        "word": t_word,
                        "spoken": u_word,
                        "type": "retroflexion",
                        "pattern": f"Alveolar stop ('t'/'d') in '{t_word}' pronounced with retroflex tongue (confidence: {prob:.2f})",
                        "target_index": align["target_idx"],
                        "confidence": prob
                    })
                    
    return deviations

def calculate_pacing_score(word_count: int, duration_seconds: float) -> dict:
    """
    Calculates Speaking Pace (WPM) and returns a pacing score.
    Ideal speaking pace is between 110 and 150 WPM.
    """
    if duration_seconds <= 0:
        return {"wpm": 0, "score": 0, "status": "No audio duration"}
        
    wpm = (word_count / duration_seconds) * 60
    
    # Optimal window: 110 to 150 WPM
    if 110 <= wpm <= 150:
        score = 100
        status = "Optimal"
    elif wpm < 110:
        # Linear decay down to 40 WPM (score 0)
        score = max(0.0, (wpm - 40) / (110 - 40) * 100)
        status = "Too slow"
    else:
        # Linear decay down to 220 WPM (score 0)
        score = max(0.0, (220 - wpm) / (220 - 150) * 100)
        status = "Too fast"
        
    return {
        "wpm": round(wpm, 1),
        "score": int(round(score)),
        "status": status
    }

# Mock Example demonstrating execution
if __name__ == "__main__":
    print("--- SpeakClear.in Linguistics Diagnostic Engine ---")
    
    # Mock Scenario: Practice Script
    target = "Wednesday vitals at the job including deploying database backups"
    
    user_spoken = "Vednesday witals at uh the joba including deploying database backups"
    
    # Mock Whisper word confidence probabilities
    mock_probs = {
        0: 0.98,  # Vednesday
        1: 0.99,  # witals
        2: 0.95,  # at
        3: 0.40,  # uh (filler)
        4: 0.99,  # the
        5: 0.97,  # joba
        6: 0.98,  # including
        7: 0.62,  # deploying (low confidence due to retroflexion)
        8: 0.55,  # database (low confidence due to retroflexion)
        9: 0.99,  # backups
    }
    
    print(f"\n[Practice Script]: {target}")
    print(f"[Transcribed Speech]: {user_spoken}")
    
    # 1. Epenthesis
    epenthesis_devs = detect_vowel_epenthesis(user_spoken, target)
    print("\n--- 1. Epenthesis Deviations ---")
    for d in epenthesis_devs:
        print(f"-> {d['pattern']} (Target: '{d['word']}', Spoken: '{d['spoken']}')")
        
    # 2. V/W Confusion
    vw_devs = detect_vw_confusion(user_spoken, target)
    print("\n--- 2. V/W Confusion ---")
    for d in vw_devs:
        print(f"-> {d['pattern']}")
        
    # 3. Retroflexion
    retro_devs = detect_retroflex_consonants(user_spoken, target, mock_probs)
    print("\n--- 3. Retroflexion ---")
    for d in retro_devs:
        print(f"-> {d['pattern']}")
        
    # 4. Pacing Score
    duration = 5.0  # 5 seconds for 10 words (120 WPM)
    pacing = calculate_pacing_score(len(user_spoken.split()), duration)
    print("\n--- 4. Speaking Pace ---")
    print(f"-> WPM: {pacing['wpm']} | Score: {pacing['score']}/100 | Status: {pacing['status']}")

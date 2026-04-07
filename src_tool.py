#!/usr/bin/env python3
"""
Text Quality & Authenticity Analyzer
Evaluates structural quality and authenticity markers in short texts (500-2400 words)
Focuses on patterns that make text feel genuine and engaging
"""

import re
import numpy as np
import math
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# ===== Heuristics Weights (easy to tune later) =====
WEIGHTS = {
    # Em-dash penalties
    'em_dash_base': 22,            # base penalty if any em-dash found
    'em_dash_density_mult': 2.5,   # add this * (em-dash density per 100 words)
    'em_dash_density_cap': 18,     # cap the density-driven add-on
    'em_dash_style_bonus': 8,      # extra penalty if no human-like dash patterns are present

    # Rhythm
    'rhythm_low': 10,
    'rhythm_mid': 5,

    # Transitions
    'transitions_mech': 10,
    'transitions_mid': 5,

    # Starters
    'starters_low': 7,
    'starters_mid': 3,

    # MTLD
    'mtld_low': 5,

    # Register stability
    'register_low': 5,

    # Hedging & intensifiers
    'hedge_high': 5,
    'intens_high': 5,

    # Polish / imperfections
    'polish_good': -3,  # natural errors reduce suspicion
    'polish_bad': 3,

    # Parentheticals
    'paren_high': 3,
}

STOPWORDS = set("""
a an the and but or nor so yet for of in on at by with from to into onto off over under above below
this that these those it its they them he she we you i me my your his her our their as than then
is am are was were be been being do does did have has had not no yes also just even very really
""".split())

CLAUSE_MARKERS = {"because","although","while","whereas","since","that","which","who","whom",
                  "whose","when","where","if","though","despite","unless","whereby","wherein"}
COORD_MARKERS  = {"and","but","or","nor","so","yet"}
GUIDE_OPENERS  = {"and then","after that","next,","so,","then,","in sum,","overall,","to conclude,"}
DIALOGUE_VERBS = {"said","asked","replied","whispered","shouted","told","noted","added","answered"}

# Abstract noun hints for AoA detection
ABSTRACT_NOUN_HINTS = {
    "freedom","justice","beauty","truth","power","identity","progress","order",
    "chaos","morality","reason","certainty","uncertainty","faith","hope",
    "knowledge","violence","technology","nature","society","culture",
    "emotion","memory","time","history","consciousness","meaning","purpose",
    "concept", "notion", "aspect", "element", "dimension", "framework",
    "perspective", "context", "essence", "principle", "value", "quality",
    "process", "structure", "pattern", "relationship", "connection",
    "complexity", "simplicity", "balance", "tension", "dynamic", "paradigm",
    "love","fear","guilt","shame","pride","dignity","grief","doubt","trust",
    "want", "need", "desire", "sorrow", "pride", "shame", "mercy",
    "promise", "threat", "honor", "cowardice", "silence", "absence",
    "forgiveness", "regret", "longing", "courage", "temper", "patience"
}

# Common "X of Y" phrases that are abstract but not AoA metaphors in practice
SKIP_OF_PHRASES = {
    "freedom of speech",
    "state of mind",
    "point of view",
    "fact of matter",
    "fact of the matter",
    "end of time",
    "matter of fact",
}

# ===================== Core Analysis Functions =====================

def detect_em_dash_presence(text: str) -> Dict[str, Any]:
    """
    Detect em-dash usage - strong indicator of AI or heavily edited text
    """
    em_dash_count = text.count('—')  # Unicode em-dash
    word_count = len(text.split())
    
    # Also check for human-typical dash patterns
    double_dash = len(re.findall(r'--', text))
    spaced_dash = len(re.findall(r'\s-\s', text))
    
    return {
        'em_dash_present': em_dash_count > 0,
        'em_dash_count': em_dash_count,
        'em_dash_density': (em_dash_count / word_count) * 100 if word_count > 0 else 0,
        'human_dash_patterns': double_dash + spaced_dash
    }

def analyze_sentence_rhythm(text: str) -> Dict[str, float]:
    """
    Measure sentence length variety - humans naturally vary, AI is often consistent
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 3:
        return {'rhythm_variety': 0.5, 'avg_sentence_length': 0, 'length_variance': 0, 'short_sentence_ratio': 0, 'long_sentence_ratio': 0}
    
    lengths = [len(s.split()) for s in sentences]
    
    # Calculate variance normalized by mean
    mean_length = np.mean(lengths)
    std_length = np.std(lengths)
    variance_coefficient = std_length / mean_length if mean_length > 0 else 0
    
    # Also track very short (<5 words) and very long (>30 words) sentences
    short_sentences = sum(1 for l in lengths if l < 5)
    long_sentences = sum(1 for l in lengths if l > 30)
    
    return {
        'rhythm_variety': variance_coefficient,
        'avg_sentence_length': mean_length,
        'length_variance': std_length,
        'short_sentence_ratio': short_sentences / len(sentences),
        'long_sentence_ratio': long_sentences / len(sentences)
    }

def analyze_transitions(text: str) -> Dict[str, float]:
    """
    Detect mechanical vs natural transitions between sentences
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 2:
        return {'mechanical_ratio': 0, 'natural_ratio': 0, 'transition_quality': 0.5}
    
    mechanical_transitions = [
        r'^(?:furthermore|moreover|additionally|consequently|therefore|thus)',
        r'^(?:however|nevertheless|nonetheless)',
        r'^(?:firstly|secondly|thirdly|finally)',
        r'^(?:in\s+conclusion|in\s+summary|overall)',
        r'^(?:for\s+example|for\s+instance)',
    ]
    
    natural_transitions = [
        r'^(?:but|and|so|then|well|now|yet)',
        r'^(?:the|a|an)\s',  # Article starts
        r'^[A-Z][a-z]+\s',  # Proper noun starts
        r'^(?:i|you|he|she|it|we|they)\s',  # Pronoun starts
    ]
    
    mechanical_count = 0
    natural_count = 0
    
    for sent in sentences[1:]:  # Skip first sentence
        sent_lower = sent.lower().strip()
        
        for pattern in mechanical_transitions:
            if re.match(pattern, sent_lower):
                mechanical_count += 1
                break
        else:
            for pattern in natural_transitions:
                if re.match(pattern, sent_lower):
                    natural_count += 1
                    break
    
    total = len(sentences) - 1
    mechanical_ratio = mechanical_count / total if total > 0 else 0
    natural_ratio = natural_count / total if total > 0 else 0
    
    # Quality score (more natural = better)
    transition_quality = natural_ratio / (mechanical_ratio + natural_ratio + 0.1)
    
    return {
        'mechanical_ratio': mechanical_ratio,
        'natural_ratio': natural_ratio,
        'transition_quality': transition_quality
    }

def analyze_starter_diversity(text: str) -> Dict[str, float]:
    """
    Measure variety in sentence beginnings
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 3:
        return {'starter_diversity': 0.5, 'repetitive_starters': []}
    
    # Extract first 2 words of each sentence
    starters = []
    starter_counts = Counter()
    
    for sent in sentences:
        words = sent.split()
        if words:
            starter = words[0].lower()
            if len(words) > 1:
                starter = f"{words[0].lower()} {words[1].lower()}"
            starters.append(starter)
            starter_counts[starter] += 1
    
    # Diversity score
    unique_starters = len(set(starters))
    diversity = unique_starters / len(starters) if starters else 0
    
    # Find most repetitive starters
    repetitive = [s for s, count in starter_counts.items() if count > 2]
    
    return {
        'starter_diversity': diversity,
        'repetitive_starters': repetitive[:3]  # Top 3 most repeated
    }

def calculate_mtld(text: str) -> float:
    """
    Measure of Textual Lexical Diversity - length-independent vocabulary richness
    """
    words = re.findall(r'\b\w+\b', text.lower())
    
    if len(words) < 50:
        return 0.0
    
    def mtld_forward(words_list, ttr_threshold=0.72):
        factors = 0.0
        factor_lengths = []
        start = 0
        
        for i in range(len(words_list)):
            segment = words_list[start:i+1]
            if len(segment) == 0:
                continue
                
            ttr = len(set(segment)) / len(segment)
            
            if ttr <= ttr_threshold and i < len(words_list) - 1:
                factors += 1
                factor_lengths.append(len(segment))
                start = i + 1
        
        # Partial factor for remaining words
        if start < len(words_list):
            segment = words_list[start:]
            if len(segment) > 0:
                ttr = len(set(segment)) / len(segment)
                factors += (1 - ttr) / (1 - ttr_threshold)
                factor_lengths.append(len(segment))
        
        if factors > 0:
            return sum(factor_lengths) / factors
        return 0.0
    
    # Calculate forward and backward, then average
    forward_mtld = mtld_forward(words)
    backward_mtld = mtld_forward(words[::-1])
    
    return (forward_mtld + backward_mtld) / 2 if forward_mtld and backward_mtld else 0.0

def analyze_register_stability(text: str) -> Dict[str, float]:
    """
    Check for consistency in formality level
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    formality_scores = []
    
    # Informal markers
    informal_markers = [
        r'\b(?:gonna|wanna|gotta|kinda|sorta|yeah|nope|yep)\b',
        r'\b(?:stuff|thing|guy|kid)\b',
        r"(?:can't|won't|didn't|doesn't|isn't|aren't)",  # Contractions
        r'\b(?:pretty|really|very|super)\s+\w+',  # Casual intensifiers
    ]
    
    # Formal markers
    formal_markers = [
        r'\b(?:therefore|furthermore|moreover|consequently|nevertheless)\b',
        r'\b(?:utilize|implement|demonstrate|facilitate|constitute)\b',
        r'\b(?:shall|whom|whereby|wherein|thereof)\b',
    ]
    
    for sent in sentences:
        sent_lower = sent.lower()
        informal_count = sum(1 for pattern in informal_markers 
                           if re.search(pattern, sent_lower))
        formal_count = sum(1 for pattern in formal_markers 
                         if re.search(pattern, sent_lower))
        
        # Score: -1 (informal) to +1 (formal)
        if informal_count + formal_count > 0:
            formality = (formal_count - informal_count) / (formal_count + informal_count)
            formality_scores.append(formality)
    
    if not formality_scores:
        return {'register_stability': 1.0, 'register_variance': 0.0}
    
    variance = np.std(formality_scores) if len(formality_scores) > 1 else 0
    stability = 1 - min(1, variance * 2)  # Convert variance to stability score
    
    return {
        'register_stability': stability,
        'register_variance': variance
    }

def analyze_hedge_intensity(text: str) -> Dict[str, float]:
    """
    Measure hedging language and intensifier usage
    """
    words = re.findall(r'\b\w+\b', text.lower())
    word_count = len(words)
    
    if word_count == 0:
        return {'hedge_density': 0, 'intensifier_density': 0}
    
    # Hedging words
    hedges = ['perhaps', 'maybe', 'possibly', 'probably', 'might', 
              'could', 'somewhat', 'fairly', 'rather', 'quite',
              'apparently', 'seemingly', 'arguably', 'presumably']
    
    # Intensifiers (often overused)
    intensifiers = ['very', 'really', 'extremely', 'absolutely', 
                   'totally', 'completely', 'utterly', 'highly',
                   'incredibly', 'amazingly', 'remarkably']
    
    hedge_count = sum(1 for w in words if w in hedges)
    intensifier_count = sum(1 for w in words if w in intensifiers)
    
    return {
        'hedge_density': (hedge_count / word_count) * 100,
        'intensifier_density': (intensifier_count / word_count) * 100
    }

def detect_polish_indicators(text: str) -> Dict[str, Any]:
    """
    Detect signs of natural imperfection vs over-polishing
    """
    # Natural errors/variations
    double_spaces = len(re.findall(r'  +', text))
    
    # Mixed dash styles (human pattern)
    has_double_dash = '--' in text
    has_spaced_dash = bool(re.search(r'\s-\s', text))
    has_em_dash = '—' in text
    mixed_dashes = sum([has_double_dash, has_spaced_dash, has_em_dash]) > 1
    
    # Sentence fragments (intentional or not)
    sentences = re.split(r'[.!?]+', text)
    fragments = sum(1 for s in sentences 
                   if s.strip() and len(s.split()) < 3)
    
    # Calculate polish score (lower = more natural)
    polish_score = 0
    if double_spaces == 0:
        polish_score += 1
    if not mixed_dashes and has_em_dash:
        polish_score += 2
    if fragments == 0:
        polish_score += 1
    
    return {
        'polish_score': polish_score,
        'has_natural_errors': double_spaces > 0 or mixed_dashes,
        'fragment_count': fragments
    }

def analyze_parenthetical_density(text: str) -> Dict[str, float]:
    """
    Measure parenthetical asides and interruptions
    """
    word_count = len(text.split())
    
    # Count parentheses
    paren_count = text.count('(')
    
    # Count paired dashes used parenthetically
    em_dash_pairs = len(re.findall(r'—[^—.!?]+—', text))
    en_dash_pairs = len(re.findall(r'–[^–.!?]+–', text))
    
    # Comma asides (harder to detect, approximate)
    comma_asides = len(re.findall(r',\s*(?:which|who|though|however)[^,]+,', text))
    
    total_parentheticals = paren_count + em_dash_pairs + en_dash_pairs + comma_asides
    density = (total_parentheticals / word_count) * 100 if word_count > 0 else 0
    
    return {
        'parenthetical_density': density,
        'parenthetical_count': total_parentheticals
    }

def count_syllables(word: str) -> int:
    w = re.sub(r'[^a-z]', '', word.lower())
    if not w:
      return 0
    # naive syllable heuristic
    vowels = re.findall(r'[aeiouy]+', w)
    syl = max(1, len(vowels))
    if w.endswith('e') and len(vowels) > 1:
        syl -= 1
    return max(1, syl)

def lexical_sophistication(words: List[str]) -> float:
    if not words: return 0.0
    content = [w for w in words if w not in STOPWORDS and re.search(r'[a-z]', w)]
    if not content: return 0.0
    long_tail = sum(1 for w in content if len(w) >= 8) / len(content)
    trisyl   = sum(1 for w in content if count_syllables(w) >= 3) / len(content)
    # Combine (weights tuned lightly)
    return min(1.0, 0.6*trisyl + 0.4*long_tail)

def content_complexity(words: List[str], text: str) -> float:
    # strip parentheticals and em-dash asides for a simpler structure estimate
    s = re.sub(r'\([^)]*\)', ' ', text)
    s = re.sub(r'—[^—]*—', ' ', s)
    tokens = [w for w in re.findall(r"[A-Za-z']+", s.lower())]
    if not tokens: return 0.0
    n = len(tokens)
    commas = s.count(',')
    semis  = s.count(';')
    # proxies
    clause_hits = sum(1 for w in tokens if w in CLAUSE_MARKERS)
    coord_hits  = sum(1 for w in tokens if w in COORD_MARKERS)
    # crude finite-verb proxy: ends/ed/es or common auxiliaries
    verb_hits = sum(1 for w in tokens if re.search(r'(ed|ing|es)$', w) or w in {"is","are","was","were","be","been","being","do","does","did","have","has","had","can","could","may","might","will","would","shall","should"})
    # normalize each component to ~0–1 and combine (higher = more complex)
    len_score   = min(1.0, n / 30)         # saturate around ~30 words
    punct_score = min(1.0, (commas + semis) / 2)
    clause_score= min(1.0, clause_hits / 2)
    coord_score = min(1.0, coord_hits / 2)
    verb_score  = min(1.0, verb_hits / 4)
    return max(0.0, min(1.0, 0.25*len_score + 0.25*clause_score + 0.2*coord_score + 0.15*punct_score + 0.15*verb_score))

def is_scaffold_sentence(sent: str, tokens: List[str]) -> bool:
    s = sent.strip().lower()
    
    # Skip very short fragments (list items, etc)
    if len(tokens) <= 2:
        return False
    
    # Weighted scaffold scoring instead of binary
    scaffold_score = 0.0
    
    if any(s.startswith(g) for g in GUIDE_OPENERS):
        scaffold_score += 0.9
    if any(v in tokens for v in DIALOGUE_VERBS) and ('"' in sent or "'" in sent):
        scaffold_score += 0.8
    if s.startswith(("i ", "he ", "she ", "they ", "we ")) and len(tokens) < 8:
        scaffold_score += 0.4  # Simple subject-verb sentences
    if re.match(r'^\d+\.', s):  # Numbered lists
        scaffold_score += 0.7
        
    return scaffold_score >= 0.5  # Threshold for "is scaffold"

def analyze_contextual_diversity(text: str, margin: float = 0.10, cil_threshold: float = 0.20) -> Dict[str, Any]:
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if not sentences:
        return {'inappropriate_diversity_rate': 0.0, 'details': []}
    offenders = []
    flagged = 0
    for idx, sent in enumerate(sentences):
        tokens = [w.lower() for w in re.findall(r"[A-Za-z']+", sent)]
        if not tokens: 
            continue
        lexS = lexical_sophistication(tokens)
        ccs  = content_complexity(tokens, sent)
        cil  = max(0.0, lexS - ccs - margin)
        scaffold = is_scaffold_sentence(sent, tokens)
        # flag only if it's a scaffold OR the gap is large
        flag = (scaffold and cil > 0) or (cil >= cil_threshold)
        if flag:
            flagged += 1
            offenders.append({
                'index': idx,
                'sentence': sent,
                'lexical_sophistication': round(lexS, 3),
                'content_complexity': round(ccs, 3),
                'cil': round(cil, 3),
                'reason': 'scaffold_mismatch' if scaffold else 'excess_gap'
            })
    return {
        'inappropriate_diversity_rate': flagged / len(sentences),
        'offender_examples': offenders
    }

# ------------------ NEW HELPERS ------------------

def _rankdata(vals: List[float]) -> np.ndarray:
    """
    Tie-aware ranks (average ranks for ties), like scipy.stats.rankdata(method='average').
    """
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    order = np.argsort(arr)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        # average rank for ties (1-based ranks)
        avg = 0.5 * (i + j) + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks

def _spearman_rho(x: List[float], y: List[float]) -> float:
    """
    Spearman correlation without scipy. Returns 0.0 if degenerate.
    """
    if len(x) != len(y) or len(x) < 3:
        return 0.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    # Pearson on ranks
    cx = rx - rx.mean()
    cy = ry - ry.mean()
    denom = np.sqrt((cx**2).sum()) * np.sqrt((cy**2).sum())
    if denom == 0:
        return 0.0
    return float((cx * cy).sum() / denom)

def _sentence_tokens(s: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z']+", s)]

def _contains_ngram(text_lc: str, phrases: List[str]) -> int:
    """
    Count occurrences of any multiword phrase (simple substring match, lowercase).
    """
    return sum(text_lc.count(p) for p in phrases)

def compute_lex_rhythm_coupling(text: str) -> Dict[str, Any]:
    """
    Per-sentence Lexical Sophistication vs sentence length coupling.
    Returns Spearman rho and counts.
    """
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if len(sentences) < 3:
        return {'rho': 0.0, 'n_sentences': len(sentences), 'lengths': [], 'lexS': []}
    lengths, lexS = [], []
    for s in sentences:
        toks = _sentence_tokens(s)
        lengths.append(len(toks))
        lexS.append(lexical_sophistication(toks))
    rho = _spearman_rho(lexS, lengths)
    return {'rho': rho, 'n_sentences': len(sentences), 'lengths': lengths, 'lexS': lexS}

def normalize(value: float, lo: float, hi: float) -> float:
    """Linear clamp to [0,1]."""
    if hi == lo: return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))

def analyze_abstract_metaphors(text: str):
    """Enhanced AoA detector with pattern extraction"""
    
    # Extended abstract nouns
    ABSTRACT_NOUN_HINTS_EXTENDED = ABSTRACT_NOUN_HINTS | {
        "want", "need", "desire", "sorrow", "pride", "shame", "mercy",
        "promise", "threat", "honor", "cowardice", "silence", "absence",
        "forgiveness", "regret", "longing", "courage", "temper", "patience",
        "grief", "dignity", "fate", "shadow", "storm", "weight"
    }
    
    sents = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if not sents:
        return {"abstract_density": 0.0, "abstract_metaphor_density": 0.0, "examples": []}

    # All your existing patterns
    pat_of = re.compile(r'\b([A-Za-z]+)\s+of\s+([A-Za-z]+)\b', re.I)
    pat_like = re.compile(r'\b(?:like|as)\b', re.I)
    pat_metaphor_verbs = re.compile(
        r'\b([A-Za-z]+)\s+(braided|woven|married|wrapped|bound|tied|laced|mixed|blended)\s+(to|with)\s+([A-Za-z]+)\b',
        re.I
    )
    
    # NEW: Physical verb + abstract noun pattern
    physical_verbs = r'(fold|folded|keep|keeps|hold|holds|carry|carries|wear|wears|wrap|wrapped|bind|bound|tie|tied|plant|planted|bury|buried|wash|washed|dress|dressed)'
    pat_physical_verb = re.compile(
        physical_verbs + r'\s+(?:\w+\s+){0,3}(' + '|'.join(ABSTRACT_NOUN_HINTS_EXTENDED) + r')\b', 
        re.I
    )

    total_abstract_tokens = 0
    weighted_pairs = 0.0
    found_examples = []

    for i, s in enumerate(sents):
        sl = s.lower()
        toks = [w.lower() for w in re.findall(r"[A-Za-z']+", sl)]
        abs_in_sent = sum(1 for w in toks if w in ABSTRACT_NOUN_HINTS_EXTENDED)
        total_abstract_tokens += abs_in_sent

        edge_weight = 1.5 if (i == 0 or i == len(sents) - 1) else 1.0

        # Pattern 1: "X of Y"
        for a, b in pat_of.findall(sl):
            phrase = f"{a} of {b}"
            if phrase not in SKIP_OF_PHRASES:
                if a in ABSTRACT_NOUN_HINTS_EXTENDED and b in ABSTRACT_NOUN_HINTS_EXTENDED:
                    weighted_pairs += 1.0 * edge_weight
                    found_examples.append(phrase)

        # Pattern 2: "A braided with B"
        for match in pat_metaphor_verbs.findall(sl):
            if match[0].lower() in ABSTRACT_NOUN_HINTS_EXTENDED and match[3].lower() in ABSTRACT_NOUN_HINTS_EXTENDED:
                weighted_pairs += 1.0 * edge_weight
                found_examples.append(f"{match[0]} {match[1]} {match[2]} {match[3]}")

        # NEW Pattern 3: Physical verbs with abstract nouns
        for match in pat_physical_verb.findall(sl):
            if isinstance(match, tuple) and len(match) >= 2:
                if match[1].lower() in ABSTRACT_NOUN_HINTS_EXTENDED:
                    weighted_pairs += 0.8 * edge_weight
                    # Extract a bit more context for the example
                    start = sl.find(match[0])
                    end = sl.find(match[1]) + len(match[1])
                    found_examples.append(sl[start:end])

        # Pattern 4: Two abstracts in close proximity (looser)
        if abs_in_sent >= 2 and pat_like.search(sl):
            weighted_pairs += 0.75 * edge_weight

    total_words = max(1, len(re.findall(r'\b\w+\b', text)))
    
    return {
        "abstract_density": total_abstract_tokens / total_words,
        "abstract_metaphor_density": weighted_pairs / max(1, len(sents)),
        "examples": list(set(found_examples))[:5]  # Unique examples, max 5
    }

def compute_concreteness_from_aoa(text: str) -> float:
    """
    Softer, capped penalty with a floor so texts can't be "0 concrete."
    """
    aoa = analyze_abstract_metaphors(text)

    # Cap metaphor influence at 0.3; cap raw abstractness at 0.2
    metaphor_penalty = min(0.3, aoa["abstract_metaphor_density"] * 2.0)
    abstract_penalty = min(0.2, aoa["abstract_density"] * 10.0)

    penalty = metaphor_penalty + abstract_penalty
    return max(0.3, 1.0 - penalty)  # keep a reasonable lower bound

# --- Voice consistency (perspective + emotion/opinion presence)
def compute_voice_consistency(features: Dict, text: str) -> float:
    """
    Voice = consistent, felt narrator + stance.
    Revised to:
      - treat mixed 1st/3rd as OK (2nd-person heavy vs 1st-person heavy is what hurts),
      - count multiword stance phrases,
      - use a broader evaluative lexicon,
      - add a small rhetorical-question bonus.
    Returns [0,1].
    """
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    text_lc = text.lower()
    n_words = max(1, len(re.findall(r"[a-z']+", text_lc)))

    # ---- 1) Perspective consistency (0.4) ----
    first_sent  = sum(bool(re.search(r'\b(i|me|my|mine|we|our|ours)\b', s, re.I)) for s in sentences)
    second_sent = sum(bool(re.search(r'\byou(r|’re|re)?\b', s, re.I)) for s in sentences)

    if first_sent >= max(1, 3*second_sent) or second_sent >= max(1, 3*first_sent):
        perspective_score = 1.0
    else:
        perspective_score = 0.7  # essays often mix narration & exposition

    # ---- 2) Evaluative / affect presence (0.3) ----
    emotional_words = set((
        'love','hate','fear','hope','angry','happy','sad','terrible','wonderful','awful','beautiful',
        # evaluatives suited to argumentative prose
        'absurd','trivial','triviality','vital','grave','urgent','glamorous','tasteless','shocking',
        'disturbing','alarming','remarkable','notable','elegant','crude','banal','cynical','hopeful',
        'bleak','perilous','important','significant','misleading','harmful','problematic','compelling',
        'profound','incoherent','coherent','shallow','generous','mean','pernicious'
    ))
    emo_count = sum(1 for w in re.findall(r"[a-z']+", text_lc) if w in emotional_words)
    emotional_component = min(1.0, (emo_count / n_words) * 20)

    # ---- 3) Opinion / stance markers (0.3) ----
    opinion_unigrams = set((
        'think','believe','feel','reckon','suppose','argue','contend','claim','suggest','propose',
        'maintain','assert','conclude','infer','estimate','judge','posit','insist','deem','seems','appears'
    ))
    uni_count = sum(1 for w in re.findall(r"[a-z']+", text_lc) if w in opinion_unigrams)

    opinion_phrases = [
        'i argue','i contend','i maintain','i suggest','i propose','i claim','i will argue','i will show',
        'we argue','we contend','we maintain','we suggest','we propose','we claim','we will argue','we find',
        'it seems','it appears','the argument is','this suggests','i take it that','i take the view',
        'my view is','in my view','i would argue','i would suggest'
    ]
    phrase_count = _contains_ngram(text_lc, opinion_phrases)

    opinion_component = min(1.0, ((uni_count + phrase_count) / n_words) * 30)

    # ---- 4) Rhetorical question bonus (light, capped at 0.1) ----
    rq_bonus = min(0.1, text.count('?') / max(1, len(sentences)))

    # Combine
    voice = 0.4*perspective_score + 0.3*emotional_component + 0.3*opinion_component + rq_bonus
    return max(0.0, min(1.0, voice))

def explain_natural_imperfections(features: Dict, text: str) -> List[str]:
    """
    Generate human-readable explanations of natural imperfections
    """
    explanations = []
    
    if features['polish']['fragment_count'] > 0:
        explanations.append("sentence fragments")
    
    if '--' in text:
        explanations.append("double hyphens (--)") 
    
    if bool(re.search(r'\s-\s', text)):
        explanations.append("spaced hyphens ( - )")
    
    double_spaces = len(re.findall(r'  +', text))
    if double_spaces > 0:
        explanations.append(f"{double_spaces} double-space(s)")
    
    # Check for informal contractions
    informal_contractions = len(re.findall(r"\b(gonna|wanna|gotta|shouldn't've|wouldn't've)\b", text))
    if informal_contractions > 0:
        explanations.append("informal contractions")
    
    # Check for starting sentences with conjunctions
    conj_starts = len(re.findall(r'(?:^|\. )(And|But|Or|So) ', text))
    if conj_starts > 2:
        explanations.append("sentences starting with And/But/So")
    
    return explanations

# ===================== Scoring and Classification =====================

def calculate_authenticity_score(features: Dict[str, Any], text: str) -> Dict[str, Any]:
    """
    Calculate overall authenticity score based on all features.
    Now accepts text parameter for natural imperfection analysis.
    """
    suspicion_score = 0  # Points toward AI/inauthenticity
    evidence_positive: List[str] = []
    evidence_negative: List[str] = []

    # ---------- 1) Em-dash presence ----------
    em = features['em_dash']
    if em['em_dash_present']:
        base = WEIGHTS['em_dash_base']
        density_add = min(WEIGHTS['em_dash_density_mult'] * em['em_dash_density'],
                          WEIGHTS['em_dash_density_cap'])
        style_bonus = WEIGHTS['em_dash_style_bonus'] if em['human_dash_patterns'] == 0 else 0
        em_penalty = base + density_add + style_bonus
        suspicion_score += em_penalty
        detail = f"Em-dash present (count={em['em_dash_count']}, density={em['em_dash_density']:.2f}/100w)"
        if style_bonus:
            detail += "; no human-like dash patterns"
        evidence_negative.append(detail)
    elif em['human_dash_patterns'] > 0:
        evidence_positive.append("Uses natural dash patterns ('--' / ' - ')")

    # ---------- 2) Sentence rhythm ----------
    rhythm = features['rhythm']['rhythm_variety']
    if rhythm < 0.3:
        suspicion_score += WEIGHTS['rhythm_low']
        evidence_negative.append("Unnaturally consistent sentence lengths")
    elif rhythm > 0.6:
        evidence_positive.append("Natural sentence variety")
    else:
        suspicion_score += WEIGHTS['rhythm_mid']

    # ---------- 3) Transitions ----------
    trans = features['transitions']
    if trans['mechanical_ratio'] > 0.3:
        suspicion_score += WEIGHTS['transitions_mech']
        evidence_negative.append(f"Formulaic transitions ({trans['mechanical_ratio']:.1%})")
    elif trans['transition_quality'] > 0.7:
        evidence_positive.append("Natural transitions")
    else:
        suspicion_score += WEIGHTS['transitions_mid']

    # ---------- 4) Starter diversity ----------
    starters = features['starters']['starter_diversity']
    if starters < 0.5:
        suspicion_score += WEIGHTS['starters_low']
        evidence_negative.append("Repetitive sentence openings")
    elif starters > 0.7:
        evidence_positive.append("Varied sentence openings")
    else:
        suspicion_score += WEIGHTS['starters_mid']

    # ---------- 5) MTLD ----------
    mtld = features['mtld']
    if mtld < 40:
        suspicion_score += WEIGHTS['mtld_low']
        evidence_negative.append("Limited vocabulary diversity")
    elif mtld > 80:
        evidence_positive.append("Rich vocabulary")

    # ---------- 6) Register stability ----------
    if features['register']['register_stability'] < 0.6:
        suspicion_score += WEIGHTS['register_low']
        evidence_negative.append("Inconsistent tone/register")
    elif features['register']['register_stability'] > 0.8:
        evidence_positive.append("Consistent tone throughout")

    # ---------- 7) Hedging ----------
    if features['hedging']['hedge_density'] > 3:
        suspicion_score += WEIGHTS['hedge_high']
        evidence_negative.append("Excessive hedging reduces conviction")

    # ---------- 8) Intensifiers ----------
    if features['hedging']['intensifier_density'] > 2:
        suspicion_score += WEIGHTS['intens_high']
        evidence_negative.append("Overuses intensifiers")

    # ---------- 9) Polish indicators ----------
    if features['polish']['has_natural_errors']:
        suspicion_score += WEIGHTS['polish_good']  # negative weight reduces suspicion
        # Get specific examples of natural imperfections
        imperfection_examples = explain_natural_imperfections(features, text)
        if imperfection_examples:
            evidence_positive.append(f"Natural imperfections: {', '.join(imperfection_examples[:2])}")
    elif features['polish']['polish_score'] > 3:
        suspicion_score += WEIGHTS['polish_bad']
        evidence_negative.append("Suspiciously polished")

    # ---------- 10) Parenthetical density ----------
    if features['parentheticals']['parenthetical_density'] > 3:
        suspicion_score += WEIGHTS['paren_high']
        evidence_negative.append("Excessive parenthetical asides")

    # ---------- 11) Context-inappropriate diversity (CIL) ----------
    cil = features['context']['inappropriate_diversity_rate']
    if cil > 0.25:
        suspicion_score += 12
        evidence_negative.append(f"Inflated diction on simple scaffolds (CIL={cil:.2f})")
    elif cil > 0.15:
        suspicion_score += 8
        evidence_negative.append(f"Some context-inappropriate diversity (CIL={cil:.2f})")
    elif cil <= 0.05 and features['rhythm']['rhythm_variety'] >= 0.5:
        # small authenticity bonus when diction fits roles and rhythm is healthy
        suspicion_score = max(0, suspicion_score - 4)
        evidence_positive.append("Diction fits sentence roles")

    # ---------- Final score & class ----------
    suspicion_score = max(0, min(100, suspicion_score))
    authenticity_score = 100 - suspicion_score

    if authenticity_score >= 70:
        classification = "Highly Authentic"
        confidence = 0.8
    elif authenticity_score >= 50:
        classification = "Moderately Authentic"
        confidence = 0.6
    elif authenticity_score >= 30:
        classification = "Questionable Authenticity"
        confidence = 0.6
    else:
        classification = "Low Authenticity"
        confidence = 0.8

    return {
        'score': authenticity_score,
        'classification': classification,
        'confidence': confidence,
        'evidence_positive': evidence_positive[:3],
        'evidence_negative': evidence_negative[:3]
    }

# ===================== Main Analysis Function =====================

def analyze_text_quality(text: str) -> Dict[str, Any]:
    """
    Comprehensive text quality and authenticity analysis
    """
    if not text or not text.strip():
        return {'error': 'No text provided'}
    
    word_count = len(text.split())
    
    # Check text length
    if word_count < 100:
        return {'error': f'Text too short ({word_count} words). Minimum 100 words required.'}
    
    if word_count < 500:
        length_warning = f"Text is short ({word_count} words). Results may be less reliable."
    elif word_count > 2400:
        length_warning = f"Text is long ({word_count} words). Optimized for 500-2400 words."
    else:
        length_warning = None
    

    # Run all analyses
    features = {
        'em_dash': detect_em_dash_presence(text),
        'rhythm': analyze_sentence_rhythm(text),
        'transitions': analyze_transitions(text),
        'starters': analyze_starter_diversity(text),
        'mtld': calculate_mtld(text),
        'context': analyze_contextual_diversity(text),
        'register': analyze_register_stability(text),
        'hedging': analyze_hedge_intensity(text),
        'polish': detect_polish_indicators(text),
        'parentheticals': analyze_parenthetical_density(text)
    }
    

    # NEW: AoA-based concreteness
    features['concreteness'] = compute_concreteness_from_aoa(text)
    features['aoa'] = analyze_abstract_metaphors(text)
    
    # ---- Scores ----
    scoring = calculate_authenticity_score(features, text)  # Pass text parameter
    quality_score, quality_breakdown = compute_quality(features, text)  # Pass text parameter

    # ---- New authenticity flags ----
    inv = flag_mtld_variety_inversion(text, features)
    crd_flag = flag_crd(quality_breakdown, features)

    # Apply modest suspicion penalties post-hoc (keeps your main scorer intact)
    suspicion_delta = 0
    evidence_notes = []

    if inv['flag']:
        suspicion_delta += 5
        evidence_notes.append(
            f"Decoupled richness: MTLD {inv['mtld']:.1f} vs sentence variety {inv['variety']:.2f} (ρ={inv['rho']:.2f})"
        )

    if crd_flag['flag']:
        if crd_flag['severity'] == 'hard':
            suspicion_delta += 7
        else:
            suspicion_delta += 4
        direction_txt = "Coherence ≫ Readability" if crd_flag['direction'] == 'coh_over_read' \
                        else ("Readability ≫ Coherence" if crd_flag['direction'] == 'read_over_coh' else "Balanced")
        evidence_notes.append(f"Balance gap {direction_txt}: Δ={crd_flag['gap']:.0f} (corr={crd_flag['corroborators']})")

    # Adjust authenticity score (convert to authenticity by subtracting from 100 - suspicion)
    adjusted_auth = max(0, min(100, scoring['score'] - suspicion_delta))

    # New balance gauge
    balance_index = compute_authenticity_balance(features, quality_breakdown, text)

    return {
        'word_count': word_count,
        'length_warning': length_warning,
        'authenticity_score': adjusted_auth,
        'classification': scoring['classification'],
        'confidence': scoring['confidence'],
        'strengths': scoring['evidence_positive'],
        'concerns': (scoring['evidence_negative'] + evidence_notes)[:6],
        'quality_score': quality_score,
        'quality_breakdown': quality_breakdown,
        'balance_index': balance_index,
        'flags': {'mtld_variety_inversion': inv, 'crd': crd_flag},
        'detailed_metrics': features
    }

# ------------------ NEW FLAGS ------------------

def flag_mtld_variety_inversion(text: str, features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flag when MTLD is very high but sentence variety is modest (decoupled richness).
    Guards: length floor, coupling check, genre leeway.
    """
    mtld = float(features['mtld'])
    variety = float(features['rhythm']['rhythm_variety'])
    word_count = sum(len(s.split()) for s in re.split(r'[.!?]+', text) if s.strip())
    sent_count = len([s for s in re.split(r'[.!?]+', text) if s.strip()])

    # length floors
    if sent_count < 12 or word_count < 600:
        return {'flag': False, 'reason': 'short_text', 'mtld': mtld, 'variety': variety, 'rho': 0.0}

    # coupling check
    coup = compute_lex_rhythm_coupling(text)
    rho = coup['rho']

    # base thresholds
    mtld_thr = 120.0
    variety_thr = 0.55

    # simple genre guard: if transitions look mechanical OR register is ultra formal, keep thresholds strict
    # else for technical/legal-ish texts (heuristic: high parentheticals), relax slightly
    parent = features['parentheticals']['parenthetical_density']
    if parent >= 6.0:  # dense parentheticals: allow higher MTLD before flagging
        mtld_thr = 130.0

    decoupled = (mtld > mtld_thr and variety < variety_thr and rho <= 0.10)
    return {
        'flag': decoupled,
        'reason': 'mtld_variety_inversion' if decoupled else 'ok',
        'mtld': mtld,
        'variety': variety,
        'rho': rho,
        'sentences': sent_count,
        'words': word_count
    }

def flag_crd(quality_breakdown: Dict[str, float], features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Coherence-Readability Divergence flag with corroborators.
    """
    coh = float(quality_breakdown.get('coherence', 0.0))
    rea = float(quality_breakdown.get('readability', 0.0))
    gap = abs(coh - rea)

    # corroborators
    parent = features['parentheticals']['parenthetical_density']
    mtld  = float(features['mtld'])
    variety = float(features['rhythm']['rhythm_variety'])
    trans_mech = float(features['transitions']['mechanical_ratio'])
    reg_stab = float(features['register']['register_stability'])

    corroborators = 0
    # for Coherence >> Readability case
    if coh > rea:
        if parent >= 6.0: corroborators += 1
        if mtld >= 100.0 and variety <= 0.60: corroborators += 1
        # uniform fanciness proxy: low contextual-diversity rate and very high register
        cil_rate = features.get('context', {}).get('inappropriate_diversity_rate', 0.0)
        if cil_rate <= 0.08 and reg_stab >= 0.9: corroborators += 1
    else:  # Readability >> Coherence
        if trans_mech >= 0.30: corroborators += 1
        if reg_stab < 0.60: corroborators += 1

    hard_flag = (gap >= 30.0 and corroborators >= 2)
    soft_flag = (gap >= 20.0 and corroborators >= 1)

    return {
        'flag': hard_flag or soft_flag,
        'severity': 'hard' if hard_flag else ('soft' if soft_flag else 'none'),
        'gap': gap,
        'direction': 'coh_over_read' if coh > rea else ('read_over_coh' if rea > coh else 'balanced'),
        'corroborators': corroborators
    }

# ------------------ NEW BALANCE INDEX ------------------

def compute_authenticity_balance(features: Dict[str, Any],
                                 quality_breakdown: Dict[str, float],
                                 text: str) -> float:
    """
    Returns a value in [-1, 1]: -1 underwritten, 0 balanced, +1 overwritten.
    """
    mtld = float(features['mtld'])
    variety = float(features['rhythm']['rhythm_variety'])
    parent = float(features['parentheticals']['parenthetical_density'])
    reg = float(features['register']['register_stability'])
    cil = float(features.get('context', {}).get('inappropriate_diversity_rate', 0.0))
    coh = float(quality_breakdown.get('coherence', 0.0))
    rea = float(quality_breakdown.get('readability', 0.0))
    crd = abs(coh - rea)

    # Underwritten components (tighter ranges for more sensitivity)
    u_mtld = 1.0 - normalize(mtld, 60, 100)          # Changed from 45,120 - more sensitive
    u_var  = 1.0 - normalize(variety, 0.40, 0.60)    # Changed from 0.35,0.75 - tighter
    # High CIL can indicate underwritten if it's from oversimplification
    u_cil  = normalize(cil, 0.10, 0.25)              # Slightly tighter
    
    # Add a component for very short sentences (underwritten signal)
    short_ratio = features['rhythm'].get('short_sentence_ratio', 0)
    u_short = normalize(short_ratio, 0.15, 0.40)
    
    underwritten = 0.35*u_mtld + 0.35*u_var + 0.15*u_cil + 0.15*u_short

    # Overwritten components (also tighter ranges)
    inv = flag_mtld_variety_inversion(text, features)
    inv_score = 1.0 if inv['flag'] else 0.0
    o_parent = normalize(parent, 2.0, 5.0)           # Changed from 4.0,10.0
    o_crd = normalize(crd, 15.0, 35.0)              # Changed from 20.0,40.0
    
    # Polish indicator - very high register + very low CIL
    o_polish = 0.5*normalize(reg, 0.80, 0.95) + 0.5*(1.0 - normalize(cil, 0.0, 0.08))
    
    # Add em-dash signal
    em_signal = 0.7 if features['em_dash']['em_dash_present'] else 0.0
    
    overwritten = 0.30*inv_score + 0.25*o_crd + 0.15*o_parent + 0.15*o_polish + 0.15*em_signal

    # Apply slight exponential scaling to make differences more visible
    # This makes small imbalances more apparent
    if underwritten > overwritten:
        bal = -(underwritten - overwritten) ** 0.85  # Slight dampening
    else:
        bal = (overwritten - underwritten) ** 0.85   # Slight dampening
    
    return max(-1.0, min(1.0, bal))

# --- Render helpers (place above display_analysis) ---

def _render_balance_bar_blocks(b: float, bar_len: int = 40) -> str:
    """
    One-sided, center-out fill using '█' (fill) and '░' (background).
    Layout (left→right): Underwritten | Human-like | Overwritten.
    b in [-1,1]: b<0 fill goes LEFT of center only; b>0 fill goes RIGHT only.
    """
    # force an even length so there's a true center cell
    if bar_len % 2 != 0:
        bar_len += 1
    mid = bar_len // 2  # center index
    half = bar_len // 2

    track = ['░'] * (bar_len + 1)
    track[mid] = '|'   # center tick

    mag = max(0.0, min(1.0, abs(b)))
    fill = int(round(mag * (half)))  # max fills one half

    if b > 0:
        # Fill ONLY to the right of center (overwritten)
        start, end = mid + 1, min(mid + fill, bar_len)
        for i in range(start, end + 1):
            track[i] = '█'
    elif b < 0:
        # Fill ONLY to the left of center (underwritten)
        start, end = max(0, mid - fill), mid - 1
        for i in range(start, end + 1):
            track[i] = '█'

    return '[' + ''.join(track) + ']'

def _balance_label(b: float) -> str:
    if b > 0.02:
        side = "Overwritten"
    elif b < -0.02:
        side = "Underwritten"
    else:
        return "Balance: Human-like"
    ab = abs(b)
    sev = "Slight" if ab < 0.15 else ("Moderate" if ab < 0.35 else "Strong")
    return f"Balance: {sev} {side}"

# ===================== Display Function =====================

def display_analysis(result: Dict[str, Any]) -> None:
    """
    Display analysis results in a user-friendly format
    """
    print("=" * 60)
    print("TEXT QUALITY & AUTHENTICITY ANALYSIS")
    print("=" * 60)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
        return
    
    # Basic info
    print(f"\n📊 Text Length: {result['word_count']} words")
    if result['length_warning']:
        print(f"⚠️  {result['length_warning']}")
    
    # Authenticity (overall score)
    print(f"\n🎯 Authenticity Score: {result['authenticity_score']}/100")
    print(f"📋 Classification: {result['classification']}")
    print(f"💪 Confidence: {result['confidence']:.1%}")

    b = float(result.get('balance_index', 0.0))
    print("\nAuthenticity balance:")
    print(_render_balance_bar_blocks(b))
    print("Underwritten      Human-like      Overwritten")

    # Quality
    if 'quality_score' in result:
        print(f"\n✨ Quality Score: {result['quality_score']}/100")
        qb = result.get('quality_breakdown', {})
        if qb:
            print(f"   • Clarity {qb['clarity']:.0f} | Coherence {qb['coherence']:.0f} | "
                  f"Readability {qb['readability']:.0f} | Specificity {qb['specificity']:.0f} | "
                  f"Voice {qb['voice']:.0f}")

    # Strengths and concerns
    if result['strengths']:
        print("\n✅ Strengths:")
        for strength in result['strengths']:
            print(f"   • {strength}")
    if result['concerns']:
        print("\n⚠️  Areas of Concern:")
        for concern in result['concerns']:
            print(f"   • {concern}")
    
    # Key Metrics
    print("\n📈 Key Metrics:")
    metrics = result['detailed_metrics']
    print(f"   • Sentence variety: {metrics['rhythm']['rhythm_variety']:.2f}")
    print(f"   • Transition quality: {metrics['transitions']['transition_quality']:.2f}")
    print(f"   • Vocabulary richness (MTLD): {metrics['mtld']:.1f}")
    print(f"   • Register stability: {metrics['register']['register_stability']:.2f}")
    print(f"   • Context-inappropriate diversity (CIL rate): {metrics['context']['inappropriate_diversity_rate']:.2f}")
    
    # In the Key Metrics section:
    if 'aoa' in metrics:
        aoa_density = metrics['aoa']['abstract_metaphor_density']
        abstract_share = metrics['aoa']['abstract_density']
    
    # Interpret the density levels
        if aoa_density < 0.1:
            aoa_level = "Minimal"
        elif aoa_density < 0.3:
            aoa_level = "Moderate"
        else:
            aoa_level = "High"
        
        print(f"   • Abstract metaphors: {aoa_level} ({aoa_density:.2f} per sentence)")
        print(f"   • Abstract language: {abstract_share*100:.1f}% of words")
    
    # Show examples if found
    if metrics['aoa'].get('examples'):
        exs = [f'"{ex}"' for ex in metrics['aoa']['examples'][:3]]
        print(f"   • Examples: {', '.join(exs)}")
    
    if metrics['em_dash']['em_dash_present']:
        print(f"   • ⚠️  Em-dashes: {metrics['em_dash']['em_dash_count']}")

    # Optional offender examples
    offenders = metrics['context'].get('offender_examples', [])
    if offenders:
        print("\n🔎 Examples of context-inappropriate diversity:")
        for o in offenders:
            s = o['sentence']
            preview = s if len(s) <= 140 else s[:140] + "…"
            print(f"   • (sent #{o['index']+1}, CIL={o['cil']}, reason={o['reason']}): {preview}")

    print("\n" + "=" * 60)

def compute_quality(features, text):
    """
    Compute quality score with improved voice metric
    """
    # Normalize helper: clamp to [0,1]
    nz = lambda x,a,b: max(0,min(1,(x-a)/(b-a)))  # linear norm for ranges

    rhythm = features['rhythm']['rhythm_variety']     # ~0–1 (higher better up to a point)
    transq = features['transitions']['transition_quality']  # 0–1
    reg    = features['register']['register_stability']     # 0–1
    hedge  = features['hedging']['hedge_density']           # % of tokens
    intens = features['hedging']['intensifier_density']     # % of tokens
    polish = 1 - nz(features['polish']['polish_score'], 0, 4)  # invert: more polished ≠ always better
    parent = features['parentheticals']['parenthetical_density']  # % per 100w

    # New: CIL (lower is better)
    cilrate = features['context']['inappropriate_diversity_rate']  # 0–1; typical 0–0.4
    
    # New: concreteness already computed upstream (0–1)
    conc = features.get('concreteness', 0.5)

    # Map to quality sub-scores
    clarity    = 0.35*(1 - nz(cilrate, 0.08, 0.25)) + 0.25*polish + 0.20*(1 - nz(hedge, 2, 6)) + 0.20*(1 - nz(intens, 1, 3))
    coherence  = 0.55*transq + 0.25*(1 - nz(cilrate, 0.08, 0.25)) + 0.20*reg
    readability= 0.45*min(rhythm, 0.8)/0.8 + 0.20*(1 - nz(parent, 2, 6)) + 0.35*polish
    specificity= 0.60*conc + 0.40*(1 - nz(cilrate, 0.08, 0.25))

    # >>> NEW: voice from your dedicated function (0–1)
    voice      = compute_voice_consistency(features, text)

    # Weighted blend → 0–100
    quality = 100 * (0.28*clarity + 0.24*coherence + 0.22*readability + 0.14*specificity + 0.12*voice)
    return round(quality, 1), {
        'clarity': round(100*clarity,1),
        'coherence': round(100*coherence,1),
        'readability': round(100*readability,1),
        'specificity': round(100*specificity,1),
        'voice': round(100*voice,1),
    }

# ===================== Example Usage =====================

if __name__ == "__main__":
    # Example text (you can replace with any text)
    sample_text = """


 """
    
    # Analyze the text
    results = analyze_text_quality(sample_text)
    
    # Display results
    display_analysis(results)


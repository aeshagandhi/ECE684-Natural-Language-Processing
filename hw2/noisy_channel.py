import csv
import math
from typing import List, Tuple, Dict, Set

ALPHABET = "abcdefghijklmnopqrstuvwxyz"

def load_csv_to_dict(filename: str, keys: List[str]) -> Dict[tuple,int]:
    d = {}
    with open(filename, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = tuple(row[k] for k in keys)
            d[key] = int(row.get("count", 0))

    return d


def get_candidates(original: str) -> List[Tuple[str,str,tuple]]:
    """
    Return list of tuples (candidate_word, edit_type, details)
    details:
      - deletion: (prev_char, deleted_char)
      - insertion: (prev_char, added_char)
      - substitution: (old_char, new_char)
      - transpose: (a, b) 
    """
    word = original.lower()
    splits = [(word[:i], word[i:]) for i in range(len(word)+1)]
    results: Set[Tuple[str,str,tuple]] = set()

    # deletion: one character deleted in observed -> candidate has that char
    for L, R in splits:
        if R:
            prev = L[-1] if L else "#"
            candidate = L + R[1:]
            # prev = char before the deleted char in the correct word (or '#')
            results.add((candidate, "deletion", (prev, R[0])))


    # substitution: one char replaced by another in observed -> candidate has the original char
    for L, R in splits:
        if R:
            old = R[0]
            for c in ALPHABET:
                if c != old:
                    candidate = L + c + R[1:]
                    results.add((candidate, "substitution", (old, c)))

    # insertion: one extra char inserted in observed -> candidate missing that char
    for L, R in splits:
        prev = L[-1] if L else "#"
        for c in ALPHABET:
            candidate = L + c + R
            results.add((candidate, "insertion", (prev, c)))

    return sorted(results)


def editprob(edit_type: str, details: tuple,
             additions: Dict[tuple,int],
             deletions: Dict[tuple,int],
             substitutions: Dict[tuple,int],
             bigrams: Dict[tuple,int],
             unigrams: Dict[tuple,int]) -> float:
    """
    Return probability
    """

    if edit_type == "insertion":
        # insertion: observed has extra letter inserted after prev char (prev, added)
        # numerator is # times we see error with addition
        # denominator is # times prev char occurs normally
        prev, added = details
        num = additions.get((prev, added), 0)
        denom = unigrams.get((prev,), 0)
        if prev == '#':
            # no unigram for # previous char, so sum over all possible previous chars
            denom = sum(additions.get((prev, a), 0) for a in ALPHABET)
        # denom = unigrams.get((prev,), 0) 
        # # Laplace add one smoothing:
        # return num + 1 / (denom + len(ALPHABET))
        if denom == 0:
            return 0.0
        return num / denom

    if edit_type == "deletion":
        # deletion: a character deleted in observed, details (prev, deleted) where
        prev, deleted = details
        # numerator is # deletions of that char after prev
        # denominator is # times bigram (prev, deleted) occurs normally
        num = deletions.get((prev, deleted), 0)
        bigram = prev + deleted
        denom = bigrams.get((bigram,), 0)
        if prev == "#":
            # no bigram for #, deleted because start of word, so look at all possible deletions
            denom = sum(deletions.get((prev, c), 0) for c in ALPHABET)
        # # Laplace add one smoothing:
        # return num + 1 / (denom + len(ALPHABET))
        if denom == 0:
            return 0.0
        return num / denom

    if edit_type == "substitution":
        old, new = details  # old = correct char, new = observed char
        # numerator is # times we see error with that substitution
        # denominator is # times old char occurs normally
        num = substitutions.get((old, new), 0)
        denom = unigrams.get((old,), 0)
        # # # Laplace add one smoothing:
        # return num + 1 / (denom + len(ALPHABET) - 1) # because 25 possible substitutions
        if denom == 0:
            return 0.0
        return num / denom

    return 0.0


def get_prior(candidate: str, freqs: Dict[str,int]) -> float:
    total_count = sum(freqs.values())
    if total_count == 0:
        return 0.0
    
    # # if doing laplace add one smoothing:
    # return (freqs.get(candidate, 0) + 1) / (total_count + len(freqs))

    return freqs.get(candidate, 0) / total_count


def correct(original: str) -> str:
    freqs = {}
    # get word frequencies
    with open("word_freq.txt", "r") as f:
        for line in f:
            word, count = line.strip().split("\t")  
            freqs[word] = int(count)  

    # load all the error model data
    additions = load_csv_to_dict("additions.csv", ["prefix", "added"])
    deletions = load_csv_to_dict("deletions.csv", ["prefix", "deleted"])
    substitutions = load_csv_to_dict("substitutions.csv", ["original", "substituted"])
    bigrams = load_csv_to_dict("bigrams.csv", ["bigram"])
    unigrams = load_csv_to_dict("unigrams.csv", ["unigram"])

    word = original.lower()

    # if word is already correct, return it
    # if word in freqs:
    #     print("word is already correct")
    #     return original

    # generate candidates
    raw_candidates = get_candidates(word)

    scores: Dict[str, float] = {}
    for cand, etype, info in raw_candidates:
        # only consider real words that appear in the frequency list
        if cand not in freqs:
            continue
        channel = editprob(etype, info, additions, deletions, substitutions, bigrams, unigrams)
        prior = get_prior(cand, freqs)
        if channel > 0 and prior > 0:
            scores[cand] = math.log(channel) + math.log(prior)

    if not scores:
        return original

    best = max(scores, key=scores.get)

    return best


# Example usage:
if __name__ == "__main__":
    test_words = ["spelping", "teh", "speling", "spellnig", "hungri", "definitelyp", "datset", "enviroment", "obma", "orenge", "strreet", "houte", "ecieve", "housa"]
    for word in test_words:
        corrected = correct(word)
        print(f"Original: {word} -> Corrected: {corrected}")

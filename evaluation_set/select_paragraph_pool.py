"""Select the 15 four-sentence paragraphs for the paragraph-level tasks.

Windows of four consecutive sentences are filtered (no overlap with the
evaluation set, no colon-final bridge sentence, at least 20 tokens), scored
by content richness and picked greedily per fairytale.

Usage: python3 select_paragraph_pool.py sentences.tsv eval_set_40.tsv pharasiot.conllu
Writes paragraph_pool_15.tsv and a translation template.
"""

import sys
import csv
import re
import random


SEED = 7           # fixed seed for reproducibility
WINDOW_SIZE = 4    # each paragraph is 4 consecutive sentences

MIN_TOTAL_LENGTH = 20

NEAR_DUPLICATE_JACCARD = 0.35

TARGET_PER_FAIRYTALE = {
    1: 3,
    2: 3,
    3: 2,
    4: 1,
    5: 3,
    6: 3,
}

# Parsing a sentence ID into (fairytale number, position)
def parse_sent_id(sent_id):
    """Turn a sentence ID like 'Fairytale1.7' into (1, 7)."""
    match = re.match(r"Fairytale(\d+)\.(\d+)(Title)?$", sent_id)
    if match is None:
        return None, None
    if match.group(3):  # ends with "Title"
        return None, None

    fairytale_number = int(match.group(1))
    position = int(match.group(2))
    return fairytale_number, position


# Loading  sentences from the sentences.tsv file
def load_sentences(sentences_path):
    """Load sentences.tsv and return a list of dicts."""
    numeric_columns = ["len", "pron3", "propn", "cscore"]

    sentences = []
    with open(sentences_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            fairytale_num, position = parse_sent_id(row["sent_id"])

            # Skip titles and non-F1-F6 sentences
            if fairytale_num is None:
                continue
            if fairytale_num > 6:
                continue

            # Add the extra fields for convenience
            row["_fairytale"] = fairytale_num
            row["_position"] = position

            # Convert numeric fields from string to int
            for column in numeric_columns:
                try:
                    row[column] = int(row[column])
                except (ValueError, KeyError):
                    row[column] = 0

            sentences.append(row)

    return sentences


#Loading the set of sentence IDs in the evaluation set
def load_eval_ids(eval_set_path):
    """Return the set of sentence IDs that are in the evaluation set."""
    eval_ids = set()
    with open(eval_set_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            eval_ids.add(row["sent_id"])
    return eval_ids


# Loading  English glosses from the CoNLL-U file
def load_english_glosses(conllu_path):
    """Read the CoNLL-U file and pull out the '# text_en =' lines."""
    glosses = {}
    current_sent_id = None

    with open(conllu_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")

            if line.startswith("# sent_id"):
                # "# sent_id = Fairytale1.7"
                current_sent_id = line.split("=", 1)[1].strip()
            elif line.startswith("# text_en") and current_sent_id is not None:
                # "# text_en = Every day the hunters come..."
                gloss = line.split("=", 1)[1].strip()
                glosses[current_sent_id] = gloss

    return glosses


# Checking whether a sentence is a "bridge" to direct speech
def is_bridge_sentence(text):
    """A bridge sentence is one that sets up direct speech following it."""
    # Strip trailing whitespace and any closing quotation mark
    stripped = text.rstrip()
    if stripped.endswith("\u00bb"):  # "»" - right-pointing double angle quote
        stripped = stripped[:-1].rstrip()

    return stripped.endswith(":")


# Find all candidate windows for each fairytale

def find_candidate_windows(sentences, eval_ids):
    """Look at every possible 4-sentence window in each fairytale and return
    only the ones that pass all our filters."""
    # Group sentences by fairytale
    sentences_by_fairytale = {}
    for sentence in sentences:
        fairytale_num = sentence["_fairytale"]
        if fairytale_num not in sentences_by_fairytale:
            sentences_by_fairytale[fairytale_num] = []
        sentences_by_fairytale[fairytale_num].append(sentence)

    candidates = {}

    for fairytale_num, fairytale_sentences in sentences_by_fairytale.items():
        # Sort by position so we can look at consecutive windows
        fairytale_sentences.sort(key=lambda s: s["_position"])

        valid_windows = []

        # Try every possible starting position for a 4-sentence window
        for i in range(len(fairytale_sentences) - WINDOW_SIZE + 1):
            window = fairytale_sentences[i : i + WINDOW_SIZE]

            positions = [s["_position"] for s in window]
            first_position = positions[0]
            last_position = positions[-1]
            if last_position - first_position != WINDOW_SIZE - 1:
                continue

            # --- Filter 2: no sentence in the window can be in the eval set ---
            has_eval_sentence = False
            for s in window:
                if s["sent_id"] in eval_ids:
                    has_eval_sentence = True
                    break
            if has_eval_sentence:
                continue

            # --- Filter 3: the 4th sentence must not be a bridge ---
            if is_bridge_sentence(window[-1]["text"]):
                continue

            # --- Filter 4: total length must be at least MIN_TOTAL_LENGTH ---
            total_length = 0
            for s in window:
                total_length += s["len"]
            if total_length < MIN_TOTAL_LENGTH:
                continue

            # All filters passed - keep this window
            valid_windows.append(window)

        candidates[fairytale_num] = valid_windows

    return candidates


# Statifying content 
def score_window(window):
    """Give a window a richness score. Higher = better paragraph."""
    total_length = 0
    total_pron3 = 0
    total_propn = 0
    total_complexity = 0

    for sentence in window:
        total_length += sentence["len"]
        total_pron3 += sentence["pron3"]
        total_propn += sentence["propn"]
        total_complexity += sentence["cscore"]

    # Weighted sum
    score = (0.3 * total_length
             + 3.0 * total_pron3
             + 2.0 * total_propn
             + 0.5 * total_complexity)
    return score


# Helpers for near-duplicate detection

def get_content_tokens(window):
    """Extract a set of alphabetic tokens from a window's combined text."""
    combined_text = ""
    for sentence in window:
        combined_text += sentence["text"].lower() + " "

    # Grab sequences of letters (both Latin and Greek)
    tokens = re.findall(r"[a-z\u03b1-\u03c9\u03ca\u03cb\u0390\u03b0\u03ac\u03ad\u03ae\u03af\u03cc\u03cd\u03ce]+", combined_text)
    return set(tokens)


def jaccard(set_a, set_b):
    """Return the Jaccard similarity between two token sets."""
    if not set_a and not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


# Greedy selection of paragraphs

def select_paragraphs(candidates, targets):
    """Greedy pick: for each fairytale, pick the top-scoring windows that: -
    don't overlap with already-picked windows in the same fairytale - aren't
    near-duplicates of already-picked windows"""
    rng = random.Random(SEED)
    selected = []

    # Process fairytales in numeric order
    for fairytale_num in sorted(targets.keys()):
        target_count = targets[fairytale_num]
        available_windows = candidates.get(fairytale_num, [])

        if not available_windows:
            print(f"  WARNING: no valid windows for Fairytale{fairytale_num}")
            continue

        scored_windows = []
        for window in available_windows:
            score = score_window(window)
            tie_breaker = rng.random()
            scored_windows.append((score, tie_breaker, window))

        # Sort: highest score first, then random tie-breaker
        scored_windows.sort(key=lambda t: (-t[0], t[1]))

        # --- Greedy pick ---
        picked_windows_this_fairytale = []
        picked_positions = set()   # positions already used
        picked_token_sets = []     # content tokens of already-picked windows

        for score, tie_breaker, window in scored_windows:
            # Stop when we have enough paragraphs for this fairytale
            if len(picked_windows_this_fairytale) >= target_count:
                break

            # Check position overlap with already-picked windows
            window_positions = set()
            for s in window:
                window_positions.add((fairytale_num, s["_position"]))
            if window_positions & picked_positions:
                continue

            # Check near-duplicate content
            window_tokens = get_content_tokens(window)
            is_near_duplicate = False
            for previously_picked_tokens in picked_token_sets:
                similarity = jaccard(window_tokens, previously_picked_tokens)
                if similarity > NEAR_DUPLICATE_JACCARD:
                    is_near_duplicate = True
                    break
            if is_near_duplicate:
                continue

            # This window is OK to pick
            picked_windows_this_fairytale.append(window)
            picked_positions |= window_positions
            picked_token_sets.append(window_tokens)

        # Warn if we couldn't hit the target for this fairytale
        if len(picked_windows_this_fairytale) < target_count:
            print(f"  WARNING: Fairytale{fairytale_num} only yielded "
                  f"{len(picked_windows_this_fairytale)}/{target_count} paragraphs")

        # Add to the master list
        for window in picked_windows_this_fairytale:
            selected.append((fairytale_num, window))

    return selected


def write_paragraph_pool(selected, output_path):
    """Write paragraph_pool_15.tsv: the pool of selected paragraphs with
    metadata like their sentence IDs, combined text, and scoring info."""
    columns = ["paragraph_id", "fairytale", "sent_ids", "text",
               "total_length", "total_pron3", "total_propn",
               "total_complexity", "score"]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(columns)

        for i, (fairytale_num, window) in enumerate(selected, start=1):
            paragraph_id = f"para_{i:02d}"
            fairytale_name = f"Fairytale{fairytale_num}"

            # Join the 4 sentence IDs with " | " for readability
            sent_ids_joined = " | ".join(s["sent_id"] for s in window)

            # Join the 4 sentence texts with a single space
            combined_text = " ".join(s["text"] for s in window)

            # Sum the feature values
            total_length = sum(s["len"] for s in window)
            total_pron3 = sum(s["pron3"] for s in window)
            total_propn = sum(s["propn"] for s in window)
            total_complexity = sum(s["cscore"] for s in window)

            score = score_window(window)

            writer.writerow([paragraph_id, fairytale_name, sent_ids_joined,
                             combined_text, total_length, total_pron3,
                             total_propn, total_complexity, f"{score:.1f}"])


def write_translation_template(selected, glosses, output_path):
    """Write paragraph_translation_template.tsv, with an empty column to fill
    in Greek translations."""
    columns = ["paragraph_id", "fairytale", "sent_ids", "pharasiot_text",
               "english_text", "greek_translation_FILL_IN"]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(columns)

        for i, (fairytale_num, window) in enumerate(selected, start=1):
            paragraph_id = f"para_{i:02d}"
            fairytale_name = f"Fairytale{fairytale_num}"

            sent_ids_joined = " | ".join(s["sent_id"] for s in window)
            pharasiot_text = " ".join(s["text"] for s in window)

            # Join the English glosses (or a placeholder if any is missing)
            english_parts = []
            for s in window:
                gloss = glosses.get(s["sent_id"], "[no gloss]")
                english_parts.append(gloss)
            english_text = " ".join(english_parts)

            writer.writerow([paragraph_id, fairytale_name, sent_ids_joined,
                             pharasiot_text, english_text, ""])
def main():
    if len(sys.argv) < 4:
        print("Usage: python3 select_paragraph_pool.py "
              "<sentences.tsv> <eval_set_40.tsv> <pharasiot.conllu>")
        sys.exit(1)

    sentences_path = sys.argv[1]
    eval_set_path = sys.argv[2]
    conllu_path = sys.argv[3]

    # Load everything we need
    print(f"Loading sentences from {sentences_path}...")
    sentences = load_sentences(sentences_path)
    print(f"  Loaded {len(sentences)} non-title sentences from F1-F6")

    print(f"Loading evaluation set from {eval_set_path}...")
    eval_ids = load_eval_ids(eval_set_path)
    print(f"  {len(eval_ids)} sentence IDs will be excluded")

    print(f"Loading English glosses from {conllu_path}...")
    glosses = load_english_glosses(conllu_path)
    print(f"  Loaded {len(glosses)} glosses")

    # Find candidate windows
    print(f"Finding candidate 4-sentence windows...")
    candidates = find_candidate_windows(sentences, eval_ids)
    for fairytale_num in sorted(candidates.keys()):
        print(f"  Fairytale{fairytale_num}: "
              f"{len(candidates[fairytale_num])} candidate windows")

    # Greedy selection
    print(f"Selecting paragraphs (targets: {TARGET_PER_FAIRYTALE})...")
    selected = select_paragraphs(candidates, TARGET_PER_FAIRYTALE)
    print(f"  Selected {len(selected)} paragraphs total")

    # Write outputs
    pool_path = "paragraph_pool_15.tsv"
    print(f"Writing pool to {pool_path}...")
    write_paragraph_pool(selected, pool_path)

    template_path = "paragraph_translation_template.tsv"
    print(f"Writing translation template to {template_path}...")
    write_translation_template(selected, glosses, template_path)

    # Final summary
    print()
    print("Selected paragraphs:")
    print(f"  {'id':<10} {'fairytale':<12} {'range':<30} "
          f"{'len':>4} {'pron3':>5} {'propn':>5} {'score':>7}")
    for i, (fairytale_num, window) in enumerate(selected, start=1):
        paragraph_id = f"para_{i:02d}"
        fairytale_name = f"Fairytale{fairytale_num}"
        range_str = f"{window[0]['sent_id']} .. {window[-1]['sent_id']}"

        total_length = sum(s["len"] for s in window)
        total_pron3 = sum(s["pron3"] for s in window)
        total_propn = sum(s["propn"] for s in window)
        score = score_window(window)

        print(f"  {paragraph_id:<10} {fairytale_name:<12} {range_str:<30} "
              f"{total_length:>4} {total_pron3:>5} {total_propn:>5} "
              f"{score:>7.1f}")

    print("Done.")


if __name__ == "__main__":
    main()

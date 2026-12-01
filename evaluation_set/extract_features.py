"""Compute per-sentence linguistic features of the Pharasiot treebank.

Usage: python3 extract_features.py pharasiot.conllu
Writes sentences.tsv (one row per sentence), used by select_sent_eval_set.py.
"""

import re
import sys


# Constants

SHORT_MAX_LENGTH = 5    # up to and including 5 tokens = "short"
MEDIUM_MAX_LENGTH = 12  # 6 to 12 tokens = "medium"; 13 or more = "long"

SIMPLE_MAX_SCORE = 3    # 0 to 3 = "simple"
MID_MAX_SCORE = 5       # 4 to 5 = "mid"; 6 or more = "complex"

# Negation particles (Pharasiot τζο / jο, plus μη / μην / δεν)
NEGATION_LEMMAS = {"τζο", "jο", "μη", "μην", "δεν"}


# Helper: read one sentence from the CoNLL-U file

def read_sentences_from_conllu(conllu_path):
    """Read the CoNLL-U file and yield one sentence at a time."""
    with open(conllu_path, encoding="utf-8") as f:
        current_sent_id = None
        current_text = None
        current_tokens = []

        for line in f:
            # Remove trailing newlines and Windows-style \r
            line = line.rstrip("\r\n")

            # Comment lines start with "#" and give us metadata
            if line.startswith("#"):
                if line.startswith("# sent_id"):
                    # Format: "# sent_id = Fairytale1.7"
                    current_sent_id = line.split("=", 1)[1].strip()
                elif line.startswith("# text ="):
                    # Format: "# text = Some Pharasiot sentence."
                    current_text = line.split("=", 1)[1].strip()
                continue

            # A blank line marks the end of a sentence
            if line == "":
                if current_sent_id is not None:
                    yield {
                        "sent_id": current_sent_id,
                        "text": current_text or "",
                        "tokens": current_tokens,
                    }
                # Reset for the next sentence
                current_sent_id = None
                current_text = None
                current_tokens = []
                continue

            # Otherwise this line is a token. Split by tab.
            fields = line.split("\t")
            if len(fields) < 8:
                continue  # malformed line, skip it

            # We only care about main tokens, not multi-word ranges (e.g. "1-2")
            token_id = fields[0]
            if "-" in token_id or "." in token_id:
                continue

            # Build a small dict for this token
            token = {
                "id": int(token_id),
                "form": fields[1],
                "lemma": fields[2],
                "upos": fields[3],
                "feats": fields[5],
                "head": int(fields[6]) if fields[6] != "_" else 0,
                "deprel": fields[7],
            }
            current_tokens.append(token)

        if current_sent_id is not None:
            yield {
                "sent_id": current_sent_id,
                "text": current_text or "",
                "tokens": current_tokens,
            }


# Helper: get gender from a feats string

def get_gender(feats_string):
    """Extract the Gender value from a UD feats string, or None if absent."""
    if feats_string == "_" or not feats_string:
        return None

    parts = feats_string.split("|")
    for part in parts:
        if part.startswith("Gender="):
            return part.split("=", 1)[1]  # e.g. "Masc" or "Fem"
    return None


# Helper: compute parse-tree depth

def compute_tree_depth(tokens):
    """Return the maximum depth of the dependency parse tree."""
    if not tokens:
        return 0

    # Build a lookup from token ID to its head ID
    head_of = {}
    for token in tokens:
        head_of[token["id"]] = token["head"]

    # Depth of each token, computed by walking up to the root
    depths = {}
    max_depth = 0
    for token in tokens:
        current_id = token["id"]
        depth = 0
        seen = set()  # detect cycles just in case
        while current_id != 0 and current_id not in seen:
            seen.add(current_id)
            depth += 1
            current_id = head_of.get(current_id, 0)
        depths[token["id"]] = depth
        if depth > max_depth:
            max_depth = depth

    return max_depth


# Main feature extraction

def compute_features(sentence):
    """Compute all features for one sentence."""
    tokens = sentence["tokens"]
    text = sentence["text"]

    word_count = 0
    for t in tokens:
        if t["upos"] != "PUNCT":
            word_count += 1

    # --- Length band ---
    if word_count <= SHORT_MAX_LENGTH:
        length_band = "short"
    elif word_count <= MEDIUM_MAX_LENGTH:
        length_band = "medium"
    else:
        length_band = "long"

    borrowing_count = 0
    adposition_count = 0
    propn_count = 0     # proper nouns
    pron_count = 0      # all pronouns
    pron3_count = 0     # 3rd-person pronouns specifically
    negation_count = 0

    # And the post-verbal counts
    postposed_subject_count = 0
    postposed_object_count = 0
    postposed_adposition_count = 0

    # Gender mismatch: when a modifier and its head have different genders
    gender_mismatch_count = 0

    # We'll also need to find each verb's position for post-verbal checks
    verb_positions = set()
    for t in tokens:
        if t["upos"] == "VERB":
            verb_positions.add(t["id"])

    # Build a quick lookup for token by ID (for gender-mismatch checks)
    token_by_id = {}
    for t in tokens:
        token_by_id[t["id"]] = t

    # Now walk through every token
    for t in tokens:
        lemma = t["lemma"].lower() if t["lemma"] != "_" else ""
        upos = t["upos"]
        tok_id = t["id"]
        head_id = t["head"]

        if re.search(r"[A-Za-z]", lemma):
            borrowing_count += 1

        # Count by part of speech
        if upos == "ADP":
            adposition_count += 1
            if 0 < head_id < tok_id:
                postposed_adposition_count += 1

        elif upos == "PROPN":
            propn_count += 1

        elif upos == "PRON":
            pron_count += 1
            # 3rd-person pronoun? Check the feats string
            if "Person=3" in t["feats"]:
                pron3_count += 1

        if lemma in NEGATION_LEMMAS:
            negation_count += 1

        # Post-verbal subject: a subject that comes after its head
        if t["deprel"] in ("nsubj", "csubj"):
            if 0 < head_id < tok_id:
                postposed_subject_count += 1

        if t["deprel"].split(":")[0] in ("obj", "ccomp"):
            if 0 < head_id < tok_id:
                postposed_object_count += 1

        my_gender = get_gender(t["feats"])
        if my_gender is not None and head_id in token_by_id:
            head_token = token_by_id[head_id]
            head_gender = get_gender(head_token["feats"])
            if head_gender is not None and head_gender != my_gender:
                # Only flag a determiner (article) that disagrees with its noun
                if t["deprel"] == "det":
                    gender_mismatch_count += 1

    # --- Syntactic complexity ---
    tree_depth = compute_tree_depth(tokens)

    # Count subordinate clauses (advcl, ccomp, xcomp, acl, csubj)
    subordinate_count = 0
    for t in tokens:
        # split(":") so that subtypes count too (e.g. acl:relcl, advcl:cmp)
        if t["deprel"].split(":")[0] in ("advcl", "ccomp", "xcomp", "acl", "csubj"):
            subordinate_count += 1

    # Count coordinated clauses (conj at the sentence level)
    coordination_count = 0
    for t in tokens:
        if t["deprel"].split(":")[0] == "conj":
            coordination_count += 1

    # Count relative clauses (acl:relcl)
    relative_clause_count = 0
    for t in tokens:
        if t["deprel"] == "acl:relcl":
            relative_clause_count += 1

    complexity_score = tree_depth + 2 * subordinate_count + coordination_count

    # Complexity band
    if complexity_score <= SIMPLE_MAX_SCORE:
        complexity_band = "simple"
    elif complexity_score <= MID_MAX_SCORE:
        complexity_band = "mid"
    else:
        complexity_band = "complex"

    is_direct_speech = 0
    if any(ch in text for ch in ["«", "»", '"', "“"]):
        is_direct_speech = 1
    for t in tokens:
        feats = t["feats"]
        if t["upos"] in ("VERB", "AUX") and ("Person=1" in feats or "Person=2" in feats
                                            or "Mood=Imp" in feats):
            is_direct_speech = 1
        if "Case=Voc" in feats:
            is_direct_speech = 1
    register = "direct" if is_direct_speech else "narrative"

    sent_id = sentence["sent_id"]
    source = re.match(r"[A-Za-z]*", sent_id).group(0)

    return {
        "sent_id": sent_id,
        "src": source,
        "len": word_count,
        "band": length_band,
        "borrow": borrowing_count,
        "adp": adposition_count,
        "propn": propn_count,
        "pron": pron_count,
        "pron3": pron3_count,
        "neg": negation_count,
        "postsubj": postposed_subject_count,
        "postobj": postposed_object_count,
        "postadp": postposed_adposition_count,
        "gendermis": gender_mismatch_count,
        "depth": tree_depth,
        "n_sub": subordinate_count,
        "n_conj": coordination_count,
        "relcl": relative_clause_count,
        "cscore": complexity_score,
        "register": register,
        "is_direct": is_direct_speech,
        "text": text,
        "cband": complexity_band,
    }


# Write results to TSV

def write_output(all_features, output_path):
    """Write the list of feature dicts to a TSV file."""
    # The column order for the output file
    columns = ["sent_id", "src", "len", "band", "borrow", "adp", "propn",
               "pron", "pron3", "neg", "postsubj", "postobj", "postadp",
               "gendermis", "depth", "n_sub", "n_conj", "relcl", "cscore",
               "register", "is_direct", "text", "cband"]

    with open(output_path, "w", encoding="utf-8") as f:
        # Write the header row
        f.write("\t".join(columns) + "\n")

        # Write one row per sentence
        for row in all_features:
            values = []
            for col in columns:
                values.append(str(row[col]))
            f.write("\t".join(values) + "\n")


# Main entry point

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 extract_features.py <pharasiot.conllu>")
        sys.exit(1)

    conllu_path = sys.argv[1]

    print(f"Reading treebank from {conllu_path}...")
    all_features = []
    for sentence in read_sentences_from_conllu(conllu_path):
        features = compute_features(sentence)
        all_features.append(features)

    print(f"  Processed {len(all_features)} sentences")

    output_path = "sentences.tsv"
    print(f"Writing features to {output_path}...")
    write_output(all_features, output_path)

    print("Done.")


if __name__ == "__main__":
    main()

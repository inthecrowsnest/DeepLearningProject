# -*- coding: utf-8 -*-
"""data_processing_m1 — builds tokens_dataset_updated.csv from the whole Hungarian OpenSubtitles
corpus (hu.zip), labeled via labeled_words.csv (four classes).

Lemmatizing every sentence with HuSpaCy would take days, so this works per word form instead:

  Pass 1  Read every subtitle sentence and count each distinct word form (lower-cased, letters only).
          No HuSpaCy here, so the whole corpus takes ~20 minutes.
  Pass 2  Lemmatize each distinct form once with HuSpaCy (as a single word, without its sentence).
          Only forms that could belong to a labeled lemma are lemmatized: the form must start with
          the lemma minus its last two letters (ignoring accents), which allows for Hungarian
          suffixes and stem changes such as bokor → bokrok, kéz → kezek.
          A lemma's count = the summed counts of all forms that lemmatize to it.
  Pass 3  For every labeled lemma found, look for an example sentence and lemmatize that sentence
          in context with HuSpaCy. A lemma is kept only if some sentence confirms it in context
          (and it is not a stop word); this guards against forms that only look like the lemma
          out of context. The confirmed sentence becomes the `text` column.

Output columns (same as before): token, lemma, label, text, count.

Passes 1 and 2 are cached (cache_*.pkl next to this script), so a re-run skips them.
On Apple Silicon install `thinc-apple-ops` (pip install thinc-apple-ops): HuSpaCy is ~10x faster.

Run locally from the project folder:   python preprocessing_updated.py
"""
import gzip, importlib.util, os, pickle, random, re, subprocess, sys, time, unicodedata, urllib.request, zipfile
import xml.etree.ElementTree as ET
from collections import Counter

# ── settings ──
LABELS_CSV = "labeled_words.csv"
CLASSES = {"inherited", "german", "slavic", "turkic"}   # the four project classes
OUT_CSV = "tokens_dataset_updated.csv"
ZIP_PATH = "hu.zip"       # saved next to this script
ZIP_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/raw/hu.zip"
CACHE_FORMS = "cache_form_counts.pkl"     # pass 1 result
CACHE_LEMMAS = "cache_form_lemmas.pkl"    # pass 2 result
MAX_FILES = None          # None = whole corpus; a small number for a quick test run
MAX_TRIES = 30            # in-context checks per lemma before giving up on it
SEED = 42
WORD = re.compile(r"[^\W\d_]+")           # runs of letters = alphabetic tokens


# ── setup: HuSpaCy model and corpus ──
def install_model():
    if importlib.util.find_spec("hu_core_news_lg") is not None:
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "spacy", "huspacy"], check=True)
    url = "https://huggingface.co/huspacy/hu_core_news_lg/resolve/main/hu_core_news_lg-any-py3-none-any.whl"
    tmp = "/tmp/hu_core_news_lg.whl"
    urllib.request.urlretrieve(url, tmp)
    with zipfile.ZipFile(tmp) as z:
        meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        version = re.search(r"^Version: (.+)$", z.read(meta).decode(), re.M).group(1).strip()
    fixed = f"/tmp/hu_core_news_lg-{version}-py3-none-any.whl"
    os.rename(tmp, fixed)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", fixed], check=True)
    print("Model installed — run the script again to continue.")
    sys.exit(0)


def download_corpus():
    def progress(blocks, block_size, total):
        if total > 0 and blocks % 2000 == 0:
            print(f"\r  downloading hu.zip: {blocks * block_size / total:5.1%} of {total / 1e9:.1f} GB",
                  end="", flush=True)
    if not os.path.exists(ZIP_PATH):
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH + ".part", progress)
        os.rename(ZIP_PATH + ".part", ZIP_PATH)
        print()
    print(f"{ZIP_PATH}: {os.path.getsize(ZIP_PATH) / 1e9:.1f} GB")


def load_labels():
    import pandas as pd
    labels = pd.read_csv(LABELS_CSV)
    labels = labels[labels["label"].isin(CLASSES)].copy()   # drop disputed, ottoman, other_*
    labels["lemma"] = labels["lemma"].astype(str).str.lower().str.strip()
    return dict(zip(labels["lemma"], labels["label"]))


def subtitle_files():
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = [n for n in z.namelist() if n.endswith((".xml", ".xml.gz"))]
    random.Random(SEED).shuffle(names)   # zip is ordered by year; shuffle for varied examples
    return names[:MAX_FILES]


def iter_sentences(names, report_every=10_000):
    """Yield subtitle sentences one at a time without unzipping anything."""
    start = time.time()
    with zipfile.ZipFile(ZIP_PATH) as z:
        for i, name in enumerate(names, 1):
            with z.open(name) as f:
                if name.endswith(".gz"):
                    f = gzip.open(f)
                try:
                    for _, elem in ET.iterparse(f, events=("end",)):
                        if elem.tag == "s":
                            text = " ".join("".join(elem.itertext()).split())
                            if text:
                                yield text
                            elem.clear()
                except (ET.ParseError, EOFError, OSError):
                    pass
            if i % report_every == 0:
                m = (time.time() - start) / 60
                print(f"  {i:,}/{len(names):,} files ({m:.0f} min, ~{m * (len(names) - i) / i:.0f} min left)",
                      flush=True)


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


# ── pass 1: count word forms ──
def count_forms(names):
    if os.path.exists(CACHE_FORMS):
        print(f"pass 1: using cached {CACHE_FORMS}")
        return pickle.load(open(CACHE_FORMS, "rb"))
    print("pass 1: counting word forms in every sentence")
    forms, n_sent = Counter(), 0
    for text in iter_sentences(names):
        n_sent += 1
        forms.update(w.lower() for w in WORD.findall(text))
    print(f"pass 1: {n_sent:,} sentences, {sum(forms.values()):,} words, {len(forms):,} distinct forms")
    result = {"forms": forms, "n_sentences": n_sent}
    pickle.dump(result, open(CACHE_FORMS, "wb"))
    return result


# ── pass 2: lemmatize candidate forms ──
def lemmatize_forms(forms, label_lookup, nlp):
    if os.path.exists(CACHE_LEMMAS):
        print(f"pass 2: using cached {CACHE_LEMMAS}")
        return pickle.load(open(CACHE_LEMMAS, "rb"))
    prefixes = {strip_accents(l[:max(2, len(l) - 2)]) for l in label_lookup}
    lengths = sorted({len(p) for p in prefixes})

    def candidate(form):
        f = strip_accents(form)
        return any(f[:k] in prefixes for k in lengths if k <= len(f))

    cands = [f for f in forms if candidate(f)]
    print(f"pass 2: lemmatizing {len(cands):,} of {len(forms):,} forms that could belong to a labeled lemma")
    form_lemma, start = {}, time.time()
    for i, doc in enumerate(nlp.pipe(cands, batch_size=1000), 1):
        if len(doc) == 1 and not doc[0].is_stop:
            lemma = doc[0].lemma_.lower()
            if lemma in label_lookup:
                form_lemma[doc.text] = lemma
        if i % 200_000 == 0:
            m = (time.time() - start) / 60
            print(f"  {i:,}/{len(cands):,} forms ({m:.0f} min, ~{m * (len(cands) - i) / i:.0f} min left)", flush=True)
    pickle.dump(form_lemma, open(CACHE_LEMMAS, "wb"))
    return form_lemma


# ── pass 3: confirm each lemma in a real sentence ──
def confirm_in_context(names, form_lemma, label_lookup, nlp):
    todo = set(form_lemma.values())
    tries = Counter()
    rows = {}
    print(f"pass 3: confirming {len(todo):,} lemmas in context")

    def check(batch):
        for doc, wanted in zip(nlp.pipe([b[0] for b in batch], batch_size=256), [b[1] for b in batch]):
            for t in doc:
                lemma = t.lemma_.lower()
                if lemma in wanted and lemma in todo and t.is_alpha and not t.is_stop:
                    rows[lemma] = {"token": t.text.lower(), "lemma": lemma,
                                   "label": label_lookup[lemma], "text": doc.text}
                    todo.discard(lemma)

    batch = []
    for text in iter_sentences(names, report_every=20_000):
        wanted = set()
        for w in WORD.findall(text):
            lemma = form_lemma.get(w.lower())
            if lemma in todo and tries[lemma] < MAX_TRIES:
                wanted.add(lemma)
        if not wanted:
            continue
        for lemma in wanted:
            tries[lemma] += 1
        batch.append((text, wanted))
        if len(batch) == 256:
            check(batch)
            batch = []
            if not any(tries[l] < MAX_TRIES for l in todo):
                break                      # everything confirmed or given up on
    if batch:
        check(batch)
    print(f"pass 3: {len(rows):,} confirmed, {len(todo):,} not confirmed in context (dropped)")
    return rows


def main():
    install_model()
    download_corpus()
    import pandas as pd
    import spacy

    label_lookup = load_labels()
    print(len(label_lookup), "labeled lemmas available")
    names = subtitle_files()
    print(f"{len(names):,} subtitle files")

    p1 = count_forms(names)
    forms = p1["forms"]
    nlp = spacy.load("hu_core_news_lg", disable=["ner", "parser"])
    form_lemma = lemmatize_forms(forms, label_lookup, nlp)

    counts = Counter()
    for form, lemma in form_lemma.items():
        counts[lemma] += forms[form]

    rows = confirm_in_context(names, form_lemma, label_lookup, nlp)

    df = pd.DataFrame(rows.values(), columns=["token", "lemma", "label", "text"])
    df["count"] = df["lemma"].map(counts)          # subtitle frequency, for the frequency baseline
    df = df.sort_values("count", ascending=False, ignore_index=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} rows → {OUT_CSV} ({p1['n_sentences']:,} sentences read)")
    print(df["label"].value_counts().to_string())
    print(f"{len(df)} of {len(label_lookup)} labeled lemmas were found in the subtitles")


if __name__ == "__main__":
    main()

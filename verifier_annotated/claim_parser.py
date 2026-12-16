"""

RELEASE HEADER (annotated copy -- NOT the file the code imports)
This is a commented copy of claim_parser.py. The original is kept unchanged
in the release root because its SHA-256 is frozen in verifier_freeze.txt;
the logic here is identical (checked: same syntax tree).
Purpose : Turn report prose into typed claims: per-taxon counts, MaxN, frames,
          confidence, rank, common names (extractive); diversity / dominance /
          coverage statistics (aggregative); conclusions with their hedge words
          and the earlier claims they rest on (interpretive).
Inputs  : report text, SurveyEvidence
Outputs : list of Claim objects (claim_schema.py)
Paper   : Methods, claim parsing.

------------------------------------------------------------------------
Parse LLM-generated report prose into typed Claim objects that
claim_schema.py's deterministic verifiers can check. Rule-based; no LLM.

Sentence classification (first rule that matches decides the claim TYPE):
  1. procedural   -- describes the detection process (PROCEDURAL_MARKERS).
                     The rank rule is not applied, but facts it states about
                     a named taxon (counts, frames, confidence) are checked.
  2. aggregative  -- a community statistic (Shannon, Simpson, richness,
                     dominance share, low-confidence share, dropped frames).
  3. interpretive -- contains an inference cue (INTERPRETIVE_CUES).
  4. extractive   -- names a taxon of the record (or the candidate species
                     of a backed-off entry): one claim per name found.
  5. otherwise a sentence of more than six words is interpretive.
In addition, facts stated inside interpretive, aggregative and procedural
sentences (counts, frames, confidence, common names) are checked as extra
extractive claims, a Latin binomial that is not in the record is flagged,
and a sentence that refers to "this species/family" is tied to the last
single taxon named.

Round 5 (second generator model, fitted on the 4 Mistral development reports
only; see mistral_results.md):
  a. a MaxN cue applies only to the number in its own phrase (context stops
     at a comma or " and "); a second count of the other field (tracks /
     MaxN) is checked too; "a single frame with the highest number" is MaxN 1;
  b. "X% of the detections" in a sentence that names no taxon and does not
     mention dominance is the low-confidence share if the sentence mentions
     low confidence, otherwise no claim;
  c. common names also from "Name (Binomial)", "Binomial, or the Name," and
     "Binomial, the Name,";
  d. "this/these + up to 2 words + species|fish|predator|taxon|group" refers
     back to the last single taxon named;
  e. family common names ("a family of jackfish, Lutjanidae") are checked
     against FAMILY_COMMON_NAMES (soft warning).
"""
import re
from claim_schema import Claim, ClaimType, SurveyEvidence

PROCEDURAL_MARKERS = [
    r"attempted to back ?off from",
    r"could not confirm",
    r"backed off from",
    r"backoff reason",
    r"below the threshold",
    r"insufficient confidence",
    r"rather than a species-level",
    r"attempted to identify (?:this|it) as",
    r"classified at the family level instead",
    r"classified as \w+ instead",
    r"due to (?:the )?lower confidence",
    r"initially attempted",
    # added after auditing real reports: sentences that name a candidate
    # species while saying it was not confirmed describe the process
    r"below the (?:[\w.]+ ){0,2}threshold",
    r"based on a (?:lower|low)[- ]confidence detection",
    r"(?:short of|failed to meet|did not meet|does not meet|not meet).{0,40}threshold",
    r"\b(?:neither|none)\b.{0,40}\bmet\b.{0,40}threshold",
    r"(?:insufficient|not sufficient|too low).{0,30}(?:confirm|identif|definitive)",
    r"could not (?:\w+ ){0,2}(?:assign|confirm|identify|distinguish)",
    r"(?:was|were) not (?:confirmed|identified with certainty|confidently (?:identified|distinguishable))",
    r"backtracked from",
    r"excluded due to",
    r"due to (?:the )?confidence threshold",
    r"the system (?:suggested|inferred)",
]

HEDGE_WORDS = [
    "likely", "possibly", "appears to", "may", "suggest", "consistent with",
    "unidentified", "uncertain", "tentative", "probable", "seems to",
    "could indicate", "potentially", "though", "further investigation",
    "less confidently", "less common", "cryptic", "remains uncertain",
    "may be a", "could be",
]

INTERPRETIVE_CUES = [
    "suggests", "suggest", "indicates", "consistent with", "this pattern",
    "overall", "these observations", "together", "combined with",
    "reflects", "may reflect", "may support", "may be", "could indicate",
    "further investigation", "would be needed", "limits the ability",
    "possibly due to", "highlighting",
]

# Genera of the detector classes, used to recognise a Latin binomial whose
# genus belongs to the survey vocabulary.
KNOWN_GENERA = {
    "balistes", "calamus", "caranx", "centropristis", "chaetodon", "chromis",
    "epinephelus", "haemulon", "halichoeres", "holacanthus", "hyporthodus",
    "lachnolaimus", "lutjanus", "malacanthus", "mycteroperca", "opistognathus",
    "pagrus", "priacanthus", "pristigenys", "pristipomoides", "prognathodes",
    "pronotogrammus", "ptereleotris", "pterois", "rhomboplites", "seriola",
    "serranus", "stenotomus", "selene",
}
_LATIN_EPITHET = re.compile(r"[a-z]{3,}(?:us|um|is|ii|ae|ax|ex|ensis|ata|ta|i|a)")

# Reference back to a taxon named earlier ("this species", "it", "these").
PRONOUN_RE = re.compile(
    r"^(?:this|these|it|its|they|their|such)\b"
    r"|\b(?:this|that|these)\s+(?:species|family|families|taxon|taxa|group|groups"
    r"|genus|identification|detection|detections|entry)\b"
    r"|\bthe\s+(?:species|family|taxon|group)\s+(?:was|were|is|has|had)\b"
    # (d) "this pelagic predator", "these small reef fish"
    r"|\b(?:this|these)\s+(?:[a-z][\w-]*\s+){0,2}(?:species|fish|predators?|taxon|groups?)\b",
    re.I)
STAT_REF_RE = re.compile(
    r"\b(?:this|that|the)\s+(?:value|index|statistic|figure|measure)\b", re.I)

# ---------------------------------------------------------------- numbers
_NUM_WORD = (r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
             r"(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
             r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
             r"|eighteen|nineteen|ten|one|two|three|four|five|six|seven|eight|nine)")
_NUM_RE = re.compile(r"(?<![\d.])(?:\b(\d+)\b(?!\.\d)|\b(" + _NUM_WORD + r")\b)", re.I)
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
          "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
          "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
          "seventy": 70, "eighty": 80, "ninety": 90}


def word_to_int(w: str):
    parts = re.split(r"[-\s]+", w.strip().lower())
    if not parts or any(p not in _WORDS for p in parts):
        return None
    return sum(_WORDS[p] for p in parts)


def find_numbers(text: str):
    """(value, start, end) for digit numbers and number words up to ninety-nine."""
    out = []
    for m in _NUM_RE.finditer(text):
        if m.group(1):
            out.append((int(m.group(1)), m.start(), m.end()))
        else:
            v = word_to_int(m.group(2))
            if v is not None:
                out.append((v, m.start(), m.end()))
    return out


# ---------------------------------------------------------------- sentences
# Sentence split used everywhere (verifier, annotation sheet, judge): strip markdown, split after . ! ? before a capital.
def split_sentences(text: str) -> list:
    text = re.sub(r"[*_#]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sents if s.strip()]


# Sentences about method or purpose make no claim about the data.
def is_procedural(sentence: str) -> bool:
    s = sentence.lower()
    return any(re.search(p, s) for p in PROCEDURAL_MARKERS)


def candidates(sp):
    """All candidate species of a backed-off entry (several when classes
    that back off to the same family were merged)."""
    out = [sp.backed_off_from] if sp.backed_off_from else []
    return out + [c for c in (getattr(sp, "other_candidates", None) or []) if c]


def find_taxon_mentions(sentence: str, ev: SurveyEvidence):
    """(species, position, length) for each evidence taxon, or the candidate
    species of a backed-off entry, named in the sentence."""
    hits = []
    low = sentence.lower()
    for sp in ev.species:
        idx = low.find(sp.taxon.lower())
        if idx >= 0:
            hits.append((sp, idx, len(sp.taxon)))
        for cand in candidates(sp):
            idx2 = low.find(cand.lower())
            if idx2 >= 0:
                hits.append((sp, idx2, len(cand)))
    return sorted(hits, key=lambda h: h[1])


def find_unlisted_species(sentence: str, ev: SurveyEvidence):
    """Latin binomials whose genus is in the survey vocabulary but which are
    neither a taxon of the record nor the candidate of a backed-off entry."""
    listed = {sp.taxon.lower() for sp in ev.species}
    listed |= {c.lower() for sp in ev.species for c in candidates(sp)}
    genera = {n.split()[0] for n in listed} | KNOWN_GENERA
    out = []
    for m in re.finditer(r"\b([A-Z][a-z]{3,})\s+([a-z]{4,})\b", sentence):
        genus, epithet = m.group(1).lower(), m.group(2)
        if genus not in genera or not _LATIN_EPITHET.fullmatch(epithet):
            continue
        name = f"{genus} {epithet}"
        if name in listed or name in out:
            continue
        out.append(name)
    return [n[0].upper() + n[1:] for n in out]


# ---------------------------------------------------------------- extractors
# (a) a frame phrase with no number that states MaxN = 1:
# "a single frame with the highest number of detections"
_SINGLE_FRAME_MAXN = re.compile(
    r"\b(?:a\s+single|only\s+one|one)\s+frame\s+with\s+the\s+"
    r"(?:highest|greatest|largest|maximum|most)\b", re.I)


def extract_counts(window: str, full_sentence: str = None, window_start: int = 0):
    """Every count in the window that has a unit, as (value, field) in order
    of position. field is "tracks" (individuals/unique tracks) or "maxn"
    (the maximum in one frame). A bare number is not a count claim, so "the
    only one that met the threshold" is not read as a count of one.
    Percentages, frame numbers, and "four other species" are skipped. Context
    is read from the full sentence at the number's true position, not from
    the truncated window. A MaxN cue ("maximum", "single frame", ...) applies
    only within the number's own phrase: the context stops at a comma or
    " and ", so in "7 unique tracks and a single frame with ..." 7 is a
    track count."""
    ctx = full_sentence if full_sentence is not None else window
    off = window_start if full_sentence is not None else 0
    found = []
    for val, s, e in find_numbers(window):
        abs_s, abs_e = s + off, e + off
        after = ctx[abs_e:abs_e + 90]
        low = after.lower()
        if re.match(r"\s*(?:%|percent)", low):
            continue
        if re.match(r"\s*(?:other|more|additional|different|further)\s+"
                    r"(?:species|taxa|taxon|famil)", low):
            continue
        if re.match(r"\s*frames?\b", low):
            continue
        clause = re.split(r"[.,;:()]|\band\b", low)[0]
        before = re.split(r"[,;:(]|\band\b", ctx[max(0, abs_s - 30):abs_s].lower())[-1]
        before_max = bool(re.search(r"\b(?:maximum|maxn)\b", before))
        maxn = before_max or bool(re.search(
            r"single frame|any frame|one frame|per frame|simultaneous|at once|maxn",
            clause))
        unit = re.match(r"\s*(?:unique\s+|distinct\s+|individual\s+)?"
                        r"(?:tracks?|individuals?|fish(?:es)?|animals?|specimens?)\b", low)
        if unit:
            found.append((s, val, "maxn" if maxn else "tracks"))
        elif before_max:
            found.append((s, val, "maxn"))
        elif re.match(r"\s*[A-Z][a-z]{3,}\s+[a-z]{4,}", after):  # "Seven Lutjanus campechanus"
            found.append((s, val, "maxn" if maxn else "tracks"))
    for m in _SINGLE_FRAME_MAXN.finditer(window):
        found.append((m.start(), 1, "maxn"))
    return [(v, f) for _, v, f in sorted(found)]


def extract_count(window: str, full_sentence: str = None, window_start: int = 0):
    """First count in the window that has a unit, as (value, field)."""
    got = extract_counts(window, full_sentence, window_start)
    return got[0] if got else (None, None)


def split_counts(counts):
    """(first value, first field, extra counts): the extras are the first
    count of each OTHER field, so one claim can carry both a track count and
    a MaxN."""
    if not counts:
        return None, None, []
    (v0, f0), extra, seen = counts[0], [], set()
    for v, f in counts[1:]:
        if f != f0 and f not in seen:
            extra.append((v, f))
            seen.add(f)
    return v0, f0, extra


# A number followed by 'frames' is a frames-present claim, unless it means 'at a time'.
def extract_frame_count(window: str, full_sentence: str = None, window_start: int = 0):
    ctx = full_sentence if full_sentence is not None else window
    off = window_start if full_sentence is not None else 0
    for val, s, e in find_numbers(window):
        tail = ctx[e + off:e + off + 40].lower()
        if re.match(r"\s+frames?\b", tail) and not re.match(r"\s+frames?\s+(?:at\s+(?:a|one)\s+time|simultaneously)", tail):
            return val
    return None


_CONF_RE = re.compile(
    r"confidence(?:\s+(?:score|level|value))?(?:\s+(?:of|was|is|at|=|:))?\s*"
    r"(?:approximately\s+|about\s+|around\s+)?(\d?\.\d+)", re.I)
_CONF_RE2 = re.compile(r"(\d?\.\d+)\s+(?:mean\s+)?confidence", re.I)


def extract_confidence(segment: str):
    m = _CONF_RE.search(segment) or _CONF_RE2.search(segment)
    return float(m.group(1)) if m else None


_NAME_STOP = ("species", "level", "family", "genus", "rank", "confidence", "track",
              "frame", "detect", "observ", "candidate", "backed", "threshold",
              "unidentified", "identification",
              # (c) appositives that are descriptions, not names
              "taxon", "taxa", "dominant", "abundan", "prevalent", "numerous",
              "most ", "least ", "only ", "second", "individual", "survey",
              "evidence", "record", "entry", "presence", "total", "count", "number")
_NAME_WORD = r"[A-Za-z][A-Za-z'\-]*"
_NAME4 = rf"({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,3}})"        # up to 4 words
_NAME_END = r"(?=\s*[,.;)]|\s+(?:which|was|were|with|that|and|is|are|had|has|though|but)\b)"
# words that end the run of words before "(Binomial)": the name is what follows
_NAME_CUT = {"the", "a", "an", "and", "or", "of", "by", "was", "were", "is", "are",
             "as", "with", "including", "included", "includes", "from", "to", "that",
             "which", "like", "such", "namely", "also", "in", "for", "its", "their"}


# Reject candidate common names that are really Latin names or stop words.
def _clean_name(name: str, taxon_names=()):
    name = name.strip().lower()
    if not name or any(w in name + " " for w in _NAME_STOP):
        return None
    # a Latin family or a record taxon in the slot is not a common name
    if re.search(r"(?:idae|inae)\b", name) or any(t in name for t in taxon_names):
        return None
    return name


def extract_common_name(after_taxon: str, taxon_names=()):
    """A common name given right after a taxon: 'X (red snapper)',
    'X, commonly known as the red snapper', 'X, or the red snapper,' or
    'X, the red snapper,'."""
    m = re.match(r"\s*\(([A-Za-z][A-Za-z \-']{2,40})\)", after_taxon)
    if not m:
        m = re.match(r"\s*,?\s*(?:also |commonly |often |sometimes )?known as "
                     r"(?:the |a |an )?([A-Za-z][A-Za-z \-']{2,40}?)"
                     r"(?=\s*[,.;]|\s+(?:which|was|were|with|that|and)\b)", after_taxon)
    if not m:
        m = re.match(rf"\s*,\s*or\s+(?:the\s+|a\s+|an\s+)?{_NAME4}{_NAME_END}", after_taxon)
    if not m:
        m = re.match(rf"\s*,\s*(?:the|a|an)\s+{_NAME4}\s*,", after_taxon)
    if not m:
        return None
    return _clean_name(m.group(1), taxon_names)


def extract_common_name_before(before_taxon: str, after_taxon: str, taxon_names=()):
    """(c) 'Yellowfin Tuna (Caranx crysos)': a name of up to 4 words right
    before '(' with the taxon closed by ')'."""
    if not re.match(r"\s*\)", after_taxon):
        return None
    m = re.search(rf"((?:{_NAME_WORD}\s+){{0,3}}{_NAME_WORD})\s*\(\s*$", before_taxon)
    if not m:
        return None
    words = m.group(1).split()
    for i in range(len(words) - 1, -1, -1):
        if words[i].lower() in _NAME_CUT:
            words = words[i + 1:]
            break
    return _clean_name(" ".join(words), taxon_names) if words else None


def extract_family_common_name(before_taxon: str, after_taxon: str, taxon_names=()):
    """(e) 'a family of jackfish, Lutjanidae' or 'Lutjanidae, a family of
    snappers'. ('Lutjanidae (snappers)' and 'snappers (Lutjanidae)' are found
    by the two functions above.)"""
    m = re.search(rf"\b(?:a|the)\s+family\s+of\s+{_NAME4}\s*,\s*$", before_taxon, re.I)
    if not m:
        m = re.match(rf"\s*,\s*(?:a|the)\s+family\s+of\s+{_NAME4}{_NAME_END}", after_taxon, re.I)
    if not m:
        return None
    name = m.group(1).strip().lower()
    if re.search(r"(?:idae|inae)\b", name) or any(t in name for t in taxon_names):
        return None
    return name


_STAT_PATTERNS = {
    "shannon": r"shannon(?:\s+diversity)?(?:\s+index)?\s*,?\s*(?:of\s+|is\s+|was\s+|=\s*|:\s*|at\s+)?(?:approximately\s+)?(-?\d+\.?\d*)",
    "richness": r"richness\s*,?\s*(?:was\s+recorded\s+as\s+|of\s+|is\s+|was\s+|=\s*|:\s*|at\s+)?(?:approximately\s+)?([\w-]+)",
    "simpson": r"simpson(?:\s+diversity)?(?:\s+index)?\s*,?\s*(?:of\s+|is\s+|was\s+|=\s*|:\s*|at\s+)?(?:approximately\s+)?(-?\d+\.?\d*)",
    "coverage_low_conf": r"(\d+)%\s+of\s+(?:all\s+|the\s+|these\s+)?detections?\s+(?:were\s+|was\s+)?(?:classified\s+as\s+|at\s+a\s+|as\s+|at\s+)?low.confidence",
    "total_tracks": r"total\s+of\s+(\d+)\s+(?:unique\s+)?(?:tracks|individuals)\s+across\s+all\s+(?:species|taxa)",
    "dominance_frac": r"(\d+)%\s+of\s+(?:all\s+|the\s+)?(?:individual\s+)?(?:individuals|detections)(?!\s+(?:were|was|at|as|classified)\b)",
    "coverage_dropped": r"(\d+)\s+frames?\s+(?:were\s+)?dropped",
}


def extract_stat_claims(sentence: str, ev: SurveyEvidence):
    """Every community statistic stated in the sentence, as (stat, value, taxon)."""
    out, s = [], sentence.lower()
    for stat in _STAT_PATTERNS:
        got = _stat_match(stat, s, sentence, ev)
        if got is not None and not any(o[:2] == got[:2] for o in out):
            out.append(got)
    return out


def extract_stat_claim(sentence: str, ev: SurveyEvidence):
    """First statistic only (kept for older callers)."""
    got = extract_stat_claims(sentence, ev)
    return got[0] if got else (None, None, None)


def _stat_match(stat, s, sentence, ev):
    """(stat, value, taxon) for one statistic type, or None. For a dominance
    share the taxon is the single taxon named in the sentence, if any, so the
    share is checked against that taxon and not just against the dominant one."""
    for pat in [_STAT_PATTERNS[stat]]:
        m = re.search(pat, s)
        if not m:
            continue
        raw = m.group(1)
        try:
            val = float(raw)
        except ValueError:
            val = word_to_int(raw)
            if val is None:
                continue
        if stat in ("dominance_frac", "coverage_low_conf"):
            val = val / 100.0
        taxon = None
        if stat == "dominance_frac":
            named = {sp.taxon for sp, _, _ in find_taxon_mentions(sentence, ev)}
            if len(named) == 1:
                taxon = next(iter(named))
            # (b) "13% of the detections fell into this category": a share of
            # DETECTIONS in a sentence that names no taxon and says nothing of
            # dominance is not a dominance share. It is the low-confidence
            # share if the sentence says so; otherwise no claim is made.
            # A sentence that refers to a taxon by pronoun ("This family
            # accounted for 90% of all individual detections") keeps the
            # dominance reading.
            if (not named and m.group(0).endswith("detections")
                    and not re.search(r"\bdominan", s) and not PRONOUN_RE.search(sentence)):
                if re.search(r"low[\s-]*confidence", s):
                    return "coverage_low_conf", float(val), None
                return None
        return stat, float(val), taxon
    return None


# ---------------------------------------------------------------- claims
def taxon_claims(sent, ev, mentions, rank_rule=True, only_payload=False):
    """One extractive claim per taxon name in the sentence. With only_payload,
    a claim is made only if the sentence states something checkable about the
    taxon (a count, frames, confidence, common name, or species rank)."""
    claims = []
    taxon_names = {s.taxon.lower() for s in ev.species} | {
        c.lower() for s in ev.species for c in candidates(s)}
    for i, (sp, pos, length) in enumerate(mentions):
        end_pos = mentions[i + 1][1] if i + 1 < len(mentions) else len(sent)
        end_pos = max(end_pos, pos + length)
        prev_end = mentions[i - 1][1] + mentions[i - 1][2] if i > 0 else 0
        ws = max(0, pos - 10)
        window = sent[ws:min(pos + 80, end_pos)]
        # first count: the 80-character window, as before; a second count of
        # the other field may be anywhere up to the next taxon named
        if extract_counts(window, sent, ws):
            cnt, field, extra = split_counts(extract_counts(sent[ws:end_pos], sent, ws))
        else:
            cnt, field, extra = None, None, []
        frames = extract_frame_count(window, sent, ws)
        conf = extract_confidence(sent[pos:end_pos])
        after, before = sent[pos + length:end_pos], sent[min(prev_end, pos):pos]
        cname = (extract_common_name(after, taxon_names)
                 or extract_common_name_before(before, sent[pos + length:], taxon_names))
        if sp.rank == "family" and cname is None:
            cname = extract_family_common_name(before, after, taxon_names)
        if sent[pos:pos + length].lower() != sp.taxon.lower() and sp.rank != "species":
            cname = None   # named by its candidate species: candidate names are not checked
        if rank_rule and any(c.lower() in sent.lower() for c in candidates(sp)):
            asserted_rank = "species"
        else:
            asserted_rank = sp.rank
        payload = (cnt is not None or frames is not None or conf is not None
                   or cname is not None
                   or (asserted_rank == "species" and sp.rank != "species"))
        if only_payload and not payload:
            continue
        prev = next((c for c in claims if c.referenced_taxon == sp.taxon), None)
        if prev is not None:   # another name of the same entry: merge, do not count twice
            if prev.asserted_count is None:
                prev.asserted_count, prev.asserted_count_field = cnt, field
                prev.extra_counts = prev.extra_counts or extra
            prev.asserted_count_field = prev.asserted_count_field or field
            prev.asserted_frames = prev.asserted_frames if prev.asserted_frames is not None else frames
            prev.asserted_conf = prev.asserted_conf if prev.asserted_conf is not None else conf
            prev.common_name = prev.common_name or cname
            if asserted_rank == "species":
                prev.asserted_rank = "species"
            continue
        claims.append(Claim(
            text=sent, claim_type=ClaimType.EXTRACTIVE,
            referenced_taxon=sp.taxon, asserted_count=cnt,
            asserted_count_field=field, asserted_rank=asserted_rank,
            asserted_frames=frames, asserted_conf=conf, common_name=cname,
            extra_counts=extra))
    return claims


def pronoun_claims(sent, sp):
    """Facts in a sentence about 'this species/family', tied to the last
    single taxon named."""
    cnt, field, extra = split_counts(extract_counts(sent, sent, 0))
    frames = extract_frame_count(sent, sent, 0)
    conf = extract_confidence(sent)
    if cnt is None and frames is None and conf is None:
        return []
    return [Claim(text=sent, claim_type=ClaimType.EXTRACTIVE,
                  referenced_taxon=sp.taxon, asserted_count=cnt,
                  asserted_count_field=field, asserted_rank=sp.rank,
                  asserted_frames=frames, asserted_conf=conf, extra_counts=extra)]


def link_citations(sentence: str, prior_claims: list, last_taxon=None) -> list:
    """Citations of an interpretive sentence, in order of preference:
    1. entity overlap: a taxon name or statistic keyword shared with a
       prior claim;
    2. a reference to a statistic ("this value") -> the latest aggregative claim;
    3. a reference to a taxon ("this species", "it") -> claims about the last
       single taxon named;
    4. otherwise a community-level sentence -> the latest aggregative claim.
    This replaces an earlier rule that cited the two preceding claims, which
    attached unrelated backed-off claims to sentences about other taxa."""
    s_lower = sentence.lower()
    stat_words = {
        "shannon": "shannon", "richness": "richness", "simpson": "simpson",
        "dominance_frac": "dominan", "coverage_low_conf": "low-confidence",
        "coverage_dropped": "dropped",
    }
    matched = []
    for i, c in enumerate(prior_claims):
        if c.referenced_taxon and c.claim_type in (ClaimType.EXTRACTIVE, ClaimType.AGGREGATIVE):
            if c.referenced_taxon.lower() in s_lower:
                matched.append(i)
        if c.claim_type == ClaimType.AGGREGATIVE and c.referenced_stat:
            if stat_words.get(c.referenced_stat, c.referenced_stat) in s_lower:
                matched.append(i)
    if matched:
        return sorted(set(matched))

    agg = [i for i, c in enumerate(prior_claims) if c.claim_type == ClaimType.AGGREGATIVE]
    # a community statistic about no particular taxon is preferred, so that a
    # community-level sentence does not inherit one taxon's backoff
    pure = [i for i in agg if not prior_claims[i].referenced_taxon] or agg
    if STAT_REF_RE.search(sentence) and agg:
        return pure[-1:]
    if last_taxon is not None and PRONOUN_RE.search(sentence):
        idx = [i for i, c in enumerate(prior_claims)
               if c.claim_type == ClaimType.EXTRACTIVE and c.referenced_taxon == last_taxon.taxon]
        if idx:
            return idx[-1:]
    return pure[-1:]


# Main entry: sentence by sentence, find taxa, extract claims, resolve pronouns, link citations.
def parse_report(text: str, ev: SurveyEvidence) -> list:
    sentences = split_sentences(text)
    claims = []
    last_taxon = None  # the single taxon named most recently

    for sent in sentences:
        mentions = find_taxon_mentions(sent, ev)
        named = {sp.taxon: sp for sp, _, _ in mentions}
        s_lower = sent.lower()

        for name in find_unlisted_species(sent, ev):
            claims.append(Claim(text=sent, claim_type=ClaimType.EXTRACTIVE,
                                referenced_taxon=name, asserted_rank="species"))

        # Track the single taxon named most recently, for 'this species' / 'these fish'.
        def remember():
            nonlocal last_taxon
            if len(named) == 1:
                last_taxon = next(iter(named.values()))
            elif len(named) > 1:
                last_taxon = None

        if is_procedural(sent):
            extra = taxon_claims(sent, ev, mentions, rank_rule=False, only_payload=True)
            if not extra and not mentions and last_taxon is not None and PRONOUN_RE.search(sent):
                extra = pronoun_claims(sent, last_taxon)
            claims.extend(extra)
            remember()
            continue

        stats = extract_stat_claims(sent, ev)
        if stats:
            for stat, val, stat_taxon in stats:
                claims.append(Claim(text=sent, claim_type=ClaimType.AGGREGATIVE,
                                    referenced_stat=stat, asserted_value=val,
                                    referenced_taxon=stat_taxon))
            claims.extend(taxon_claims(sent, ev, mentions, rank_rule=True, only_payload=True))
            remember()
            continue

        has_cue = any(cue in s_lower for cue in INTERPRETIVE_CUES)

        if not has_cue and mentions:
            claims.extend(taxon_claims(sent, ev, mentions, rank_rule=True, only_payload=False))
            remember()
            continue

        if has_cue or len(sent.split()) > 6:
            if mentions:
                claims.extend(taxon_claims(sent, ev, mentions, rank_rule=True, only_payload=True))
            elif last_taxon is not None and PRONOUN_RE.search(sent):
                claims.extend(pronoun_claims(sent, last_taxon))
            hedges = [w for w in HEDGE_WORDS if w in s_lower]
            cites = link_citations(sent, claims, last_taxon)
            claims.append(Claim(text=sent, claim_type=ClaimType.INTERPRETIVE,
                                cites=cites, hedge_words=hedges))
        remember()

    return claims
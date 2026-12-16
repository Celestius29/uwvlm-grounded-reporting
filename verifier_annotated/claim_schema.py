"""

RELEASE HEADER (annotated copy -- NOT the file the code imports)
This is a commented copy of claim_schema.py. The original is kept unchanged
in the release root because its SHA-256 is frozen in verifier_freeze.txt;
the logic here is identical (checked: same syntax tree).
Purpose : Data classes for the evidence record (SpeciesEvidence,
          DiversityEvidence, SurveyEvidence) and for claims and verdicts, plus
          the checks: each claim is supported, a hard failure (contradicts the
          record) or a soft warning (missing hedge, missing citation, wrong
          common name).
Inputs  : Claim list, SurveyEvidence
Outputs : list of VerificationResult; summarize() gives counts per claim type
Paper   : Methods, claim verification.

"""
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


@dataclass
# One reported taxon: rank, backoff (rejected guess + reason), counts, confidence.
class SpeciesEvidence:
    taxon: str
    rank: str
    backed_off_from: Optional[str] = None
    backoff_reason: Optional[str] = None
    count_unique_tracks: int = 0
    count_max_frame: int = 0
    conf_mean: float = 0.0
    conf_min: float = 0.0
    frames_present: int = 0
    occupancy_frac: float = 0.0
    other_candidates: list = field(default_factory=list)  # further candidate species merged into this entry


@dataclass
class DiversityEvidence:
    richness: int
    shannon: float
    simpson: float
    dominance_taxon: str
    dominance_frac: float


@dataclass
class SurveyEvidence:
    survey_id: str
    species: list
    diversity: DiversityEvidence
    coverage_low_conf_frac: float
    coverage_frames_dropped: int


class ClaimType(str, Enum):
    EXTRACTIVE = "extractive"
    AGGREGATIVE = "aggregative"
    INTERPRETIVE = "interpretive"


@dataclass
class Claim:
    text: str
    claim_type: ClaimType
    referenced_taxon: Optional[str] = None
    asserted_count: Optional[int] = None
    asserted_count_field: Optional[str] = None  # "tracks", "maxn", or None (either)
    asserted_rank: Optional[str] = None
    asserted_frames: Optional[int] = None
    asserted_conf: Optional[float] = None
    common_name: Optional[str] = None
    referenced_stat: Optional[str] = None
    asserted_value: Optional[float] = None
    cites: list = field(default_factory=list)
    hedge_words: list = field(default_factory=list)
    # further counts stated for the same taxon in the same phrase group, as
    # (value, field), e.g. "7 unique tracks and a maximum frame count of one"
    # gives asserted_count=7/"tracks" and extra_counts=[(1, "maxn")]
    extra_counts: list = field(default_factory=list)


@dataclass
class VerificationResult:
    claim_index: int
    claim_type: ClaimType
    supported: bool
    reason: str
    severity: str = "fail"


KNOWN_FAMILIES = {
    "Lutjanidae", "Sparidae", "Carangidae", "Serranidae", "Epinephelidae",
    "Chaetodontidae", "Labridae", "Priacanthidae", "Anthiadidae",
    "Pomacanthidae", "Balistidae", "Haemulidae",
}
FAMILY_NAME_MAP = {}
for _name in KNOWN_FAMILIES:
    FAMILY_NAME_MAP[_name.lower()] = _name
    if _name.endswith("idae"):
        FAMILY_NAME_MAP[_name[:-2].lower()] = _name

# Reference common names for the species-level detector classes. DRAFT:
# compiled from general knowledge and meant to be reviewed by a fisheries
# biologist (or checked against WoRMS/FishBase vernacular names) before the
# list is treated as authoritative. A common name given for a taxon that is
# in this table but not in its set is reported as a soft warning; taxa not
# in the table are not checked.
# Accepted English names per species (wrong name -> soft warning).
COMMON_NAMES = {
    "Lutjanus campechanus": {"northern red snapper", "red snapper", "campeche snapper"},
    "Rhomboplites aurorubens": {"vermilion snapper", "beeliner"},
    "Lutjanus griseus": {"gray snapper", "grey snapper", "mangrove snapper"},
    "Lutjanus synagris": {"lane snapper"},
    "Balistes capriscus": {"gray triggerfish", "grey triggerfish", "triggerfish"},
    "Caranx crysos": {"blue runner", "hardtail", "hardtail jack"},
    "Seriola dumerili": {"greater amberjack", "amberjack"},
    "Seriola rivoliana": {"almaco jack", "longfin yellowtail"},
    "Calamus leucosteus": {"whitebone porgy", "porgy"},
    "Calamus nodosus": {"knobbed porgy", "porgy"},
    "Pagrus pagrus": {"red porgy", "porgy"},
    "Stenotomus caprinus": {"longspine porgy", "porgy"},
    "Mycteroperca phenax": {"scamp", "scamp grouper", "grouper"},
    "Mycteroperca microlepis": {"gag", "gag grouper", "grouper"},
    "Epinephelus morio": {"red grouper", "grouper"},
    "Hyporthodus flavolimbatus": {"yellowedge grouper", "grouper"},
    "Centropristis philadelphica": {"rock sea bass", "sea bass"},
    "Serranus annularis": {"orangeback bass", "sea bass"},
    "Serranus phoebe": {"tattler", "tattler bass", "sea bass"},
    "Serranus subligarius": {"belted sandfish", "sandfish"},
    "Chaetodon ocellatus": {"spotfin butterflyfish", "butterflyfish"},
    "Chaetodon sedentarius": {"reef butterflyfish", "butterflyfish"},
    "Holacanthus bermudensis": {"blue angelfish", "angelfish"},
    "Halichoeres bivittatus": {"slippery dick", "wrasse"},
    "Lachnolaimus maximus": {"hogfish"},
    "Malacanthus plumieri": {"sand tilefish", "tilefish"},
    "Priacanthus arenatus": {"bigeye", "atlantic bigeye"},
    "Pristigenys alta": {"short bigeye", "bigeye"},
    "Prognathodes aya": {"bank butterflyfish", "butterflyfish"},
    "Haemulon aurolineatum": {"tomtate", "grunt"},
    "Pronotogrammus martinicensis": {"roughtongue bass"},
}


# Reference common names for the family-level entries (KNOWN_FAMILIES). Same
# DRAFT status as COMMON_NAMES. Checked only where the parser extracts a
# name in "a family of <name>, <Family>", "<Family>, a family of <name>",
# "<Family> (<name>)" or "<name> (<Family>)"; a wrong one is a soft warning.
FAMILY_COMMON_NAMES = {
    "Lutjanidae": {"snappers", "snapper"},
    "Sparidae": {"porgies", "porgy", "seabreams", "sea breams", "breams"},
    "Carangidae": {"jacks", "jack", "jackfish", "pompanos", "trevallies", "amberjacks"},
    "Serranidae": {"sea basses", "sea bass", "seabasses", "basses", "groupers", "grouper"},
    "Epinephelidae": {"groupers", "grouper"},
    "Chaetodontidae": {"butterflyfishes", "butterflyfish"},
    "Labridae": {"wrasses", "wrasse"},
    "Priacanthidae": {"bigeyes", "bigeye", "catalufas"},
    "Anthiadidae": {"anthias", "anthiases", "basslets"},
    "Pomacanthidae": {"angelfishes", "angelfish"},
    "Balistidae": {"triggerfishes", "triggerfish"},
    "Haemulidae": {"grunts", "grunt"},
}


def _name_ok(name: str, allowed) -> bool:
    n = re.sub(r"^(?:the|a|an)\s+", "", name.lower().strip())
    return any(a in n or n in a for a in allowed)


def taxon_share(ev: SurveyEvidence, taxon: str):
    """Share of all unique tracks held by one taxon. The dominant taxon uses
    the stored dominance share, so the two always agree."""
    if taxon == ev.diversity.dominance_taxon:
        return ev.diversity.dominance_frac
    total = sum(s.count_unique_tracks for s in ev.species)
    sp = next((s for s in ev.species if s.taxon == taxon), None)
    if sp is None or total == 0:
        return None
    return sp.count_unique_tracks / total


# Interpretive claims: a family named in the text must match the taxa it refers to.
def check_family_consistency(claim: Claim, all_claims, ev: SurveyEvidence):
    # Interpretive claims only. An extractive claim's own taxon name is, by
    # construction, literally present in its sentence, so the check cannot
    # help there, and running it on extractive claims flagged sentences that
    # merely list several correct families together.
    if claim.claim_type != ClaimType.INTERPRETIVE:
        return None

    text_lower = claim.text.lower()
    mentioned = {full for key, full in FAMILY_NAME_MAP.items()
                 if re.search(rf"\b{re.escape(key)}\b", text_lower)}
    if not mentioned:
        return None

    linked_species = []
    for i in claim.cites:
        if 0 <= i < len(all_claims):
            c = all_claims[i]
            if c.claim_type == ClaimType.EXTRACTIVE and c.referenced_taxon:
                sp = next((s for s in ev.species if s.taxon == c.referenced_taxon), None)
                if sp and sp.backed_off_from:
                    linked_species.append(sp)

    # A family name is wrong only if it is neither a cited entry nor any
    # other entry of the record: a sentence may name several families that
    # were all detected (e.g. "the Lutjanidae and Sparidae families").
    if not linked_species:
        return None
    allowed = {sp.taxon for sp in linked_species} | {s.taxon for s in ev.species}
    for fam in sorted(mentioned):
        if fam not in allowed:
            sp = linked_species[0]
            return VerificationResult(-1, claim.claim_type, False,
                f"asserts family '{fam}' but evidence shows this backed-off "
                f"detection resolved to family '{sp.taxon}' -- wrong family name")
    return None


# Per-taxon claim: taxon in record? rank not finer than recorded? counts, frames, confidence, common name.
def verify_extractive(claim: Claim, ev: SurveyEvidence) -> VerificationResult:
    sp = next((s for s in ev.species if s.taxon == claim.referenced_taxon), None)
    if sp is None:
        return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
            f"'{claim.referenced_taxon}' not present in evidence at all")

    if claim.asserted_rank and sp.rank != claim.asserted_rank:
        rank_order = ["order", "family", "genus", "species"]
        if rank_order.index(claim.asserted_rank) > rank_order.index(sp.rank):
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"claim asserts rank='{claim.asserted_rank}' but detector only "
                f"resolved to rank='{sp.rank}' (backoff_reason={sp.backoff_reason})")

    counts = ([(claim.asserted_count, claim.asserted_count_field)]
              if claim.asserted_count is not None else []) + list(claim.extra_counts or [])
    for n, f in counts:
        if f == "tracks":
            if n != sp.count_unique_tracks:
                return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                    f"count {n} as unique tracks does not match "
                    f"unique_tracks={sp.count_unique_tracks}")
        elif f == "maxn":
            if n != sp.count_max_frame:
                return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                    f"count {n} as the maximum in one frame does not match "
                    f"max_frame={sp.count_max_frame}")
        elif n not in (sp.count_unique_tracks, sp.count_max_frame):
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"count {n} matches neither unique_tracks="
                f"{sp.count_unique_tracks} nor max_frame={sp.count_max_frame}")

    if claim.asserted_frames is not None:
        if claim.asserted_frames != sp.frames_present:
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"claim asserts {claim.asserted_frames} frames present, "
                f"evidence shows frames_present={sp.frames_present}")

    if claim.asserted_conf is not None:
        c = claim.asserted_conf
        if abs(c - sp.conf_mean) > 0.02 and abs(c - sp.conf_min) > 0.02:
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"claim asserts confidence {c:.2f}, evidence shows "
                f"conf_mean={sp.conf_mean:.2f}")

    if claim.common_name and sp.rank == "species":
        allowed = COMMON_NAMES.get(sp.taxon)
        if allowed and not _name_ok(claim.common_name, allowed):
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"common name '{claim.common_name}' is not in the reference "
                f"list for {sp.taxon}", severity="warn")
    elif claim.common_name and sp.rank == "family":
        allowed = FAMILY_COMMON_NAMES.get(sp.taxon)
        if allowed and not _name_ok(claim.common_name, allowed):
            return VerificationResult(-1, ClaimType.EXTRACTIVE, False,
                f"family common name '{claim.common_name}' is not in the "
                f"reference list for {sp.taxon}", severity="warn")

    return VerificationResult(-1, ClaimType.EXTRACTIVE, True, "matched")


# Statistic claim: compare with the record's diversity / coverage values within rounding.
def verify_aggregative(claim: Claim, ev: SurveyEvidence) -> VerificationResult:
    stat_map = {
        "shannon": ev.diversity.shannon,
        "richness": ev.diversity.richness,
        "simpson": ev.diversity.simpson,
        "dominance_frac": ev.diversity.dominance_frac,
        "coverage_low_conf": ev.coverage_low_conf_frac,
        "coverage_dropped": ev.coverage_frames_dropped,
        "total_tracks": sum(sp.count_unique_tracks for sp in ev.species),
    }
    if claim.referenced_stat not in stat_map:
        return VerificationResult(-1, ClaimType.AGGREGATIVE, False,
            f"unknown stat '{claim.referenced_stat}'")
    true_val = stat_map[claim.referenced_stat]
    label = claim.referenced_stat
    if claim.referenced_stat == "dominance_frac" and claim.referenced_taxon:
        share = taxon_share(ev, claim.referenced_taxon)
        if share is not None:
            true_val = share
            label = f"dominance_frac for {claim.referenced_taxon}"
    if claim.asserted_value is None:
        return VerificationResult(-1, ClaimType.AGGREGATIVE, False,
            "aggregative claim has no numeric value to check")
    if abs(true_val - claim.asserted_value) > max(0.05, 0.05 * abs(true_val)):
        return VerificationResult(-1, ClaimType.AGGREGATIVE, False,
            f"recomputed {label}={true_val:.3f}, "
            f"claim asserts {claim.asserted_value:.3f}")
    return VerificationResult(-1, ClaimType.AGGREGATIVE, True, "recomputation matched")


# Conclusion: must cite evidence (else soft warning) and be hedged if it rests on a backed-off taxon.
def verify_interpretive(claim: Claim, all_claims, ev: SurveyEvidence) -> VerificationResult:
    if not claim.cites:
        return VerificationResult(-1, ClaimType.INTERPRETIVE, False,
            "interpretive claim cites no supporting evidence", severity="warn")
    cited = [all_claims[i] for i in claim.cites if 0 <= i < len(all_claims)]
    if not cited:
        return VerificationResult(-1, ClaimType.INTERPRETIVE, False,
            "cited claim indices don't resolve to real claims")

    def backed_off(c):
        if not c.referenced_taxon:
            return False
        sp = next((s for s in ev.species if s.taxon == c.referenced_taxon), None)
        return bool(sp and sp.backed_off_from)

    if any(backed_off(c) for c in cited) and not claim.hedge_words:
        return VerificationResult(-1, ClaimType.INTERPRETIVE, False,
            "claim rests on a backed-off (family/genus-level) detection but "
            "uses no hedging language", severity="warn")
    return VerificationResult(-1, ClaimType.INTERPRETIVE, True,
        "cites supporting evidence" + (", appropriately hedged" if claim.hedge_words else ""))


# Dispatch every claim to its check; claim_index is the position in the claims list.
def verify_report(claims, ev: SurveyEvidence):
    results = []
    for i, c in enumerate(claims):
        if c.claim_type == ClaimType.EXTRACTIVE:
            r = verify_extractive(c, ev)
        elif c.claim_type == ClaimType.AGGREGATIVE:
            r = verify_aggregative(c, ev)
        else:
            r = verify_interpretive(c, claims, ev)
        if r.supported:
            fam_check = check_family_consistency(c, claims, ev)
            if fam_check is not None:
                r = fam_check
        r.claim_index = i
        results.append(r)
    return results


def summarize(results):
    by_type = {}
    for r in results:
        d = by_type.setdefault(r.claim_type.value,
            {"total": 0, "supported": 0, "hard_fail": 0, "warn": 0})
        d["total"] += 1
        d["supported"] += r.supported
        if not r.supported:
            if r.severity == "warn":
                d["warn"] += 1
            else:
                d["hard_fail"] += 1
    for t, d in by_type.items():
        d["rate"] = d["supported"] / d["total"] if d["total"] else None
        d["hallucination_rate"] = d["hard_fail"] / d["total"] if d["total"] else None
    return by_type
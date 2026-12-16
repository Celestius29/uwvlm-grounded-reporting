"""
RELEASE HEADER
Purpose : The report generator. Defines the four prompt conditions
          (unconstrained, structured, verified, full = increasingly strict
          grounding rules), renders the evidence record as the prompt's EVIDENCE
          block, and wraps the LLM: Qwen3-8B (thinking off), Mistral-7B-Instruct-
          v0.3 (system prompt merged into the user turn), Llama-3.1-8B-Instruct
          (stops on <|eot_id|>). Decoding: temperature 0.6, top-p 0.95, top-k 20,
          600 new tokens; the torch seed is set before every generation.
          richness_label 'species' (default, original runs) or 'taxon'.
Inputs  : SurveyEvidence; model weights (local qwen3-8b/ or a Hugging Face id)
Outputs : report text
Run     : python generate_report.py --condition full     (built-in demo evidence)
Paper   : Methods, prompt conditions and generation settings.
------------------------------------------------------------------------
Generate survey reports from structured evidence using Qwen3-8B, across
the 5-condition ablation ladder.

Usage:
    python generate_report.py --condition full
    python generate_report.py --condition unconstrained --n 5
"""
import argparse
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from claim_schema import SurveyEvidence, SpeciesEvidence, DiversityEvidence

MODEL_PATH = "qwen3-8b"

# Fixed seed for reproducible generation. Every script that calls
# Generator.generate() (make_fig_casestudy.py, run_pipeline.py, demo_run.py)
# must produce the SAME sampled report for the SAME evidence, or figures
# and tables built from separate runs will silently describe different
# generations and disagree with each other.
GENERATION_SEED = 42

SYSTEM_PROMPTS = {
    "unconstrained":
        "You are a marine biologist writing an underwater habitat survey "
        "report. Write a natural, informative report based on the survey "
        "data provided.",
    "structured":
        "You are a marine biologist writing an underwater habitat survey "
        "report from automated detector output. The evidence below is "
        "STRUCTURED DATA from a computer vision system, not your own "
        "observation. Write a report describing what the evidence shows.\n\n"
        "Evidence schema:\n"
        "- species[].taxon: detected taxon name\n"
        "- species[].rank: the taxonomic rank the detector actually resolved "
        "to (species/genus/family) -- do not claim a finer rank than this\n"
        "- species[].count_unique_tracks / count_max_frame: two DIFFERENT "
        "abundance estimates -- be specific about which you cite\n"
        "- diversity.*: derived statistics, already computed -- do not "
        "recompute or estimate your own",
    "verified":
        "You are a marine biologist writing an underwater habitat survey "
        "report from automated detector output. The evidence below is "
        "STRUCTURED DATA from a computer vision system, not your own "
        "observation.\n\n"
        "STRICT RULES:\n"
        "1. Every factual claim (species presence, counts) must come "
        "directly from the evidence -- never state a species or count not "
        "listed.\n"
        "2. Never assert a taxonomic rank finer than what the evidence's "
        "'rank' field shows for that entry.\n"
        "3. Any interpretive statement (habitat assessment, notable "
        "observations) must be clearly framed as an inference and must "
        "reference the specific evidence it's based on.\n"
        "4. Use exact numbers from the evidence -- do not round without "
        "saying 'approximately'.",
    "full":
        "You are a marine biologist writing an underwater habitat survey "
        "report from automated detector output. The evidence below is "
        "STRUCTURED DATA from a computer vision system, not your own "
        "observation.\n\n"
        "STRICT RULES:\n"
        "1. Every factual claim (species presence, counts) must come "
        "directly from the evidence -- never state a species or count not "
        "listed.\n"
        "2. Never assert a taxonomic rank finer than what the evidence's "
        "'rank' field shows for that entry. If an entry's rank is 'family' "
        "or 'genus', describe it at that level (e.g. 'an unidentified "
        "serranid') -- do NOT name a specific species for it, even if a "
        "'backed_off_from' field shows what species it might be.\n"
        "3. If an entry has a 'backoff_reason', that means detection "
        "confidence was too low for a species-level call -- your language "
        "for that entry must be visibly more hedged (e.g. 'likely', "
        "'appears to be', 'an unidentified X') than for high-confidence "
        "species-level entries.\n"
        "4. Any interpretive statement (habitat assessment, notable "
        "observations) must be clearly framed as an inference and must "
        "reference the specific evidence it's based on. If that evidence "
        "includes a backed-off (uncertain) detection, the interpretive "
        "claim must inherit that uncertainty in its language.\n"
        "5. Use exact numbers from the evidence -- do not round without "
        "saying 'approximately'.",
}


RICHNESS_LABELS = ("species", "taxon")


def richness_line(ev: SurveyEvidence, richness_label: str = "species") -> str:
    """'species' (default, the wording of all runs before 2026-12-08) prints
    'Species richness = N' although N counts every entry, family-level ones
    included. 'taxon' names it correctly and gives the split."""
    if richness_label == "species":
        return f"  Species richness = {ev.diversity.richness}"
    if richness_label != "taxon":
        raise ValueError(f"richness_label must be one of {RICHNESS_LABELS}")
    s = sum(1 for x in ev.species if x.rank == "species")
    f = sum(1 for x in ev.species if x.rank == "family")
    parts = [f"{s} identified to species", f"{f} to family only"]
    g = sum(1 for x in ev.species if x.rank == "genus")
    o = len(ev.species) - s - f - g
    if g:
        parts.append(f"{g} to genus only")
    if o:
        parts.append(f"{o} to a coarser rank")
    return f"  Taxon richness = {ev.diversity.richness} ({', '.join(parts)})"


def evidence_to_text(ev: SurveyEvidence, richness_label: str = "species") -> str:
    lines = ["EVIDENCE", "Species:"]
    for s in ev.species:
        boff = f" (backed off from {s.backed_off_from}: {s.backoff_reason})" \
            if s.backed_off_from else ""
        lines.append(
            f"  {s.taxon} [rank={s.rank}]{boff}: "
            f"unique_tracks={s.count_unique_tracks}, max_frame={s.count_max_frame}, "
            f"conf_mean={s.conf_mean:.2f}, frames_present={s.frames_present}"
        )
    lines.append("Derived statistics:")
    lines.append(f"  Shannon diversity = {ev.diversity.shannon:.2f}")
    lines.append(richness_line(ev, richness_label))
    lines.append(f"  Dominant taxon = {ev.diversity.dominance_taxon} "
                 f"({ev.diversity.dominance_frac:.0%} of individuals)")
    lines.append("Coverage:")
    lines.append(f"  {ev.coverage_low_conf_frac:.0%} of detections were "
                 f"low-confidence, {ev.coverage_frames_dropped} frames dropped")
    return "\n".join(lines)


def template_report(ev: SurveyEvidence) -> str:
    """Condition 1: deterministic, no LLM. The faithfulness/usefulness floor."""
    parts = [f"Survey {ev.survey_id}: {ev.diversity.richness} taxa observed."]
    for s in ev.species:
        rank_note = f" ({s.rank}-level ID)" if s.rank != "species" else ""
        parts.append(f"{s.taxon}{rank_note}: {s.count_unique_tracks} individuals "
                     f"(max {s.count_max_frame} in a single frame).")
    parts.append(f"Shannon diversity index: {ev.diversity.shannon:.2f}. "
                 f"Dominant taxon: {ev.diversity.dominance_taxon} "
                 f"({ev.diversity.dominance_frac:.0%}).")
    parts.append(f"Coverage: {ev.coverage_low_conf_frac:.0%} low-confidence "
                 f"detections, {ev.coverage_frames_dropped} frames dropped.")
    return " ".join(parts)


# Prompt handling depends on the model family (chat template differences).
def model_family(model_type: str) -> str:
    """Map a Hugging Face config.model_type to the prompt family it needs."""
    if model_type.startswith("qwen"):
        return "qwen"
    if model_type in ("llama", "mistral"):
        return model_type
    raise ValueError(f"unsupported generator model_type {model_type!r} "
                     "(supported: qwen*, llama, mistral)")


class Generator:
    def __init__(self, model_path=MODEL_PATH):
        print(f"loading {model_path}...")
        self.family = model_family(AutoConfig.from_pretrained(model_path).model_type)
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self._setup_tokens()
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto")
        print(f"loaded on {self.model.device} (prompt family: {self.family})")

    def _setup_tokens(self):
        # Qwen: nothing to do (its tokenizer has a pad token and its
        # generation_config already lists both stop tokens).
        if self.family == "qwen":
            return
        # Llama-3.1 / Mistral tokenizers ship without a pad token.
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def _stop_token_ids(self):
        """Non-Qwen only: eos ids from generation_config, plus the
        tokenizer's eos and (Llama-3) <|eot_id|>, de-duplicated."""
        ids = []
        gc = getattr(getattr(self, "model", None), "generation_config", None)
        gc_eos = getattr(gc, "eos_token_id", None)
        if gc_eos is not None:
            ids += gc_eos if isinstance(gc_eos, list) else [gc_eos]
        ids.append(self.tok.eos_token_id)
        if self.family == "llama":
            ids.append(self.tok.convert_tokens_to_ids("<|eot_id|>"))
        return list(dict.fromkeys(i for i in ids if i is not None))

    def build_prompt(self, condition: str, ev: SurveyEvidence,
                     richness_label: str = "species"):
        """Return (prompt_text, kwargs for self.tok(...)). Loads no weights,
        so it can be tested with a tokenizer alone."""
        system = SYSTEM_PROMPTS[condition]
        user = evidence_to_text(ev, richness_label) + (
            "\n\nWrite the survey report as flowing prose paragraphs, the "
            "way a field biologist would write it up -- not a bulleted "
            "field-by-field data dump. No markdown headers or bold text.")

        if self.family == "qwen":
            # Qwen: system + user messages, thinking disabled in the template.
            # Unchanged original path.
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user}]
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
            return text, {}

        if self.family == "mistral":
            # Mistral v0.3's template rejects a system role: prepend the
            # system prompt to the first (only) user message instead.
            messages = [{"role": "user", "content": system + "\n\n" + user}]
        else:  # llama
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        # These templates already emit BOS (<|begin_of_text|> / <s>); don't
        # let the tokenizer add a second one.
        return text, {"add_special_tokens": False}

    def generate(self, condition: str, ev: SurveyEvidence, max_new_tokens=600,
                 seed=GENERATION_SEED, richness_label: str = "species") -> str:
        if condition == "template":
            return template_report(ev)

        # Fixed seed EVERY call, not just once at script start -- this is
        # what actually guarantees the same (condition, evidence) pair
        # produces the same report across separate script invocations,
        # regardless of what random calls happened earlier in the process.
        # Reseed before every call: the same (prompt, seed) gives the same report.
        torch.manual_seed(seed)

        text, tok_kwargs = self.build_prompt(condition, ev, richness_label)
        inputs = self.tok(text, return_tensors="pt", **tok_kwargs).to(self.model.device)
        extra = {} if self.family == "qwen" else {
            "eos_token_id": self._stop_token_ids(),
            "pad_token_id": self.tok.pad_token_id}
        out = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=0.6,
            top_p=0.95, top_k=20, do_sample=True, **extra)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True)


def demo_evidence() -> SurveyEvidence:
    return SurveyEvidence(
        survey_id="demo-001",
        species=[
            SpeciesEvidence("Lutjanus campechanus", "species",
                            count_unique_tracks=7, count_max_frame=7,
                            conf_mean=0.91, conf_min=0.85, frames_present=120,
                            occupancy_frac=0.4),
            SpeciesEvidence("Serranidae", "family",
                            backed_off_from="Serranus annularis",
                            backoff_reason="conf 0.41 < thr 0.55",
                            count_unique_tracks=3, count_max_frame=3,
                            conf_mean=0.41, conf_min=0.35, frames_present=40,
                            occupancy_frac=0.13),
        ],
        diversity=DiversityEvidence(richness=2, shannon=0.41, simpson=0.24,
                                    dominance_taxon="Lutjanus campechanus",
                                    dominance_frac=0.7),
        coverage_low_conf_frac=0.16, coverage_frames_dropped=12,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=list(SYSTEM_PROMPTS) + ["template"],
                    default="full")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--richness-label", choices=RICHNESS_LABELS, default="species",
                   help="'species' (default, as in all earlier runs) or 'taxon'")
    a = p.parse_args()

    ev = demo_evidence()

    if a.condition == "template":
        print(template_report(ev))
    else:
        gen = Generator()
        for i in range(a.n):
            print(f"\n--- {a.condition} run {i+1} ---")
            print(gen.generate(a.condition, ev, richness_label=a.richness_label))
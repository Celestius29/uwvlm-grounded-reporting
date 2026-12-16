"""
RELEASE HEADER
Purpose : Video -> structured evidence record. Runs the detector with the
          BoT-SORT tracker, aggregates per class (unique tracks, MaxN, frames
          present, confidence), backs low-confidence classes off to their
          WoRMS family (mean confidence < theta, default 0.55), and computes
          richness, Shannon, Simpson, dominance and coverage. The record is the
          only thing the language model sees.
Inputs  : video file, runs/detect/runs_ablation/yolo26s/weights/best.pt,
          fathomnet_reef/worms_taxonomy.json
Outputs : SurveyEvidence (claim_schema.py); as a script <video>_evidence.json
Run     : python evidence_bridge.py pilot_clip.mp4 --conf-thr 0.55
Paper   : Methods, evidence record and taxonomic backoff.
------------------------------------------------------------------------
Structuring layer: run the trained detector + tracker over a video, apply
confidence-aware taxonomic backoff, aggregate into a SurveyEvidence object
that generate_report.py / claim_schema.py consume.

Usage:
    python evidence_bridge.py path/to/video.mp4
    python evidence_bridge.py path/to/video.mp4 --conf-thr 0.55
"""
import argparse, json
from collections import defaultdict
import numpy as np
import cv2
from ultralytics import YOLO

from claim_schema import SurveyEvidence, SpeciesEvidence, DiversityEvidence

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
WORMS_MAP = "fathomnet_reef/worms_taxonomy.json"

# Below this mean confidence, a species-level detection backs off to its
# WoRMS family. Single global threshold for now -- calibrating per-class
# thresholds against a held-out set is future work, flagged here rather
# than silently assumed correct.
DEFAULT_CONF_THR = 0.55


def load_backoff_map():
    """taxon name -> family name, from the WoRMS lookup already run."""
    try:
        data = json.load(open(WORMS_MAP))
    except FileNotFoundError:
        print(f"!! {WORMS_MAP} not found -- backoff disabled, all species "
              f"will be reported at species rank regardless of confidence")
        return {}
    return {name: rec.get("family") for name, rec in data.get("taxonomy", {}).items()
            if rec.get("family")}


def load_taxonomy():
    """Full WoRMS records, used to read each label's own rank."""
    try:
        return json.load(open(WORMS_MAP)).get("taxonomy", {})
    except FileNotFoundError:
        return {}


# Labels above family rank that WoRMS may not give a rank for.
COARSE_LABELS = {"Anomura"}


def label_rank(name, taxonomy):
    """Rank of a detector label: species, genus, family, or 'order' for
    anything coarser than family (the verifier's coarsest level)."""
    rec = taxonomy.get(name) or {}
    r = str(rec.get("rank", "")).lower()
    if r in ("species", "genus", "family"):
        return r
    if r:
        return "order"
    if name in COARSE_LABELS:
        return "order"
    if len(name.split()) >= 2:
        return "species"
    if name.endswith("idae"):
        return "family"
    return "genus"


def run_survey(video, weights, conf_thr, det_conf=0.35):
    model = YOLO(weights)
    taxon_to_family = load_backoff_map()

    per_frame = defaultdict(lambda: defaultdict(int))
    tracks = defaultdict(set)
    confs = defaultdict(list)
    first_last = {}
    n_frames = 0
    low_conf_dets = 0
    total_dets = 0

    # Detection + tracking, frame by frame; persist=True keeps track ids across frames.
    for i, r in enumerate(model.track(video, conf=det_conf, persist=True,
                                       stream=True, tracker="botsort.yaml",
                                       verbose=False)):
        n_frames = i + 1
        if r.boxes is None or r.boxes.id is None:
            continue
        for cls, tid, c in zip(r.boxes.cls.tolist(), r.boxes.id.tolist(),
                                r.boxes.conf.tolist()):
            name = model.names[int(cls)]
            total_dets += 1
            # Detections within 0.1 of the detection threshold count as low-confidence (coverage stat).
            if c < det_conf + 0.1:  # crude low-confidence-detection counter
                low_conf_dets += 1
            per_frame[i][name] += 1
            tracks[name].add(int(tid))
            confs[name].append(c)
            fl = first_last.setdefault(name, [i, i])
            fl[1] = i

    # ---- per class: reported taxon and rank ------------------------------
    taxonomy = load_taxonomy()
    groups = defaultdict(list)      # reported taxon -> [(class, mean conf, backed off)]
    group_rank = {}
    for name in tracks:
        mean_conf = float(np.mean(confs[name]))
        rank, report_taxon, backed_off = label_rank(name, taxonomy), name, False
        # Backoff: a class below theta is reported at its WoRMS family instead of species.
        if mean_conf < conf_thr:
            family = taxon_to_family.get(name)
            if family and family != name:
                rank, report_taxon, backed_off = "family", family, True
            # If no family mapping exists, the class keeps its own rank.
        groups[report_taxon].append((name, mean_conf, backed_off))
        group_rank[report_taxon] = rank

    # ---- per reported taxon: pool the member classes ---------------------
    # A frame in which two member classes appear is counted once; MaxN is
    # the largest number of member detections in a single frame; a track
    # whose label switches between members is counted once.
    species = []
    for report_taxon, members in groups.items():
        names = [m[0] for m in members]
        # Pool the member classes of one reported taxon: a track counted once even if its label switched.
        ids = set().union(*(tracks[n] for n in names))
        pooled = [c for n in names for c in confs[n]]
        frames = [fr for fr in per_frame.values() if any(n in fr for n in names)]
        present = len(frames)
        max_frame = max((sum(fr.get(n, 0) for n in names) for fr in frames), default=0)
        # Rejected species guesses of a backed-off entry, most tracks first.
        cands = sorted([m for m in members if m[2]], key=lambda m: -len(tracks[m[0]]))
        backed_off_from = cands[0][0] if cands else None
        if len(cands) == 1:
            backoff_reason = f"conf_mean={cands[0][1]:.2f} < thr={conf_thr}"
        elif cands:
            backoff_reason = "; ".join(f"{m[0]}: conf_mean={m[1]:.2f} < thr={conf_thr}" for m in cands)
        else:
            backoff_reason = None
        species.append(SpeciesEvidence(
            taxon=report_taxon, rank=group_rank[report_taxon],
            backed_off_from=backed_off_from, backoff_reason=backoff_reason,
            other_candidates=[m[0] for m in cands[1:]],
            count_unique_tracks=len(ids), count_max_frame=max_frame,
            conf_mean=float(np.mean(pooled)), conf_min=float(min(pooled)),
            frames_present=present, occupancy_frac=present / max(n_frames, 1),
        ))

    # ---- dropped frames: reported by the file but never processed --------
    try:
        _cap = cv2.VideoCapture(video)
        _reported = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        _cap.release()
        frames_dropped = max(0, _reported - n_frames) if _reported > 0 else 0
    except Exception:
        frames_dropped = 0

    counts = np.array([s.count_unique_tracks for s in species], float)
    if counts.sum() > 0:
        # Diversity statistics are computed from unique-track counts per reported taxon.
        p = counts / counts.sum()
        dom_i = int(p.argmax())
        diversity = DiversityEvidence(
            richness=len(species),
            shannon=float(-(p * np.log(p + 1e-12)).sum()),
            simpson=float(1 - (p ** 2).sum()),
            dominance_taxon=species[dom_i].taxon,
            dominance_frac=float(p[dom_i]),
        )
    else:
        diversity = DiversityEvidence(0, 0.0, 0.0, "none", 0.0)

    return SurveyEvidence(
        survey_id=video,
        species=species,
        diversity=diversity,
        coverage_low_conf_frac=low_conf_dets / max(total_dets, 1),
        coverage_frames_dropped=frames_dropped,  # TODO: wire up real frame-drop tracking
                                    # (corrupt/unreadable frames) once the
                                    # eval video pipeline exists
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--conf-thr", type=float, default=DEFAULT_CONF_THR)
    a = p.parse_args()

    ev = run_survey(a.video, a.weights, a.conf_thr)

    print(f"\nsurvey: {ev.survey_id}")
    print(f"richness={ev.diversity.richness}  shannon={ev.diversity.shannon:.2f}  "
          f"dominant={ev.diversity.dominance_taxon} ({ev.diversity.dominance_frac:.0%})")
    print(f"coverage: {ev.coverage_low_conf_frac:.0%} low-confidence detections\n")
    for s in ev.species:
        boff = f"  [BACKED OFF from {s.backed_off_from}: {s.backoff_reason}]" if s.backed_off_from else ""
        print(f"  {s.taxon:30s} rank={s.rank:8s} tracks={s.count_unique_tracks:3d} "
              f"maxN={s.count_max_frame:3d} conf={s.conf_mean:.2f}{boff}")

    out = a.video.rsplit("/", 1)[-1].rsplit(".", 1)[0] + "_evidence.json"
    json.dump({
        "survey_id": ev.survey_id,
        "species": [vars(s) for s in ev.species],
        "diversity": vars(ev.diversity),
        "coverage_low_conf_frac": ev.coverage_low_conf_frac,
        "coverage_frames_dropped": ev.coverage_frames_dropped,
    }, open(out, "w"), indent=2)
    print(f"\nwrote {out}")

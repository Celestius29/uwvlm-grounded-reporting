"""
RELEASE HEADER
Purpose : Experiment 2 (backoff threshold). 'dump' runs detector + tracker once
          per clip and saves every tracked detection; 'build' rebuilds the
          evidence record for any theta from that cache with run_survey's own
          aggregation, checks that theta 0.55 reproduces the stored record of
          the original runs exactly, and writes evidence_tXXX.json.
Inputs  : videos + detector weights (dump); backup/pipeline_results_models.json (check)
Outputs : detections_<clip>.json, evidence_t050.json, evidence_t060.json
Run     : python detection_cache.py dump pilot_clip.mp4 clip3_fwc.mp4
          python detection_cache.py build --thetas 0.50 0.55 0.60
Paper   : Backoff-threshold experiment (evidence at theta 0.50 / 0.60).
------------------------------------------------------------------------
Experiment 2: same detections and tracks, only the backoff threshold changes.

  python detection_cache.py dump pilot_clip.mp4 clip3_fwc.mp4
      Runs the detector + tracker ONCE per clip, exactly as
      evidence_bridge.run_survey() does (same weights, det_conf 0.35,
      botsort.yaml, persist=True), and saves every tracked detection
      (frame, class name, track id, confidence) to detections_<clip>.json.

  python detection_cache.py build --thetas 0.50 0.55 0.60
      Rebuilds the evidence record for each theta from the cached detections
      with run_survey()'s aggregation code (copied verbatim below, operating on
      the cache instead of the live tracker). Checks that theta 0.55
      reproduces the stored evidence record of the existing runs EXACTLY, then
      writes evidence_tXXX.json = {video: evidence record} for the others.

evidence_bridge.py itself is not changed.
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np

from claim_schema import SurveyEvidence, SpeciesEvidence, DiversityEvidence

VIDEOS = ["pilot_clip.mp4", "clip3_fwc.mp4"]


def cache_path(video):
    return f"detections_{os.path.splitext(os.path.basename(video))[0]}.json"


def dump(video, weights, det_conf=0.35):
    import cv2
    from ultralytics import YOLO
    model = YOLO(weights)
    frames, n_frames, total_dets, low_conf_dets = [], 0, 0, 0
    for i, r in enumerate(model.track(video, conf=det_conf, persist=True, stream=True,
                                      tracker="botsort.yaml", verbose=False)):
        n_frames = i + 1
        if r.boxes is None or r.boxes.id is None:
            continue
        dets = []
        for cls, tid, c in zip(r.boxes.cls.tolist(), r.boxes.id.tolist(), r.boxes.conf.tolist()):
            dets.append([model.names[int(cls)], int(tid), c])
        frames.append([i, dets])
    try:
        cap = cv2.VideoCapture(video)
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frames_dropped = max(0, reported - n_frames) if reported > 0 else 0
    except Exception:
        frames_dropped = 0
    out = {"video": video, "weights": weights, "det_conf": det_conf, "tracker": "botsort.yaml",
           "n_frames": n_frames, "frames_dropped": frames_dropped, "frames": frames}
    json.dump(out, open(cache_path(video), "w"))
    n = sum(len(d) for _, d in frames)
    print(f"{video}: {n_frames} frames, {len(frames)} with tracked detections, {n} detections "
          f"-> {cache_path(video)}")


# Same aggregation as evidence_bridge.run_survey, fed from the cache instead of the tracker.
def build_evidence(cache, conf_thr):
    """run_survey()'s aggregation, verbatim, fed from the cache."""
    from evidence_bridge import load_backoff_map, load_taxonomy, label_rank
    taxon_to_family = load_backoff_map()
    det_conf = cache["det_conf"]
    per_frame = defaultdict(lambda: defaultdict(int))
    tracks = defaultdict(set)
    confs = defaultdict(list)
    first_last = {}
    low_conf_dets = 0
    total_dets = 0
    n_frames = cache["n_frames"]
    for i, dets in cache["frames"]:
        for name, tid, c in dets:
            total_dets += 1
            if c < det_conf + 0.1:
                low_conf_dets += 1
            per_frame[i][name] += 1
            tracks[name].add(int(tid))
            confs[name].append(c)
            fl = first_last.setdefault(name, [i, i])
            fl[1] = i

    taxonomy = load_taxonomy()
    groups = defaultdict(list)
    group_rank = {}
    for name in tracks:
        mean_conf = float(np.mean(confs[name]))
        rank, report_taxon, backed_off = label_rank(name, taxonomy), name, False
        if mean_conf < conf_thr:
            family = taxon_to_family.get(name)
            if family and family != name:
                rank, report_taxon, backed_off = "family", family, True
        groups[report_taxon].append((name, mean_conf, backed_off))
        group_rank[report_taxon] = rank

    species = []
    for report_taxon, members in groups.items():
        names = [m[0] for m in members]
        ids = set().union(*(tracks[n] for n in names))
        pooled = [c for n in names for c in confs[n]]
        frames = [fr for fr in per_frame.values() if any(n in fr for n in names)]
        present = len(frames)
        max_frame = max((sum(fr.get(n, 0) for n in names) for fr in frames), default=0)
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

    counts = np.array([s.count_unique_tracks for s in species], float)
    if counts.sum() > 0:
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
    return SurveyEvidence(survey_id=cache["video"], species=species, diversity=diversity,
                          coverage_low_conf_frac=low_conf_dets / max(total_dets, 1),
                          coverage_frames_dropped=cache["frames_dropped"])


def to_json(ev):
    return {"survey_id": ev.survey_id, "species": [vars(s) for s in ev.species],
            "diversity": vars(ev.diversity), "coverage_low_conf_frac": ev.coverage_low_conf_frac,
            "coverage_frames_dropped": ev.coverage_frames_dropped}


def build(thetas):
    stored = {}
    for r in json.load(open("backup/pipeline_results_models.json")):
        stored.setdefault(r["video"], r["evidence"])
    caches = {v: json.load(open(cache_path(v))) for v in VIDEOS}
    ok = True
    for v in VIDEOS:
        rebuilt = json.loads(json.dumps(to_json(build_evidence(caches[v], 0.55))))
        # Guard: the cache must reproduce the original evidence exactly before other thetas are trusted.
        same = rebuilt == stored[v]
        ok &= same
        print(f"{v}: rebuild at theta 0.55 == stored evidence of the existing runs: {same}")
        if not same:
            for k in ("diversity", "coverage_low_conf_frac", "coverage_frames_dropped"):
                if rebuilt[k] != stored[v][k]:
                    print(f"   {k}: stored {stored[v][k]}  rebuilt {rebuilt[k]}")
            for a, b in zip(stored[v]["species"], rebuilt["species"]):
                if a != b:
                    print(f"   stored  {a}\n   rebuilt {b}")
    if not ok:
        sys.exit("STOP: the cached detections do not reproduce the stored evidence")
    for th in thetas:
        if abs(th - 0.55) < 1e-9:
            continue
        recs = {v: json.loads(json.dumps(to_json(build_evidence(caches[v], th)))) for v in VIDEOS}
        out = f"evidence_t{int(round(th * 100)):03d}.json"
        json.dump(recs, open(out, "w"), indent=2)
        print(f"\nwrote {out}")
        for v in VIDEOS:
            e, s = recs[v], stored[v]
            print(f"  {v}: richness {s['diversity']['richness']} -> {e['diversity']['richness']}, "
                  f"Shannon {s['diversity']['shannon']:.2f} -> {e['diversity']['shannon']:.2f}, "
                  f"dominant {s['diversity']['dominance_taxon']} ({s['diversity']['dominance_frac']:.1%}) -> "
                  f"{e['diversity']['dominance_taxon']} ({e['diversity']['dominance_frac']:.1%})")
            old = {x["taxon"]: x for x in s["species"]}
            new = {x["taxon"]: x for x in e["species"]}
            for t in old.keys() - new.keys():
                print(f"     - {t:24s} [{old[t]['rank']}] tracks={old[t]['count_unique_tracks']}")
            for t in new.keys() - old.keys():
                x = new[t]
                print(f"     + {t:24s} [{x['rank']}] tracks={x['count_unique_tracks']} maxN={x['count_max_frame']} "
                      f"frames={x['frames_present']} conf={x['conf_mean']:.2f}"
                      + (f"  backed off from {x['backed_off_from']} {x['other_candidates'] or ''}" if x['backed_off_from'] else ""))
            for t in old.keys() & new.keys():
                a, b = old[t], new[t]
                if a != b:
                    print(f"     ~ {t:24s} tracks {a['count_unique_tracks']}->{b['count_unique_tracks']}, "
                          f"maxN {a['count_max_frame']}->{b['count_max_frame']}, frames {a['frames_present']}->"
                          f"{b['frames_present']}, conf {a['conf_mean']:.2f}->{b['conf_mean']:.2f}, "
                          f"members {[a['backed_off_from']] + a['other_candidates']} -> "
                          f"{[b['backed_off_from']] + b['other_candidates']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); d.add_argument("videos", nargs="+")
    d.add_argument("--weights", default="runs/detect/runs_ablation/yolo26s/weights/best.pt")
    b = sub.add_parser("build"); b.add_argument("--thetas", nargs="+", type=float, default=[0.50, 0.55, 0.60])
    a = p.parse_args()
    if a.cmd == "dump":
        for v in a.videos:
            dump(v, a.weights)
    else:
        build(a.thetas)

"""
RELEASE HEADER
Purpose : Show which detector classes back off to family level at backoff
          thresholds 0.45, 0.55 and 0.65.
Inputs  : videos, detector weights
Outputs : printed table
Run     : python theta_sweep.py pilot_clip.mp4 clip3_fwc.mp4
Paper   : Backoff-threshold sensitivity paragraph.
------------------------------------------------------------------------
How many detector classes back off at different thresholds.
Usage: python theta_sweep.py pilot_clip.mp4 clip3_fwc.mp4
"""
import sys
from evidence_bridge import run_survey, WEIGHTS

THETAS = [0.45, 0.55, 0.65]
for video in sys.argv[1:]:
    print(f"\n{video}")
    print(f"{'theta':>6} {'entries':>8} {'backed off':>11}  reported at family rank (candidates)")
    for th in THETAS:
        # Re-runs detector + tracker for each threshold (same video, same weights).
        ev = run_survey(video, WEIGHTS, th)
        bo = [s for s in ev.species if s.backed_off_from]
        n_classes = sum(1 + len(s.other_candidates or []) for s in bo)
        desc = "; ".join(f"{s.taxon} ({', '.join([s.backed_off_from] + list(s.other_candidates or []))})" for s in bo)
        print(f"{th:>6.2f} {len(ev.species):>8} {n_classes:>11}  {desc or '-'}")

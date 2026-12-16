"""
RELEASE HEADER
Purpose : Train and evaluate seven YOLO architectures (v5s ... YOLO26s) on the
          same data with the same settings. The yolo26s run is the detector
          used everywhere else: runs/detect/runs_ablation/yolo26s/weights/best.pt
          Exact Ultralytics settings of that run: configs/yolo26s_args.yaml.
Inputs  : fathomnet_reef/data.yaml + images + labels; pretrained yolo*.pt
          (downloaded by Ultralytics)
Outputs : runs/detect/runs_ablation/<arch>/ (weights, results.csv),
          ablation_results.json (mAP50, mAP50-95, precision, recall, params, hours)
Run     : python ablation.py                     (all seven)
          python ablation.py --archs yolo26s.pt  (paper detector only)
Paper   : Detector architecture comparison table; detector of the pipeline.
------------------------------------------------------------------------
Architecture ablation: same data, same hyperparameters, different YOLO
generations. Justifies the YOLO26 choice with a real comparison rather
than an assumption.

Runs sequentially (single GPU). Each arch uses identical config and its own
early stopping, so this is a fair one-shot comparison, not a claim that
every arch has fully converged to its ceiling.

Usage:
    python ablation.py                    # run all 3, in order
    python ablation.py --archs yolo26s.pt # run just one (e.g. to resume
                                           # after an interruption)
"""
import argparse, json, time
from ultralytics import YOLO

# YOLOv4 and YOLOv7 are NOT part of the Ultralytics package -- they're
# separate codebases (Darknet/AlexeyAB and WongKinYiu's original repo
# respectively) with no pretrained .pt checkpoints hosted by Ultralytics.
# v3 is the actual floor of what's trainable through this API.
#
# v3 has no small/medium/large/xlarge scaling like v5+ -- yolov3u.pt is the
# closest available, but it is NOT a true apples-to-apples size match to the
# rest of this list. Note this explicitly in the paper's ablation table.
#
# v6 pretrained-weight availability via Ultralytics' asset hosting is
# unconfirmed -- the run loop below skips it gracefully rather than failing
# the whole batch if the checkpoint can't be fetched.
# YOLOv4 and YOLOv7 are NOT part of the Ultralytics package -- separate
# codebases, no pretrained .pt checkpoints hosted here.
#
# v3 and v6 cut: v3 has no -s scale (not size-matched to the rest of this
# comparison) and v6 pretrained-weight hosting via Ultralytics was
# unconfirmed -- both dropped to keep this a clean, same-scale comparison
# across 7 architectures rather than burning time on a 9th/10th that either
# isn't comparable or might not even load.
ARCHS = [
    "yolov5s.pt",
    "yolov8s.pt",
    "yolov9s.pt",
    "yolov10s.pt",
    "yolo11s.pt",
    "yolo12s.pt",
    "yolo26s.pt",
]
DATA = "fathomnet_reef/data.yaml"


def run_one(arch, epochs, imgsz, batch, workers, patience):
    name = arch.replace(".pt", "")
    print(f"\n{'='*60}\nablation: {arch}\n{'='*60}")
    t0 = time.time()

    model = YOLO(arch)
    # Train; Ultralytics writes to runs/detect/runs_ablation/<name>/.
    model.train(data=DATA, imgsz=imgsz, batch=batch, epochs=epochs,
                device=0, workers=workers, patience=patience,
                project="runs_ablation", name=name, exist_ok=True,
                save_period=10, plots=True)

    # Evaluate the best weights on the validation split (the numbers in the table).
    metrics = model.val(data=DATA, imgsz=imgsz, device=0)
    elapsed_hr = (time.time() - t0) / 3600

    result = {
        "arch": arch,
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "params": sum(p.numel() for p in model.model.parameters()),
        "train_hours": elapsed_hr,
    }
    print(f"\n{arch} done in {elapsed_hr:.1f}h: "
          f"mAP50-95={result['map50_95']:.4f}  mAP50={result['map50']:.4f}")
    return result


def main(archs, epochs, imgsz, batch, workers, patience):
    results, failed = [], []
    try:
        # Resume: architectures already in ablation_results.json are skipped.
        results = json.load(open("ablation_results.json"))
        done = {r["arch"] for r in results}
        print(f"resuming -- already done: {done}")
    except FileNotFoundError:
        done = set()

    for arch in archs:
        if arch in done:
            print(f"skipping {arch} (already in ablation_results.json)")
            continue
        try:
            r = run_one(arch, epochs, imgsz, batch, workers, patience)
            results.append(r)
            json.dump(results, open("ablation_results.json", "w"), indent=2)
        except Exception as e:
            # Don't let one unavailable/broken arch (e.g. v6 checkpoint
            # missing) kill a multi-day unattended batch run.
            print(f"\n!! {arch} FAILED, skipping: {e}\n")
            failed.append(arch)
            json.dump({"results": results, "failed": failed},
                      open("ablation_failures.json", "w"), indent=2)

    print(f"\n{'='*60}\nABLATION SUMMARY\n{'='*60}")
    print(f"{'arch':16s} {'params':>12s} {'hours':>8s} {'mAP50':>8s} {'mAP50-95':>10s}")
    for r in results:
        print(f"{r['arch']:16s} {r['params']:12,d} {r['train_hours']:8.1f} "
              f"{r['map50']:8.4f} {r['map50_95']:10.4f}")
    if failed:
        print(f"\nfailed/skipped: {failed}")
    print("\nresults saved to ablation_results.json -- use for the paper's "
          "architecture-justification table.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archs", nargs="+", default=ARCHS)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    main(a.archs, a.epochs, a.imgsz, a.batch, a.workers, a.patience)

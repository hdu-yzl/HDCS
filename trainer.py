"""Train and evaluate optimized HDCS on AliCCP or AliMama."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

from dataloader.Dtfloader import DATASETS, Dataset, batches
from modules.hdcs import HDCSModel
from modules.training import fit_hdcs, record_decisions, warmup_selector

JOINT_OVERRIDES = ("lr", "l2", "threshold", "lambda1", "lambda2", "lambda_tr")
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "hdcs.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="ali-ccp")
    parser.add_argument("--model", choices=("dnn", "deepfm", "dcn"), default="dnn")
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device index, or -1 for CPU")
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", default=[2022])
    parser.add_argument(
        "--mode",
        choices=("fixed", "joint"),
        default="joint",
        help="Stop after the fixed stage or continue through joint tuning",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--demo", action="store_true", help="Use synthetic data and smaller layers")
    parser.add_argument("--skip-test", action="store_true", help="Evaluate on validation only")
    parser.add_argument(
        "--eval-only", action="store_true", help="Load a saved model and skip training"
    )
    for key in JOINT_OVERRIDES:
        parser.add_argument(f"--{key}", type=float, help=f"Override joint-stage {key}")
    args = parser.parse_args(argv)
    if args.cuda < -1 or args.cuda >= torch.cuda.device_count():
        parser.error("Unavailable CUDA index. Choose a visible GPU or use --cuda -1.")
    for key in JOINT_OVERRIDES:
        if getattr(args, key) is not None and (args.mode != "joint" or args.eval_only):
            raise ValueError(f"--{key} applies only to joint training")
    return args


def preset(args):
    cfg = json.loads(args.config.read_text())[f"{args.dataset}_{args.model}"]
    for key in JOINT_OVERRIDES:
        value = getattr(args, key)
        if value is not None:
            cfg["joint"][key] = value
    for phase, params in cfg.items():
        if args.demo:
            params["batch"] = 16
        if params["batch"] < 2:
            raise ValueError("Batch size must be at least 2")
        if not 0 <= params.get("threshold", 0.0) < 1:
            raise ValueError(f"Invalid {phase} threshold")
        if not 0 <= params.get("ema", 0.0) < 1 or not 0 <= params.get("decay", 1.0) <= 1:
            raise ValueError(f"Invalid {phase} EMA or cosine decay")
        for key, value in params.items():
            if key in ("l2", "lambda1", "lambda2", "lambda_tr") and value < 0:
                raise ValueError(f"Negative {phase} {key}")
            if key.endswith(("lr", "steps", "interval", "eps", "temp")) and value <= 0:
                raise ValueError(f"Nonpositive {phase} {key}")
    return cfg


def model_options(data):
    return dict(
        latent_dim=4 if data.demo else 16,
        feat_num=data.vocab,
        field_num=data.fields,
        domain_num=data.scenarios,
        cross=3,
        use_bn=False,
        mlp_dropout=0.0,
        mlp_dims=[32, 16] if data.demo else [1024, 512, 256],
        hdcs_dims=[16, 8] if data.demo else [512, 256, 128],
    )


def metrics(y, p):
    auc = float(roc_auc_score(y, p)) if len(y) and y.min() != y.max() else None
    loss = float(log_loss(y, p.astype(np.float64), labels=[0, 1])) if len(y) else None
    return {"auc": auc, "logloss": loss}


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    p = np.empty(len(rows), dtype=np.float32)
    for idx, x, _, d in batches(rows, 8192, device):
        p[idx] = model.predict_native(x, d).sigmoid().flatten().cpu().numpy()
    labels, domains = rows[:, -2], rows[:, -1]
    scores = {}
    for i in range(model.domain_num):
        chosen = domains == i
        scores[f"S{i+1}"] = metrics(labels[chosen], p[chosen])
    macro = {}
    for metric in ("auc", "logloss"):
        values = [s[metric] for s in scores.values()]
        macro[metric] = float(np.mean(values)) if None not in values else None
    return dict(scenarios=scores, macro=macro, overall=metrics(labels, p))


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def run(args, data, cfg, seed, device):
    root = args.output / "demo" if args.demo else args.output
    out = root / args.dataset / args.model / str(seed)
    options = model_options(data)
    config_path = out / "config.json"
    print(f"{args.dataset} {args.model} seed={seed} device={device} output={out}", flush=True)
    if args.eval_only:
        saved = json.loads(config_path.read_text())
        if (
            saved["options"] != options
            or saved["model"] != args.model
            or saved["dataset"] != args.dataset
            or saved["seed"] != seed
        ):
            raise ValueError("Model or dataset does not match the checkpoint")
        if args.mode == "joint" and saved["mode"] == "fixed":
            raise ValueError("This run only trained a fixed model. Use --mode fixed.")
        cfg = saved["training"]
        model = HDCSModel(options, args.model, cfg["joint"]["threshold"])
        state = torch.load(out / f"{args.mode}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if not args.demo and config_path.exists():
            raise FileExistsError(
                f"Run already exists at {out}. Use --eval-only or another --output."
            )
        train = data.split("train")
        if len(train) < 2:
            raise ValueError("Training needs at least two rows")
        write_json(
            config_path,
            dict(
                dataset=args.dataset,
                model=args.model,
                seed=seed,
                options=options,
                training=cfg,
                mode=args.mode,
            ),
        )
        torch.manual_seed(seed)
        masks = record_decisions(train, options, args.model, cfg["dcs"], device)
        torch.manual_seed(seed)
        model = HDCSModel(options, args.model, cfg["joint"]["threshold"]).to(device)
        fit_hdcs(model, train, cfg["fixed"], seed, device, masks)
        torch.save(model.state_dict(), out / "fixed.pt")
        if args.mode == "joint":
            warmup_selector(model, train, masks, cfg["joint"], seed, device)
            del masks
            fit_hdcs(model, train, cfg["joint"], seed, device)
            torch.save(model.state_dict(), out / "joint.pt")

    report = dict(mode=args.mode, seed=seed)
    for split in ["val"] if args.skip_test else ["val", "test"]:
        report[split] = evaluate(model, data.split(split), device)
        print(split, json.dumps(report[split]), flush=True)
    write_json(out / ("metrics.json" if args.mode == "joint" else "fixed_metrics.json"), report)
    return report


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cpu" if args.cuda == -1 else f"cuda:{args.cuda}")
    if args.demo:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    data = Dataset(args.data_dir, args.dataset, args.cache_dir, args.demo)
    cfg = None if args.eval_only else preset(args)
    for seed in args.seeds:
        run(args, data, cfg, seed, device)


if __name__ == "__main__":
    main()

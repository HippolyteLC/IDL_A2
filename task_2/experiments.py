import csv
import random

import numpy as np
import torch

from . import data
from .models import Image2TextRNN, Text2ImageRNN, Text2TextRNN
from .plotting import (
    plot_failure_bars_grid,
    plot_latent_scatter_combined,
    plot_text2img_depth_comparison,
    plot_text2img_samples,
)
from .training import (
    decode_logits,
    evaluate_seq2seq,
    evaluate_text2img,
    train_seq2seq,
    train_text2img,
)
from .utils import load_checkpoint

ONEHOT_VOCAB = tuple([len(data.VOCAB)] * data.ANSWER_LEN)
BINARY_VOCAB = (data.SIGN_CLASSES, data.BYTE_CLASSES)
TEXT_MODELS = ("t2t_onehot", "t2t_binary", "img2t")


def _run_key(modality, train_frac, depth):
    return f"{modality}_s{int(round(train_frac * 100))}_d{depth}"


def _split_label(train_frac):
    return f"split {int(round(train_frac * 100))}/{int(round((1 - train_frac) * 100))}"


def _modalities(cfg):
    mods = []
    if cfg.embedding in ("onehot", "both"):
        mods.append("t2t_onehot")
    if cfg.embedding in ("binary", "both"):
        mods.append("t2t_binary")
    mods += ["img2t", "t2i"]
    return tuple(mods)


def _build_model(cfg, modality, depth):
    if modality == "t2t_onehot":
        return Text2TextRNN(input_size=len(data.VOCAB), out_vocabs=ONEHOT_VOCAB,
                            hidden_size=cfg.hidden_size, num_layers=depth)
    if modality == "t2t_binary":
        return Text2TextRNN(input_size=cfg.n_bits, out_vocabs=BINARY_VOCAB,
                            hidden_size=cfg.hidden_size, num_layers=depth)
    if modality == "img2t":
        return Image2TextRNN(out_vocabs=ONEHOT_VOCAB, hidden_size=cfg.hidden_size,
                             num_layers=depth, feature_extr=cfg.feature_extr)
    if modality == "t2i":
        return Text2ImageRNN(input_size=len(data.VOCAB), hidden_size=cfg.hidden_size,
                             num_layers=depth)
    raise ValueError(modality)


def _train_one(cfg, device, modality, depth, train_frac, packs, skip_training=False):
    key = _run_key(modality, train_frac, depth)
    checkpoint_path = cfg.checkpoint_dir / f"{key}.pt"
    model = _build_model(cfg, modality, depth).to(device)
    binary = modality == "t2t_binary"
    if checkpoint_path.exists():
        payload = load_checkpoint(checkpoint_path, map_location=device)
        model.load_state_dict(payload["model"])
        history = payload["history"]
        print(f"[{key}] loaded checkpoint ({len(history['train_loss'])} epochs)")
    elif skip_training:
        raise FileNotFoundError(f"Missing checkpoint {checkpoint_path}; train first or drop --skip-training")
    else:
        batch_size = cfg.resolved_batch_size(device)
        if modality == "t2i":
            history, _ = train_text2img(
                model, packs["train"], packs["test"], device, cfg.epochs, cfg.lr, batch_size, key,
                checkpoint_path=checkpoint_path,
            )
        else:
            history, _ = train_seq2seq(
                model, packs["train"], packs["test"], device, cfg.epochs, cfg.lr, batch_size, key,
                checkpoint_path=checkpoint_path, binary=binary,
            )

    if modality == "t2i":
        eval_out = evaluate_text2img(model, packs["test"], device, cfg.resolved_batch_size(device))
    else:
        eval_out = evaluate_seq2seq(
            model, packs["test"], device, cfg.resolved_batch_size(device), binary=binary
        )
    return model, history, eval_out


def _category_accuracy(eval_out, queries, answers):
    member = data.categorize(queries, answers)
    seq_ok = np.asarray(eval_out["seq_ok"], dtype=bool)
    char_ok = []
    for p, t in zip(eval_out["preds"], answers):
        p = p[: data.ANSWER_LEN].ljust(data.ANSWER_LEN)
        char_ok.append(sum(pc == tc for pc, tc in zip(p, t)) / data.ANSWER_LEN)
    char_ok = np.asarray(char_ok)
    out = {}
    for category, mask in member.items():
        if mask.sum() == 0:
            continue
        out[category] = {
            "n": int(mask.sum()),
            "seq_acc": float(seq_ok[mask].mean()),
            "char_acc": float(char_ok[mask].mean()),
        }
    return out


def _failure_examples(eval_out, queries, answers, member, n_examples):
    seq_ok = np.asarray(eval_out["seq_ok"], dtype=bool)
    rows = []
    for category, mask in member.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        wrong = idx[~seq_ok[idx]][:n_examples]
        shown = wrong if len(wrong) >= n_examples else np.concatenate(
            [wrong, idx[seq_ok[idx]][: n_examples - len(wrong)]]
        )
        for i in shown:
            rows.append({
                "category": category,
                "query": str(queries[i]),
                "pred": eval_out["preds"][i],
                "true": str(answers[i]),
                "ok": bool(seq_ok[i]),
            })
    return rows


def _pick_text2img_queries(queries, answers, n, seed):
    rng = random.Random(seed)
    order = list(range(len(queries)))
    rng.shuffle(order)
    buckets = {}
    for i in order:
        value = int(answers[i].strip())
        bucket = "neg" if value < 0 else "1d" if value < 10 else "2d" if value < 100 else "3d"
        if bucket not in buckets:
            buckets[bucket] = i
        if len(buckets) == 4:
            break
    chosen = list(buckets.values())
    for i in order:
        if len(chosen) >= n:
            break
        if i not in chosen:
            chosen.append(i)
    return chosen[:n]


def _generate_text2img(model, inputs, device):
    with torch.no_grad():
        return model.predict(inputs.to(device)).cpu().numpy()


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(cfg, device, which=("a", "b", "c"), skip_training=False, raw=None, mnist=None):
    """Run the train/eval matrix (splits x depths x models) and write metrics + figures."""
    if cfg.depth_sweep_split not in cfg.splits:
        print(f"depth_sweep_split {cfg.depth_sweep_split} not in splits; using {cfg.splits[-1]}")
        cfg.depth_sweep_split = cfg.splits[-1]
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, category_rows, example_rows = [], [], []
    evals = {}
    split_cache = {}
    mods = _modalities(cfg)

    for train_frac in cfg.splits:
        splits = split_cache.get(train_frac)
        if splits is None:
            splits = split_cache[train_frac] = data.get_split(cfg, train_frac, modalities=mods, raw=raw)
        for depth in cfg.depths:
            for modality in mods:
                key = _run_key(modality, train_frac, depth)
                packs = splits[modality]
                model, history, eval_out = _train_one(
                    cfg, device, modality, depth, train_frac, packs, skip_training=skip_training
                )
                row = {
                    "model": modality,
                    "split": f"{int(round(train_frac * 100))}/{int(round((1 - train_frac) * 100))}",
                    "depth": depth,
                    "n_train": len(packs["train"]["queries"]),
                    "n_test": len(packs["test"]["queries"]),
                    "epochs": len(history["train_loss"]),
                }
                if modality == "t2i":
                    row["mse"] = eval_out["mse"]
                else:
                    row["char_acc"] = eval_out["char_acc"]
                    row["seq_acc"] = eval_out["seq_acc"]
                    cats = _category_accuracy(eval_out, packs["test"]["queries"], packs["test"]["answers"])
                    for category, stats in cats.items():
                        category_rows.append({"model": modality, **row, "category": category, **stats})
                    if depth == 1 or train_frac == cfg.depth_sweep_split:
                        member = data.categorize(packs["test"]["queries"], packs["test"]["answers"])
                        for ex in _failure_examples(
                            eval_out, packs["test"]["queries"], packs["test"]["answers"], member,
                            cfg.failure_examples,
                        ):
                            example_rows.append({"model": modality, **row, **ex})
                metric_rows.append(row)
                evals[key] = eval_out

    _write_csv(cfg.results_dir / "metrics.csv", metric_rows)
    _write_csv(cfg.results_dir / "failure_categories.csv", category_rows)
    _write_csv(cfg.results_dir / "failure_examples.csv", example_rows)

    if "a" in which:
        if mnist is None:
            mnist = data.load_mnist(cfg.data_dir)
        experiment_a(cfg, evals, split_cache, example_rows, mnist)
    if "b" in which:
        experiment_b(cfg, device, split_cache)
    if "c" in which:
        experiment_c(cfg, device, split_cache)
    print("Done. Outputs are in", cfg.results_dir)
    return metric_rows


def experiment_a(cfg, evals, split_cache, example_rows, mnist):
    """Failure-mode figures: category accuracy per split (depth 1) and per depth; examples; OOD probe."""
    panels = []
    for modality in TEXT_MODELS:
        series = []
        for train_frac in cfg.splits:
            key = _run_key(modality, train_frac, 1)
            if key not in evals:
                continue
            packs = split_cache[train_frac][modality]
            cats = _category_accuracy(evals[key], packs["test"]["queries"], packs["test"]["answers"])
            series.append((_split_label(train_frac), {c: s["seq_acc"] for c, s in cats.items()}))
        if series:
            panels.append((modality, series))
    if panels:
        plot_failure_bars_grid(
            panels, cfg.results_dir / "exp_a_failure_bars_splits.png",
            title="Failure modes by category (depth 1)",
        )

    panels = []
    for modality in TEXT_MODELS:
        series = []
        for depth in cfg.depths:
            key = _run_key(modality, cfg.depth_sweep_split, depth)
            if key not in evals:
                continue
            packs = split_cache[cfg.depth_sweep_split][modality]
            cats = _category_accuracy(evals[key], packs["test"]["queries"], packs["test"]["answers"])
            series.append((f"depth {depth}", {c: s["seq_acc"] for c, s in cats.items()}))
        if series:
            panels.append((modality, series))
    if panels:
        plot_failure_bars_grid(
            panels, cfg.results_dir / "exp_a_failure_bars_depths.png",
            title=f"Failure modes by category ({_split_label(cfg.depth_sweep_split)})",
        )

    for modality in ("t2t_onehot", "img2t"):
        grouped = {}
        for row in example_rows:
            if row["model"] != modality or row["ok"]:
                continue
            if not (row["split"].startswith(str(int(round(cfg.depth_sweep_split * 100)))) and row["depth"] == 1):
                continue
            grouped.setdefault(row["category"], []).append(row)
        if not grouped:
            continue
        lines = [
            f"# Failure examples: {modality} ({_split_label(cfg.depth_sweep_split)}, depth 1)",
            "",
        ]
        for category in sorted(grouped):
            lines += [f"## {category}", "", "| query | pred | true |", "| --- | --- | --- |"]
            for row in grouped[category][:cfg.failure_examples]:
                lines.append(f"| `{row['query']}` | `{row['pred']}` | `{row['true']}` |")
            lines.append("")
        out = cfg.results_dir / f"exp_a_failure_examples_{modality}.md"
        out.write_text("\n".join(lines))
        print(f"Wrote {out}")

    _ood_probe(cfg, split_cache, mnist, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def _ood_probe(cfg, split_cache, mnist, device):
    queries, imgs, truths = data.make_ood_probe(cfg, mnist=mnist, n_per_op=8, seed=cfg.seed)
    rows = []
    for modality in TEXT_MODELS:
        key = _run_key(modality, cfg.depth_sweep_split, 1)
        ckpt = cfg.checkpoint_dir / f"{key}.pt"
        if not ckpt.exists():
            continue
        model = _build_model(cfg, modality, 1).to(device)
        model.load_state_dict(load_checkpoint(ckpt, map_location=device)["model"])
        model.eval()
        with torch.no_grad():
            if modality == "t2t_onehot":
                x = data.encode_onehot(queries, cfg.max_query_length, strict=False)
                logits = model(x.to(device))
                preds = ["".join(data.VOCAB[i] for i in seq)
                         for seq in torch.argmax(logits, dim=-1).cpu().numpy()]
            elif modality == "t2t_binary":
                x = data.encode_input_binary(queries, cfg.n_bits, strict=False)
                preds = decode_logits(model(x.to(device)), binary=True)
            else:
                x = torch.from_numpy(imgs.astype(np.float32) / 255.0)
                preds = ["".join(data.VOCAB[i] for i in seq)
                         for seq in torch.argmax(model(x.to(device)), dim=-1).cpu().numpy()]
        for i, (q, t) in enumerate(zip(queries, truths)):
            if len(rows) <= i:
                rows.append((q, t, {}))
            rows[i][2][modality] = preds[i]
    if not rows:
        return
    lines = [
        "# Out-of-distribution operator probe (* and / unseen in training)",
        "",
        "| query | true | t2t_onehot | t2t_binary | img2t |",
        "| --- | --- | --- | --- | --- |",
    ]
    for q, t, preds in rows:
        cells = [preds.get(m, "") for m in TEXT_MODELS]
        lines.append("| `" + str(q).strip() + "` | `" + str(t).strip() + "` | "
                     + " | ".join(f"`{c}`" for c in cells) + " |")
    out = cfg.results_dir / "exp_a_ood_probe.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def experiment_b(cfg, device, split_cache):
    """Text2Image sampling: per-depth sample figures + one cross-depth comparison figure."""
    packs = split_cache[cfg.depth_sweep_split]["t2i"]
    idx = _pick_text2img_queries(packs["test"]["queries"], packs["test"]["answers"],
                                 cfg.text2img_samples, cfg.seed)
    queries = [str(packs["test"]["queries"][i]) for i in idx]
    answers = [str(packs["test"]["answers"][i]) for i in idx]
    gt = packs["test"]["targets"][0][idx].numpy()
    samples_by_depth = {}
    for depth in cfg.depths:
        key = _run_key("t2i", cfg.depth_sweep_split, depth)
        model = _build_model(cfg, "t2i", depth).to(device)
        model.load_state_dict(load_checkpoint(cfg.checkpoint_dir / f"{key}.pt", map_location=device)["model"])
        model.eval()
        gen = _generate_text2img(model, packs["test"]["inputs"][idx], device)
        samples_by_depth[depth] = gen
        samples = [(queries[i], answers[i], gt[i], gen[i]) for i in range(len(idx))]
        plot_text2img_samples(
            samples, cfg.results_dir / f"exp_b_samples_d{depth}.png",
            title=f"Text2Image samples (depth {depth}, {_split_label(cfg.depth_sweep_split)})",
        )
    rows = [
        (queries[i], answers[i], gt[i], {d: samples_by_depth[d][i] for d in cfg.depths})
        for i in range(len(idx))
    ]
    plot_text2img_depth_comparison(
        rows, cfg.results_dir / "exp_b_depth_comparison.png",
        title=f"Text2Image across depths ({_split_label(cfg.depth_sweep_split)})",
    )


def experiment_c(cfg, device, split_cache):
    """PCA of encoder top-layer hidden states: all modalities and depths in one scatter."""
    series = []
    n_queries = 0
    for modality in ("t2t_onehot", "t2t_binary", "img2t"):
        if modality not in split_cache[cfg.depth_sweep_split]:
            continue
        pack = split_cache[cfg.depth_sweep_split][modality]["test"]
        queries, answers, idx = data.probe_inputs(cfg, pack, cfg.pca_inputs, seed=cfg.seed)
        points = {}
        for depth in cfg.depths:
            key = _run_key(modality, cfg.depth_sweep_split, depth)
            ckpt = cfg.checkpoint_dir / f"{key}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint {ckpt}; run without --skip-training first")
            model = _build_model(cfg, modality, depth).to(device)
            model.load_state_dict(load_checkpoint(ckpt, map_location=device)["model"])
            model.eval()
            with torch.no_grad():
                h_n = model.encode(pack["inputs"][idx].to(device))
            points[f"depth {depth}"] = h_n[-1].cpu().numpy()
        series.append((modality, points))
        n_queries = len(queries)
    if series:
        plot_latent_scatter_combined(
            series, cfg.results_dir / "exp_c_pca.png",
            title=f"Encoder latent space (PCA of top-layer h_n): "
                  f"{n_queries} queries x {len(cfg.depths)} depths x {len(series)} models",
        )

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import decode_answer_binary, decode_char_indices
from .utils import save_checkpoint


def _loader(tensors, batch_size, shuffle=True, pin=False):
    dataset = TensorDataset(*tensors)
    return DataLoader(
        dataset,
        batch_size=max(1, min(batch_size, len(dataset))),
        shuffle=shuffle,
        pin_memory=pin,
    )


def _move(batch, device, non_blocking=True):
    return tuple(t.to(device, non_blocking=non_blocking) for t in batch)


def seq_loss(logits, targets):
    """Uniform heads: logits (B,T,K) vs targets (B,T). Mixed heads: list of (B,k) vs list of (B,)."""
    if torch.is_tensor(logits):
        if isinstance(targets, (list, tuple)):
            targets = targets[0]
        b, t, k = logits.shape
        return F.cross_entropy(logits.reshape(-1, k), targets.reshape(-1))
    losses = [F.cross_entropy(out, tgt) for out, tgt in zip(logits, targets)]
    return sum(losses) / len(losses)


def decode_logits(logits, binary=False):
    if not binary:
        idx = torch.argmax(logits, dim=-1).cpu().numpy()
        return decode_char_indices(idx)
    sign = torch.argmax(logits[0], dim=-1).cpu().numpy()
    byte = torch.argmax(logits[1], dim=-1).cpu().numpy()
    return decode_answer_binary(sign, byte)


def char_seq_accuracy(preds, trues, length=3):
    preds = [p[:length].ljust(length) for p in preds]
    seq_ok = [p == t for p, t in zip(preds, trues)]
    char_correct = sum(sum(pc == tc for pc, tc in zip(p, t)) for p, t in zip(preds, trues))
    char_acc = char_correct / (len(preds) * length)
    return char_acc, seq_ok


@torch.inference_mode()
def evaluate_seq2seq(model, pack, device, batch_size, binary=False):
    """Returns {"loss", "char_acc", "seq_acc", "preds"} over a full pack."""
    model.eval()
    loader = _loader((pack["inputs"], *pack["targets"]), batch_size, shuffle=False)
    total = torch.zeros((), device=device)
    n = 0
    preds = []
    for batch in loader:
        x, *targets = _move(batch, device)
        logits = model(x)
        total += seq_loss(logits, targets).detach() * x.size(0)
        n += x.size(0)
        preds.extend(decode_logits(logits, binary=binary))
    char_acc, seq_ok = char_seq_accuracy(preds, list(pack["answers"]))
    return {
        "loss": (total / n).item(),
        "char_acc": char_acc,
        "seq_acc": sum(seq_ok) / len(seq_ok),
        "seq_ok": seq_ok,
        "preds": preds,
    }


def train_seq2seq(model, train_pack, test_pack, device, epochs, lr, batch_size, label,
                  checkpoint_path=None, binary=False):
    pin = device.type == "cuda"
    loader = _loader((train_pack["inputs"], *train_pack["targets"]), batch_size, shuffle=True, pin=pin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "val_char_acc": [], "val_seq_acc": []}
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        n = 0
        for batch in loader:
            x, *targets = _move(batch, device)
            optimizer.zero_grad()
            loss = seq_loss(model(x), targets)
            loss.backward()
            optimizer.step()
            total += loss.detach() * x.size(0)
            n += x.size(0)
        history["train_loss"].append((total / n).item())

        eval_out = evaluate_seq2seq(model, test_pack, device, batch_size, binary=binary)
        history["val_loss"].append(eval_out["loss"])
        history["val_char_acc"].append(eval_out["char_acc"])
        history["val_seq_acc"].append(eval_out["seq_acc"])
        print(
            f"[{label}] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f} - "
            f"char {eval_out['char_acc'] * 100:.2f}% - seq {eval_out['seq_acc'] * 100:.2f}%"
        )

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "history": history})
    return history, eval_out


@torch.inference_mode()
def evaluate_text2img(model, pack, device, batch_size):
    model.eval()
    loader = _loader((pack["inputs"], *pack["targets"]), batch_size, shuffle=False)
    bce_total = torch.zeros((), device=device)
    mse_total = torch.zeros((), device=device)
    n = 0
    for batch in loader:
        x, y = _move(batch, device)
        logits = model(x)
        bce_total += F.binary_cross_entropy_with_logits(logits, y, reduction="sum").detach()
        mse_total += ((torch.sigmoid(logits) - y) ** 2).sum().detach()
        n += x.size(0)
    return {
        "loss": (bce_total / n).item(),
        "mse": (mse_total / n).item(),
    }


def train_text2img(model, train_pack, test_pack, device, epochs, lr, batch_size, label,
                   checkpoint_path=None):
    pin = device.type == "cuda"
    loader = _loader((train_pack["inputs"], *train_pack["targets"]), batch_size, shuffle=True, pin=pin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "val_mse": []}
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        n = 0
        for batch in loader:
            x, y = _move(batch, device)
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.detach() * x.size(0)
            n += x.size(0)
        history["train_loss"].append((total / n).item())

        eval_out = evaluate_text2img(model, test_pack, device, batch_size)
        history["val_loss"].append(eval_out["loss"])
        history["val_mse"].append(eval_out["mse"])
        print(
            f"[{label}] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f} - "
            f"mse {eval_out['mse']:.4f}"
        )

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "history": history})
    return history, eval_out

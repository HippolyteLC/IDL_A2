import re
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

VOCAB = "0123456789+- "
CHAR_MAP = {c: i for i, c in enumerate(VOCAB)}
QUERY_LEN = 5
ANSWER_LEN = 3
SIGN_CLASSES = 2
BYTE_CLASSES = 256
MNIST_REPO = "ylecun/mnist"

CATEGORY_ORDER = [
    "op_plus", "op_minus",
    "add_carry_units", "add_carry_tens",
    "sub_borrow_units", "sub_cross_zero",
    "result_neg", "result_1d", "result_2d", "result_3d",
    "combo_1+1", "combo_1+2", "combo_2+1", "combo_2+2",
    "ans_len_1", "ans_len_2", "ans_len_3",
]

MODALITIES = ("t2t_onehot", "t2t_binary", "img2t", "t2i")


def load_mnist(data_dir):
    """MNIST train images/labels as uint8 arrays, cached as .npz (downloaded once via HF datasets)."""
    path = Path(data_dir) / "mnist_28x28.npz"
    if path.exists():
        with np.load(path) as z:
            return z["images"], z["labels"]
    from datasets import load_dataset

    ds = load_dataset(MNIST_REPO, split="train").with_format("numpy")
    images = np.asarray(ds["image"][:])
    labels = np.asarray(ds["label"][:])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=images, labels=labels)
    return images, labels


def generate_images(number_of_images=50, sign="-", rng=None):
    rng = np.random.default_rng() if rng is None else rng
    blank_images = np.zeros([number_of_images, 28, 28])
    x = rng.integers(12, 16, (number_of_images, 2))
    y1 = rng.integers(6, 10, number_of_images)
    y2 = rng.integers(18, 22, number_of_images)
    for i in range(number_of_images):
        cv2.line(blank_images[i], (y1[i], x[i, 0]), (y2[i], x[i, 1]), (255, 0, 0), 2, cv2.LINE_AA)
        if sign in ("+", "*"):
            cv2.line(blank_images[i], (x[i, 0], y1[i]), (x[i, 1], y2[i]), (255, 0, 0), 2, cv2.LINE_AA)
        if sign in ("*", "/"):
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i, 0], y1[i]), (x[i, 1], y2[i]), (255, 0, 0), 2, cv2.LINE_AA)
    return blank_images


def to_padded_chars(integer, max_len=ANSWER_LEN, pad_right=False):
    length = len(str(integer))
    padding = (max_len - length) * " "
    if pad_right:
        return str(integer) + padding
    return padding + str(integer)


_QUERY_RE = re.compile(r"^\s*(\d+)\s*([+\-*/])\s*(\d+)\s*$")


def parse_query(query):
    match = _QUERY_RE.match(query)
    if match is None:
        raise ValueError(f"Cannot parse query: {query!r}")
    a, op, b = int(match.group(1)), match.group(2), int(match.group(3))
    return a, op, b


def compute_result(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            raise ZeroDivisionError(f"{a}/{b}")
        return a // b if a % b == 0 else a / b
    raise ValueError(f"Unknown operator: {op}")


def build_glyph_mapping(images, labels, rng):
    mapping = {str(d): images[labels == d] for d in range(10)}
    mapping["-"] = generate_images(sign="-", rng=rng)
    mapping["+"] = generate_images(sign="+", rng=rng)
    mapping["*"] = generate_images(sign="*", rng=rng)
    mapping["/"] = generate_images(sign="/", rng=rng)
    mapping[" "] = np.zeros([1, 28, 28])
    return mapping


def _render(text, mapping, rng):
    frames = []
    for char in text:
        pool = mapping[char]
        frames.append(pool[rng.integers(0, len(pool))].squeeze())
    return np.stack(frames).astype(np.uint8)


def create_data(highest_integer, operands=("+", "-"), mnist=None, seed=42, data_dir=None):
    """All (i, op, j) pairs with random MNIST/glyph renderings; cached as .npz.

    mnist: optional (images, labels) override (used by tests to avoid downloads).
    Returns dict with X_text (N,) str, X_img (N,5,28,28) uint8, y_text (N,) str, y_img (N,3,28,28) uint8.
    """
    cache_key = f"arith_hi{highest_integer}_ops{'_'.join(operands)}_seed{seed}.npz"
    cache_path = Path(data_dir) / cache_key if data_dir is not None else None
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as z:
            return {k: z[k] for k in ("X_text", "X_img", "y_text", "y_img")}

    if mnist is None:
        images, labels = load_mnist(data_dir)
    else:
        images, labels = mnist
    glyph_rng = np.random.default_rng(seed + 1)
    draw_rng = np.random.default_rng(seed)
    mapping = build_glyph_mapping(images, labels, glyph_rng)

    queries, query_imgs, answers, answer_imgs = [], [], [], []
    for i in range(highest_integer + 1):
        for j in range(highest_integer + 1):
            for op in operands:
                query = to_padded_chars(f"{i}{op}{j}", max_len=len(str(highest_integer)) * 2 + 1, pad_right=True)
                result = compute_result(i, op, j)
                answer = to_padded_chars(result, max_len=ANSWER_LEN, pad_right=True)
                queries.append(query)
                query_imgs.append(_render(query, mapping, draw_rng))
                answers.append(answer)
                answer_imgs.append(_render(answer, mapping, draw_rng))

    data = {
        "X_text": np.array(queries),
        "X_img": np.stack(query_imgs),
        "y_text": np.array(answers),
        "y_img": np.stack(answer_imgs),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **data)
    return data


def encode_onehot(texts, max_len, strict=True):
    """(N, max_len, len(VOCAB)) float32 one-hot over VOCAB.

    With strict=False, characters outside VOCAB (e.g. the unseen operators '*' and '/'
    in the OOD probe) are encoded as all-zero vectors.
    """
    n = len(texts)
    one_hot = np.zeros((n, max_len, len(VOCAB)), dtype=np.float32)
    for i, text in enumerate(texts):
        for j, char in enumerate(text[:max_len]):
            if char in CHAR_MAP:
                one_hot[i, j, CHAR_MAP[char]] = 1.0
            elif strict:
                raise ValueError(f"Character {char!r} is not in the vocabulary")
    return torch.from_numpy(one_hot)


def encode_char_indices(texts, max_len):
    idx = np.full((len(texts), max_len), CHAR_MAP[" "], dtype=np.int64)
    for i, text in enumerate(texts):
        for j, char in enumerate(text[:max_len]):
            idx[i, j] = CHAR_MAP[char]
    return torch.from_numpy(idx)


def decode_char_indices(idx):
    return ["".join(VOCAB[i] for i in seq) for seq in np.asarray(idx)]


def _to_bits(value, n_bits):
    return [float((value >> (n_bits - 1 - k)) & 1) for k in range(n_bits)]


def encode_input_binary(queries, n_bits=8, strict=True):
    """(N, 3, n_bits) float32: [operand bits][operator one-hot in first 2 slots][operand bits].

    With strict=False, unseen operators ('*', '/') get an all-zero operator token
    (used by the OOD probe).
    """
    n = len(queries)
    x = np.zeros((n, 3, n_bits), dtype=np.float32)
    for i, query in enumerate(queries):
        a, op, b = parse_query(query)
        x[i, 0] = _to_bits(a, n_bits)
        if op == "+":
            x[i, 1, 0] = 1.0
        elif op == "-":
            x[i, 1, 1] = 1.0
        elif strict:
            raise ValueError(f"Binary encoding supports only + and -, got {op!r}")
        x[i, 2] = _to_bits(b, n_bits)
    return torch.from_numpy(x)


def encode_answer_binary(answers, n_bits=8):
    """Answers as (sign_idx, byte_idx): sign one-hot class + 8-bit magnitude (<= 255)."""
    signs, magnitudes = [], []
    for text in answers:
        value = int(text.strip())
        magnitude = abs(value)
        if magnitude >= 2**n_bits:
            raise ValueError(f"Magnitude {magnitude} does not fit in {n_bits} bits")
        signs.append(1 if value < 0 else 0)
        magnitudes.append(magnitude)
    return torch.tensor(signs, dtype=torch.int64), torch.tensor(magnitudes, dtype=torch.int64)


def decode_answer_binary(sign_idx, byte_idx):
    texts = []
    for s, b in zip(np.asarray(sign_idx), np.asarray(byte_idx)):
        value = -int(b) if int(s) == 1 else int(b)
        texts.append(to_padded_chars(value, max_len=ANSWER_LEN, pad_right=True)[:ANSWER_LEN])
    return texts


def categorize(queries, answers):
    """Per-sample membership dict: category -> boolean np.array, over CATEGORY_ORDER keys."""
    n = len(queries)
    member = {key: np.zeros(n, dtype=bool) for key in CATEGORY_ORDER}
    for i, (query, answer) in enumerate(zip(queries, answers)):
        a, op, b = parse_query(query)
        value = int(answer.strip())
        if op == "+":
            member["op_plus"][i] = True
            carry_units = (a % 10 + b % 10) >= 10
            if carry_units:
                member["add_carry_units"][i] = True
            if (a // 10 + b // 10 + int(carry_units)) >= 10:
                member["add_carry_tens"][i] = True
        else:
            member["op_minus"][i] = True
            if a % 10 < b % 10:
                member["sub_borrow_units"][i] = True
            if a < b:
                member["sub_cross_zero"][i] = True
        if value < 0:
            member["result_neg"][i] = True
        elif value < 10:
            member["result_1d"][i] = True
        elif value < 100:
            member["result_2d"][i] = True
        else:
            member["result_3d"][i] = True
        member[f"combo_{len(str(a))}+{len(str(b))}"][i] = True
        member[f"ans_len_{len(answer.strip())}"][i] = True
    return member


def make_split_indices(n, train_frac, seed):
    train_idx, test_idx = train_test_split(np.arange(n), train_size=train_frac, random_state=seed)
    return train_idx, test_idx


def _pack(cfg, raw, idx, modality):
    queries = raw["X_text"][idx]
    answers = raw["y_text"][idx]
    if modality in ("t2t_onehot", "t2i"):
        inputs = encode_onehot(queries, cfg.max_query_length)
    elif modality == "t2t_binary":
        inputs = encode_input_binary(queries, cfg.n_bits)
    elif modality == "img2t":
        inputs = torch.from_numpy(raw["X_img"][idx].astype(np.float32) / 255.0)
    else:
        raise ValueError(f"Unknown modality: {modality}")

    if modality in ("t2t_onehot", "img2t"):
        targets = (encode_char_indices(answers, ANSWER_LEN),)
    elif modality == "t2t_binary":
        targets = encode_answer_binary(answers, cfg.n_bits)
    else:
        targets = (torch.from_numpy(raw["y_img"][idx].astype(np.float32) / 255.0),)
    return {"inputs": inputs, "targets": targets, "queries": queries, "answers": answers}


def get_split(cfg, train_frac, modalities=MODALITIES, raw=None):
    """Split the dataset once and build per-modality tensor packs.

    Returns dict modality -> {"train": pack, "test": pack}; pack = inputs/targets/queries/answers.
    """
    if raw is None:
        raw = create_data(
            cfg.highest_integer,
            operands=cfg.operands,
            seed=cfg.seed,
            data_dir=cfg.data_dir,
        )
    train_idx, test_idx = make_split_indices(len(raw["X_text"]), train_frac, cfg.seed)
    return {
        modality: {
            "train": _pack(cfg, raw, train_idx, modality),
            "test": _pack(cfg, raw, test_idx, modality),
        }
        for modality in modalities
    }


def make_ood_probe(cfg, mnist=None, n_per_op=8, seed=42):
    """Unseen '*' and '/' queries (never in training data) with rendered images and true values."""
    if mnist is None:
        mnist = load_mnist(cfg.data_dir)
    mapping = build_glyph_mapping(mnist[0], mnist[1], np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 2)
    hi = cfg.highest_integer

    queries, imgs, truths = [], [], []
    for op in ("*", "/"):
        pairs = []
        for i in range(hi + 1):
            for j in range(1, hi + 1):
                value = compute_result(i, op, j)
                if value <= 198 and (op != "/" or i % j == 0):
                    pairs.append((i, j, value))
        chosen = rng.choice(len(pairs), size=min(n_per_op, len(pairs)), replace=False)
        for k in chosen:
            i, j, value = pairs[k]
            query = to_padded_chars(f"{i}{op}{j}", max_len=cfg.max_query_length, pad_right=True)
            queries.append(query)
            imgs.append(_render(query, mapping, rng))
            truths.append(str(value))
    return queries, np.stack(imgs), truths


def probe_inputs(cfg, split_pack, n, seed=42):
    """n seeded test queries (strings + images) for the PCA latent-space probe."""
    rng = np.random.default_rng(seed)
    n = min(n, len(split_pack["queries"]))
    idx = rng.choice(len(split_pack["queries"]), size=n, replace=False)
    return split_pack["queries"][idx], split_pack["answers"][idx], idx


def make_loader(tensors, batch_size, shuffle=True, pin=False):
    dataset = TensorDataset(*tensors)
    return torch.utils.data.DataLoader(
        dataset, batch_size=max(1, min(batch_size, len(dataset))), shuffle=shuffle, pin_memory=pin
    )

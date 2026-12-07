"""GoPro NAFNet inference and LISA fine-tuning for motion deblurring."""
import argparse
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from . import config
from .classifier import DEVICE
from .data import crop_window, load_clean_frame, load_manifest
from .degrade import blur_angle, motion_blur

MODEL_DIR = config.ROOT / "data" / "nafnet"
PRETRAINED = MODEL_DIR / "NAFNet-GoPro-width32.pth"
FINETUNED = MODEL_DIR / "NAFNet-LISA-width32.pth"
COLLECTED = MODEL_DIR / "NAFNet-collected-width32.pth"  # then adapted to our camera
GOPRO_SHA256 = "19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c"


def load_network(weights):
    from spandrel import ModelLoader

    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. See the motion blur section in README.md.")
    if weights == PRETRAINED:
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != GOPRO_SHA256:
                raise ValueError("Unexpected GoPro checkpoint checksum. Download the width-32 weights again.")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    net = ModelLoader().load_from_state_dict(state).model
    return net.to(device=DEVICE, memory_format=torch.channels_last).eval()


def tensor(images):
    batch = torch.from_numpy(np.stack(images)).to(DEVICE)
    return batch.permute(0, 3, 1, 2).float() / 255


def restorer(weights):
    net = load_network(weights)

    @torch.inference_mode()
    def restore(image):
        out = net(tensor([image]))[0].permute(1, 2, 0)
        return out.clamp(0, 1).mul(255).round().byte().cpu().numpy()

    return restore


def pair(row, length, size):
    """Degrade a complete frame before extracting aligned training patches."""
    clean = load_clean_frame(row["file"])
    blurred = motion_blur(clean, length, blur_angle(row["file"]))
    center = row["cx"], row["cy"]
    return crop_window(blurred, *center, size), crop_window(clean, *center, size)


@torch.inference_mode()
def validation_psnr(net, pairs):
    scores = []
    net.eval()
    for blurred, clean in pairs:
        out = net(blurred).clamp(0, 1).mul(255).round()
        # Score the middle 112 pixels of the 160-pixel validation crop.
        error = (out - clean * 255)[:, :, 24:-24, 24:-24]
        mse = error.square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
        scores.extend((10 * torch.log10(255 ** 2 / mse)).tolist())
    return float(np.mean(scores))


def train(steps, batch_size, check_every, collected=False):
    """GoPro -> LISA train, or with `collected` LISA -> our own frames (collected_train)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rows = load_manifest("collected_train" if collected else "train")
    val = load_manifest("collected_val" if collected else "val")
    initial, out = (FINETUNED, COLLECTED) if collected else (PRETRAINED, FINETUNED)
    indices = np.random.default_rng(1).choice(len(val), 48, replace=False)
    pairs = []
    for start in range(0, len(indices), 4):
        batch = [pair(val[idx], config.BLUR_LENGTHS[i % 3], 160)
                 for i, idx in enumerate(indices[start:start + 4], start)]
        x, y = zip(*batch)
        pairs.append((tensor(x), tensor(y)))
    net = load_network(initial)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0)
    best = -np.inf
    print(f"Starting validation crop PSNR: {validation_psnr(net, pairs):.3f} dB", flush=True)
    for step in range(1, steps + 1):
        net.train()
        batch = [pair(rows[rng.integers(len(rows))], rng.choice(config.BLUR_LENGTHS), 96)
                 for _ in range(batch_size)]
        x, y = zip(*batch)
        loss = F.l1_loss(net(tensor(x)), tensor(y))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % check_every == 0 or step == steps:
            score = validation_psnr(net, pairs)
            print(f"step {step:4d}  L1 {loss.item():.5f}  val PSNR {score:.3f} dB", flush=True)
            if score > best:
                best = score
                temp = out.with_suffix(".tmp.pth")
                torch.save(net.state_dict(), temp)
                temp.replace(out)
    print(f"Best fine-tuned checkpoint: {best:.3f} dB -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--check-every", type=int, default=50)
    parser.add_argument("--collected", action="store_true", help="adapt the LISA model to our own frames")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.check_every) <= 0:
        parser.error("Training counts must be positive")
    train(args.steps, args.batch_size, args.check_every, args.collected)

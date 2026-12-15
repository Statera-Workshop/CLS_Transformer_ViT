"""cls.py - image classification on Crop36 (36 classes), first-pass convergence check (S).

    python p1/cls.py --model resnet50     # resnet50 | mobilenetv3 | efficientnetv2 | convnext | vit | mobilevit
ImageNet-pretrained weights (torchvision; MobileViT-S from timm), fine-tuned 5 epochs (V1 = adapted), AdamW,
grayscale crops repeated to 3 channels, 112 px (ViT-B/16: 224 px, its fixed position embedding).
Pass: loss decreased and test top-1 > chance (1/36).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, load_crops, loss_decreased, seed_all  # noqa: E402


def build(name):
    import torchvision.models as tv
    if name == "mobilevit":
        import timm
        m = timm.create_model("mobilevit_s", pretrained=True, num_classes=36)
        return m, 112
    if name == "resnet50":
        m = tv.resnet50(weights="IMAGENET1K_V2")
        m.fc = nn.Linear(m.fc.in_features, 36)
    elif name == "mobilenetv3":
        m = tv.mobilenet_v3_large(weights="IMAGENET1K_V2")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 36)
    elif name == "efficientnetv2":
        m = tv.efficientnet_v2_s(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 36)
    elif name == "convnext":
        m = tv.convnext_tiny(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 36)
    else:
        m = tv.vit_b_16(weights="IMAGENET1K_V1")
        m.heads.head = nn.Linear(m.heads.head.in_features, 36)
        return m, 224
    return m, 112


def prep(x, size):
    x = F.interpolate((x + 1) / 2, size=size, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    m = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["resnet50", "mobilenetv3", "efficientnetv2", "convnext", "vit", "mobilevit"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, _ = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    run = Run(f"cls_{a.model}", "CLS", "S-train", a.max_min)
    net, size = build(a.model)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4 if a.model in ("vit", "convnext") else 1e-3, weight_decay=0.05)
    steps = a.epochs * (len(xtr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]["lr"], total_steps=steps, pct_start=0.1)
    step = 0
    for ep in range(a.epochs):
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr) - a.bs + 1, a.bs):
            j = perm[i:i + a.bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(net(prep(xtr[j], size)), ytr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                run.log(step, loss=loss.item(), epoch=ep)
            if run.out_of_time():
                break
        if run.out_of_time():
            break
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        acc = sum((net(prep(xte[i:i + 256], size)).argmax(1) == yte[i:i + 256]).sum().item()
                  for i in range(0, len(xte), 256)) / len(xte)
    conv = loss_decreased(run)
    ok = conv and acc > 1 / 36
    run.finish("pass" if ok else "fail", "converged" if ok else ("loss did not decrease" if not conv else
                                                                "top-1 at chance"), "top1", acc, 1 / 36,
               f"ImageNet-pretrained, fine-tuned {ep + 1} epochs at {size} px (adapted)")


if __name__ == "__main__":
    main()

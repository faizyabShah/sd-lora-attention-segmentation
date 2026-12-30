"""Cityscapes exploration: generate a grid of configs x prompts x seeds; write PNGs + a contact sheet."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

ROOT = Path("/home/shafa/sd-lora-attention-segmentation"); LORA = ROOT / "outputs/lora"
PROMPTS = {
 "p1": "a photo of a city street in a German city, cars parked along the road, pedestrians on the sidewalk, a cyclist, traffic lights, traffic signs, poles, buildings, trees, sky",
 "p2": "a dashcam photo of an urban road with a bus and a truck, people crossing the street, buildings on both sides, trees, traffic signs, sky",
 "p3": "The image shows a city street with cars driving down it, surrounded by trees, poles, traffic signals, boards, people, and buildings. The sky is visible in the background.",
 "p4": "a street with cars, a person riding a bicycle, a motorcycle, a sidewalk with a fence, buildings, green trees and blue sky",
 "p5": "a photo from a car of pedestrians crossing a city street at a crosswalk, a cyclist, parked cars, a bus, traffic lights, buildings, trees, sky",
 "p6": "a photo from a car driving in a European city, people walking on the sidewalk next to the road, a man riding a bicycle, cars, a truck, traffic signs, buildings, trees, sky",
 "p7": "a city intersection with cars, a bus, motorcycles, pedestrians and cyclists, traffic lights and traffic signs on poles, buildings, trees and sky, dashcam photo",
 "p8": "a residential street with parked cars, a person walking a dog on the sidewalk, a fence, a low wall, grass, trees, houses and sky, photo from a car",
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--configs", required=True)  # e.g. frozen,r8s1:final:1.0,r8s1:c400:1.0
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--out", required=True); ap.add_argument("--prompts", default="p1,p2,p3,p4")
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--gs", type=float, default=7.5); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--negative", default="")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    seeds = [int(s) for s in a.seeds.split(",")]; pk = a.prompts.split(","); rows = []
    for cfg in a.configs.split(","):
        pipe.unload_lora_weights() if hasattr(pipe, "unload_lora_weights") else None
        scale = 1.0
        if cfg != "frozen":
            name, ck, scale = cfg.split(":"); scale = float(scale)
            if name.startswith("r"):
                r, s = name[1:].split("s"); d = LORA / f"rank_{r}" / f"seed_{s}"
            else:
                d = Path(name.replace("~", ":"))
            d = d if ck == "final" else d / f"checkpoint-{ck[1:]}"
            pipe.load_lora_weights(str(d), weight_name="pytorch_lora_weights.safetensors")
        imgs = []
        for p in pk:
            for sd in seeds:
                g = torch.Generator("cuda").manual_seed(sd)
                im = pipe(PROMPTS.get(p, p), generator=g, num_inference_steps=a.steps, guidance_scale=a.gs, height=a.size, width=a.width or a.size,
                          negative_prompt=a.negative or None, cross_attention_kwargs={"scale": scale}).images[0]
                fn = out / f"{cfg.replace(':','_').replace('/','-')}__{p}__s{sd}.png"; im.save(fn); imgs.append(im)
        rows.append((cfg, imgs)); print(cfg, "done", flush=True)
    # contact sheet: one row per config, 256 px tiles
    t = 256; tw = int(t * (a.width or a.size) / a.size); ncol = len(rows[0][1])
    sheet = Image.new("RGB", (ncol * tw + 170, len(rows) * t), "white"); dr = ImageDraw.Draw(sheet)
    for i, (cfg, imgs) in enumerate(rows):
        dr.text((4, i * t + t // 2), cfg[:26], fill="black")
        for j, im in enumerate(imgs):
            sheet.paste(im.resize((tw, t)), (170 + j * tw, i * t))
    sheet.save(out / "sheet.jpg", quality=85); print("sheet", out / "sheet.jpg")

if __name__ == "__main__":
    main()

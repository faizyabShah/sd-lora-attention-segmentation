import json, os, sys
W = {"p1": ["road","sidewalk","car","person","bicycle","traffic light","sign","building","tree","sky"],
     "p2": ["road","bus","truck","person","building","tree","sign","sky"],
     "p3": ["road","car","tree","traffic light","sign","person","building","sky"],
     "p4": ["road","car","person","bicycle","motorbike","sidewalk","fence","building","tree","sky"],
     "p5": ["road","person","bicycle","car","bus","traffic light","building","tree","sky"],
     "p6": ["road","person","sidewalk","bicycle","car","truck","sign","building","tree","sky"],
     "p7": ["road","car","bus","motorbike","person","bicycle","traffic light","sign","building","tree","sky"],
     "p8": ["road","car","person","sidewalk","fence","wall","grass","tree","building","sky"]}
d = sys.argv[1]
json.dump({f: W[f.split("__")[1]] for f in sorted(os.listdir(d)) if f.endswith(".png")}, open(os.path.join(d, "words.json"), "w"), indent=0)

# Run 97 addendum: where an absent word's seed map lands (`PLAN.md`, addendum)

Per photo: seed map for its own class word and for a different VOC word (absent). AUC = object vs background of the map; top-1% on object = share of the map's top 1% tokens (gate grid) that lie on the photo's object. Mean over photos.

| Backbone | AUC own word | AUC absent word | top-1% on object, own | top-1% on object, absent | object area | photos |
|---|---:|---:|---:|---:|---:|---:|
| sd15 | 0.868 | 0.654 | 0.636 | 0.269 | 0.161 | 472 |
| sd35 | 0.849 | 0.654 | 0.602 | 0.285 | 0.161 | 472 |

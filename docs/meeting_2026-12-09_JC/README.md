# Meeting with JC, 9 December 2026: slide deck

Source of the 19-slide deck as published at https://claude.ai/artifact/WMucvrMW7JZpBjCoBiVZfS (private; version 1796815631-40ad).

- `project/deck.json`: slide order and sections.
- `project/deck.css`: shared style (Inter; white background; tables with row rules only).
- `project/slides/*.html`: one file per slide; speaker notes are in each `<aside>`.
- `images/`: the image tiles. In the slides they are referenced as uploaded assets (`/_blob/<id>`):

| Slide images | Files |
|---|---|
| real "car" (photo, cross-attention, gate, walk, mask) | `realcar_{photo,ca,gate,walk,mask}.png` |
| real "sofa" | `realsofa_*.png` |
| generated "person" | `genperson_*.png` |
| generated "sofa" | `gensofa_*.png` |
| "dog" reference photos: caption names the word / does not | `ref_pos{0,1,2}.png` / `ref_neg{0,1,2}.png` |

Tiles were cropped from `docs/NEGATE_update_2026-12-02.docx`. Numbers on the slides come from runs 42-91 (see each slide's notes and the protocol); rows marked "earlier gate" predate F (run 90).

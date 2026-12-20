# Theme "Lumen" (face recognition demo)

Soft light surface, one violet accent. Coral is reserved for "Unknown" faces only.

| Token | Value | Use |
|---|---|---|
| bg | `#F7F6FB` | page background |
| surface | `#FFFFFF` | sidebar, metric cards |
| surface-2 | `#EEEBF7` | inputs, secondary blocks |
| border | `#E2DEEE` | card and widget borders |
| text | `#1F1B2E` | body text (contrast 15:1 on bg) |
| accent | `#6D4AFF` | primary buttons, recognized-face boxes, charts (5.2:1 on white) |
| accent-strong | `#4429B0` | metric values |
| unknown | `#E4572E` | dashed box for Unknown faces |
| radius | 12 px (cards 12, hero 16) | |
| type | system sans-serif, headings 750/650/600 | |

Status never relies on colour alone: recognized = solid box, Unknown = dashed box, and every box has a text label.
Tokens live in `.streamlit/config.toml`; the hero header and metric cards are small CSS in `app.py` (`apply_theme`).

# Theme: monochrome (face recognition demo)

Black, white and grays only. Dark is the default; light is a switch (Streamlit: app menu > Settings; replay page: header toggle).

| Token | Dark | Light | Use |
|---|---|---|---|
| bg | `#0B0B0C` | `#FAFAFA` | page background |
| surface-2 | `#1C1C1F` | `#F0F0F2` | inputs, secondary blocks |
| border | `#2E2E33` | `#DCDCE0` | card and widget borders |
| text | `#EDEDEF` | `#141417` | body text (15:1+) |
| muted | `#A3A3AB` | `#55555D` | secondary text (7:1+) |
| primary | `#F4F4F5` | `#141417` | primary buttons, emphasis |

Status never relies on colour: recognized = solid white box over a black halo with a white label; Unknown = dashed box with a black "? Unknown" label.
Tokens live in `.streamlit/config.toml` ([theme.dark], [theme.light]) and `docs/style.css`; the hero and metric cards are small CSS in `app.py` (`apply_theme`).

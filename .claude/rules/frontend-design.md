---
paths:
  - "src/dance_dataset_builder/review/**"
---

# Review App — Design Rules

## Users
Solo ML engineer/researcher — also the sole reviewer. Post-pipeline QA sessions, reviewing hundreds of segments. Keyboard-first workflow.

## Brand Personality
Personal, precise, playful. A solo research project at the intersection of music, movement, and machine learning. Feel: a composer's annotation notebook crossed with a performance program. Not a startup product, not enterprise software.

## Aesthetic Direction
- **Theme**: Light, editorial. Warm off-white paper-like background. High contrast ink.
- **Tone**: Playful-but-precise. Energy that never gets in the way of fast review.
- **Typography**: Distinctive display font for structural elements; clean geometric sans for metadata/body. Never Inter, Roboto, or Arial.
- **Color**: No constraints. Prefer unexpected accents that evoke movement/energy.
- **Anti-references**: Generic SaaS dashboards. Dark mode with glowing accents. Rounded card grids with icon+heading+text.
- **Specific**: Pose animation = visually interesting animated dots, not raw mediapipe circles.

## Design Principles
1. **Data first** — audio, pose, and mel are the content. Chrome exists only to serve them.
2. **Speed of review** — every interaction should feel instant. Keyboard-native.
3. **Personality over polish** — distinctive visual voice beats safe and generic.
4. **Panel-level resilience** — missing assets degrade gracefully. Nothing crashes the view.
5. **Keyboard-native** — primary navigation is keyboard; mouse is secondary.

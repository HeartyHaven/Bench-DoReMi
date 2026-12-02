# Bench-DoReMi logo

The mark of Bench-DoReMi (**Do**main model **Re**pair with **Mi**ssing information).

**Icon.** A tuning fork, the tool for tuning by ear, stands for repair. One prong is interrupted, and the loose orange tip
beside it is the piece of information that is missing.

**Wordmark.** "Bench-DoReMi" in small capitals; the syllables Do, Re, Mi are told apart by colour.

## Files

| File | Use |
|---|---|
| `logo.svg`, `logo.png` | Icon and wordmark side by side, for a light background (README header, slides) |
| `logo_dark.svg` | The same for a dark background |
| `icon.svg`, `icon.pdf`, `icon_512.png`, `icon_64.png` | Icon alone, square (avatar, favicon, inline in text) |
| `icon_mono.svg` | Icon in one colour |
| `wordmark.svg` | Wordmark alone |

All SVG and PDF files are pure vector paths: no raster image, no embedded font, no text element. The letters of the wordmark
are outlines taken from Liberation Serif Bold (SIL Open Font License 1.1).

## Colours

| Role | Light background | Dark background |
|---|---|---|
| Fork, "Bench-" | `#003262` | `#E6EDF3` |
| Do | `#2F5597` | `#9DC3E6` |
| Re, loose tip | `#C55A11` | `#F4B183` |
| Mi | `#548235` | `#A9D18E` |
| One-colour icon | `#262626` | |

## README header (GitHub; follows the reader's light or dark theme)

```html
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo_dark.svg">
    <img src="assets/logo/logo.svg" alt="Bench-DoReMi" width="460">
  </picture>
</p>
```

## Dataset card (Hugging Face)

```html
<p align="center"><img src="assets/logo/logo.png" alt="Bench-DoReMi" width="460"></p>
```

Use `icon_512.png` as the avatar of the organization or of the dataset.

## LaTeX

```latex
\definecolor{DRMdo}{HTML}{2F5597}\definecolor{DRMre}{HTML}{C55A11}\definecolor{DRMmi}{HTML}{548235}
\DeclareRobustCommand{\doremi}{\mbox{\textsc{Bench-\textcolor{DRMdo}{Do}\textcolor{DRMre}{Re}\textcolor{DRMmi}{Mi}}}}
\DeclareRobustCommand{\doremilogo}{\mbox{\raisebox{-0.16em}{\includegraphics[height=1em]{icon.pdf}}\kern0.12em\doremi}}
```

## Clear space and size

Keep a margin of at least a quarter of the icon's height around the logo. Do not set the icon below 12 px in height; below
16 px prefer the one-colour icon.

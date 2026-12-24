# Demo plan: 4 GIFs and a 60-second video

For the builder, who records them; Fathom's code does not make any media. When the four GIFs are in `docs/media/` with the names below, ask for the README's Demo section to be added.

## Before recording

- Use the live site (https://fathom.shiwin-dev.workers.dev/) in a clean Edge or Chrome profile: no bookmarks bar, no other tabs, no profile picture or personal details on screen.
- Window about 1280 × 800, browser zoom 100%. Load the page once and wait for "Ready" before recording, so the GIFs don't show the wait (the video shows the loading screen on purpose, briefly).
- Seed 42 (the default), so what you record matches what anyone else gets.
- Data: the two built-in samples, and the synthetic **Titanic-style** file from this repo (`tests/fixtures/titanic-style.csv`, made by `npm run fixtures`; it is not the real Titanic data). It has 41 held-out mistakes, so the boundaries and the error explorer have something to show; the samples score 0.97–0.99 and have few mistakes.
- **GIFs:** ScreenToGif (free, open source). Record a region of about 800 px wide at 12–15 fps, trim dead frames, and save each GIF under 5 MB (lower the frame rate or the region if it's bigger). At most 10 s each.

## GIFs

| File | Length | Shot |
|---|---|---|
| `docs/media/01-sample-and-checks.gif` | ≤ 10 s | Press **Breast Cancer Wisconsin (Diagnostic)**. The column table fills in and the target becomes **diagnosis**. Press **Check my data**: the finding `"id" looks like an ID column` appears. The first stage shrinks to one line. Hold on it for 2 s. |
| `docs/media/02-leaderboard-and-cloud.gif` | ≤ 10 s | (Same data, checks done.) Press **Train models**: rows arrive in the leaderboard, each with a score bar. Press **Explore your data**, then drag to turn the cloud once; hover one dot so its tooltip shows. |
| `docs/media/03-boundaries-and-mistake.gif` | ≤ 10 s | Titanic-style file, target **Survived**, trained. In Explore, open the **Model's boundaries** tab and tick **Show decision boundaries**; the coloured cells and glowing (wrong) points appear. Click a glowing point: the **Mistakes** tab opens and the white neighbour lines appear; scroll a little to show the **Error explorer** ("Why this prediction"). |
| `docs/media/04-tune-terrain.gif` | ≤ 10 s | Titanic-style file. In **Tune a model**, keep **Decision tree**, press **Tune**: spheres pop onto the terrain and the surface grows. End on the finished terrain, turned a little. |

## Screenshots

`docs/screenshots/m13b/` has the page before (M13a) and after (M13b) the declutter, on Palmer Penguins, at 1280 × 900 and 390 × 844: `surface`, `checks`, `models` and `explore`, plus `explore-boundaries` and `explore-mistakes` (after only). For the README, use the 1280 "after" set.

## 60-second video

Record at 1920 × 1080 (Xbox Game Bar, Win+Alt+R, or ScreenToGif's recorder), then cut and add captions in Clipchamp (comes with Windows 11; check that the free export is 1080p without a watermark before relying on it). Speed up any wait instead of showing it. Upload it unlisted to YouTube, or attach it to a GitHub release or issue; don't commit the video file to the repository.

| Time | On screen | Caption |
|---|---|---|
| 0:00–0:05 | The page, tagline visible. | Don't just trust your model. Fathom it. |
| 0:05–0:12 | Fresh profile: press the "Getting ready…" pill; the loading steps tick through (sped up). Press **Palmer Penguins** while it loads. | Python runs in your browser. Your data never leaves your computer. |
| 0:12–0:20 | Switch to **Breast Cancer Wisconsin**, press **Check my data**: the ID column finding. | Pre-flight checks catch common mistakes before training. |
| 0:20–0:28 | **Train models**: the leaderboard fills in, ranked by F1. | Several kinds of model, compared fairly with cross-validation. |
| 0:28–0:38 | Titanic-style file, trained: the 3D cloud, then the **Model's boundaries** tab with **Show decision boundaries**; turn the view. | See where each model draws its lines (an approximate 3D view). |
| 0:38–0:46 | Click a glowing point: neighbours and "Why this prediction". | Find out why it got a row wrong. |
| 0:46–0:53 | **Tune**: the terrain grows. | Watch the settings being tried. |
| 0:53–1:00 | **Download model (.zip)**, then **Predict this row** with the ★ in the cloud. End on the live link. | Take the model with you. Works offline. fathom.shiwin-dev.workers.dev |

Captions use the app's own words; keep "approximate" in the boundaries caption, because that view is an approximation.

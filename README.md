# ComfyUI-H3LookSheets

Reference sheets of a person wearing a specific look, built on **MiniMax H3**'s
multi-reference conditioning (`ref2va`).

Reference images go in — the person, and the look (an outfit, shown in one
or several photos, with hairstyle, makeup and accessories planned) — and H3
renders that person, in that look, from every angle the sheet needs.

Built around `MiniMaxH3ReferenceToVideo`: describe the references, write
the shot-by-shot prompt, generate, pick the frames worth keeping out of the
rendered move, lay them out as one sheet.

> **v1**: one person photo + one outfit photo, each captioned by **Describe
> Reference**; a shot-by-shot prompt built from up to 15 **Shot Config**
> nodes; **Select Frames** to pick the keepers out of the rendered take; and
> **Datasheet Settings** to lay them out as one contact sheet.
>
> **v1.1**: describe up to 8 outfit reference photos at once (front/back per
> garment, up to 4 accessories), auto-detects the person's gender, and adds
> an **Image Aggregator** node to route everything into
> `MiniMaxH3ReferenceToVideo`'s 9 fixed reference slots.
>
> **v1.2**:
> - **Shot Config** describes each shot with one `shot_description` combo
>   (8 body regions × 8 camera orientations) instead of separate
>   angle/framing combos; `expression` is only written when the face is in
>   frame. Experimental — see [Shot Config](#shot-config-h3-look-sheet).
> - The prompt now asks for an instant hard cut to a static, locked-off
>   camera on every shot, holds the last shot until the end of the video, and states that an
>   outfit photo's own camera angle and pose aren't kept, only the garment.
> - **Look Sheet Prompt - Custom Shots** gets a `shot_count` output.
> - **Select Frames** gets a `per_shot` scope: picks frames inside each shot
>   instead of over the whole take.
> - New nodes: **Prompt View** (colorized prompt preview with copy and
>   override), **Ref Image Size** (`match`/`max` combo that survives a
>   Set/Get pair) and **Datasheet Images** (pick which images go into the
>   datasheet, from the flow and/or added by hand).
> - Fix: stale CUDA graph replay crash in **Describe Reference**.
> - Example workflow adds post-processing: H3 Face Refine, a SeedVR2 upscale
>   and the datasheet; its **Note: Model Links** lists every model and custom
>   node it uses. New standalone `ComfyUI-H3LookSheets-Datasheet.json` to
>   build a datasheet from existing images.
>
> **v1.3**:
> - The example workflow is renamed
>   `ComfyUI-H3LookSheets-2StageSamplingUpscaleSeedVR2.json`.
> - New `ComfyUI-H3LookSheets-2StageSamplingUpscaleRelayVSR.json`: the same
>   pipeline with a RelayVSR x2 upscale (core RelayVSR nodes) in place of
>   SeedVR2. It upscales the whole video right after H3 Face Refine (saved as
>   a video), before **Select Frames**. **Needs ComfyUI v0.45.0 or later**
>   — see [Requirements](#requirements).
>
> **v1.4**:
> - **2 Stage Sampling + Upscale** (MiniMax H3) gets a `turbo` toggle for the first pass.
>   On: turbo LoRA (as in v1.3). Off: no LoRA, 20 steps. A separate
>   `upscale + pass 2` toggle turns the latent upscale and the second pass on
>   or off.
> - **H3 Face Refine** gets its own `turbo` toggle. On: turbo LoRA,
>   `steps (turbo)` (8). Off: no LoRA, `steps (no turbo)` (20).
> - New node **Face Size Fade**, wired inside **H3 Face Refine**: the refined
>   face is only pasted where the face is small in the frame; close-ups keep
>   the face H3 rendered. Works the same with turbo on or off.
> - One workflow per model, replacing the v1.3 ones:
>   `ComfyUI-H3LookSheets-MiniMax-H3-Turbo8Steps-or-20Steps.json` and the new
>   `ComfyUI-H3LookSheets-Singularity-v1.3.json`.
> - RelayVSR and SeedVR2 are now in the same workflow: pick one, or none, with
>   the **Upscale: RelayVSR, SeedVR2 or none** toggles in **Settings**.

📺 [Demo videos](https://www.youtube.com/playlist?list=PLR0q7a2fnl5w)

<details>
<summary><b>v1</b> — person + outfit references in, look sheet out</summary>

| Picture 1 — Person | Picture 2 — Outfit |
|---|---|
| ![Person reference](example_results/1/1_person.webp) | ![Outfit reference](example_results/1/1_outfit.webp) |

![Result look sheet](example_results/1/1_result.webp)

</details>

<details>
<summary><b>v1.1</b> — person + outfit + accessories references in, look sheet out</summary>

| Person (front/back) | Outfit (front/back) | Shoes | Glasses |
|---|---|---|---|
| ![Person reference](example_results/1.1/1.1_person_front_back.webp) | ![Outfit reference](example_results/1.1/1.1_outfit_front_back_nohair.webp) | ![Shoes reference](example_results/1.1/1.1_shoes.webp) | ![Glasses reference](example_results/1.1/1.1_glasses.webp) |

![Result look sheet](example_results/1.1/1.1_result.webp)

</details>

<details open>
<summary><b>v1.3</b> — person + outfit + accessories references in, RelayVSR x2 upscale, look sheet out</summary>

![MiniMax base vs + Face Refine vs + Face Refine + RelayVSR](example_results/1.3/compare.webp)

| Person (front) | Outfit (front/back) | Glasses | Shoes |
|---|---|---|---|
| ![Person reference](example_results/1.3/1.3_person_front.webp) | ![Outfit reference](example_results/1.3/1.3_outfit_mannequin_front_back.webp) | ![Glasses reference](example_results/1.3/1.3_glasses.webp) | ![Shoes reference](example_results/1.3/1.3_shoes.webp) |

![Result look sheet](example_results/1.3/1.3_result.webp)

</details>

---

## The pipeline, node by node

As wired in `example_workflows/ComfyUI-H3LookSheets-MiniMax-H3-Turbo8Steps-or-20Steps.json`
(`ComfyUI-H3LookSheets-Singularity-v1.3.json` only differs at step 5).
Steps 1–4, 7, 9 and 10 are this pack. Step 5 is core ComfyUI/MiniMax H3 (plus
H3-Optimizations on the second pass), steps 6 and 8 are optional post-processing from
other packs (step 6 with this pack's **Face Size Fade** inside). The workflow's **Note: Model Links** lists every model and
custom node used.

1. **Load the reference photos** (`LoadImage` — the person, usually one
   photo, and the look, one or several photos: front/back of a garment,
   shoes, accessories…).
2. **Describe them** with two **Describe Reference** nodes: `target=person`
   with the person photo(s) on `image_0`, `image_1`…, `target=outfit` with the
   outfit photo(s) → `description` (JSON, one entry per image) + `images`.
3. **Route the images**: both `images` outputs go into **Image Aggregator**
   (`images_person`, `images_outfit`) → `ref_image_0` … `ref_image_8`, in the
   order the prompt numbers them.
4. **Write the prompt**: both `description` outputs, plus one **Shot Config**
   per shot, go into **Look Sheet Prompt - Custom Shots** → `prompt` +
   `shot_count`. **Prompt View** shows the prompt colorized and can override
   it before it reaches the sampler.
5. **Generate**: `prompt` and the 9 `ref_image_N` go into the **2 Stage
   Sampling + Upscale** subgraph — `MiniMaxH3ReferenceToVideo` (its
   `ref_image_size` set by **Ref Image Size**), a first pass at low
   resolution, the core `MiniMaxH3LatentUpscaleWithModel` (final size = first
   pass × **Upscale multiplier**), a second pass with sparse attention + memory
   optimization, VAE decode → the
   decoded frames (also saved as a video). Two separate toggles:
   - `turbo` only changes the first pass: turbo LoRA when on, 20 steps
     without the LoRA when off.
   - `upscale + pass 2` turns the latent upscale and the second pass on or
     off, whatever `turbo` is set to. Off: the first pass is the final result,
     at the **Resolution - 1st Stage** size (with `turbo` on it then runs the
     full 8 steps).

   In the Singularity workflow this subgraph is **Singularity v1.3 Sampling +
   Upscale**: 6 steps with the Pika flex LoRA, the same latent upscale, then 1
   step with the DMD turbo LoRA. Both LoRAs are part of the recipe, so there is
   no `turbo` toggle; `upscale + pass 2` works the same way.
6. **Refine the face** (optional): the **H3 Face Refine** subgraph
   ([ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine))
   re-renders the face on every frame, and **Face Size Fade** decides, frame
   by frame, how much of it is pasted back: all of it on small faces, none on
   close-ups → refined frames (also saved as a video). Its `turbo` toggle
   picks 8 steps with the turbo LoRA or 20 steps without.
7. **Pick the keepers**: the frames go into **Select Frames**, with
   `shot_count` from step 4 for the `per_shot` scope → `frames` (saved).
8. **Upscale** (optional): pick one with the **Upscale: RelayVSR, SeedVR2 or
   none** toggles in **Settings** (enabling one disables the other, both off =
   none). This is separate from the latent upscale of step 5.
   - **SeedVR2**: only the selected `frames`, after step 7, go through the
     **Upscale Image (SeedVR2 7B Int8)** subgraph (core SeedVR2 nodes) →
     images (saved). Its multiplier is set to 1, which keeps the size; raise it
     for bigger images.
   - **RelayVSR**: the whole video, between steps 6 and 7, goes through the
     **Upscale Image (RelayVSR x2)** subgraph (core RelayVSR nodes, fixed 2×
     upscale) → upscaled frames (also saved as a video), and **Select Frames**
     picks from those.
9. **Choose the images**: the resulting images go into **Datasheet Images**,
   where each one can be switched on/off and more can be added by hand →
   `images`.
10. **Lay them out**: `images` goes into **Datasheet Settings** → `sheet`
    (IMAGE), the finished contact sheet, saved under `h3looksheet/datasheet`.

With **SeedVR2**, or no upscaler:

```
LoadImage (person) ─► Describe Reference (target=person) ─► description ──────┐
                               │ images                                       │
LoadImage (outfit) ×N ─► Describe Reference (target=outfit) ─► description ───┤
                               │ images                                       │
                               ▼                         Shot Config ×N ──────┤
                       Image Aggregator                                       ▼
                               │ ref_image_0…8      Look Sheet Prompt - Custom Shots
                               │                       │ prompt         │ shot_count
                               │                       ▼                │
                               │                  Prompt View           │
                               │                       │ prompt         │
                               ▼                       ▼                │
       2 Stage Sampling + Upscale (MiniMaxH3ReferenceToVideo,           │
       1st pass ─► latent upscale ─► 2nd pass ─► VAE decode)            │
                               │ frames                                 │
                               ▼                                        │
                   H3 Face Refine (optional)                            │
                               │ frames                                 │
                               ▼                                        │
                         Select Frames ◄────────────────────────────────┘
                               │ frames
                               ▼
               Upscale Image - SeedVR2 (optional)
                               │ images
                               ▼
                       Datasheet Images
                               │ images
                               ▼
                      Datasheet Settings ─► sheet (IMAGE)
```

With **RelayVSR** (same up to step 5, the upscale moves before Select Frames):

```
       2 Stage Sampling + Upscale ...                                   │ shot_count
                               │ frames                                 │
                               ▼                                        │
                   H3 Face Refine (optional)                            │
                               │ frames                                 │
                               ▼                                        │
         Upscale Image - RelayVSR x2 (optional) ─► video                │
                               │ frames                                 │
                               ▼                                        │
                         Select Frames ◄────────────────────────────────┘
                               │ frames
                               ▼
                       Datasheet Images
                               │ images
                               ▼
                      Datasheet Settings ─► sheet (IMAGE)
```

---

## Nodes

| Node | Category | What it does |
|---|---|---|
| **Look Sheet Prompt - Custom Shots (H3)** | `H3LookSheets` | Writes the ref2va prompt from a freely chosen list of 1–15 shots (`H3LookSheetsCustomPrompt`) |
| **Shot Config (H3 Look Sheet)** | `H3LookSheets` | One shot's description/expression, packed for the node above (`H3LookSheetsShotConfig`) |
| **Describe Reference (H3 Look Sheet)** | `H3LookSheets` | One-sentence vision description per reference photo (up to 8), with retry and fallback prompts (`H3LookSheetsDescribe`) |
| **Image Aggregator (H3 Look Sheet)** | `H3LookSheets` | Routes the person and outfit images into `MiniMaxH3ReferenceToVideo`'s 9 `ref_image` slots (`H3ImageAggregator`) |
| **Prompt View (H3 Look Sheet)** | `H3LookSheets` | Colorized read-only preview of a prompt, with a copy button and an edit-a-copy override (`H3LookSheetsPromptView`) |
| **Ref Image Size (match/max)** | `H3LookSheets` | A `match`/`max` picker for `MiniMaxH3ReferenceToVideo`'s `ref_image_size`, output as a real combo so it survives a Set/Get pair (`H3LookSheetsRefImageSize`) |
| **Face Size Fade (H3 Look Sheet)** | `H3LookSheets` | In H3 Face Refine, pastes the refined face only where the face is small; close-ups keep the original (`H3LookSheetsFaceSizeFade`) |
| **Select Frames (H3 Look Sheet)** | `H3LookSheets` | Picks reference frames out of the rendered take (`H3LookSheetsSelectFrames`) |
| **Datasheet Images (H3 Look Sheet)** | `H3LookSheets` | Chooses which images go into the datasheet, from the flow and/or added by hand (`H3LookSheetsDatasheetImages`) |
| **Datasheet Settings (H3 Look Sheet)** | `H3LookSheets` | Lays the picked frames out as one contact-sheet image (`H3LookSheetsDatasheetSettings`) |

---

### Look Sheet Prompt - Custom Shots (H3)

Writes the `subject_definitions` / `summary` / `retention_analysis` /
`detailed_description` prompt `MiniMaxH3ReferenceToVideo` expects, referencing
`<Picture 1>` (the person — or `<Picture 1>`, `<Picture 2>`... when the
person is shown across several photos too) and the look, numbered right
after however many person photos there were, per H3's ref2va guide.

The shot list itself is not fixed. Up to 15 `shot_N` sockets (plug one, the
next appears), each fed by a **Shot Config** node — however many are
actually connected becomes the shot count.

`person_description` / `outfit_description` take either plain text or
**Describe Reference**'s JSON output directly: each JSON entry becomes its
own `<Picture N>`, so the tags always match the images wired into
`MiniMaxH3ReferenceToVideo` — person photo(s) first, then outfit photo(s). An
outfit entry left empty (Describe gave up on that image) is kept as "the
outfit shown" so the numbering never shifts.

| Input | Type | Notes |
|---|---|---|
| `person_description` | STRING | From `Describe Reference` (`target=person`) or written by hand |
| `outfit_description` | STRING | From `Describe Reference` (`target=outfit`) or written by hand |
| `person_gender` | `auto` / `female` / `male` | Auto-detects from the first person description's wording; override when needed |
| `backdrop` | STRING (multiline) | Default: plain light neutral grey studio backdrop |
| `video_duration_seconds` | FLOAT | The take's real length — feed it from whatever sets `length` on `MiniMaxH3ReferenceToVideo`, divided by however many shots are connected |
| `shot_0` … `shot_14` | STRING (Autogrow) | Each fed by a **Shot Config** node |

| Output | Type | Notes |
|---|---|---|
| `prompt` | STRING | The finished ref2va prompt |
| `shot_count` | INT | How many shots the prompt describes. Wire it into **Select Frames**' `shot_count` so `per_shot` always cuts the take into the right number of shots |

### Shot Config (H3 Look Sheet)

**Experimental** — two inline dropdowns, packed into one string for the
node above.

| Combo | Options |
|---|---|
| `shot_description` | one combo covering body region and camera orientation together, e.g. `Lower Legs - Back` (8 regions × 8 orientations = 64 options) |
| `expression` | neutral, happy, smiling, sad, angry, surprised, scared, disgusted, shy/embarrassed, confident, serious, laughing, crying, smirking, confused |

`expression` only shows up in the prompt when the region includes the
head (`Full Body`, `Upper Body`, `Head`) and the orientation faces the
camera (`Front`, `Front 3/4 Left`, `Front 3/4 Right`) — elsewhere the
face isn't in frame, so stating an expression would ask for something
that can't be read.

This replaces the previous `angle` + `framing` + `camera_target`
combos: composing them independently didn't hold up well across
testing (see `camera_position_tests/report.txt`), so each shot is now
described as one literal, physical framing instead.

---

### Describe Reference (H3 Look Sheet)

Wraps core's `TextGenerate` node with one of two fixed system prompts
selected by `target`:

| `target` | Asks the vision model to… |
|---|---|
| `person` | Describe face, hair, eyes, skin, body shape; ignore outfit and clothes |
| `outfit` | Describe the outfit and accessories only; skip hair |

One node per target. `images` is an Autogrow input (`image_0` … `image_7`,
plug one, the next appears): the person is usually one photo, but can be
several (e.g. front + back); the outfit can be shown across up to 8 photos.
Connect them in the order they should reach `MiniMaxH3ReferenceToVideo`.

| Output | Notes |
|---|---|
| `description` | JSON, one entry per connected image: `{"person_0": "..."}` or `{"outfit_0": "...", "outfit_1": "...", ...}`. Plug straight into `person_description`/`outfit_description` on **Look Sheet Prompt - Custom Shots** |
| `debug` | Per image: the exact system prompt sent and every raw reply, retries included |
| `images` | The connected images, same order as `description` — wire into **Image Aggregator** |

With `target=outfit`, per-category combos appear to say which connected image
is the source for what:

| Combo | Use |
|---|---|
| `top_image_front` / `top_image_back` | Top, front and back view |
| `bottom_image_front` / `bottom_image_back` | Bottom (skirt, trousers, dress bottom), front and back view |
| `shoes_image` | Shoes |
| `accessory_image_1` … `accessory_image_4` | Up to 4 distinct accessories, each from its own photo (e.g. glasses in one, a bag in another) |

All default to `auto` (each image describes the whole outfit). As soon as
one is set, each image describes only what it was assigned and skips what
another image covers — so two photos that both show shoes don't produce two
pairs. Set a `..._back` only when the back actually differs from the front.

Retries automatically (up to 3 times, with a new seed) on an empty reply, a
refusal, a leaked chat-template role tag, or — for an image assigned a
category — a "there's none here" answer. If that still fails, one more try
runs with a simpler fallback prompt; an image that still fails gets an empty
entry, the others are kept.

Inherited from `TextGenerate`: `max_length`, `sampling_mode` (on/off +
temperature/top_k/top_p/seed/…), `thinking`, `use_default_template`. `video`
and `audio` inputs are dropped — this node only describes still images.

---

### Image Aggregator (H3 Look Sheet)

Concatenates `images_person`, `images_outfit`, `images_extra_1`,
`images_extra_2` (each a single image or a list, e.g. **Describe Reference**'s
`images` output), in that order, onto `ref_image_0` … `ref_image_8`. Wire all 9
into `MiniMaxH3ReferenceToVideo`; unused slots come out empty and are skipped
like a disconnected socket. Past 9 images, the rest are dropped with a
warning. `images` returns the same images as one list.

---

### Prompt View (H3 Look Sheet)

A preview of the prompt right before it reaches `MiniMaxH3ReferenceToVideo`:
`<Picture N>`, `<Subject N>`, `<Audio N>`, `[Shot N]` and the section headers
(`subject_definitions`, `summary`, `retention_analysis`,
`detailed_description`, `overall_soundscape`, `non_diegetic_music`) are
colorized, and a **Copy** button copies the text shown.

Read-only by default, always mirroring whatever is wired into `prompt`.
**Override prompt** unlocks it for editing a copy in place — the node then
outputs that edited copy instead, until **Revert to original** is clicked to
go back to mirroring `prompt` again.

| | |
|---|---|
| Input | `prompt` (STRING, force input) — wire it from **Look Sheet Prompt - Custom Shots** or anywhere else a prompt string comes from |
| Output | `prompt` (STRING) — the edited copy while overridden, otherwise the input unchanged |

---

### Ref Image Size (match/max)

A dropdown for `MiniMaxH3ReferenceToVideo`'s `ref_image_size` (`match` /
`max`), with a real combo output — so it can be routed through a KJNodes
Set/Get pair to drive several `MiniMaxH3ReferenceToVideo` nodes from one
place. A plain `Primitive` or `STRING` node cannot connect to a combo input;
this node can.

---

### Face Size Fade (H3 Look Sheet)

Goes between **H3 Face Track Crop** and **H3 Face Stitch**
([ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine)),
inside the **H3 Face Refine** subgraph. Face Refine helps small, distant
faces; on a close-up it only adds wrinkles and age. This node measures the
face on every frame and sets how much of the refined face is pasted back:

| Face height | Pasted |
|---|---|
| up to `full_fix_below_percent` of the video height | all of the refined face |
| between the two settings | a gradual mix |
| from `no_fix_above_percent` of the video height | nothing: the original face is kept |

The sizes are a % of the height of the video that goes into Face Refine, so
the same values work at any resolution and with `turbo` on or off.

| Input | Notes |
|---|---|
| `transform` | From **H3 Face Track Crop** |
| `full_fix_below_percent` | Default 10 |
| `no_fix_above_percent` | Default 17 |

| Output | Notes |
|---|---|
| `transform` | To **H3 Face Stitch** (its `undetected_frames` must stay on `fade_out`) |
| `refine` | `false` when no frame gets any of the refined face |
| `report` | Face size range, the two thresholds in pixels, and how many frames got the full fix, a mix, the original face, or had no face |

---

### Select Frames (H3 Look Sheet)

Picks reference frames out of the rendered take, via a fixed three-tier
cascade, run either once over the whole take or once inside each shot:

1. **Tier 1 — cluster by content.** Groups the frames into
   `tier1_shots_clusters` visually distinct clusters, takes the sharpest
   frame of each. Deterministic, always runs.
2. **Tier 2 — vision-informed diversity fill.** If slots remain
   (`saved_frame_count > tier1_shots_clusters`) and `tier2_clip` is wired,
   builds a second content-diverse shortlist and fills the remaining slots
   with whichever of those are most different from what's already picked.
   The vision model judges the shortlist and its reply is shown in `debug`,
   but does not decide which frames are kept.
3. **Tier 3 — sharpness + diversity fallback.** Fills whatever tier 2
   didn't, the same diversity-first way, so the node always returns exactly
   `saved_frame_count` frames (or every frame, if there are fewer).

`selection_scope` picks what the cascade runs over, and each scope has its
own copy of every setting:

| `selection_scope` | Runs over | Settings read | Frames returned |
|---|---|---|---|
| `whole_video` (default) | the whole take, once | `video_*` | `video_saved_frame_count` |
| `per_shot` | each shot, separately | `shot_count` and `shot_*` | `shot_count × shot_saved_frame_count` |

| Input | Tier | Notes |
|---|---|---|
| `images` | — | The rendered take (decoded frames) |
| `selection_scope` | — | `whole_video` or `per_shot`, see above |
| `shot_count` | per_shot | Number of shots in the take — wire it from **Look Sheet Prompt - Custom Shots**' `shot_count` output |
| `tier2_clip` | 2 | In-graph vision CLIP, shared by both scopes. Leave unplugged to skip straight to tier 3 |
| `<scope>_saved_frame_count` | — | Frames returned: for the whole take, or for each shot |
| `<scope>_tier1_shots_clusters` | 1 | Distinct views to guarantee. Set equal to `<scope>_saved_frame_count` for a fully deterministic run — tiers 2/3 never trigger |
| `<scope>_tier2_candidates` | 2 | Clusters formed from the leftover pool for the shortlist |
| `tier2_prompt_subject_description` | 2 | What the frames should document, shown to the vision model. Shared by both scopes |
| `<scope>_tier2_prompt_how_to_select_frames` | 2 | Selection criteria shown to the vision model |
| `<scope>_tier2_free_vram_first` | 2 | Unload other resident models before the tier-2 vision call |
| `<scope>_tier2_max_token_length` / `<scope>_tier2_temperature` / `<scope>_tier2_thinking` | 2 | Passed to the vision call |
| `<scope>_tier3_sharpness_diversity` | 3 | Off returns fewer than `<scope>_saved_frame_count` instead of filling |
| `<scope>_tier3_sharpness_weight` | 3 | Balance between sharpness and diversity when filling |

`<scope>` is `video` or `shot`. The `shot_*` set defaults to 2 frames and 2
clusters per shot, the `video_*` set to 6 and 6.

The node only shows the inputs the current scope reads: the set of the other
scope is hidden and `shot_count` only shows for `per_shot`. `tier2_clip` and
`tier2_prompt_subject_description` always show, since both scopes use them.
An input that has a link plugged into it always stays visible.

`debug` (STRING output) lists, per returned frame, which tier picked it:

```
8/120 frames — 6 Tier 1: cluster (by content), 2 Tier 2: vision (clip, diversity-picked)
  frame 13: Tier 1: cluster (by content)
  ...
  frame 71: Tier 2: vision (clip, diversity-picked)
tier 2 shortlist shown to model (16): [...]
tier 2 raw reply (json_ok=True, 153 chars): {"picks": [1, 2, ...], "why": "..."}
```

#### `per_shot` scope

The take is cut into `shot_count` shots at its hardest scene changes, then
the cascade runs inside each shot on its own frames, so every shot gets its
own `shot_saved_frame_count` frames and nothing competes across shots. The
result is in video order.

`shot_count` must match the real number of shots: too low merges two shots,
too high splits one. A shot shorter than `shot_saved_frame_count` returns all
its frames.

With `tier2_clip` wired and more slots than clusters, tier 2 makes one
vision call per shot, not one per take.

`debug` lists the frame range of each detected shot, what was kept from it,
and that shot's own tier notes:

```
12/120 frames — 6 Tier 1: cluster (by content), 6 Tier 3: sharpness+diversity (fallback)
  frame 3: Tier 1: cluster (by content)
  ...
shot 1: frames 0-19 -> [3, 14]
  shot 1: tier 2 skipped: no clip connected
shot 2: frames 20-44 -> [27, 39]
```

---

### Datasheet Images (H3 Look Sheet)

Chooses which images go into the datasheet. Works inside the main workflow
(images coming from the flow) or on its own in a new workflow (images added
by hand) — see `example_workflows/ComfyUI-H3LookSheets-Datasheet.json`.

- **`images`** (optional): an image list or a batch, e.g. the frames from
  **Select Frames** or from an upscale. Their thumbnails show up after the
  node has run once.
- **Add images**: uploads one or more images into `input/h3looksheets/`;
  each gets a **×** to remove it.
- **Click a thumbnail** to switch it on/off. **All** / **None** switch every
  image at once; the counter shows how many are kept. The choice is saved
  with the workflow.

| Output | Notes |
|---|---|
| `images` | The kept images as one batch: flow images first, then added ones. Each is converted to RGB and resized to the first kept image's size (the datasheet stretches every tile to that aspect ratio anyway) |

---

### Datasheet Settings (H3 Look Sheet)

Lays the frames from **Datasheet Images** (or straight from **Select
Frames**) out as one contact-sheet image. No per-tile labels, no vision call.

| Input | Notes |
|---|---|
| `images` | The frames to lay out |
| `columns` | Per row (default 3) |
| `columns_width` | Per-tile width in pixels; height follows the first frame's aspect ratio (default 384) |
| `padding` | Gap in pixels, on every side and between tiles (default 8) |

---

## Requirements

**Models**: MiniMax H3 in `ref2va` mode (`MiniMaxH3ReferenceToVideo`) plus a
vision-language CLIP that supports `.generate()` (Qwen3-VL) for **Describe
Reference** and (optionally) tier 2 of **Select Frames**. The example
workflow's post-processing needs more models and custom nodes (latent
upscaler, H3 Face Refine, SeedVR2 or RelayVSR, KJNodes, Impact Pack…): its **Note: Model
Links** lists them all with download links.

**ComfyUI**: the RelayVSR upscale needs ComfyUI **v0.45.0** or later. Its
`RelayVSRConditioning` and `VSR Decode` nodes are core ComfyUI nodes, first
released in v0.45.0 (2026-11-10), which ships comfyui-frontend-package 1.58.5
and comfy-kitchen 0.2.41. On v0.44.0 or older the RelayVSR subgraph shows
missing nodes: update ComfyUI, no custom node to install. The SeedVR2 upscale
runs on v0.44.0.

**Python**: nothing outside what ComfyUI already ships (`torch`, `numpy`,
`Pillow`) — no `requirements.txt` needed.

---

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/shisa84/ComfyUI-H3LookSheets
```

Restart ComfyUI. The nodes appear under the **H3LookSheets** category.

To update to the latest version:

```bash
cd ComfyUI/custom_nodes/ComfyUI-H3LookSheets
git pull
```

Restart ComfyUI and refresh the browser page. Reload the graphs from
`example_workflows/` to get the new versions (a graph already open or saved
keeps its old copy).

Load a graph from `example_workflows/` (canvas format, drag onto the canvas):

| Workflow | What it is |
|---|---|
| `ComfyUI-H3LookSheets-MiniMax-H3-Turbo8Steps-or-20Steps.json` | The complete pipeline with MiniMax H3: describe, prompt, 2-stage sampling + latent upscale, H3 Face Refine (with Face Size Fade), Select Frames, RelayVSR / SeedVR2 / no upscale, datasheet. Sampling and Face Refine each have a `turbo` toggle (turbo LoRA, 8 steps / no LoRA, 20 steps). Its **Note: Model Links** lists every model and custom node it needs |
| `ComfyUI-H3LookSheets-Singularity-v1.3.json` | Same pipeline with the Singularity v1.3 model: 6 steps with the Pika flex LoRA, latent upscale, then 1 step with the DMD turbo LoRA. Its **Note: Model Links** lists every model and custom node it needs |
| `ComfyUI-H3LookSheets-Datasheet.json` | Datasheet only: **Datasheet Images** → **Datasheet Settings** → save, for images you already have |

---

## License

MIT

# Bookcaster

Turn a book into a **full-cast audiobook with music and sound effects**, and from there into a
**video**, from still illustrations up to fully animated shots. Everything runs on your own
hardware: there is no cloud service and no API key.

The repository holds two command-line tools:

- **`bookcaster`** is the studio. It keeps a library of books and runs the whole job in plain,
  non-interactive steps: find a book, pick chapters, cast it, record it, score it, film it.
- **`tts-reader`** is the voice engine layer underneath. It converts one text file to an MP3 or
  `.m4b` with one voice or a cast. Its simplest path (Piper) needs no GPU. Its full reference is in
  [docs/TTS_READER.md](docs/TTS_READER.md).

Sample audio: [single narrator](docs/demo/demo_single_narrator.mp3),
[full cast](docs/demo/demo_full_cast.mp3).

<details>
<summary><b>How it works</b>: the flow from text to audiobook and video, with the model at each step</summary>

![Bookcaster's flow: the book's text is planned by a language model, voiced, scored and given sound effects into the audiobook; for the video, characters and places are drawn, made into 3D figures and sets, staged in Unreal Engine, redrawn into keyframes, checked, animated with LTX-2.5 and assembled under the audiobook](docs/flow.svg)

Each box is a step and the model that does it; its colour is where it runs. The steps are described under
[Video](#video).

</details>

## How far a book can go

`bookcaster make <book> --level <level>` chooses how much is produced. Each level includes the
ones above it.

| Level | What you get |
|-------|--------------|
| `audio` | Each chapter read by a cast: a narrator plus a voice per character, with delivery cues. |
| `music` (default) | The same with a composed score, one cue per scene. |
| `pictures` | A video of illustrations that change with the story, with a slow pan and zoom and subtitles, over the audiobook. |
| `moments` | The picture video with a few key moments animated. |
| `animated` | A fully animated video: the narration is split into 2-5 second shots, each staged in 3D, drawn and then animated. |

Sound effects (ambience beds and spot effects) are added by default at the video levels. Add
them to an audiobook with `--sfx` or `bookcaster sfx <book>`.

**Status.** The audio levels are the settled part. The video levels are work in progress. Since
December the animated video is staged in 3D first (see [Video](#video)), so people keep their
places and the rooms stay the same from shot to shot. The rough edges are in the 3D figures
(arms and shoulders under heavy coats, faces covered by veils) and in some rooms' layouts, and
some shots still need a redraw or a retake.

## What it needs

`tts-reader` with Piper runs on a CPU. Everything else needs GPUs and local model servers.

| Part | Model | Runs as |
|------|-------|---------|
| Voices | Fish Audio S2 Pro | `tools/fish_engine_server.py` (:8891) and the adapter `tools/fish_tts_server.py` (:5014) |
| Planning, casting, directing | Any OpenAI-compatible chat model | `BOOKCASTER_LLM_URL` (default `http://127.0.0.1:18100/v1/chat/completions`) |
| Music | ACE-Step 1.5 | its API server (:8001) |
| Sound effects | MOSS-SoundEffect v2.0 | `tools/sfx_gen.py`, started per job |
| Pictures and keyframes | Qwen-Image 2.1 with a 4-step Lightning LoRA | `tools/qwen_image.py`, started per job |
| Character identity | One LoRA per character, trained from the book's own reference sheets | `tools/charlora.py`, started per job |
| Animation | LTX-2.5 | started per job, on both cards |
| 3D figures and props | TRELLIS.2 (a picture to a textured 3D model), fitted and rigged in Blender | started per job |
| 3D staging | Unreal Engine 5 with MetaHuman bodies; a depth model and a pose model for the guides and checks | the asset line (`tools/assets/README.md`) |
| Checks | A vision model for pictures and takes, SyncNet for lip sync, Whisper for timings | started per job, or the vision model on another machine (`VL_URL`) |

The reference machine has two Radeon RX 7900 XTX cards (24 GB each, ROCm) and an AMD Strix Halo
whose integrated GPU runs the language model in shared memory (see
[The reference machine](#the-reference-machine)). ffmpeg is needed for video and `.m4b`.

**Portability.** The audio path is configured through environment variables (see
[Configuration](#configuration)). The video path is not packaged for other machines yet: several
interpreter and model paths under `tools/` are the reference machine's own, and you would have to
edit them. Each model has its own licence. Check them before you publish what you make.

## Install

Requires Python 3.9 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .          # installs the `bookcaster` and `tts-reader` commands
```

That is enough for `tts-reader` with Piper. For bookcaster, set up the model servers above, then
start them:

```bash
tools/fish_stack.sh up --music     # voices + music; the first start compiles for a few minutes
tools/fish_stack.sh up all         # the same, then the language model and the agent proxy
tools/fish_stack.sh status         # also: bookcaster services
tools/fish_stack.sh down all
```

The servers run as memory-capped systemd user units. `up all` starts the voice and music servers
before the language model, which pins about 90 GiB of shared memory on the reference machine, and
refuses a start that would not fit. The venv paths and GPU pins come from environment variables
listed in the script's header.

## Quick start

```bash
bookcaster search "sherlock holmes"          # find books on Project Gutenberg
bookcaster fetch 1661                        # download one into the library
bookcaster chapters adventures               # list its chapters (a unique part of the name is enough)
bookcaster pick adventures "speckled"        # choose what to record: numbers, ranges, title words, or all
bookcaster cast adventures                   # see the proposed cast
bookcaster cast adventures --do "Roylott should sound old and gravelly"
bookcaster audition adventures Roylott       # hear one of his lines
bookcaster storyboard adventures             # a cheap review pack before the long job
bookcaster estimate adventures               # rough machine time for each level
bookcaster make adventures --level music     # record in the background
bookcaster status                            # progress
```

To use your own text, make a folder in the library with the text saved as `book.txt`.

Books live in `$BOOKCASTER_HOME/<book>/` (default `~/audiobooks`):

```
book.txt, meta.json     the text and its title and author
chapters/               the chapters you picked
work/                   caches, the job log (work/job.log), and work/video/<chapter>/ for video
out/                    finished files: <book>_<chapter>_<date-time>.mp3 and .mp4, and out/storyboard/
```

`make`, `video`, `sfx` and `storyboard` run as background jobs, one per book. `bookcaster status`
reports them, and `bookcaster stop <book>` cancels one. Finished steps are cached, so a job that is
stopped or fails picks up where it left off.

## Commands

| Command | What it does |
|---------|--------------|
| `search`, `fetch`, `library` | Find a book on Project Gutenberg, download it, list the books on this machine. |
| `chapters`, `pick` | List a book's chapters and choose which to record. |
| `cast [--do "..."] [--fresh]` | Show the proposed cast, or direct it in plain English or with `Name = voice`. |
| `voices [--filter text] [--mine]` | The voice library. |
| `voice-add <recording> --name NAME`, `voice-remove` | Make a cast voice from your own recording, or delete one. |
| `audition` | Render one of a character's lines in their cast voice. |
| `storyboard` | A review pack before recording: the main voices, every character's look, a music sample and the first scenes in the art style. |
| `estimate` | Rough machine time for each level. |
| `make [--level ...] [--music-only] [--sfx] [--no-sfx]` | Record the picked chapters. |
| `music [style] [--sample] [--clear]` | Set or show the music style. `make --music-only` then redoes only the music. |
| `pace [value] [--who NAME]` | Listening speed, pitch kept (default 1.25), for the book or one voice. |
| `sfx` | Add sound effects to chapters already recorded. |
| `video [--level ...] [--flow ...]` | Make or remake the video of recorded chapters (see below). |
| `abridge` | Make a shorter version of a book, as a new book in the library. |
| `mood [text]` | The feeling you want in how the story's places are built and dressed. |
| `put <book> Who "where"` | 3D: put someone somewhere by hand for a stretch of time (`--from`, `--to`, `--pose`, `--place`). |
| `dress <book> "place" "..."` | 3D: say how a place is laid out and dressed ("the desk on the other side"); its drawing and set are made again. |
| `shot` | 3D: direct one shot by hand: what is seen and how it is framed. |
| `direct-beside` | 3D: have the director plan a stretch another way beside the book's plan, and list both sets of shots. |
| `song <dir> --audio FILE --lyrics FILE` | Turn a song into a one-chapter book that `video` films as a music video (see below). |
| `art [style] [--sample] [--auto] [--clear]` | Set or show the picture style. |
| `period [text] [--clear]` | Set the story's time period. Every picture is drawn in it. |
| `look [--do "Name = description"] [--swap A B]` | Show or change how characters and places look. |
| `redraw <book> 12:30` | Redraw the picture on screen at that time, then rebuild the video. |
| `keyframes`, `sheets` | Preview the keyframe stage on a few frames; list unused character sheets. |
| `plan`, `assets`, `stage`, `review`, `approve` | The October 3D flow's stages. Retired: they say so and start nothing. |
| `status`, `stop` | Job progress; cancel a job. |
| `jellyfin` | Copy finished videos to a Jellyfin server. |
| `services` | Status of the voice, music and language model servers. |
| `tidy [--do]`, `archive` | List (and with `--do` remove) a book's leftovers; copy a book's essentials to a second disk. |

Every command has `--help`.

## Video

```bash
bookcaster make  <book> --level animated               # record, then film, in one job
bookcaster video <book> --level animated               # film chapters that are already recorded
bookcaster video <book> --keys-only --to 5:00          # stage and draw the keyframes only, and preview them
bookcaster video <book> --to 5:00 --render 2:10-5:00   # direct the stretch, film only the window
```

`bookcaster video` uses the **3D flow** by default (`tools/engine_flow.py`, which runs `tools/assets/story_keys.py`).
Every shot is staged in a 3D engine before it is drawn, so the drawing only has to paint people
and rooms that are already in the right place:

1. **Plan.** The language model reads the chapter and fixes how each character looks (with
   outfit changes timed to the text: a veil worn, then raised), how each place looks, and the
   story's period. Each character and outfit gets a reference sheet, and each character a LoRA
   trained from it.
2. **Direct.** The director splits the narration into shots of 2-5 seconds with one physical
   action each: who is in it, where they stand or sit, what they do, how it is framed.
3. **Places.** Each place is drawn once, as a whole room or landscape in the book's style. The
   director writes a plan of its large parts from that drawing; each piece of furniture is made
   from its own crop of the drawing (picture to 3D), stood where the drawing has it, and then
   moved where the scene needs it (a chair set beside the fire, the hearth kept clear).
4. **Figures.** Each character, in each outfit, is drawn standing with the arms held out, made
   into a 3D figure from that drawing, and fitted to a MetaHuman skeleton: the figure's arms and
   shoulders are set on the skeleton's own shoulder joints, and it is bound in a relaxed stance
   (upper arm down and out, elbow outside the shoulder line, forearm back in) so a scene bends it
   little. Hands are the skeleton's own jointed hands.
5. **Staging.** Each shot is posed in Unreal Engine: people at their places, seated on the seat
   the shot names, turned to whom they speak to, the camera framed as directed.
6. **Keys.** The engine's still is redrawn into the shot's opening picture with the characters'
   LoRAs, guided by the still's depth and the people's poses. Each key is checked against the
   still: everyone there and no one extra, each person's arms, hands and neck, their clothes, a
   human face that is theirs (a moustache drawn on a clean-shaven man is someone else's), the
   place's lights lit. A failing key is drawn again with the fault named, and the better of the
   two is kept.
7. **Animate and assemble** as in the shots flow below.

The figures and sets are the book's own (`work/video/engine/`), made once and used by every
chapter; a change to a figure or set rule rebuilds them once. Useful options:

- `--keys-only` stops after the keys, with a sheet of them in `out/`.
- `--rebuild sets|staging|keys|sheet` with `--place "words"` makes one place again from a given
  step; `bookcaster put` and `bookcaster dress` change where people are and how a room is laid
  out, by hand, before a rebuild.
- `--from`, `--to` and `--render a-b` work as in the shots flow.

The **shots flow** (`--flow shots`, `tools/shot_flow.py`) draws each shot's opening picture
straight from the place's reference image and the characters' LoRAs, with no 3D:

1. **Plan** and **character LoRAs** as above.
2. **Direct.** The director works through the chapter in passages of up to 30 seconds.
3. **Keyframes.** Qwen-Image draws one opening picture per shot. A vision model checks each.
4. **Animate.** LTX-2.5 animates each shot from its keyframe. Action shots use the two-stage
   model, quiet shots the distilled one, and talking shots are driven by the recorded voice.
   A vision model judges the takes and faulty ones are taken again. Talking shots are scored
   for lip sync with SyncNet and retaken, up to three takes, when they score low.
5. **Assemble.** The clips are laid under the narration, music and sound effects. The video
   model's own sound is not used.

Options for both flows:

- `--from` and `--to` limit the job to a stretch of the chapter. `--render a-b` directs that
  whole stretch but draws and animates only the window, which makes a short test cycle.
- Each action line's takes wait on a review card for an agent to pick one (`--review agent`, the
  default). `--review user` holds them for a person, and `--review off` leaves every pick to the
  vision judge. A card unanswered for 10 minutes takes the judge's pick.

`--flow 2d` is the picture video, with animated moments at `--level moments`. The 3D flow of
October (`assets`, `stage`, `review`, `approve`, and `--flow mannequin`) is retired: those
commands say so and start nothing.

### Music videos

`bookcaster song` turns a recording and its lyrics into a one-chapter book, which the shots flow then films:

```
bookcaster song ~/audiobooks/my_song --audio song.flac --lyrics lyrics.txt \
    --direction "an 80s hair band playing in a chip factory"
bookcaster video ~/audiobooks/my_song --level animated --flow shots
```

- The lyrics file marks its sections with lines like `[Verse 1]` and `[Chorus]`.
- The song is used as it is. The finished video carries the original recording, and nothing is re-sung or
  remixed. The vocals are separated only to time the words and to drive the singers' lips.
- `--direction` is your own description of the video. Looks, outfits, places and shots follow it. Changing it
  plans the video again; with `--keep-looks` only the scenes and shots are planned again.
- `--singer` names who sings lead on screen. Without it the language model picks.
- `--tags` gives the recording's style notes, and `--suno clip.json` reads the title and tags from a Suno clip file.

## Changing the result

Most fixes are a plain-language change and a rebuild of only what it affects:

- **A voice:** `cast --do "..."`, check it with `audition`, then `make` again.
- **The music:** `music <book> solo piano, romantic era --sample`, then `make --music-only`.
- **The picture style or period:** `art` and `period`.
- **How someone looks:** `look <book> --do "Roylott = a man of about 60, clean-shaven, ..."`.
- **One picture:** `redraw <book> 12:30`.
- **Where someone is (3D):** `put <book> "Helen Stoner" "in the armchair by the fire" --pose sitting --from 3:00`,
  then `video <book> --rebuild staging --place "sitting room"`.
- **How a room is laid out (3D):** `dress <book> "sitting room" "the desk on the other side of the room"`.

## Your own voices

```bash
bookcaster voice-add me.m4a --name jim --gender Male --description "warm baritone"
```

Give it 20 seconds to a few minutes of clear reading in any format ffmpeg reads. The clearest
8-15 seconds become the voice's reference clip, and the voice can be cast at once.

`tools/mine_voice.py` builds voices from public-domain LibriVox recordings and rejects clips that
are flat or robotic. See [docs/VOICE_MINING.md](docs/VOICE_MINING.md).

## Jellyfin

Bookcaster can copy finished videos to a Jellyfin library over an SMB share and ask Jellyfin to
rescan. Set it up once in `~/.config/bookcaster/jellyfin` (mode 600):

```
JELLYFIN_URL=http://<server>:8096
JELLYFIN_KEY=<Dashboard -> API Keys>
SMB_SHARE=//<server>/bookcaster
SMB_USER=bookcaster
SMB_PASS=...
```

With that file in place a finished whole-chapter video is sent automatically.
`bookcaster jellyfin [book]` sends on request; `--tag v2` sends a new version beside the old one,
and `--part` sends a partial cut. Without the file nothing is sent.

## Driving it with an agent

Every command is non-interactive and long jobs run in the background, so a coding agent can run
the studio for you. Start the servers with `tools/fish_stack.sh up all`, open the agent in the
library folder with a short instruction file that lists the commands above, and ask in plain
language:

```
> I'd like to listen to The Speckled Band. Roylott should sound old and gravelly.
```

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `BOOKCASTER_HOME` | `~/audiobooks` | The library folder. |
| `BOOKCASTER_LLM_URL`, `BOOKCASTER_LLM_MODEL` | `http://127.0.0.1:18100/v1/chat/completions`, `flashnext-c2t8` | The chat model for planning, casting and directing. |
| `BOOKCASTER_DIRECTOR_CONTEXT` | `64000` | The director's context in tokens (the request and its answer). |
| `BOOKCASTER_DIRECT_TEMP`, `BOOKCASTER_DIRECT_THINK_TOKENS`, `BOOKCASTER_DIRECT_EFFORT` | `0.7`, `32000`, unset | The director's temperature, its thinking budget on top of each answer's cap, and a reasoning effort for models that take one. |
| `BOOKCASTER_DIRECT_SCENE_PLAN`, `BOOKCASTER_DIRECT_WHOLE_SCENE`, `BOOKCASTER_SHOTS_AS` | unset | Experimental: plan each scene whole before its shots, keep the scene's whole conversation, and keep that plan beside the book's under its own name (as `direct-beside` does). |
| `VL_URL` | unset | A vision model's server on another machine for the 3D flow's checks. If it does not answer, the box's own is started for the job. |
| `BOOKCASTER_ARCHIVE`, `BOOKCASTER_MIN_FREE_GB` | `~/dev-nvme/bookcaster-archive`, `40` | Where `archive` copies a book; the free space a 3D job needs to start. |
| `BOOKCASTER_DIRECTOR_URL`, `BOOKCASTER_DIRECTOR_MODEL` | unset (the two above) | A chat model for the director's passes only (the shots and their direction: text, no pictures), e.g. a faster server on another machine. Its requests go one at a time and stay under 64K tokens with the answer. If it does not answer `/v1/models` within 5 s, or fails during a run, the usual model directs and the log says so. Everything that looks at pictures stays on `BOOKCASTER_LLM_URL`. |
| `BOOKCASTER_FISH_URL` | `http://127.0.0.1:5014/v1/audio/speech` | The voice adapter. |
| `BOOKCASTER_ACE_URL` | `http://127.0.0.1:8001` | The music server. |
| `BOOKCASTER_PACE` | `1.25` | Default listening speed. |
| `BOOKCASTER_EXCLUDE_VOICES` | `ears_` | Voice-name prefixes left out of casting, comma-separated. |
| `BOOKCASTER_VIDEO_CODEC`, `BOOKCASTER_VIDEO_BITRATE` | `libopenh264`, `2500k` | Video encoding. |
| `BOOKCASTER_REVIEW` | `agent` | Review cards for action takes: `off`, `agent` or `user`. |
| `BOOKCASTER_SFX_PYTHON`, `BOOKCASTER_WHISPER_PYTHON` | reference-machine paths | Interpreters for the sound-effect model and Whisper. |

`tools/fish_stack.sh` has its own variables for venvs and GPU pins, listed in its header.
`tts-reader` uses `TTS_READER_MODELS_DIR` for its Piper voice cache.

## The reference machine

Everything runs on one desktop. No cloud GPU is used.

| Part | What it is | What runs on it |
|------|------------|-----------------|
| CPU and memory | AMD Ryzen AI Max+ 395 (Strix Halo), 16 cores, about 123 GiB of usable RAM | The job itself, ffmpeg, assembly |
| Integrated GPU | Radeon 8060S. It uses system RAM as its memory; the kernel's limit for that is raised to about 124 GiB | The language model (about 90 GiB, pinned), the vision judge, keyframes for quiet shots |
| Two cards | Radeon RX 7900 XTX, 24 GB each, each on a PCIe 4.0 x4 link | Voices on one and music on the other while recording. LoRA training, keyframes and LTX while filming |
| Software | Fedora 44, PyTorch 2.11 on ROCm 7 nightly builds | |

### How the work is spread

Filming is the slow part, so the aim is that no device waits for another.

- The language model plans on the integrated GPU while both cards train the character LoRAs.
- LTX's transformer is split evenly over the two cards (24 blocks each), with three clips in
  flight. Each card does one piece of work at a time, and finished clips are decoded in pairs,
  one on each card.
- For prompt encoding, the text encoder runs on one card. The connector on the other card embeds
  each batch while the encoder runs the next.
- The cards draw keyframes and the integrated GPU judges each one as it lands. While the cards
  render the main shots, the integrated GPU draws the keyframes for the quiet shots.
- The director is one running conversation per chapter, so the language model reads only the new
  turn each time.

### What was tuned

Each figure was measured on this machine against the version before it.

| Change | Effect |
|--------|--------|
| LTX weights cast to fp8 ahead of time and read from the internal NVMe | Model ready in 18.7 s instead of 101.9 s |
| All guidance passes of a step in one batched call | Action clips: 16-20% less card time |
| Guidance on the first 60% of steps only, for talking shots | 13-17% less card time; the lip sync score stayed within 0.15 |
| The character LoRA folded into the weight as it is upcast | Quiet clips: 7.6% less card time |
| Paired decode, the even split, one job at a time per card | 7 talking clips: 463 s to 387 s |
| A Triton kernel for the video decoder's 3x3x3 convolution | A 177-frame decode: 21.0 s to 9.5 s, with half the peak memory |
| Three clips in flight under a full lock on the first card | 13% less wall time than two clips; 0 bad clips in 9 |
| Hand-written fused kernels in place of `torch.compile` | 446 s to 372 s on the same clips, and no 50-70 s of tracing at each start |
| Prompt encoding: one model load, real tokens only, sorted batches, the connector on the other card | A chapter's 221 prompts: about 331 s to 45 s |
| LoRA training under bf16 autocast with fused AdamW | 1.52 s to 1.33 s a step |
| The integrated GPU judges a LoRA's pictures while a card draws them | Judging ends 34 s after drawing instead of 4.5 min |
| Quiet-shot keyframes drawn on the integrated GPU during the render | 6.6% less time from keyframes to the end |
| The integrated GPU's host threads kept on the first group of CPU cores | The chip runs at its heat limit, so where those threads run sets its clock: 19.5 against 11.9 TFLOPS |

### Tried and not kept

- **`torch.compile` for LTX.** It beat plain eager code, but it traced for 50-70 s at every
  start. The fused kernels are faster still.
- **MIOpen on the cards.** Each new tensor shape cost about 10 minutes of tuning. It is off, and
  convolutions go through the project's own kernels or run in tiles.
- **fp8 weights in Qwen-Image.** They gave NaNs, so its stored weights are int8.
- **Parallel requests to the language model.** They gave no gain with the model in use.
- **hipBLASLt for prompt encoding.** It saved 6-8 s and changed the embeddings by about 0.5%.

## Tests

```bash
tools/tests/run_suite.sh          # the fast suite, CPU only
tools/tests/run_suite.sh full     # every test except the manual harnesses
```

The suite expects the project venv at `~/tts_reader/.venv`.

## License

MIT for the code in this repository. The models it runs have their own licences.

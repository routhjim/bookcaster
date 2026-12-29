"""The shot-list flow (10-23 night, user: "do it"): what the dragon-fight and forge probes showed works, nothing else.

    narration -> SHOTS (the director, Strata: 2-5 s each, ONE physical action, one character where it can be)
              -> one opening picture per shot (Qwen-Image: the place's hero image + the people's LoRAs + their looks;
                 no pose or depth control - the 3D staging fought the video model and fused the bodies)
              -> LTX: action = two-stage (dev DiT + CFG/STG + negative prompt; the distilled model melted the dragon)
                 in TWO takes, quiet = distilled, talk = A2Vid; every batch pipelined over both XTXs (--pp, 2 lanes)
              -> the takes judged (melted / merged bodies, fire from hands), the better kept (a tie keeps the first)
              -> assembled to the narration (each moment's time split over its shots), clangs where the picture lands

    bookcaster video <book> --flow shots [--from m:ss --to m:ss] [--keys-only]

Research behind it (10-23): the opening frame carries a shot's consistency (arXiv 2512.16954: 7.99 -> 0.55 without
it), one exchange per ~5 s clip, extra actions creep in after ~2.8 s, one LoRA per frame (a second character picks up
the first one's features), fights covered as intent / action / reaction shots.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mannequin_flow as MF
import take_checks as TC      # noqa: E402 - drift, seams and people over a take (mechanics; no model)
import registry as RG          # noqa: E402 - the shared pieces: paths, looks, LoRAs, heroes, judge, mux

W, H = MF.W, MF.H
FPS = 24
SHOT_MIN, SHOT_MAX = 2.0, 5.0
# action shots: one take; a second (seed RETAKE) only for a take the judge faults, the better kept (10-24 user: the
# second take changed 4 of 47 shots for ~45 min of both cards; take 1 was faulted in 8 of 47)
TAKES = (42,)
RETAKE = 1042
QUIET_SEED = 7                      # a quiet shot's first take (its retake: RETAKE)
# 10-30 user: "narrow the prompt and redo the shot until we get rid of the dupes" - a take with more people than its
# shot (a second Holmes walking in) is taken again on the loaded model with the HELD prompt (the people only hold
# still), a new seed each time, up to DUPE_TAKES more; the take with the fewest faults is kept
DUPE_TAKES = 3
# 10-30 user ("re-roll the seed and keep the take with the best SyncNet" - "yeah we should do that"): a one-piece talk
# shot under TALK_SYNC_BAR is rendered again with a new seed (queued on the loaded model as it lands), up to TALK_TAKES
# takes in all; the best-scoring take is kept. (Holmes, voice lifted: 001659 scored 1.0 on one seed, 6.7 on the next)
# 11-02 (user: "that seems like an oversight on the retakes"): a long line rendered in chained pieces is scored by its
# WORST piece and retaken whole (each piece starts on the last frame of the one before). Acts 3: two of three pieced
# lines read 6.6 and 9.4 joined while a piece read 1.2 and another was noise with no face; neither was taken again.
TALK_SYNC_BAR = 5.0
TALK_TAKES = 3
_MORE_LOCK = threading.Lock()           # the take judge and the lip-sync checker both append to the runner's queue
HELD = "{who} {verb} still in place, with small natural movements: breathing, a blink, a slight turn of the head."
PP_POOL = True                      # activations between the cards through reused pinned buffers (runner --pp-pool)
DECODE_B = True                     # quiet clips decode on card 65 (runner --decode-b); on once its A/B test passes
# 10-28 talk A/B (the 15 s window, SyncNet + the user's eye): 8 s pieces + 20 steps + STG off = 44% less GPU time
# and lip sync 4.9 -> 9.0 on a 6.5 s close-up ("the close up is much better"); the long piece pushed the camera in on a
# two-shot until its last frame was lightly pinned (a 0.3 end lock: framing held; E27 below drops it)
TALK_PIECE_MIN = 73                 # no talk piece under ~3 s (talk_pieces)
TALK_PIECE_COST = 0.8               # what one more piece costs against a cut mid-word (~1.1) (talk_pieces)
TALK_PIECE = 193                    # talk lines in <= 8 s pieces, chained (10-24: 97; 10-28 A/B: 193)
TALK_STEPS = 20                     # stage-1 steps for talk (30 before; no measured lip-sync loss)
TALK_GUIDER = {"stg_scale": 0.0, "modality_scale": 1.0}   # STG off (as LTX's own HQ preset); 10-29: the audio-video
# guidance pass off too - LTX 2.5 users found it "unusable at every strength" (HF LTX-2.5 discussion 44); measured:
# equal or better on every line (Holmes 2203 6.4/0.8 -> 6.0/7.3) and one forward pass a step fewer
# 10-29 lip-sync hunt (SyncNet, calibrated 8/8 on the user's eye at a bar of ~5): a CLOSE-UP's key pinned at 0.8 and
# copied into its last frame froze the mouth in the key's pose ("ventriloquist") - Helen's 4785 passed 1 of 6 seeds;
# with no end lock and the key at 0.5, 4 of 4 (7.0-7.8), the framing held. E27 (11-08): shots with others in them
# kept the 0.8 key and the 0.3 end lock (10-28, for a push-in on 8 s two-shots, before the 10-29 hunt); on the 11-08
# runs they passed SyncNet's first take 6 of 31 (close-ups 6 of 9), their mouths weak or near still in the failing
# takes, face size alike in passing and failing ones: every talk shot now has the close-up's settings
TALK_KEY = 0.5
# Holmes's voice drove almost no mouth (envelope swing 17.8 dB vs ~23, few dips between syllables): LTX hears a
# cleaned copy - low-passed at 3.8 kHz and expanded so the gaps between syllables drop - while the clip keeps the
# real voice (audio_mux). Farintosh: 1.1/0.5 -> 7.9/7.8 and 8.0/8.0 (two runs); good lines unchanged
TALK_DRIVE_AF = ("lowpass=f=3800,lowpass=f=3800,compand=attacks=0.003:decays=0.04:"
                 "points=-90/-90|-42/-62|-30/-34|-18/-18|0/-1:soft-knee=4")
# 10-30: Holmes still failed (close-ups 1/8 at SyncNet 5, two-shots worse) - not his amused tone (a plain re-say failed
# too) but the voice itself: a deep man (pitch ~88 Hz) moves LTX's mouth little. Raising what LTX hears 3 semitones
# (formants kept) with the treble down 6 dB took his four worst lines from 2.8 to 7.8 mean, 8 of 8 seeds passing.
# A speaker whose pitch is under TALK_SHIFT_BELOW is lifted to TALK_SHIFT_TO; everyone else is left alone. LTX input
# only: the clip keeps the real voice
TALK_SHIFT_BELOW = 100.0
TALK_SHIFT_TO = 106.0
TALK_SHIFT_MAX = 1.25
TALK_SHIFT_TREBLE = "highshelf=f=2000:g=-6"
# 10-26 user ("Peter's sermon just gets further and further out ... the last frame from one 3s clip should be the
# starting frame for the next"): each piece starts ON the previous piece's last frame (lossless, from the render, not
# the mp4) and the stitch hands over there with no crossfade; was a 12-frame overlap = 0.5 s of two blended mouths at
# every seam and an mp4 round trip per piece (sharpness 1.4-5x and drift from the key growing piece after piece)
TALK_CHAIN_OVERLAP = 1
QUIET_DLORA = 1.0                   # quiet: the distilled LoRA stands in for the whole distilled model
TALK_PRE = 12                       # frames of silence before a line (0.5 s): the mouth is live at the first word
KEY_SEEDS, MORE_SEEDS = (7, 11), (13, 17, 23)
STEPS = int(os.environ.get("SHOTS_STEPS", "20"))      # two-stage stage-1 steps (10-23 test: 20 = 30 by eye)
GUIDER = json.loads(os.environ.get("SHOTS_GUIDER", "{\"modality_scale\": 1.0}"))   # the audio-video pass off (we keep our own sound): 105 -> 64 s a 3 s clip with 2 in flight, same picture by eye (10-23)
JUDGE_BATCH = 60                    # pictures per vision-judge call (each call has a 15 min limit)
# 10-27 user: "try out thinking on medium" (every director ask had thinking off). Measured on the Speckled Band: on
# the shots, 5-6x the time for richer pictures but the same scene mistakes -> off; on for the one scene breakdown
DIRECT_EFFORT = os.environ.get("BOOKCASTER_DIRECT_EFFORT", "")
# the director tried another way BESIDE the book's own plan (bookcaster direct-beside; the user, 12-08: "making the
# shot director persist through all shots in the scene"): its shots go to a folder of their own (shots_as_<name>),
# nothing of the book's plan, its LoRAs, drawings or staging is read back or written
SHOTS_AS = re.sub(r"[^a-z0-9_]", "", os.environ.get("BOOKCASTER_SHOTS_AS", "").lower())
# how much of a director's answer may be thinking, on top of the answer's own room (the user, 12-09: "I think you
# should increase those": 12,000 before, and the answer's room half of what it is now; a request that ran out was
# cut off unseen and asked again). BOOKCASTER_DIRECT_THINK_TOKENS sets it.
# how freely the director writes (the user, 12-09: "0.7"; 0.3 before, at which a passage asked again came back
# nearly word for word and one framing was used shot after shot). BOOKCASTER_DIRECT_TEMP sets it.
DIRECT_TEMP = float(os.environ.get("BOOKCASTER_DIRECT_TEMP", "") or 0.7)
THINK_TOKENS = int(os.environ.get("BOOKCASTER_DIRECT_THINK_TOKENS", "") or 32000)
SCENE_PLAN = os.environ.get("BOOKCASTER_DIRECT_SCENE_PLAN", "") == "1"     # a book's scene planned whole first
WHOLE_SCENE = os.environ.get("BOOKCASTER_DIRECT_WHOLE_SCENE", "") == "1"   # the scene's whole conversation kept
BREAKDOWN_EFFORT = os.environ.get("BOOKCASTER_BREAKDOWN_EFFORT", "medium")
DIRECT_WORKERS = 3                  # director requests in flight (Strata serves them in its slots)

# 10-27 user ("the whole point of the director is to break up the story into individual shots... it needs more context
# right?"): the director was asked one 5 s moment at a time with only the sentences STARTING in it - 10 of the Speckled
# Band's first 19 moments had none and got a stale camera note instead ("Watson blinks up at Holmes": he lay down
# again; "Roylott walks across the lawn of Stoke Moran" while Holmes sat in Baker Street), the 67 s opening asked for 14
# shots at once and came back empty three times (one frozen title card). Now it gets a whole PASSAGE (the narration
# between two spoken lines, <= PASSAGE_MAX s), every sentence timed and tagged with who says it, the story just before
# and after, where the people really are, and the last shot before it; it splits the passage into shots itself.
# 10-27 user ("couldn't the director just run over the entire passage ... all at once"): the director is ONE running
# conversation through the chapter - these rules once, then a turn per passage with the answer kept - so it sees its own
# earlier shots in full (not an 80-word state) and Strata reads only the new turn (the prefix is cached). One giant ask
# was the frozen-title-card failure; a turn per passage keeps retries and the cache per passage.
SHOT_RULES = """You direct a film of a book. You get the story one PASSAGE at a time, in order, narration and spoken lines
together, every line timed. YOU break each passage into the film's SHOTS: where each cut falls, what each shot shows,
who is in it. Each shot starts from ONE painted picture of its opening and a video model animates it from your ACTION
words alone, so every shot must be simple, physical and unambiguous. Your shots for the earlier passages are above;
carry the film on from them. Every passage belongs to one SCENE of the chapter's scene list: its shots are at
that scene's place, or at a place the scene may cut to.

Rules:
- Cover the whole passage in order with about the number of shots it asks for. Give each shot its "start" (seconds
  from the passage's start): the first starts at 0.0, each later one after the one before, the last before the
  passage's end. A shot starting at second X shows what the narration is telling at second X.
- Every SPOKEN line is covered by "talk" shots of the one who says it: their lips are synced to the voice. Nobody
  speaks in any other shot. A talk shot starts when its line starts and runs to the line's end, however long: never
  cut away from the speaker in the middle of their line. Give "speaker", "listener" (the one spoken to, or "")
  and "framing". THE ONE SPOKEN TO IS IN THE PICTURE, looking at the speaker: a line said to someone is never the
  speaker alone, however far apart they are. "two" (both in the picture, waist up: the first line between two who are
  near each other in the scene's BLOCKING), "over-the-shoulder" (the speaker seen past the listener's shoulder: a reply
  in a running exchange, or two who are apart in the BLOCKING, one at the desk and one in the armchair), "group"
  (everyone in the scene in the picture, in the blocking's order: a line to someone other than the one they have been
  talking with, or an exchange of three or more), or "close" (the speaker alone: only a line said to nobody, or a
  reply straight after a shot that showed the listener). Keep the BLOCKING: nobody appears in a place someone else
  stood in, and everyone stays on their side. A talk shot is always where the speaker really is,
  never in a place someone describes. No picture or action words.
- Every other shot is 2 to 5 seconds long. Show what the passage says is HAPPENING to the people in it: who does what,
  where, how they react. When it describes a person (their face, clothes, manner), show that person in the moment. Each
  shot shows ONE physical action (one move, one gesture, one exchange) or a quiet held moment, played through to its
  result: about one beat for every 2 seconds of the shot. When the passage tells more than the shot's time holds,
  SIMPLIFY the action to fit, never cut it into slivers: keep the one or two moves that tell it and leave the rest out
  ("he turned to his desk and, unlocking it, drew out a small case-book" in 4 s: he turns to the desk and lifts a small
  book from its open drawer). One continuous move per shot, the video model plays it as one take. A shot may show a thing alone (a clock, a letter, a door) when the passage looks at it.
- SCREEN DIRECTION: the opening picture is the moment BEFORE the action, so a turn starts facing the old way (he turns
  from Helen to the desk: in the opening picture he still faces Helen). Every turn, walk or reach names the side of the
  picture it goes toward, and "setting" puts that thing on that side ("turns to his right, toward the desk on the right
  of the picture"; setting: "the desk on the right of the picture").
- THE ROOM AS DRAWN: where the bed, desk, fireplace and window are is the room's own ("As every picture of it is
  drawn"); say sides and spots that fit it, never move them. Someone writing or reading AT a desk or table sits in
  the chair BEHIND it, facing the viewer across it, the desk between them and the camera: "at" says "behind the
  desk". Someone in bed stays in the bed: waking, he sits up in it.
- THE NARRATION FIRST: whatever the passage says about where someone is or how they are (sitting, lying, holding,
  wearing; "he had been leaning back in his chair" too) is how the picture shows them, whatever earlier shots had.
- CONTINUITY: the first shot of a passage continues from the last shot before: the same people in the same places,
  clothes and postures, unless the passage changes them. Nobody lies down, sits or stands up again unless the passage
  says so.
- Show the characters TOGETHER. When two are here, most shots have both in the picture, one on each side, each turned
  toward the other. When three or more are here, open with a WIDE shot of them (up to {maxp}), where each stands and
  which way each faces; then the two or three who act or speak, and close reactions. A wide shot holds up to {maxp}; a
  medium or close shot at most {closemax}. One person alone only for a close reaction or a detail.
- ONE GROUP: the people of a shot stand or sit TOGETHER in one part of the place, within a few steps of each other
  and at about the same distance from the camera, so one view holds them all: their "at" names the same spot or
  things right beside each other, never one in the foreground and another at the back wall or the far side. Someone
  who is elsewhere in the place is not in that shot's "people".
- WHEN: nothing of an event (an arrival, a light, a sound, a change) is in any shot before the second its sentence
  starts.
- "place": where the shot is, one of the passage's places. "framing": "wide", "medium" or "close".
- "people": everyone in the OPENING picture, left to right, only from the passage's names (someone the passage puts
  in the place who is not among its names is left out of "people": no named person ever stands in for them, and
  nobody is shown in a place the passage gives to someone else), each with "name", "side"
  ("left", "centre" or "right"), "pose" (standing, sitting, lying, kneeling or crouching: as the passage says, someone
  leaning back in a chair is sitting), "at" (where on the set: "in the armchair by the fire", "at the writing desk",
  "in bed"; where the passage itself says where someone is, "at" is that place in the passage's own words, and two
  people the passage puts in different parts of the place are never given the same one), "facing" (toward whom or
  what) and "holds" (what is in their hands in THIS shot, or ""). [] for a thing alone.
- EMPTY HANDS: most people in most shots hold nothing. A thing is in a hand only while its holder is using it or
  would naturally keep hold of it, or where the passage itself says they hold it.
- WHERE EACH THING IS, YOUR DECISION: where the passage says a thing is taken up, put down, put away or handed
  over, that stands. Mostly it does not say, and then you direct every thing that is ever in a hand, from the shot
  it first shows in to the last. Before each shot ask of each such thing, from what its holder does now and where
  the story has come to: is it still in that hand, has it been put down, or has it been put away? Decide as a
  director watching the whole film would. It stays in the hand while the person is still using it or would
  naturally keep hold of it (what they play while they play, what lights their way while they walk), in every shot
  they are in through that stretch, the talk shots too: never in a hand in one shot, gone in the next and back in
  the third. It has left the hand before that hand does something else (claps, hauls, embraces, takes another
  thing, reaches out to someone), and once it has done what it was for: nobody stands through a whole scene with
  the same cup raised. Put AWAY (into a pocket, under a coat, off to where the picture does not reach) it is gone,
  from "holds" and from every "setting", until a shot opens with it in a hand again. Put DOWN it stands at one
  named fixed thing of the place and stays exactly there: every later shot whose picture takes in that spot names
  it there in "setting", and no shot shows it anywhere else. It is never in a hand and put down at once, never in
  two places, and changes hands only in a shot whose action hands it over, both people in the picture. Where the
  putting down or taking up is worth seeing, make it the shot's action, the thing in "holds" as the shot opens
  (or, to take it up, named in "setting" where it was put down); otherwise it happens between shots, unseen.
- "setting": one sentence for the rest of the OPENING picture: the things and light the shot needs, every object the
  action will use, set up for the action's first moment (his hand already at the drawer; a thing the action takes out
  is in sight or in an open drawer). Never a person's position or posture here (they are in "people"), nothing in mid-action, never
  writing, a title or a caption: the video model can't draw letters.
- "action": what moves in the shot, in order, plain physical verbs, played through. Every effect names its source. A
  change over time is written as visible steps. Where a hand uses a thing, say which. Call each person by their NAME (the film
  turns each name into how they look and where they are in the picture), never "the man", "she" or "the other one"
  when more than one person is in the shot. No magic words (magic, enchanted, spell), no camera directions, no
  written words or titles. At most 50 words.
- "pose_end": each person's pose at the shot's END, one word each. A pose carries over from the end of the shot before and changes
  only in a shot whose action changes it (he is pulled to his feet: "pose" sitting, "pose_end" standing). Someone the
  narration says cannot stand or walk stays sitting or lying in every shot until the narration changes that.
- "kind": "talk" (above), "action" when someone DOES something the passage tells: a hand reaches for or touches
  someone or something, a thing is picked up, bent, thrown, opened or turned, someone leans, rises, sits down, walks,
  runs, strikes or falls; "quiet" only when nobody does more than breathe, look, listen or shift a little. An action's
  opening picture has the people where it can start: in "people", one who touches another is "at" arm's reach of them.
- ACTION SHOTS also give "moment": one sentence, the picture at the instant the action BEGINS, the movement already
  under way - not the calm before it: the moving part already in motion toward what it reaches, the thing it changes
  starting to change, the one it reaches already reacting. Name each
  one; say what a hand holds where the action uses it, and where any fire, light or blow comes from; someone sitting or lying stays so. Frame an
  action "medium" or "close", "wide" only to show where everyone is.
- HANDS ON A THING: when hands change a thing (bend, break, open, pour, write, strike metal, take a pulse), its
  shot is "close" on the hands and the thing as the change starts; the next shot, wider, shows what it did (the bent
  poker in his hand, the open box).
- "state_end": how things stand at the END of the passage: where every thing that was ever in a hand now is (in whose hand, put down where, or put away), each one's posture and where they
  are, and any visible change to the place (a lamp lit, a door open, a letter on the table). Not their clothes: the
  wardrobe keeps those. Plain words, at most 80.
Reply to each passage with JSON only: {{"state_end": "...", "shots": [{{"start": 0.0, "kind": "quiet", "place": "...", "framing": "...", "people": [{{"name": "...", "side": "left", "pose": "sitting", "at": "...", "facing": "...", "holds": ""}}], "setting": "...", "action": "...", "pose_end": {{"<name>": "sitting"}}}}, {{"start": 2.9, "kind": "action", "place": "...", "framing": "close", "people": [...], "setting": "...", "moment": "...", "action": "...", "pose_end": {{...}}}}, {{"start": 4.2, "kind": "talk", "speaker": "...", "listener": "...", "framing": "two"}}]}}"""
PASSAGE_ASK = """{scene}
The story just before: {before}
THE PASSAGE ({sec:.1f} seconds). Each line: [seconds from the passage's start] who: the words. Spoken lines say
"SAYS ALOUD" with their start and end.
{text}
Right after it (only so you know where the story goes: none of it is in this passage's shots): {after}

{narrator}Where the people are now: {home}. Its fixed things (keep each where it stands): {room}
{told}Who may appear: {people}
As things stand when this passage starts (carry them on; change only what the passage changes): {now}
The last shot before this passage: {prev}
About {nmin} to {nmax} shots. Places: {places}. Names: {names}.
{extra}{fix}"""
# the rules for what only some passages have, given only when the passage has it (10-27: forge, dragon and
# tongues-of-fire rules were a third of every Speckled Band prompt)
# 11-08 song mode (tts_reader/song.py): a song made into a music video. The lyric lines are the passage's lines, each
# with its section; the song's recording is the whole sound. Only general rules here (what is shown and when to cut
# is the director's judgment); the talk machinery is the flow's own, driven by the song's vocal stem.
SONG_RULES = """
THIS FILM IS A MUSIC VIDEO of a song, and these rules come before the ones above wherever they differ. Each passage
is a stretch of the song: its lyric lines, each timed and marked with its SECTION of the song, and the music between
them. The song's own recording is the whole sound of the film; nobody speaks.
- Only {singer}'s singing is lip-synced. A "talk" shot is {singer} singing a line, the lips synced to the voice,
  framed as a talk shot above (the others around {singer} are the ones sung to). Give talk shots to the lines where
  seeing the singer matters most, never to every line: every other line plays over the other shots. A talk shot
  starts when its line starts and runs to the line's end. Two talk shots never run back to back (another shot is
  between them), and the talk shots of a passage together take at most half of it.
- A talk shot here ALSO gives "people" and "setting", as the other shots do: where {singer} is in that shot, in what
  posture, and who is with them. Across the song the talk shots differ from one another: {singer} in
  different spots of the place, with different people, in different framings; never the same picture twice running.
- Between the talk shots, cut to the others: singing along with the song in the choruses, or reacting to it.
{beat}- A line marked ALL SING is sung by many voices together. Its talk shot is framed "group": {singer} with the others
  of the scene and the crowd in the picture, everyone singing together. A line marked SINGS is {singer} alone.
- The other shots show the song's world: the people and things the lyrics sing of, doing what the lyrics say, and
  the people around the singer in the place where the song is set. The words of a line are shown while it is sung.
- Cut with the music: shots change at the start of a line or in the music between lines, and a new section of the
  song brings a new view. A stretch with no singing shows the place and its people.
- A section heard again is never the same shots again: other angles, other people, the story moved on.
- No two shots of the whole song show the same thing: every shot's action says something no shot before it said.
  The singer is one of the people there, not the only one: in every passage at least one shot is another person
  of the scene alone, doing what the story gives THEM to do, and over the song each of the
  scene's people gets shots of their own.
- People move as the song goes on: at a new section say where each one is now (another spot of the place, nearer
  another person, at another thing), so the same person is not in the same spot from the first line to the last.
- ONLY WHAT THE PICTURE HOLDS: the film plays every shot forward from its opening picture and can move only what
  that picture shows; whatever else an action names, the film makes up on the spot, in any shape and any clothes.
  So an action is done by the people in "people", with what is already in their hands in "holds" and the fixed
  things of the place they stand at, and by nothing and nobody else: nobody arrives, walks in or gathers round,
  and nothing is brought out, unwrapped, uncovered or picked up that the opening picture does not already show in
  a hand. A thing a hand will use is in that hand, in "holds", when the shot opens. The unnamed people around them
  stay where they stand and are never what the action is about: at most they sway, clap or sing where they are.
  Nor does an action set the place itself moving: no tide rolling in, no wave over the rail, no snow beginning to
  fall, no sail filling, nothing passing by on either side as someone walks; the film draws each such thing into
  the picture where it was not. The sea, the weather and the light are as the opening picture has them.
  The place holds its fixed things and nothing more: its tables, benches and shelves are bare, nothing lies or
  stands on them waiting to be used, and "setting" names no thing for an action to take up (the rule above that
  sets every object the action will use into "setting" does not hold in a song: here such a thing is in "holds"
  or it is not in the shot). The one thing that ever lies on them is a thing someone held in an earlier shot and
  put down there (WHERE EACH THING IS, below). Every action is read against its opening picture before the film is made, and one
  that needs what the picture does not show comes back to be written again.
- FEW THINGS, WITH JUDGEMENT: over the whole song only the few things the lyrics themselves name or the story turns
  on are ever in a hand, each of them one person's own; never a new thing for a new shot, and never a thing only
  because a hand is free. Most of what people do in a song they do with empty hands: a look, a turn of the head, a
  step toward someone in the picture, a hand on a shoulder, an embrace, a nod, clapping, swaying, singing.
- WHERE EACH THING IS (above) is wholly yours in a song: there is no narrator to say that something was put down,
  so every thing that is ever in a hand is directed by you from its first shot to the song's last, and nobody
  stands through three verses with the same thing raised.
"""
# (a song's breakdown only, so no book's cached breakdown is asked again: 11-08, the cabin was "Ship Deck (inside)")
SIDES_RULE = (" A new place's \"(inside)\" or \"(outside)\" only ever means the inside or the outside of the SAME "
              "building; a different room or space, inside or under a known place, is a new place with a name of its "
              "own.")
# 11-08 clap A/B (loop_state/scratch/song/clap_ab, 2 seeds): driving a clap shot's A2Vid with the percussion stem did
# not beat the vocal-driven one (beat-comb |r| 0.48 / 0.33 against 0.16 / 0.38; no impact detected in any clip), so
# it is OFF: plain clap shots. BOOKCASTER_BEAT_DRIVE=1 turns on the director's "beat" field and its percussion route
BEAT_DRIVE = os.environ.get("BOOKCASTER_BEAT_DRIVE", "0") == "1"
SONG_BEAT = ('- A shot whose people clap, stomp or dance to the music gives "beat": true; its movement then follows '
             "the song's\n  own beat.\n")
SONG_BREAKDOWN = ("This chapter is a SONG being made into a music video: every line is sung by {singer} (marked with its "
                  "section of the song), and the lines marked (music) have no singing. A scene is where the video is "
                  "set and who is there; a scene may run over several sections of the song.")


def song_of(book: Path) -> dict | None:
    """Song mode (tts_reader/song.py): the song's facts (song.json: the lossless audio, sections, the lead singer),
    or None for a book."""
    p = Path(book) / "song.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def section_starts(tl: list) -> list:
    """The section starts of a song's timeline (the first entry of each new section), its first one left out."""
    out = []
    for a, b in zip(tl, tl[1:]):
        if b.get("kind") == "quote" and b.get("section") and b.get("section") != a.get("section"):
            out.append(float(b["t"]))
    return out


RULE_TOLD = ("Other places in this passage: {others}. While someone TELLS of another time or place (recounting what "
             "happened, a memory), the shots show what they tell, there, with only the people the words describe, and "
             "the teller's voice plays over them: the teller's lines of the telling get NO talk shot, except the first "
             "line of the telling, its last, and any line said to the listeners about now - those are talk shots of the "
             "teller where the people are now. A line one of the people inside the telling says to another is a talk "
             "shot there. When the people of the story really go there, they are there.\n")
# 10-27 audit: only rules any book can need, each given only when its passage has it (the passing-effect rule made a
# lit hearth a fault; the making rule fired on "made a remark"; both were one story's band-aids)
RULE_EXTRA = [
    (re.compile(r"\bas if\b|\blike an? \w+|\btongues? of\b|\bin tongues\b", re.I),
     "- Figurative words are drawn as what a viewer would literally see, never the figure of speech: no body part an\n"
     "  idiom names, no wide-open mouths or working jaws for speech.\n"),
    (re.compile(r"\b(fight\w*|fought|sword\w*|attack\w*|lunge\w*|slash\w*|stab\w*|spear\w*|axe|arrows?|kill\w*|"
                r"slain|duel\w*|grappl\w*|wrestl\w*)\b", re.I),
     "- A fight is covered as intent (wide: both fighters, the attacker coils, the other sees the opening), action (both\n"
     "  in the picture: the one blow or move and the one it reaches), reaction (close: the one hit, or a witness). A\n"
     "  fighter's picture has a READY stance, weapon raised toward the opponent; someone knocked down but alive is on the\n"
     "  ground propped on an elbow, eyes open; someone dead lies flat, eyes closed.\n"),
]
RULE_CROWD = ("- \"crowd\": true when the scene's crowd ({crowd}) is in the picture, in the background, small and still; "
              "else false.\n")
WRITTEN = re.compile(r"\b(title card|titles?|typography|lettering|letters? reading|text reading|reads? ['\"]|written words?|"
                     r"inscription|caption)\b", re.I)          # 10-27: the title card came out "Foeckled Band"
# 10-27: "camera pushes in" got past the rules
CAMERA = re.compile(r"\b(camera|zoom\w*|dolly|close-?up|push(?:es|ing)? in|pull(?:s|ing)? back to)\b", re.I)
# 11-11: the fixed state of the room the supplied keys were staged in (supplied_keys(facts=)): its light, what is lit
# and each large piece with its look and place, one fact a line. "" = none (every flow run): the prompts as before.
SCENE_FACTS = ""
# 11-12 review: CAMERA above is the director's rule check (any camera word); as the test for "the director asked for a
# camera move" it also matched a close-up of hands, "the camera holds on her face", a drawer pushed in and a person
# pulling back to look, and dropped the hold sentence there. A move is the camera doing it, or a move's own term.
CAMERA_MOVE = re.compile(
    r"\bcamera\s+(?:(?:slowly|quickly|gently|steadily|then)\s+)*"
    r"(?:pan|tilt|zoom|doll|track|follow|mov|push|pull|crane|orbit|circl|sweep|ris|descend|swing|drift|glid|whip)\w*"
    r"|\b(?:zoom|doll(?:y|ies))\w*\s+(?:in|out|back|forward|toward|towards)\b"
    r"|\b(?:pan|tilt|tracking|crane|dolly|zoom)\s+shot\b|\bwhip[- ]pan\b", re.I)
HOLD_CAMERA = False     # the camera sentence alone, without facts (supplied_keys(hold=True))
KEY_PEOPLE: dict = {}    # shot id -> how many people its supplied key shows (supplied_keys(key_people=True))
KEY_BOXES: dict = {}     # shot id -> {cast name: [left, top, right, bottom] (0-1)} where its key's facts give boxes
KEY_BOX_PAD = 0.08       # a speaker's key box widened by this much of the picture each side for the lip-sync zone
NO_STATUS = False        # a supplied-keys run under a work root leaves the book's job status line alone
QUIET_SEEDS: tuple = ()  # a quiet shot's takes' seeds when given (supplied_keys(quiet_seeds=)); () = QUIET_SEED alone


# 11-15: with the hold sentence closing the words, 41 of 57 quiet clips of one cut still reframed (take_checks: the
# background scaled 10-53%). HOLD_FIRST says it as the talk clips do, first and without the list of moves not to
# make; off until measured on the same clips.
HOLD_FIRST = os.environ.get("BOOKCASTER_HOLD_FIRST", "off") == "on"


GIVEN_WORDS: dict = {}   # shot id -> the lines its clips are made of, given by the user and used as they are (supplied_keys(words=...))
NO_KEY: set = set()      # shots whose given words are rendered from the words alone, no start picture
KEY_NAMES: dict = {}     # shot id -> {a person's description: its plain form} (supplied_keys: the key carries the look)
NO_ARTICLE = {"armour", "armor", "mail", "plate", "leather", "rags", "furs", "fur", "silk", "wool", "linen", "clothes",
              "clothing", "black", "white", "red", "blue", "green", "grey", "gray", "brown"}


def plain_name(d: str) -> str:
    """A person's description for the video model at its plainest: who they are and the one garment's own name ("the
    man in the dull unpolished star-iron armour" -> "the man in armour"). The key picture carries the rest. (11-21
    user: the words should just say the dragon and the man in armour; extra words make the clip worse.)"""
    m = re.match(r"(?i)^(the \w+) in (?:the |a |an )?(.+)$", d.strip())
    if not m:
        return d
    cl = re.split(r"(?i),|\s+(?:stained|covered|with|and|of|over|under|at|on)\b", m[2], 1)[0].split()
    if not cl:
        return m[1]
    head = cl[-1]
    return f"{m[1]} in {head}" if head.lower() in NO_ARTICLE or (head.lower().endswith("s") and not head.lower().endswith("ss")) else f"{m[1]} in the {head}"


def key_names(R_, cx, s: dict) -> dict:
    """{description: plain form} for everyone a shot's words may describe (the cast, in their clothes then and their
    look's own), longest first. People of the shot whose plain forms would be the same keep their own descriptions."""
    people = R_.people()
    try:
        dress = MF._dress(cx.book, cx.stem, str(s.get("id") or "").rsplit("_s", 1)[0], people)
    except Exception:                                   # noqa: BLE001 - no wardrobe: the looks' own clothes
        dress = {}
    by = {}
    for w in people:
        for d in {describe(R_, w, dress), describe(R_, w), describe(R_, w, _shot_dress(cx, s))}:
            if d and d != "the figure":
                by.setdefault(d, set()).add(w)
    here = set(s.get("who") or [])
    seen = {}
    for d, ws in by.items():
        if ws & here:
            seen.setdefault(plain_name(d).lower(), set()).update(ws & here)
    out = {d: plain_name(d) for d in by}
    return {d: v for d, v in sorted(out.items(), key=lambda x: -len(x[0]))
            if v != d and len(seen.get(v.lower(), ())) < 2}


def plain_words(prompt: str, s: dict) -> str:
    for d, v in (KEY_NAMES.get(str(s.get("id") or "")) or {}).items():
        prompt = re.sub(re.escape(d) + r"(?![\w-])", lambda m, v=v: (v[0].upper() + v[1:]) if m[0][0].isupper() else v,
                        prompt, flags=re.I)
    return prompt


def with_facts(prompt: str, s: dict, words: str = "") -> str:
    """The words a clip is made of: _with_facts, each person then named plainly (plain_words; talk words keep their
    own description of the speaker)."""
    out = _with_facts(prompt, s, words)
    return out if s.get("kind") == "talk" else plain_words(out, s)


def _with_facts(prompt: str, s: dict, words: str = "") -> str:
    """A clip's words with what a supplied-keys run adds. The key's head count closes a talk shot's words. The camera
    is held on the opening picture's framing (hold, or facts) unless the director's own words for the shot (its
    action, or `words`: a chain line) ask for a camera move. The scene's fixed state (SCENE_FACTS) goes on QUIET
    shots only, here and not by the caller's shot list (11-11/11-12 measured: with the facts a close-up held on 6 of
    6 seeds, a walk froze and both talk clips dissolved into an empty room). Unchanged without any of these."""
    n = KEY_PEOPLE.get(str(s.get("id") or ""))
    # the key's head count closes talk words too (quiet ones have it from _offscreen); never action shots or chain
    # lines: measured 11-04 (CHANGES #29), the sentence drew walk-ins in action clips (5 of 6 with it, 1 of 6 without)
    if n and s.get("kind") == "talk" and "already in the picture" not in prompt:
        prompt = prompt.rstrip() + ONLY_HERE.format(n="one person" if n == 1 else f"{n} people",
                                                    be="is" if n == 1 else "are")
    if not (SCENE_FACTS or HOLD_CAMERA):
        return prompt
    # (11-21 user: the sentence is for talk and quiet shots; on an action shot or a chain line, one short sentence of
    # action, it was the longer half of the words and all of it "no move")
    moving = s.get("kind") == "action" or bool(words)
    hold = "" if moving or CAMERA_MOVE.search(f"{s.get('action') or ''} {words}") or \
        re.search(r"(?i)\bstatic camera\b", prompt) \
        else " The camera holds the opening picture's framing the whole time: no pan, no tilt, no zoom, no move."
    if hold and HOLD_FIRST and s.get("kind") == "quiet":     # (an experiment's arm: the talk clips' opening words)
        prompt, hold = f"Static camera, the framing does not change. {prompt[0].upper() + prompt[1:]}", ""
    if not SCENE_FACTS or s.get("kind") != "quiet":
        return f"{prompt.rstrip()}{hold}" if hold else prompt
    return (f"{prompt.rstrip()} The room keeps its fixed state through the whole clip, as in the opening picture: "
            f"{SCENE_FACTS}{hold}")


def quiet_take_seeds(retake: bool) -> tuple:
    """A quiet shot's takes' seeds: QUIET_SEED alone, or the given ones (QUIET_SEEDS); with a retake one more, RETAKE
    or - when that is already one of the given - the next seed not yet taken (11-12 review: the retake repeated a
    given seed, the same clip twice)."""
    qs = QUIET_SEEDS or (QUIET_SEED,)
    if not retake:
        return qs
    return qs + (next(x for x in (RETAKE + 101 * i for i in range(len(qs) + 1)) if x not in qs),)


def _chain_words(st: dict, text: str) -> str:
    """A chain line as its clips are made of it (with_facts on the chain's line; with DROP_ABSENT, without the clauses
    naming anyone its key does not show). Words the user gave for the shot are the clip's words as they are (11-22
    user: "just give ltx the following prompts")."""
    if st.get("id") in GIVEN_WORDS:
        return text
    if DROP_ABSENT and st.get("id") in AUDIT:
        cx, s = AUDIT[st["id"]]
        text = drop_absent(text, absent_words(cx, s)) or text
    text += CHAIN_HOLD.get(st.get("id"), "")
    return with_facts(text, {"id": st.get("id")}, text)


# a planner place that is no place ("Title Card": the Speckled Band's first minute was 17 shots of a dark background)
NO_PLACE = re.compile(r"\b(title|card|credits?|caption|intro\w*)\b", re.I)
SPEAKS = re.compile(r"\b(speak\w*|spoke|talk\w*|says?|said|lips|mouth\w*|tell\w*|explain\w*|recount\w*)\b", re.I)
HISTORY_CHARS = 60000               # the director's conversation (~15k tokens) before it goes on from the last two passages
SHOT_SHORT = 1.5                    # a shot shorter than this is folded into the one before (10-27: 0.9 and 1.0 s shots)
PASSAGE_MAX = 30.0                  # seconds of narration per director request (6-15 shots; 10-27: 67 s came back empty)


# 10-28 night: every talk key drawn "mid-word" that evening had the lips CLOSED, and LTX kept them shut (the key at 0.8,
# the framing lock's copy of it at the end): "Farintosh" unsaid, the two-shot still after 8 s. Swapping ONE input at a
# time into the frozen job, only the afternoon's key (mouth open mid-word) brought the mouth back. The key says it.
MOUTH_OPEN = "mid-word, lips parted and the mouth open on a vowel, the teeth just showing"
# 10-27 user: "Watson effectively disappears for certain shots... you'd need to zoom in on Holmes more": a one-person
# talk shot is a true CLOSE-UP, so the other one is simply out of frame - and a large face is more mouth to sync
TALK_PICTURE = ("a close-up of {who} alone: head and shoulders filling the frame, no one else and no shoulder or head in "
                "the foreground, face turned three-quarters with the eyes just off the camera, " + MOUTH_OPEN)
# (10-28: "turned three-quarters toward someone just beside the viewer" drew that someone - a blurred shoulder in the
# foreground, an over-the-shoulder two-shot - and 10 close-ups failed the one-person count in all 5 seeds)
# an exchange (10-24 user: "having only one person in talking shots in the exact same position that the other one was
# in isn't convincing"; "I don't like that there's only ever one person in each shot"): its first line a two-shot, the
# replies over the listener's shoulder, each one on the side the two-shot gave them
# 10-25 Acts: "a few steps apart" drew them head to toe, faces ~30 px - no lips to sync ("lip sync is off")
# 10-28: "facing each other" put the speaker in profile, turned away - SyncNet read ~1 (resolution: no gain); the
# speaker cheats out, three-quarters to the viewer, face and mouth in full view; the listener looks at them (10-28 user)
# E22 (11-07): the side-by-side two-shot and the group put every person at one size, the speaker's place said among
# theirs; on the 11-07 runs (first takes, SyncNet >= 5) a close-up passed 64% (n 22) and an over-the-shoulder 69% (26),
# a side-by-side two-shot 54% (123; 40% with the speaker on the right), a four-person group 0% (12): the keys drew the
# speaker small, in profile, behind another, or on the other side, and a seated speaker beside a standing listener small
# and looking up. The bed variant (exactly one "in/on the bed") missed "on the bunk" and two lying, and nothing said
# what was held: the night two-shots sat both up 6/6 and lost the held toy 6/6 (E16). So the picture of a talk shot
# with others in it leads with the speaker as the scene holds them (pose, spot, held thing), nearest the viewer, the
# face large; the others beyond, smaller, each as the scene holds them, looking at the speaker (user 11-07: the
# speaker's face large and turned toward the camera, talk shots only). Sides stay the scene's (talk_layout)
TALK_LEAD = ("{held}, {where}: seen from the chest up and close to the viewer, the face large in the picture and "
             "turned three-quarters to the viewer, face and mouth in full view, " + MOUTH_OPEN +
             "; beyond {who} and smaller in the picture: {rest}, listening")
BED_POSE = {"sit": "sitting up", "lie": "lying back, head raised on the pillows"}
TALK_OTS = ("over-the-shoulder: {who} on the {side} third of the picture, seen from the chest up, turned toward the "
            "{other}, " + MOUTH_OPEN + "; in the {other} foreground, close to the viewer and out of focus, the back of "
            "{listener}'s head and one shoulder, facing {who}")
TALK_CREATURE = ("a close view of {who}'s head and long neck, low to the ground, jaws slightly parted, the body behind it "
                 "on four legs")
# figures of speech the director and the video model took literally (10-26 Acts 2: "tongues of fire" drawn as tongues,
# "speaking in tongues" as wide-open mouths with working jaws): the literal sight, in every picture and action prompt
FIGURATIVE = {r"\b(?:divided\s+)?tongues?\s+(?:as\s+)?of\s+(?:fire|flame)s?\b": "small flames",
              r"\btongue-like\s+flames?\b|\bflame-like\s+tongues?\b": "small flames",
              r"\bspeak(?:ing|s)?\s+in\s+(?:other\s+|many\s+|strange\s+)?tongues\b": "talking eagerly"}
# body positions (10-26 Acts 3: the lame man was drawn up, down and up again before he was healed; since 10-27 the
# director's own per-person pose is their one owner, and the keys and clips are told it)
POSE_CAT = (("lie", re.compile(r"\b(ly\w*|lie\w*|lain|prone|sprawl\w*|flat on)\b", re.I)),
            ("kneel", re.compile(r"\bkneel\w*|\bknelt\b", re.I)),
            ("crouch", re.compile(r"\b(crouch\w*|squat\w*|hunch\w*)\b", re.I)),
            ("sit", re.compile(r"\b(sit\w*|sat|seated)\b", re.I)),
            ("stand", re.compile(r"\b(stand\w*|stood|upright|walk\w*|on (his|her|their) feet)\b", re.I)))
# plain postures: the shot's picture says where (in a chair, on a bed, on the ground). 10-27: "sitting on the ground"
# (from Acts' lame man) put Watson on the floor of Baker Street and failed every seed with him in his chair
POSE_WORDS = {"lie": "lying down", "kneel": "kneeling", "crouch": "crouching low", "sit": "sitting", "stand": "standing"}
# what a look CARRIES ("..., with a revolver", "carrying a hunting crop"): not clothes; in a picture only when the shot
# calls for it (10-27: Watson's revolver in every Baker Street key, and 28 outfit fails for not showing it)
CARRIED = re.compile(r"(?:,\s*|\s+and\s+|\s+)\b(?:carrying|holding|with an?|armed with)\b[^,;]*", re.I)


def uncarried(look: str, picture: str = "") -> str:
    """The look without what it carries, unless the shot's picture names that thing."""
    def keep(m):
        thing = re.sub(r"^\W*(carrying|holding|with an?|armed with)\s+", "", m.group(0).strip(" ,"), flags=re.I)
        head = (thing.split() or [""])[-1]
        return m.group(0) if head and re.search(rf"\b{re.escape(head)}", picture or "", re.I) else ""
    out = CARRIED.sub(keep, look or "")
    # 10-28: "...and trousers, topped with a black top-hat" lost its "with ..." here and the key said "trousers,
    # topped." - a verb left without its object goes too; and "His usual" (any case) is the wardrobe's word, not a look
    out = re.sub(r",?\s*\b(?:topped|finished|trimmed|crowned)\b(?=\s*(?:[,.;]|$))", "", out, flags=re.I)
    out = re.sub(r"\b(?:his|her|their)\s+usual\s+", "", out, flags=re.I)
    return re.sub(r"\s*,\s*$", "", out).strip()


def no_pose(look: str) -> str:
    """A look without its posture clauses (10-26: the lame man's look ends "sitting on the ground with legs extended",
    still said after he was healed); the shot's held pose is the only posture a picture or clip is told."""
    parts = [x for x in re.split(r",\s*", str(look or "")) if x.strip()]
    return ", ".join(x for x in parts if not (pose_cat(x) and not re.search(r"\bwearing\b", x)))


def video_dress(cx, who: str, t: float) -> str:
    """The look in force at t (the wardrobe's dress if any, clothes only), for the key judge's outfit question."""
    from tts_reader import video
    d = cx.dress(who, t) if hasattr(cx, "dress") else ""
    return f"wearing {video.worn_only(d)}" if d and video.worn_only(d) else ""


def clothes_of(look: str) -> str:
    """The clothing words of a look: what follows "wearing", posture and carried things left out."""
    m = re.search(r"\bwearing\b\s+(.*)", no_pose(uncarried(look)))
    return m.group(1).strip().rstrip(".") if m else ""


def garments(clothes: str) -> str:
    """The first two garments of a clothes description, whole ("a tweed jacket, white shirt with tie")."""
    parts = [x.strip() for x in re.split(r",|;|\band\b", clothes) if x.strip()]
    return ", ".join(parts[:2])


def worn_outer(clothes: str, n: int = 3) -> str:
    """The outer layer of an outfit as its first `n` WHOLE garments, for a key and its judge (E33: garments() split
    "Dull, unpolished star-iron armour consisting of a breastplate ..., a helm with a narrow eye slit, ..." into "Dull"
    + the breastplate, so every action key lost the helm (0/5) while the quiet keys, with the whole dress, kept it 5/7).
    A one-word part is an adjective of the garment after it; what is worn under it ("worn over ...") is left out."""
    outer = re.split(r",?\s*\bworn\s+(?:over|under|beneath)\b", str(clothes or ""), 1)[0]
    parts, lone = [], ""
    for x in re.split(r"[,;]", outer):
        x = re.sub(r"^and\s+", "", x.strip(), flags=re.I)
        if not x:
            continue
        if " " not in x:                # (an adjective on its own: joined to the next part)
            lone = f"{lone}, {x}" if lone else x
            continue
        parts.append(f"{lone}, {x}" if lone else x)
        lone = ""
    if lone:
        parts.append(lone)
    return ", ".join(parts[:n])


def key_clothes(book: Path, stem: str, mid: str, w: str, look: str, other=None) -> str:
    """The clothes a shot's key draws on `w`: the wardrobe in force at the shot (MF._dress, the made-outfit shift
    included), else their look's own. E33: the key judge asked the wardrobe by the raw paragraph time (cx.dress, no
    shift) - armour while the key drew the jerkin - and 16 keys shipped after 5 rejected seeds. `other()`: the dress
    to use when the plan's wardrobe cannot be read at all."""
    try:
        d = MF._dress(book, stem, mid, [w]).get(w)
    except Exception:                                   # noqa: BLE001 - no plan files: the caller's dress, or the look's
        d = other() if other else None
    return d or clothes_of(look)


def pose_cat(text) -> str:
    """'sit' / 'stand' / 'lie' / 'kneel' / 'crouch' for a pose word or phrase, '' when it names none."""
    return next((c for c, rx in POSE_CAT if rx.search(str(text or ""))), "")


def on_side(who: list, w: str) -> str:
    """" on the left" for one of the 2-3 people of a shot - the side the key draws them on (group_layout, `who` left to
    right). 11-01: the video model read "The man grabs the poker" with Roylott and Holmes both in frock coats (the
    director's "plain description" rule; 7 of 70 multi-person Speckled Band clips said only "the man") and nothing
    told it which man was where; the side is what it can see."""
    if len(who) < 2 or w not in who:
        return ""
    return " " + group_layout(len(who))[who.index(w)][1] if len(who) <= 3 else ""


def _pose_hold(cx, s: dict) -> str:
    """' The man in a ragged brown tunic stays sitting on the ground throughout.' for each person whose held pose is not
    standing and does not change in this shot (the video model's words: a plain description, never a name)."""
    out = []
    for w, c in (s.get("pose_held") or {}).items():
        c, ca = pose_cat(c) or c, (s.get("pose_after") or {}).get(w)
        if c == "stand" or c not in POSE_WORDS or (ca and (pose_cat(ca) or ca) != c):
            continue
        first = describe(RG.Book(cx.book), w, _shot_dress(cx, s)) + _side(s, w)
        out.append(f" {first[0].upper() + first[1:]} stays {POSE_WORDS[c]} throughout.")
    return "".join(out)


CHAIN_HOLD: dict = {}       # chain shot id -> its held-pose sentence(s) (_chain_hold), part of every line's words


def _chain_hold(cx, s: dict) -> str:
    """_pose_hold for a chain's head shot. A chain replaces the director's shots after the poses were carried
    (apply_chains), so it has no pose_held: its opening pose is the head's own `pose`, its last the chain's pose_end.
    (11-12: two chains with a seated person had no "stays sitting" in any line, and she stood up in both.)"""
    who = s.get("who") or []
    held = {w: pose_cat(v) for w, v in (s.get("pose") or {}).items() if w in who and pose_cat(v)}
    after = {w: pose_cat((s.get("pose_end") or {}).get(w) or "") or c for w, c in held.items()}
    return _pose_hold(cx, dict(s, pose_held=held, pose_after=after))


# 12-18: a singer whose key had empty hands gripped a rope by the clip's end (the talk words said nothing of things)
NOTHING_NEW = " Nobody picks anything up, and no new thing comes into the picture."
ONLY_HERE = " Only the {n} already in the picture {be} ever in it: nobody else comes into the picture."
GROUP_OFF = re.compile(r"\b(?:the|two|both)\s+(?:other\s+)?(?:men|women|people|others|visitors|gentlemen|ladies)\b", re.I)


# 11-12 (research note, one user's counts on LTX-2.5: naming a person "out of frame" brought them in 6 of 10 clips;
# a "nobody else enters" sentence did not stop it): with supplied keys, words for anyone the key does not show are
# left out, not reworded. supplied_keys(drop_absent=True) sets it; off, the words are as before.
DROP_ABSENT = False
AUDIT: dict = {}            # shot id -> (cx, shot) for the chain lines' words (supplied_keys, with DROP_ABSENT)


def absent_words(cx, s: dict) -> list:
    """The descriptions (describe(), in the shot's and in their usual clothes) of the book's people not in the shot,
    longest first, leaving out any that a person in the shot also answers to."""
    who = s.get("who") or []
    R_ = RG.Book(cx.book)
    gone = [w for w in R_.people() if w not in who]
    mid = str(s.get("id") or "").rsplit("_s", 1)[0]
    try:
        dress = MF._dress(cx.book, cx.stem, mid, gone)
    except Exception:                                   # noqa: BLE001 - no wardrobe: the looks' own clothes
        dress = {}
    mine = {describe(R_, w, _shot_dress(cx, s)) for w in who} | {describe(R_, w) for w in who}
    return sorted({x for w in gone for x in (describe(R_, w, dress), describe(R_, w))
                   if x != "the figure" and x not in mine}, key=len, reverse=True)


def drop_absent(text: str, absent: list) -> str:
    """`text` without the words for anyone in `absent`: a person in a joint subject goes alone ("<absent> and <present>
    stand" -> "<present> stands"); a later clause about them goes alone (after a comma, "and", "as", "while"); a
    sentence goes whole only when nobody else is left in its subject. A group word ("the two men", "the others")
    counts as absent. Who IS in the key keeps their words (11-12 review: "<absent> and <present> stand near the
    desk" lost the present man too)."""
    pat = "|".join(re.escape(d) for d in sorted(absent, key=len, reverse=True) if d)

    def names(x):
        return bool(pat and re.search(pat, x, re.I)) or bool(GROUP_OFF.search(x))

    def subject_cut(s_):
        """The sentence with an absent person taken out of its joint subject, or None when the subject is only them."""
        if not pat:
            return None
        m = re.match(rf"\s*(?:{pat})(?:\s+(?:on the left|on the right|in the centre|in the middle|further back))?"
                     rf"\s+and\s+(.*)$", s_, re.I | re.S)
        if m:
            rest = m.group(1)
            rest = re.sub(r"\b(stand|sit|look|turn|walk|watch|wait|lean|move)\b", lambda v: v.group(1) + "s", rest, 1)
            return rest
        m = re.match(rf"(.*?)\s+and\s+(?:{pat})(?:\s+(?:on the left|on the right|in the centre|in the middle))?"
                     rf"(\s+(?:stand|sit|look|turn|walk|watch|wait|lean|move)\w*\b.*)$", s_, re.I | re.S)
        if m and not names(m.group(1)):
            rest = re.sub(r"^\s+(stand|sit|look|turn|walk|watch|wait|lean|move)\b", lambda v: " " + v.group(1) + "s",
                          m.group(2), 1)
            return m.group(1) + rest
        return None
    out = []
    for sent in re.split(r"(?<=[.;!?])\s+", str(text or "").strip()):
        parts = re.split(r"(,\s*|\s+(?:as|while|whereas)\s+)", sent)
        if not parts:
            continue
        head = parts[0]
        if names(head):
            cut = subject_cut(head)
            if cut is None or names(cut):
                continue
            head = cut[0].upper() + cut[1:] if sent[:1].isupper() else cut
        keep, i = head, 1
        while i < len(parts) - 1:
            if not names(parts[i + 1]):
                keep += parts[i] + parts[i + 1]
            i += 2
        keep = keep.rstrip(" ,")
        if keep and keep[-1] not in ".;!?":
            keep += "."
        out.append(keep)
    return " ".join(x for x in out if x.strip(" ."))


def _offscreen(cx, s: dict, text: str, only: bool = True) -> str:
    """10-30: a quiet shot of one person whose action named another ("watches the man in the white nightshirt", "as
    the men approach") made LTX walk that one in - a second Holmes, Watson or Helen; and "leans forward" over "stays
    sitting" drew two Watsons. Whoever is not in the picture is "someone out of the picture", and the prompt says
    nobody else comes in. 11-04 (CHANGES #29): `only=False` (the action call) leaves that last line out - in the kill
    shot it drew walk-ins (P26: 5 of 6 clips with it, 1 of 6 without); quiet and the retake keep it."""
    who = s.get("who") or []
    if s.get("crowd") or not who:
        return text
    R_ = RG.Book(cx.book)
    gone = [w for w in R_.people() if w not in who]
    mid = str(s.get("id") or "").rsplit("_s", 1)[0]
    try:
        dress = MF._dress(cx.book, cx.stem, mid, gone)
    except Exception:                                   # noqa: BLE001 - no wardrobe: the looks' own clothes
        dress = {}
    mine = {describe(R_, w, _shot_dress(cx, s)) for w in who} | {describe(R_, w) for w in who}
    if DROP_ABSENT:                     # (11-12: left out, not reworded)
        text = drop_absent(text, absent_words(cx, s))
    else:
        for d in sorted({x for w in gone for x in (describe(R_, w, dress), describe(R_, w))
                         if x != "the figure" and x not in mine}, key=len, reverse=True):   # (one who looks the same stays)
            text = re.sub(re.escape(d), "someone out of the picture", text, flags=re.I)
        text = GROUP_OFF.sub("people out of the picture", text)
    n = len(who)
    if not only:
        return text
    return text + ONLY_HERE.format(n="one person" if n == 1 else f"{n} people", be="is" if n == 1 else "are")


def _held(cx, s: dict) -> str:
    """The narrowed prompt for a take that grew an extra person: the shot's people only hold still (no action toward
    anyone), their pose held, nobody else comes in."""
    R_ = RG.Book(cx.book)
    ds = [describe(R_, w, _shot_dress(cx, s)) for w in s.get("who") or []]
    who = ", ".join(ds[:-1]) + " and " + ds[-1] if len(ds) > 1 else ds[0]
    t = HELD.format(who=who[0].upper() + who[1:], verb="stay" if len(ds) > 1 else "stays") + _pose_hold(cx, s)
    return _offscreen(cx, s, t)


def _shot_dress(cx, s: dict) -> dict:
    """Each person's clothes at the shot's own time (the wardrobe), by its id."""
    mid = str(s.get("id") or "").rsplit("_s", 1)[0]
    try:
        return MF._dress(cx.book, cx.stem, mid, s.get("who") or [])
    except Exception:                                   # noqa: BLE001 - no wardrobe: the looks' own clothes
        return {}


def carry_poses(es: list, out: dict, cuts: tuple = ()) -> None:
    """Each shot's "held" pose per person: the director's opening pose for them, or (none given) the pose the shot
    before ended with; "pose_after" = the shot's pose_end."""
    cur, starts = {}, sorted(cuts)
    for e in es:
        if starts and float(e.get("t", -1)) >= starts[0] - 1e-6:   # a new scene: nothing carried across it
            while starts and float(e.get("t", -1)) >= starts[0] - 1e-6:
                starts.pop(0)
            cur = {}
        for s in out.get(e["id"]) or []:
            if s.get("kind") == "talk":
                continue
            # (10-31: by place - young Helen in bed in the telling is not the Helen telling it at Baker Street)
            cur_ = cur.setdefault(RG.place_key(s.get("place") or ""), {})
            p0 = {w: pose_cat(v) for w, v in (s.get("pose") or {}).items()}
            p1 = {w: pose_cat(v) for w, v in (s.get("pose_end") or {}).items()}
            held = {}
            for w in s.get("who") or []:
                # one owner: the director's own opening pose (given per person, as the narration says) wins; the
                # carried one only fills a gap (10-27: Watson "sitting" in bed was carried into the sitting room,
                # where the picture had him standing - the key prompt and its check said "sitting")
                c0 = p0.get(w) or cur_.get(w) or ""
                if not c0:
                    continue
                held[w] = c0
                cur_[w] = p1.get(w) or c0
            s["pose_held"] = held
            s["pose_after"] = {w: cur_[w] for w in held}


# words the image model draws as something else (10-23: "bellows" = a bell, twice)
GLOSS = {r"\bbellows\b": "bellows (two flat wooden boards hinged at the back, joined by pleated leather sides, a short "
                          "iron nozzle pointing into the fire)",
         # 10-31: Roylott's "metal poker" was a thin cane that flexed like a whip when he bent it
         r"\bpoker\b": "poker (a heavy black iron fireplace rod, thick as a thumb, with a hooked tip)"}
# a four-legged creature's body plan in the picture (10-23 shots keys: the dragon stood upright like a seahorse in most
# fight keys, its LoRA at 0.8 full frame; at 0.63 in a side box it crouched on all fours) + its LoRA lighter
FOUR_LEGS = ("its body long and horizontal like a giant lizard's, all four feet on the ground, never upright on its "
             "hind legs")
CREATURE_LORA = 0.5
CROP_OFF = os.environ.get("BOOKCASTER_SET_CROP", "1") == "0"
CROP_W = {"wide": 0.0, "medium": 0.6, "close": 0.4}      # a crop's share of the place picture's width by framing


def _set_crop(hero, d: Path, s: dict):
    """The part of the place picture behind an action shot, at the shot's scale (11-01 user: "a zoomed in portion of
    the set for the zoomed in key frames"): the whole place picture forced its wide view on every fight key, no place
    picture let the forge's hood, window and anvil change from shot to shot. Centred on where the people stand (their
    sides), a framing-sized cut at the key's aspect; wide shots and shots with no place picture take none.
    -> the crop's path, or None. Written once per place picture, so its age never makes the keys look stale; cut
    again when the place picture is newer (11-24: a room redrawn at night kept its daylight cut behind every action
    key), and then the keys drawn on the old cut are older than it and are drawn again."""
    if not hero or not Path(hero).exists():
        return None
    f = CROP_W.get(str(s.get("framing") or "medium"), 0.6)
    if not f:
        return None
    n = len(s.get("who") or []) or 1
    lay = group_layout(n)
    cx = sum((b[0] + b[2]) / 2 for b, _ in lay) / len(lay) if n > 1 else 0.5
    out = d / f"set_crop_{int(f * 100)}_{int(cx * 100)}.png"
    if out.exists() and out.stat().st_mtime >= Path(hero).stat().st_mtime:
        return out
    from PIL import Image
    im = Image.open(hero).convert("RGB")
    W, H = im.size
    cw = int(W * f)
    ch = min(H, int(cw * 640 / 1152))
    x0 = int(min(max(cx * W - cw / 2, 0), W - cw))
    y0 = int(min(max(0.58 * H - ch / 2, 0), H - ch))          # people stand in the lower middle of a set
    im.crop((x0, y0, x0 + cw, y0 + ch)).resize((1152, 640), Image.LANCZOS).save(out)
    return out


def moment(s: dict) -> str:
    """An action shot's key moment as the director wrote it (11-01: every fight key was the standoff BEFORE the
    action - the layout template, "X stands on the left, facing Y" - and LTX had 2-5 s to invent a tail sweep or a
    poker bending from it; of 25 rendered action clips, the clear ones were those whose key already had the motion
    under way). "" for any other shot: talk and quiet keep the layout."""
    if s.get("kind") != "action":
        return ""
    return str(s.get("keyshot") or s.get("moment") or "").strip().rstrip(".")


def closeup(s: dict) -> bool:
    """A one-person talk shot, or a close shot of one where others are in the scene: a true close-up (its key drops
    the wide room reference and the posture). 10-29: Holmes's close shots (743, 834) were drawn on the whole bedroom,
    Watson's bed empty behind him - a close shot of one must not show the spot where the others are."""
    return (s.get("kind") == "talk" or s.get("tight")) and len(s.get("who") or []) == 1


SETTING = (" The scene takes place in {place}, which fills the whole picture behind them to its edges: a single painted "
           "scene, never a character sheet, never a plain or white background.")
def shot_dir(book: Path, stem: str) -> Path:
    return MF.paths(book, stem)[0] / ("shots" if not SHOTS_AS else f"shots_as_{SHOTS_AS}")


def _frames(sec: float) -> int:
    """An LTX length (8k+1 frames) covering `sec`."""
    return 8 * max(1, math.ceil((sec * FPS - 1) / 8)) + 1


# --- groups (10-24 user: "an up to 6 people framework that appropriately sets up a wide shot for that many people and
# then handles everything from there ... with a crowd possibly in the background") ------------------------------------
MAX_PEOPLE = 6                      # named people in one picture; 3+ = a wide shot; 4+ in two depth rows
CLOSE_MAX = 2                       # medium / close shots: faces and lips matter
LORA_W = {1: 0.8, 2: 0.63, 3: 0.55, 4: 0.5, 5: 0.45, 6: 0.45}   # each LoRA lighter as the boxes shrink (bleed)


STILL_CROWD = " The people in the background stay still."   # (LTX melts a moving crowd's faces)


def group_layout(n: int) -> list:
    """[(box, where-words)] left to right for n people: one row up to 3; 4-6 in two depth rows, zig-zag (each one
    behind stands in the gap between two in front, higher and smaller), as a group is staged for a wide shot."""
    if n <= 1:
        return [([0.0, 0.0, 1.0, 1.0], "")]
    if n == 2:
        return [([0.02, 0.1, 0.5, 1.0], "on the left"), ([0.42, 0.0, 1.0, 1.0], "on the right")]
    if n == 3:
        return [([0.0, 0.1, 0.38, 1.0], "on the left"), ([0.31, 0.05, 0.69, 1.0], "in the centre"),
                ([0.62, 0.1, 1.0, 1.0], "on the right")]
    out = []                        # zig-zag: even places in front (low, big), odd places behind (higher, smaller)
    fw = min(0.5, 2.2 / n)
    for k in range(n):
        c = (k + 0.5) / n
        side = "on the far left" if c < 0.15 else "on the left" if c < 0.4 else "in the centre" if c < 0.6 else \
            "on the right" if c < 0.85 else "on the far right"
        if k % 2 == 0:
            out.append(([max(0.0, c - fw / 2), 0.3, min(1.0, c + fw / 2), 1.0], f"in front, {side}"))
        else:
            out.append(([max(0.0, c - fw * 0.32), 0.0, min(1.0, c + fw * 0.32), 0.62], f"behind, {side}"))
    return sorted(out, key=lambda b: b[0][0] + b[0][2])


def talk_layout(s: dict) -> list:
    """[(box, where-words)] in "who" order (left to right). A talk shot with others in it (its "speaker" set, not over
    the shoulder) is led by the speaker (E22, TALK_LEAD): their box the large one on their own side, nearest the
    viewer; the others in the rest of the width, higher and smaller, further back. Any other shot: group_layout."""
    who, spk = s.get("who") or [], s.get("speaker")
    if s.get("kind") != "talk" or s.get("ots") or spk not in who or len(who) < 2:
        return group_layout(len(who))
    n, i = len(who), who.index(spk)

    def side(c):
        return "on the left" if c < 0.4 else "in the centre" if c < 0.6 else "on the right"
    x0 = min(max((i + 0.5) / n - 0.3, 0.0), 0.4)
    x1 = x0 + 0.6
    out = []
    for k in range(i):              # those left of the speaker share the width left of the speaker's box
        a, b = (x0 + 0.05) * k / i, (x0 + 0.05) * (k + 1) / i
        out.append(([round(a, 3), 0.0, round(b, 3), 0.75], f"{side((a + b) / 2)}, further back"))
    out.append(([round(x0, 3), 0.0, round(x1, 3), 1.0], f"{side((i + 0.5) / n)}, nearest the viewer"))
    r = n - i - 1
    for k in range(r):              # and those right of them the width to its right
        a, b = x1 - 0.05 + (1.05 - x1) * k / r, x1 - 0.05 + (1.05 - x1) * (k + 1) / r
        out.append(([round(a, 3), 0.0, round(b, 3), 0.75], f"{side((a + b) / 2)}, further back"))
    return out


def _cast(book: Path, stem: str, e: dict) -> tuple:
    """(names in the moment, creatures among them)."""
    _, _, md = MF.paths(book, stem)
    who = e.get("who") or MF._frame(book, stem, e["id"]).get("who") or MF._who(book, stem, e["id"])
    if isinstance(who, str):
        who = re.findall(r"'([^']+)'", who) or [w.strip() for w in who.split(",") if w.strip()]
    crs = MF._creatures(md, e["id"])
    _, cx = _ctx(book, stem)
    crs += [w for w in who if w not in crs and re.search(r"^\W*(?:an?|the)?\s*(?:\w+\s+){0,3}(dragon|beast|creature|wyrm|wolf|horse|monster)\b",
                                                          cx.look(w, 0) or "", re.I)]
    return list(dict.fromkeys(who)), crs


_CTX = {}


def _ctx(book: Path, stem: str):
    import flow3d as F
    k = (str(book), stem)
    if k not in _CTX:
        _CTX[k] = F._ctx(book, stem)
    return _CTX[k]


def covered(book: Path, stem: str, t0: float, t1: float, log=print) -> list:
    """The moments of [t0, t1) once every narrated stretch of it has one (MF.cover adds them). 11-09: the moment
    list (flow3d/plan.json) is made again when some were added. It was read again as it stood, without them, and
    the director films from the first moment to the last: a chapter whose planned moments stopped 88 s before its
    narration did had those 88 s given moments, and its film still ended where the old list ended."""
    if MF.cover(book, stem, t0, t1, log):
        _CTX.pop((str(book), stem), None)   # (the planner's context read the moments when it was made)
        R, cx = _ctx(book, stem)
        R.plan(cx)
    return MF.entries(book, stem, t0, t1)


def _spans(es: list) -> dict:
    """Each moment's time: to the next moment's start (the last: its own length)."""
    return {e["id"]: (float(es[i + 1]["t"]) - float(e["t"]) if i + 1 < len(es) else float(e["dur"]))
            for i, e in enumerate(es)}


def figurative(text: str) -> str:
    """A prompt with its figures of speech replaced by what is literally seen (FIGURATIVE)."""
    for k_, v_ in FIGURATIVE.items():
        text = re.sub(k_, v_, text, flags=re.I)
    return text


def timed(tl: list, t0: float, sec: float) -> list:
    """[(seconds from t0, sentence)] for the narration starting in [t0 - 0.5, t0 + sec - 0.5): a timeline entry is a
    paragraph, so each sentence's start is estimated from its word position (the narration's pace is steady)."""
    out = []
    for i, x in enumerate(tl):
        t, nxt = float(x["t"]), float(tl[i + 1]["t"]) if i + 1 < len(tl) else float(x["t"]) + 0.4 * len(x["text"].split())
        sents = [z for z in re.split(r"(?<=[.!?;])\s+", x["text"].strip()) if z]
        n = sum(len(z.split()) for z in sents) or 1
        done = 0
        for z in sents:
            ts = t + (nxt - t) * done / n
            done += len(z.split())
            if t0 - 0.5 <= ts < t0 + sec - 0.5:
                out.append((round(max(0.0, ts - t0), 1), z))
    return out


def _faults(a: dict, cast: list, sec: float) -> list:
    out = []
    shots = a.get("shots") if isinstance(a.get("shots"), list) else []
    if not shots:
        return ["no shots"]
    for i, s in enumerate(shots, 1):
        act = str(s.get("action", ""))
        if not s.get("picture") or not act:
            out.append(f"shot {i} has no picture or action")
        if (cast and not s.get("who")) or any(w not in cast for w in s.get("who") or []):
            out.append(f"shot {i}: who must be names from {', '.join(cast)}")
        nw = len(s.get("who") or [])
        if nw > MAX_PEOPLE:
            out.append(f"shot {i} has {nw} people: at most {MAX_PEOPLE}")
        elif nw > CLOSE_MAX and s.get("framing") != "wide":
            out.append(f"shot {i} has {nw} people in a {s.get('framing')} shot: {nw} people need a wide shot")
        named = [w for w in cast if re.search(rf"\b{re.escape(w if w.lower().startswith('the ') else w.split()[-1])}\b",
                                              act)]
        if named:
            out.append(f"shot {i} names {', '.join(named)} in the action (use a plain description)")
        if s.get("who") and not all(pose_cat((s.get("pose") or {}).get(w)) for w in s["who"]):
            out.append(f"shot {i}: give \"pose\" (and \"pose_end\") for each person: standing, sitting, lying, "
                       f"kneeling or crouching")
        for sent in re.split(r"(?<=[.;])\s+", act):
            if MF.EFFECT.search(sent) and not re.search(r"\bfrom\b", sent):
                out.append(f"shot {i}: '{MF.EFFECT.search(sent).group(0)}' does not say where it comes from")
        if len(act.split()) > 70:
            out.append(f"shot {i}'s action is over 50 words")
        beats = _beats(act)
        dur = float(s.get("dur") or 0)
        if dur and beats > max(1, round(dur / 1.25)):    # (10-27: turn, walk, unlock, take out - 4 beats in 3 s;
                                                         # 10-28: two small gestures in 2 s are fine, the director
                                                         # couldn't split those and the passage was asked 3 times)
            # (10-28 user: "split it into shots" made one sentence four 1.5 s shots - choppy; simplify instead)
            out.append(f"shot {i} has {beats} actions in {dur:.1f} s: about one per 2 s; simplify it to the one or two "
                       f"moves that fit")
    tot = sum(float(s.get("dur") or 0) for s in shots)
    if abs(tot - sec) > max(1.0, 0.15 * sec):
        out.append(f"the lengths add up to {tot:.1f} s, not {sec:.1f}")
    return out


def _converse(url: str, model: str, messages: list, max_tokens: int = 5000, effort: str = "",
              prefix: int = 0, temp: float | None = None) -> tuple:
    """One turn of a conversation: (reply, prompt tokens the server had cached). `effort` ("low", "medium", ...) lets
    the model think first; the thinking stays out of the reply (and so out of the conversation). `prefix`: the first
    so many messages are a conversation that goes on after other, unrelated requests: the server keeps its state at
    that point safe from them (Strata's "strata_prefix": one such point at a time; a server that does not know the
    field ignores it)."""
    from urllib.request import Request, urlopen
    from tts_reader import director      # (words only: asked of the director's own server where there is one)

    def ask(url: str, model: str) -> tuple:
        body = {"model": model, "messages": messages, "temperature": DIRECT_TEMP if temp is None else temp,
                "max_tokens": max_tokens}
        if prefix > 0:
            body["strata_prefix"] = {"messages": min(prefix, len(messages))}
        if effort:
            body["reasoning_effort"] = effort
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = Request(url, data=json.dumps(director.named(body, url)).encode(),
                      headers={"Content-Type": "application/json"})
        t_ = time.time()
        with urlopen(req, timeout=1800) as resp:
            r = json.loads(resp.read())
        u_ = r.get("usage") or {}
        m_ = r["choices"][0].get("message") or {}
        # what the request cost: tokens read and written (the thinking's too) and how long, for _direct to say
        ASKED[threading.get_ident()] = {"out": int(u_.get("completion_tokens") or 0), "s": time.time() - t_,
                                        "read": int(u_.get("prompt_tokens") or 0), "cap": max_tokens,
                                        "end": str(r["choices"][0].get("finish_reason") or ""),
                                        "by": str(r.get("model") or ""),     # (who answered: the server's word)
                                        # (its thinking, where the server says it apart: counted, or its words / 4)
                                        "thought": int((u_.get("completion_tokens_details") or {}).get("reasoning_tokens")
                                                       or len(str(m_.get("reasoning_content") or "")) // 4)}
        return (re.sub(r"(?s)^.*</think>", "", r["choices"][0]["message"]["content"] or ""),
                ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    return director.words(ask, url, model, sum(len(str(m.get("content") or "")) for m in messages), max_tokens)


ASKED = {}                          # each thread's last request: {"out", "s", "read"}
ASKED_ALL = {"n": 0, "out": 0, "s": 0.0}


def _direct(log, messages: list, **kw) -> tuple:
    """_converse for the director's own requests: on the director's model when the book's box has one
    (bookcaster.director_call: one at a time, within its context, the usual model when it fails)."""
    from tts_reader import bookcaster as BC
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    # (an answer thought over first is asked for with room to think: max_tokens holds both)
    ASKED.pop(threading.get_ident(), None)
    res = BC.director_call(lambda u, m: _converse(u, m, messages, **kw), chars, int(kw.get("max_tokens", 5000)), log)
    u_ = ASKED.get(threading.get_ident())
    if u_ and u_["out"]:
        # (the user, 12-09, of a plan that took 17 minutes: "what was the token rate?" - nothing had kept it)
        ASKED_ALL.update(n=ASKED_ALL["n"] + 1, out=ASKED_ALL["out"] + u_["out"], s=ASKED_ALL["s"] + u_["s"])
        if u_.get("end") == "length":
            ASKED_ALL["cut"] = ASKED_ALL.get("cut", 0) + 1
        log(f"  director: {u_['out']} tokens written ({u_.get('thought', 0)} of them thinking; "
            + (f"CUT OFF at its cap of {u_.get('cap')}" if u_.get("end") == "length" else f"cap {u_.get('cap')}")
            + f") in {u_['s']:.0f} s ({u_['out'] / max(u_['s'], 0.1):.0f}/s), "
            f"{u_['read']} read{', answered by ' + u_['by'] if u_.get('by') else ''}; {ASKED_ALL.get('cut', 0)} cut off; so far {ASKED_ALL['n']} requests, {ASKED_ALL['out']} tokens, {ASKED_ALL['s']:.0f} s")
    return res


SIDE = {"left": 0, "centre": 1, "center": 1, "middle": 1, "right": 2}
IN_BED = re.compile(r"\b(?:in|on)\s+(?:the\s+|his\s+|her\s+|a\s+)?bed\b", re.I)
POSE_VERB = {"stand": "stands", "sit": "sits", "lie": "lies", "kneel": "kneels", "crouch": "crouches"}


def shot_mid(kind: str, t: float) -> str:
    """A moment's id, readable both ways: its kind, its start for a person, its start in tenths of a second for a
    machine - "quiet-02m26s-001464" = a quiet shot at 2:26 (146.4 s). 10-30 user ("make the naming useful for humans
    to read and also machines to decipher"): every non-talk shot was "action-<tenths>", quiet ones too, so the 46
    "action" retakes of a run with no action in it were quiet shots. Parsers read the trailing number (shot_seed,
    animate._shot_t, MF._dress)."""
    k = round(t * 10)
    return f"{kind}-{k // 600:02d}m{k // 10 % 60:02d}s-{k:06d}"


OLD_MID = re.compile(r"(?<![a-z])(?:talk|action)-\d{6}(?!\d)")


def _migrate_ids(sd: Path, shots: list, log=print) -> None:
    """Rename what a run before shot_mid left under the old ids ("action-001464", "talk-000868": keys, clips, sync
    records, voice cuts, prompt embeddings) to the plan's new ids, so nothing cached is drawn or rendered again."""
    m = {}
    for s_ in shots:
        mid = s_["id"].rsplit("_s", 1)[0]
        old = f"{'talk' if s_.get('kind') == 'talk' else 'action'}-{mid.rsplit('-', 1)[-1]}"
        if old != mid:
            m[old] = mid
    n = 0
    for root, dirs, files in os.walk(sd, topdown=False) if m else ():
        for name in files + dirs:
            new = OLD_MID.sub(lambda x: m.get(x.group(0), x.group(0)), name)
            if new != name and not (Path(root) / new).exists():
                os.replace(Path(root) / name, Path(root) / new)
                n += 1
    if n:
        log(f"shot names: {n} cached file(s) moved to the new ids (kind-MMmSSs-tenths)")


def shot_seed(sid: str) -> int:
    """A shot's own seed offset, from its time (10-27 user: Watson's preamble may repeat its desk shots, but the same
    words and seed drew the same pixels: a repeated setup is a fresh take of it)."""
    m = re.search(r"-(\d{4,})", sid or "")
    return 1000 * (int(m.group(1)) % 997) if m else 0


def compose(s: dict, cast: list, crs: list, sides: dict | None = None, resolve=None, carry: dict | None = None) -> dict:
    """A shot's "who", "pose", "placed" and "picture" from the director's "people" (name, side, pose, at, facing,
    holds) and "setting" (10-27 user: "the goal is to prevent the errors more than detect and fix them": who stands
    where and in what posture was written twice - the who list's order and the picture's free words - and they
    disagreed: Helen drawn at the desk opened Holmes's drawer). Said once, here. `sides`: the SCENE's one side map
    (0 left, 1 centre, 2 right), read and extended as shots are composed in order (talk shots read it too);
    `resolve`: name -> cast name (the registry). The position words are the key layout's own (10-27 audit: "on the
    centre"; two people "on the left" while the key's boxes go by order).
    `carry`: the SCENE's {name: {"pose"}} as the shot before LEFT each one, read and moved on like `sides` (10-29:
    where and facing were carried too, from the director's "at_end"/"facing_end" - in the Speckled Band's 256 rows it
    never wrote a real move, 94 were postures ("standing") and the carry wiped out where people were for the rest of
    the scene; dropped. The opening-moment and screen-direction rules hold the turn the right way)."""
    ppl = [x for x in s.get("people") or [] if isinstance(x, dict)]
    if not ppl and not s.get("setting"):
        return s                        # an old-style answer: as it is
    resolve = resolve or (lambda v: MF._cast_name(v, cast, crs))
    rows = []
    for x in ppl:
        w = resolve(x.get("name"))
        if w and w not in [r[0] for r in rows]:
            rows.append((w, SIDE.get(str(x.get("side") or "").lower(), 1), pose_cat(x.get("pose")) or "stand", x))
    if sides is not None:               # a scene keeps each one's side (10-27: Holmes right, then left, then right: the
        for i, (w, sd_, pz, x) in enumerate(rows):      # 180-degree rule); the first shot that places someone sets it
            if w in sides:
                rows[i] = (w, sides[w], pz, x)
        for w, sd_, pz, x in rows:
            sides.setdefault(w, sd_)
    rows.sort(key=lambda r: r[1])       # left to right, stable
    if sides is not None:               # the order DRAWN is the truth for the rest of the scene: no two people share a
        prev = None                     # side value, so no later shot can break a tie the other way (10-27 user: Helen
        for w, sd_, pz, x in rows:      # left, Holmes right, then Holmes left in the next two-shot - both had "right")
            if prev is not None and sides[w] <= prev:
                sides[w] = prev + 0.01
            prev = sides[w]
    lay = [l for _, l in group_layout(len(rows))]
    parts, placed, ends = [], [], {}
    for (w, sd_, pz, x), side in zip(rows, lay):
        where = str(x.get("at") or "").strip().rstrip(".")
        face = str(x.get("facing") or "").strip().rstrip(".")
        was = (carry or {}).get(w) or {}
        # the pose too (10-29 user: "Watson should just remain in bed and sit up": the shot of him pushing himself up
        # opened him already sitting, so the clip had nothing to do and the key sat him on a chair): the shot opens
        # as the last one ended; a different pose from the director is where this shot's action takes them
        end = next((pose_cat(v) for k_, v in (s.get("pose_end") or {}).items() if resolve(k_) == w), "") or pz
        if was.get("pose") and was["pose"] != pz:
            end = pz if end == pz else end
            pz = was["pose"]
        if carry is not None:
            carry[w] = {"pose": end}
        ends[w] = end
        hold = str(x.get("holds") or "").strip().rstrip(".")
        hold = "" if hold.lower() in ("", "nothing", "none") else re.sub(r"^holding\s+", "", hold)
        state = str(x.get("state") or "").strip().rstrip(".")     # (CHANGES 70: how a worn or held thing sits)
        verb = POSE_VERB[pz]
        if pz == "sit" and IN_BED.search(where):     # (not on its edge, nor in a chair beside it)
            verb, where = "sits up", IN_BED.sub("in bed, under the covers, propped against the pillows", where, 1)
        parts.append(f"{w} {verb}{' ' + where if where else ''}{' ' + side if side else ''}"
                     f"{', facing ' + re.sub(r'^(facing|toward|towards)\s+', 'toward ', face) if face else ''}"
                     f"{', holding ' + hold if hold else ''}{', ' + state if state else ''}")
        placed.append({"name": w, "pose": pz, "at": where, "facing": face, "holds": hold})
    for o in s.get("others") or []:     # CHANGES 70: someone the action needs with no cast name, by a look: in the
        if not isinstance(o, dict):     # picture, never in `who` (no LoRA, no box)
            continue
        pz = pose_cat(o.get("pose")) or "stand"
        side = {"left": "on the left", "right": "on the right"}.get(str(o.get("side") or "").lower(), "")
        where, face, hold = (str(o.get(k_) or "").strip().rstrip(".") for k_ in ("at", "facing", "holds"))
        parts.append(f"{str(o.get('look') or '').strip().rstrip('.')} {POSE_VERB[pz]}{' ' + where if where else ''}"
                     f"{' ' + side if side else ''}"
                     f"{', facing ' + re.sub(r'^(facing|toward|towards)\s+', 'toward ', face) if face else ''}"
                     f"{', holding ' + hold if hold and hold.lower() not in ('nothing', 'none') else ''}")
    setting = str(s.get("setting") or "").strip().rstrip(".")
    opened = {p_["name"]: p_["pose"] for p_ in placed}
    s = dict(s, who=[r[0] for r in rows], pose={w: POSE_WORDS[opened[w]].split()[0] for w in opened}, placed=placed,
             pose_end={w: POSE_WORDS[e_].split()[0] for w, e_ in ends.items()},
             picture=("; ".join(parts) + (". " if parts and setting else "") + setting).strip() + ".")
    return s

def _repeats(a: dict, before: list, scene: list) -> list:
    """Shots that bring back a picture of an EARLIER scene, word for word or nearly (10-27: Watson's preamble looped
    desk -> bed -> desk -> bed, copying its own earlier answers). Pictures of the scene going on now may repeat: a
    steady listener, the master shot cut back to between close-ups (10-27 user: someone listening for 30 s stays as
    they are). `before`: the pictures of the scenes before this one; `scene`: this scene's so far."""
    import difflib
    out, scene = [], [e for e in scene if e]
    for i, s in enumerate(a.get("shots") or [], 1):
        pic = str(s.get("picture") or "")
        if s.get("kind") == "talk" or not pic:
            continue
        sim = lambda e: difflib.SequenceMatcher(None, pic.lower(), e.lower()).ratio() > 0.9
        if any(sim(e) for e in before if e) and not any(sim(e) for e in scene):
            out.append(f"shot {i} brings back a picture of an earlier scene: show what THIS passage tells")
        scene.append(pic)
    return out


# 10-29 user: "is it possible to hand LTX both the audio and the text of that audio?" - LTX's training captions quote
# the dialogue ("spoken dialogue (quoted exactly in the original language)", ltx_trainer/captioning.py) and its
# negative prompt names "incorrect dialogue": a talk prompt says what is said. "you should just use the source words
# directly": the BOOK's words - the timeline holds the voice's respellings ("tee-ar-uh", "Missus"), mapped back here
_WORD = re.compile(r"[^\s]+")
_BOOK_ALIGN = {}


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _book_align(book: Path, stem: str, tl: list):
    """(book words, [per timeline entry: (first, last) book word index, or None]) - the timeline's words matched to
    the chapter text's, word by word (difflib over the whole chapter); respelled words fall inside the run."""
    import difflib
    f = book / "chapters" / f"{stem}.txt"
    key = (str(f), f.stat().st_mtime_ns if f.exists() else 0, len(tl), tl[-1].get("text") if tl else "")
    if key in _BOOK_ALIGN:
        return _BOOK_ALIGN[key]
    bw = _WORD.findall(f.read_text(encoding="utf-8")) if f.exists() else []
    tw, own = [], []
    for i, x in enumerate(tl):
        ws = _WORD.findall(str(x.get("text") or ""))
        own.append(list(range(len(tw), len(tw) + len(ws))))
        tw += ws
    a, b = [_norm(w) for w in tw], [_norm(w) for w in bw]
    to = [None] * len(tw)
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    pi = pj = 0
    for blk in blocks:
        gi, gj = blk.a - pi, blk.b - pj            # an unmatched run between matches: word for word as far as it goes
        for k in range(gi):
            if gj > 0:
                to[pi + k] = pj + min(k, gj - 1)
        for k in range(blk.size):
            to[blk.a + k] = blk.b + k
        pi, pj = blk.a + blk.size, blk.b + blk.size
    # each entry's book words run from its own first match to the next entry's (10-29: the timeline keeps only a
    # line's first ~150 characters - "happy to dev" - so a long line matched its opening words alone)
    starts = [min((to[k] for k in idx if to[k] is not None), default=None) for idx in own]
    nxt, spans_ = len(bw), [None] * len(tl)
    for i in range(len(tl) - 1, -1, -1):
        if starts[i] is not None and starts[i] < nxt:
            spans_[i] = (starts[i], nxt - 1)
            nxt = starts[i]
    got = (bw, spans_)
    _BOOK_ALIGN.clear()
    _BOOK_ALIGN[key] = got
    return got


# WHEN each book word is said: the timeline marks only where a paragraph starts (Helen's run to 28 s, and a guess by
# word position quoted words seconds off - "incorrect dialogue"). Forced alignment: Whisper's word timestamps on the
# chapter's own voice track, matched to the book's words; the words quoted are always the book's
WHISPER_PY = Path.home() / "tts-ab" / ".venv-qwen" / "bin" / "python"      # faster-whisper (CPU, int8)
WHISPER_MODEL = "small.en"
_WHISPER_RUN = r"""
import json, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                     capture_output=True, check=True).stdout
m = WhisperModel(sys.argv[3], device="cpu", compute_type="int8")
segs, _ = m.transcribe(np.frombuffer(raw, np.float32), beam_size=5, word_timestamps=True,
                       condition_on_previous_text=False, initial_prompt=sys.argv[4] or None)
json.dump([[w.word.strip(), round(w.start, 3)] for s in segs for w in (s.words or [])], open(sys.argv[2], "w"))
"""


def word_times(book: Path, stem: str, track: Path | None = None, log=print) -> list:
    """Each book word's time (s) in the voice track (None: not found), cached beside the track by its bytes. A song
    (song_of): its own Whisper model and prompt, and only its sung words matched (not the chapter's opening line
    nor the [section] labels: 11-08, the opening line's "The" took the first sung word's time)."""
    import difflib
    track = track or book / "work" / f"{stem}.mp3"
    st = track.stat()
    cp = track.with_name(track.name + ".wordtimes.json")
    song = (song_of(book) or {}).get("align") or {}
    model, prompt = song.get("model") or WHISPER_MODEL, song.get("prompt")
    key = f"{st.st_size}:{st.st_mtime_ns}:{model}" + (f":{MF._h(json.dumps(song, sort_keys=True))}" if song else "")
    try:
        got = json.loads(cp.read_text())
        if got.get("k") == key:
            return got["t"]
    except (OSError, ValueError):
        pass
    f = book / "chapters" / f"{stem}.txt"
    bw = _WORD.findall(f.read_text(encoding="utf-8")) if f.exists() else []
    if not bw or not WHISPER_PY.exists():
        return [None] * len(bw)             # no book text or no Whisper: the talk prompts quote nothing
    names = prompt if prompt is not None else \
        ", ".join(sorted({w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", " ".join(bw)) if bw.count(w) > 2})[:40])
    log(f"  word timing: {track.name} (Whisper {model}, CPU)")
    tmp = cp.with_suffix(".tmp")
    r = subprocess.run([str(WHISPER_PY), "-I", "-c", _WHISPER_RUN, str(track), str(tmp), model, names])
    try:
        hw = json.loads(tmp.read_text()) if getattr(r, "returncode", 1) == 0 else None
    except (OSError, ValueError):
        hw = None
    tmp.unlink(missing_ok=True)
    if hw is None:
        log(f"  !!! word timing failed for {track.name}: the talk prompts quote only whole lines")
        return [None] * len(bw)
    times = [None] * len(bw)
    sung = [j for j, w in enumerate(bw) if j >= int(song.get("from_word") or 0) and
            not (song and (w.startswith("[") or w.endswith("]")))]
    sm = difflib.SequenceMatcher(None, [_norm(w) for w, _ in hw], [_norm(bw[j]) for j in sung], autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            times[sung[blk.b + k]] = hw[blk.a + k][1]
    cp.write_text(json.dumps({"k": key, "t": times}))
    return times


# 10-29 user: "the audio clip starts in the middle of a word... you have to at least stop on a word boundary, better
# yet, you should cut up the talking by sentences with actual space in between them" (Helen's 4785 opened inside
# "money which"; a cut moved only to a pause within 0.6 s, else stayed where the director's second fell)
SENT_END = re.compile(r"[.!?][\"”’')\]]*$")
_CUTS = {}


def cut_points(book: Path, stem: str, voices: Path) -> tuple:
    """(sentence breaks, word breaks): track seconds, sorted - each the quietest moment between one book word's start
    and the next's (word_times on this track), a sentence break where the first word ends a sentence."""
    import numpy as np
    k = (str(voices), voices.stat().st_mtime_ns if voices.exists() else 0)
    if k in _CUTS:
        return _CUTS[k]
    f = book / "chapters" / f"{stem}.txt"
    bw = _WORD.findall(f.read_text(encoding="utf-8")) if f.exists() else []
    times = word_times(book, stem, track=voices) if bw and voices.exists() else []
    env = _envelope(voices) if times else np.zeros(0)
    sm = np.convolve(env, np.ones(8) / 8, mode="same") if len(env) else env
    sent, word = [], []
    known = [(j, x) for j, x in enumerate(times) if x is not None]
    for (j, a), (j2, b) in zip(known, known[1:]):
        if j2 != j + 1 or b - a < 0.15:
            continue
        lo, hi = int((a + 0.12) * 100), int(b * 100)
        g = (lo + int(np.argmin(sm[lo:hi]))) / 100 if hi > lo and hi <= len(sm) else (a + b) / 2
        (sent if SENT_END.search(bw[j]) else word).append(round(g, 2))
    _CUTS.clear()
    _CUTS[k] = (sent, sorted(sent + word))
    return _CUTS[k]


def snap_cut(t: float, lo: float, hi: float, pts: tuple | None, env=None, reach: float = 3.0) -> float:
    """A cut inside someone's speech: at the sentence break nearest t (within `reach`, inside [lo, hi]); else the
    nearest break between two words (within 1 s); else (no word times) the nearest real pause (_pause_near)."""
    if pts:
        for cand, r in ((pts[0], reach), (pts[1], 1.0)):
            ok = [c for c in cand if lo <= c <= hi and abs(c - t) <= r]
            if ok:
                return min(ok, key=lambda c: abs(c - t))
    return _pause_near(env, t, lo, hi) if env is not None else t


def spoken_words(book: Path, stem: str, tl: list, lines: list, t: float, d: float, times: list | None = None) -> str:
    """The book's words of `lines` (timeline entries, (start, end, entry)) said between t and t + d (word_times),
    in the book's spelling and without its quotation marks; a word heard nowhere takes its neighbours' place."""
    if not lines:
        return ""
    bw, rng = _book_align(book, stem, tl)
    times = times if times is not None else word_times(book, stem)
    idx = {id(x): i for i, x in enumerate(tl)}
    out = []
    for a_, b_, x in lines:
        i = idx.get(id(x))
        if i is None or rng[i] is None:
            continue
        lo, hi = rng[i]
        if a_ >= t - 0.5 and b_ <= t + d + 0.5:     # the whole line is in the clip: all its words, no timing needed
            out.append(" ".join(bw[lo:hi + 1]))
            continue
        sel, last = [], None                # a long line the clip's edge cuts: its words heard inside the clip
        for j in range(lo, hi + 1):
            tj = times[j] if j < len(times) and times[j] is not None else last
            last = tj
            if tj is not None and t - 0.15 <= tj < t + d - 0.05:
                sel.append(j)
        if sel:                             # a line that starts (ends) at the clip's edge: from (to) its first (last)
            a0 = lo if a_ >= t - 0.5 else min(sel)          # word (10-29: Whisper put "No," 0.4 s before the cut)
            b0 = hi if b_ <= t + d + 0.5 else max(sel)
            out.append(" ".join(bw[a0:b0 + 1]))
    txt = re.sub(r"[“”\"‘’]|(?<!\w)'|'(?!\w)", "", " ".join(out))
    if song_of(book):                   # (11-08: a talk clip was told to say "... song. [Pre-Chorus]")
        txt = re.sub(r"\[[^\]]*\]", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


def sentences(tl: list) -> list:
    """Every sentence of the chapter: (start, end, speaker, kind, words), each sentence's times estimated from its word
    position in its timeline entry (an entry is a paragraph or a spoken line; the pace is steady)."""
    out = []
    for i, x in enumerate(tl):
        t, nxt = float(x["t"]), float(tl[i + 1]["t"]) if i + 1 < len(tl) else float(x["t"]) + 0.4 * len(x["text"].split())
        sents = [z for z in re.split(r"(?<=[.!?;])\s+", x["text"].strip()) if z]
        n = sum(len(z.split()) for z in sents) or 1
        done = 0
        for z in sents:
            ts = t + (nxt - t) * done / n
            done += len(z.split())
            out.append((ts, t + (nxt - t) * done / n, x.get("speaker") or "narrator", x.get("kind") or "narration", z))
    return out


TAG_WORDS = 8                       # a narration entry this short between two lines of one speaker is a speech tag


SEAT_NEAR = re.compile(r"\s+(?:beside|by|next to|near|close to|at the (?:foot|side|head) of|in front of)\s+(?:the|his|her|a)\s+"
                       r"(?:[\w-]+\s+){0,2}?(?:chairs?|armchairs?|sofas?|settees?|couch|beds?|bench|stools?)\b", re.I)
SEAT_WORD = re.compile(r"\b(chairs?|armchairs?|sofas?|settees?|couch\w*|beds?|bench\w*|stools?|seats?)\b", re.I)


def _no_seats(sentence: str) -> str:
    """A room sentence without its seats, item by item (a close-up's glimpse of the room: a chair behind the face sat
    the speaker down). 10-31: whole sentences went, and "a Victorian study with a fireplace, a desk, a leather
    armchair, and a window overlooking London" took the fireplace and the London window with its armchair: Roylott's
    close-up got a wooden mantel and a window onto fields."""
    if not SEAT_WORD.search(sentence):
        return sentence
    end = "." if sentence.rstrip().endswith(".") else ""
    keep = [p for p in re.split(r",\s*", sentence.rstrip().rstrip(".;")) if not SEAT_WORD.search(p)]
    return (", ".join(keep) + end) if keep and keep[0] == sentence.split(",")[0] else ""


SIDE_WORDS = (("far left", 0.0), ("centre-left", 1.5), ("center-left", 1.5), ("left", 1.0), ("far right", 4.0),
              ("centre-right", 2.5), ("center-right", 2.5), ("right", 3.0), ("centre", 2.0), ("center", 2.0),
              ("middle", 2.0))


def _blocking_sides(text, names) -> dict:
    """{name: position left->right} from a scene's blocking ("Helen Stoner seated centre-left ...; Sherlock Holmes
    standing centre-right ...; Doctor Watson seated on the right") - each one's own clause, its first side word."""
    out = {}
    for part in re.split(r"[;.]|,\s+(?=[A-Z])", str(text or "")):
        for n in names or ():
            toks = [n] + [w for w in str(n).split() if len(w) > 3 and w not in ("Doctor", "Miss", "Mister")]
            if n in out or not any(re.search(rf"\b{re.escape(t)}\b", part) for t in toks):
                continue
            low = part.lower()
            hit = next((v for w, v in SIDE_WORDS if re.search(rf"\b{w}\b", low)), None)
            if hit is not None:
                out[n] = hit
    return out


def _turn_cuts(tl: list) -> dict:
    """The timeline's entry starts sorted by what a cut there would do: "inside" = inside one speaker's turn (their
    next line after a short tag like "said he", or that tag itself); "change" = where the speaker changes or a
    narration paragraph begins."""
    inside, change = set(), set()
    for i, x in enumerate(tl):
        t = float(x["t"])
        prev = tl[i - 1] if i else None
        if x.get("kind") == "quote":
            p1 = prev
            p2 = tl[i - 2] if i >= 2 else None
            tag = p1 is not None and p1.get("kind") != "quote" and len(str(p1.get("text", "")).split()) <= TAG_WORDS
            if (p1 and p1.get("kind") == "quote" and p1.get("speaker") == x.get("speaker")) or \
                    (tag and p2 and p2.get("kind") == "quote" and p2.get("speaker") == x.get("speaker")):
                inside.add(t)                       # the same speaker again, after at most a short tag
            elif prev is None or prev.get("speaker") != x.get("speaker"):
                change.add(t)
        else:
            nxt = tl[i + 1] if i + 1 < len(tl) else None
            short = len(str(x.get("text", "")).split()) <= TAG_WORDS
            if short and prev and nxt and prev.get("kind") == nxt.get("kind") == "quote" and \
                    prev.get("speaker") == nxt.get("speaker"):
                inside.add(t)                       # the tag between two lines of one speaker
            elif not short:
                change.add(t)
    return {"inside": inside, "change": change}


def passages(tl: list, t0: float, t1: float, mx: float = PASSAGE_MAX, forced: tuple = (), sent: list | None = None) -> list:
    """[(start, end)] covering [t0, t1): cut at timeline entries (a paragraph or a spoken line) once a passage has
    reached 60% of `mx`, and inside an entry at a sentence when one entry alone runs past `mx`; always cut at the
    `forced` times (the scenes' starts: no passage spans two scenes)."""
    forced = sorted(f for f in forced if t0 + 0.5 < f < t1 - 0.5)
    if forced:
        out, a = [], t0
        for f in forced + [t1]:
            out += passages(tl, a, f, mx, sent=sent)
            a = f
        return out
    # 10-28 user: "the passage boundary has to be more flexible to fall at an actual shot boundary" - a cut inside one
    # speaker's turn ("Farintosh," / said he. / "Ah yes...") split one close-up into two shots from two keys. A cut
    # never falls inside a turn; a change of speaker is preferred; a passage may run to 1.2 x mx to reach one
    turn = _turn_cuts(tl)
    cuts = sorted({float(x["t"]) for x in tl if t0 < float(x["t"]) < t1})
    # inside an entry: at a REAL sentence break (cut_points, the silence between two sentences) when the words are
    # timed; the estimate by word position (sentences) put Helen's 28 s turn's cuts mid-word (10-29)
    marks = sorted(set(cuts) | ({ts for ts in sent if t0 < ts < t1} if sent else
                                {ts for ts, _, _, _, _ in sentences(tl) if t0 < ts < t1}))
    free = [c for c in cuts if c not in turn["inside"]]
    out, a = [], t0
    while t1 - a > 0.05:
        if t1 - a <= mx:
            out.append((a, t1))
            break
        ok = [c for c in free if c in turn["change"] and a + 0.6 * mx <= c <= a + 1.2 * mx] or \
             [c for c in free if a + 0.6 * mx <= c <= a + 1.2 * mx] or \
             [c for c in marks if a + 0.6 * mx <= c <= a + mx and c not in turn["inside"]] or \
             [c for c in marks if a + 2.0 <= c <= a + mx]
        b = (max(c for c in ok if c <= a + mx) if any(c <= a + mx for c in ok) else min(ok)) if ok else a + mx
        out.append((a, b))
        a = b
    return out


def load_timeline(book: Path, stem: str, chars: list | None = None) -> list:
    """The chapter's timeline with every speaker as their CAST name, by the registry ("Stoner" -> "Helen Stoner",
    "Watson" and "Narrator" -> "Doctor Watson"; 10-27: Helen's talk prompts said "Stoner speaks ... Helen Stoner
    listens with a closed mouth" and the model moved Holmes's lips). Nothing after it sees a second name for anyone;
    narration stays "narrator"."""
    R_ = RG.Book(book)
    tl = json.loads((book / "work" / f"{stem}.timeline.json").read_text())
    for x in tl:
        spk = x.get("speaker")
        if spk and spk != "narrator":
            x["speaker"] = (R_.person(spk) if x.get("kind") == "quote" else R_.person(spk, narrator=False)) or spk
    return tl


def look_noun(look: str) -> str:
    """What a look's own words call the one it describes: a person's "man", "woman", "boy" or "girl", else the last
    word of the look's head phrase (the words before "with", "of", "that", "who" or the first comma: "a large black
    raven with ..." is a raven), as the keys name a creature (shot_people.creature_phrase). "figure" only for no look.
    (12-26: a list of six animals stood here, anything else was "the figure", and a clip told "the figure on the
    right" beside a bird drew a second person: 37 first takes of one poem faulted "2 people, not 1".)"""
    head = (look or "").split(" wearing ")[0]
    m = re.search(r"\b(man|woman|boy|girl)\b", head, re.I)
    if m:
        return m.group(1).lower()
    ws = re.split(r"\s+(?:with|of|that|who)\s+|,", re.sub(r"^\s*(?:an?|the)\s+", "", head.strip(), flags=re.I))[0].split()
    return re.sub(r"\W", "", ws[-1]).lower() or "figure" if ws else "figure"


def describe(R_, w: str, dress: dict | None = None) -> str:
    """THE description of a person for the video model's words: "the man in the tweed shooting jacket" - one
    builder for actions, pose holds, talk and checks (10-27 audit: four builders, from different times and two
    sources). Their clothes now (the wardrobe), else their look's; carried things left out."""
    lk = MF._appearance(R_.look(w) or "")
    noun = look_noun(lk)
    parts = [x.strip() for x in garments(uncarried((dress or {}).get(w) or clothes_of(lk))).split(",")]
    cl = parts[0]
    for x in parts[1:]:                 # a lone adjective is not the garment (11-01: "Dull, unpolished star-iron armour"
        if len(cl.split()) > 2:         # gave every knight clip "the man in the dull")
            break
        # (11-24: "white, a high-waisted gown" gave "the woman in the white a high-waisted gown")
        cl = f"{cl} {re.sub(r'^(?:a|an|the|his|her|their|its)\s+', '', x, flags=re.I)}"
    cl = re.split(r"\s+(?:consisting of|including|worn over)\b", cl, 1)[0].strip()
    cl = re.sub(r"^(?:(?:a|an|the|his|her|their|its)\s+)?(?:usual\s+)?", "", cl, flags=re.I)   # (10-27: "in the her usual")
    return f"the {noun.lower()} in the {cl[0].lower() + cl[1:]}" if cl else f"the {noun.lower()}"


def _problem(book: Path, log, msg: str) -> None:
    """Something the job could only work around: in the log at once and in the job's list of problems, so a finished
    job says it (10-27 audit: fallbacks that only logged, and the job said "done")."""
    log(f"!!! {msg}")
    if SHOTS_AS:                        # (a plan made beside the book's own: the book's job has no part in it)
        return
    try:
        sys.path.insert(0, str(HERE.parent))
        from tts_reader import bookcaster as BC
        if hasattr(BC, "degrade"):
            BC.degrade(book, msg)
    except Exception:                                   # noqa: BLE001 - reporting must never stop the job
        pass


def _who_full(spk: str, names: list) -> str:
    """A timeline speaker ("Holmes", "Stoner") as a cast name ("Sherlock Holmes", "Helen Stoner")."""
    if not spk or spk == "narrator":
        return ""
    return next((w for w in names if w == spk), None) or next(
        (w for w in names if re.search(rf"\b{re.escape(spk)}\b", w, re.I)), spk)


PERSON_WORD = re.compile(r"\b(he|she|they|him|her|them|his|hers|their|man|woman|men|women|lady|gentleman|girl|boy|"
                         r"figure|person|people)\b", re.I)


NAME_FILLER = {"the", "and", "old", "young", "little", "big", "mrs", "miss", "sir", "lady", "lord", "aunt", "uncle"}


def _people_words(text: str, cast=()) -> str:
    """Only the sentences of a picture that are about a person (a cast name or a person word): "a case-book sits on
    the surface" says nothing about anyone's posture."""
    # (a name's own words, never its article: "The Mate" made every sentence with "the" in it one about a person,
    # "a bench sits against the back wall" someone sitting, and 25 shots of one song were sent back for it, 11-28)
    names = [w for c in cast or () for w in [c, *str(c).split()] if len(w) > 2 and w.lower() not in NAME_FILLER]
    keep = [z for z in re.split(r"(?<=[.;!?])\s+", str(text or ""))
            if PERSON_WORD.search(z) or any(re.search(rf"\b{re.escape(n)}\b", z, re.I) for n in names)]
    return " ".join(keep)


def _no_place_words(text, places=()) -> str:
    """A picture's words without any place's name - a title can imply a posture or a piece of furniture ("Sitting
    Room", "Bedroom", "Huddle Room"), and a posture check must read the people only (10-28 user: handle whatever a
    setting's title implies, not one room). Longest names first, with and without "(inside)"/"(outside)"."""
    t = str(text or "")
    names = set()
    for p in places or ():
        if not p:
            continue
        base = re.sub(r"\s*\((inside|outside)\)$", "", str(p)).strip()
        ws = base.split()
        names |= {str(p), base} | {" ".join(ws[i:]) for i in range(1, len(ws))}   # its short forms: "the sitting room"
    for w in sorted(names, key=len, reverse=True):
        t = re.sub(r"(?<!\w)" + re.escape(w) + r"(?!\w)", " ", t, flags=re.I)
    return t


def _mend(reply: str, faults: list, cast: list, ask, named_in) -> str | None:
    """The director's answer with each sentence-level fault left after its retries mended by one short question
    (11-01 user: "do that last, like an extra final retry step"): an effect with no source ("'fire' does not say where
    it comes from": "where does the fire come from?") and a name in a setting (that one sentence rewritten without it;
    the old last resort deleted the sentence - the wrist close-up's whole subject). -> the new reply, or None."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else None
        shots = [x for x in data["shots"] if isinstance(x, dict)]
    except (ValueError, KeyError, TypeError):
        return None
    changed = False
    for f in faults:
        fire = re.match(r"shot (\d+): '([^']+)' does not say where it comes from", f)
        name = re.match(r"shot (\d+)'s setting names (.+?): where people", f)
        i = int((fire or name).group(1)) - 1 if (fire or name) else -1
        if not 0 <= i < len(shots):
            continue
        x = shots[i]
        if fire:
            w = fire.group(2)
            act = str(x.get("action") or "")
            sent = next((z for z in re.split(r"(?<=[.;])\s+", act)
                         if re.search(rf"\b{re.escape(w)}\b", z, re.I) and not re.search(r"\bfrom\b", z)), "")
            if not sent:
                continue
            ans = str(ask(f'A shot of a film: "{sent}" Where does the {w} come from? Answer with a few words starting '
                          f'with "from" and naming the thing or person it comes out of. The answer only.') or ""
                      ).strip().split("\n")[0]
            ans = ans.strip(' "\'.').rstrip(".")
            if ans.lower().startswith("from ") and len(ans) <= 60:
                x["action"] = act.replace(sent, re.sub(rf"\b({re.escape(w)})\b", rf"\1 {ans}", sent, count=1, flags=re.I))
                changed = True
        else:
            st = str(x.get("setting") or "")
            for sent in [z for z in re.split(r"(?<=[.;])\s+", st) if named_in(z, cast)]:
                ans = str(ask("Rewrite this sentence from a film shot's description of the scene so that it names nobody: "
                              "call a person by a plain description (a woman in black, a tall man), never by name. Keep "
                              f"everything else. The sentence only.\n\n{sent}") or "").strip().split("\n")[0].strip(' "')
                if ans and not named_in(ans, cast) and len(ans) < 2 * len(sent) + 40:
                    st = st.replace(sent, ans)
                    changed = True
            x["setting"] = st
    if not changed:
        return None
    return reply[:m.start()] + json.dumps(data) + reply[m.end():]


def row_keys(shots: list) -> list:
    """Each action shot's key is its own staging row through compose() - the picture, as a chain head's (11-06,
    CHANGES 63: the separately written opening picture put end states and stray people in the key, and had no facing
    words; the row's own picture kept them out). The shot's action stays the LTX line."""
    for x in shots:
        if isinstance(x, dict) and x.get("kind") == "action":
            x["keyshot"] = str(x.get("picture") or "")
    return shots


# 11-05 (loop P47/P48, user: "lock in the best known setup"): an action passage's continuous physical action is played
# as a CHAIN of one-move clips, each starting on the last frame of the take picked before it. The chain ask (P47's C4,
# one user message after the director's answer) writes the lines; its head key is the first replaced shot's own
# staging row through compose() (G5 route a), with each thing's look (CHANGES 55, 56). Filled with str.replace (the
# text has JSON braces). 11-05 user, on "runs forward" read as toward the camera: "the direction should be runs toward
# the dragon" - the one rule added to C4, in general words
CHAINS = os.environ.get("BOOKCASTER_CHAINS", "1") != "0"
CHAIN_ASK = """You plan the ACTION CHAINS of one passage of a film made from a book. The passage, as the film's director was given it:

{q0}

The director has cut this passage into these shots (start in seconds from the passage's start, kind, who is in it):
{shot_list}

How the director staged the shots that are not talk (who is where, and the things set up for them):
{staging}

The look to call each one by in the lines:
{looks}

The video model makes each clip from ONE short line of words, starting from the last picture of the clip before it: it plays one move in a clip well and loses a second one, and a line whose move does not fit that last picture goes wrong. Wherever the passage tells one continuous physical action of more than one step (one move leading straight into the next, by the same bodies or things), write that action as a CHAIN:
- "lines": the moves in the order the passage tells them, ONE move to a line, at most four lines, written from the passage's own words: where one sentence holds two moves, they are two lines. Two things the passage tells as happening at the same time are two moves too: one line each, in the order a viewer would see them. A move the passage tells as repeated is one line for each time it is seen, at most two. A breath or a look that goes with a move is its own line only if a viewer could see it alone; else leave it out. Each line is one plain sentence of at most 25 words: who moves, the move, and where it leaves them or the thing it reaches. Each line starts from how the line before left things, the first from the opening picture, the first shot's staging as the director wrote it: when the one moving is no longer as they were there, the line says how they are as it begins, and a hand that takes hold of something is free first. An effect the move itself makes where it lands may go in the same line. When one body's move changes another (knocks down, pushes, lifts), the line says how the one moving is as the move ends too, so that only the one it reaches changes. When the move goes toward, at or away from another body, or that body is close by it, the line names that body too, with where it is, so that it is not lost between clips; someone who only watches from apart is not named.
- A move that goes somewhere is told by where it goes relative to someone or something in the picture: toward, away from, past or around them. Never forward, back, left or right on their own: the video model reads those from the viewer.
- "head": only when the FIRST shot's staging, as the director wrote it, would not let the first line start (someone the first line needs is missing from it, or does not hold what they must hold, or a thing the lines act on is not in it or not where the move needs it), give that shot's staging again with only that mended, in the same fields: {"people": [{"name": "...", "side": "...", "pose": "...", "at": "...", "facing": "...", "holds": "..."}], "setting": "..."}. Keep its people as they are, add only someone the first line needs, and no one who comes in later. The setting holds things and light only, never a person. Otherwise "head" is {}.
- "things": for every thing the lines act on and every thing anyone in the first shot holds, how it looks in the opening picture, before any line changes it, so that a painter draws the right object: its shape, material, size, colour and state in at most 12 plain words, without the book's name for it. A change the lines make is never in its look. Only things in the passage or the staging.
- "shots": the numbers of the director's consecutive shots whose time this action covers. None of them is a talk shot. The chain takes their place. A cut to someone only watching, or to another place, is not part of a chain.
- The video model reads each line alone and knows no names: call each one by the look given for them above, the same in every line. Never a name, never he, she, it or they, and never begin a line with his, her, its or their.
- Only what the passage and the staging tell: no side, place or detail it does not give, and nothing from after it.
- "from_last_shot": true only when the first line goes straight on from the director's last shot before this passage, with no cut in time; else false.
A single move, talk and quiet moments are not chains. Reply with JSON only: {"chains": [{"lines": ["...", "..."], "head": {}, "things": {"<name of the thing>": "<how it looks>"}, "shots": [3, 4], "from_last_shot": false}]}, or {"chains": []} when there is none."""
CHAIN_OPEN = re.compile(r"^(his|her|its|their)\b", re.I)
CHAIN_PRON = re.compile(r"\b(he|she|it|they)\b", re.I)


def _chain_message(q0: str, shots: list, looks: dict) -> str:
    """The chain ask filled from the director's question (its shot count line left out) and its composed shots."""
    q0b = "\n".join(x for x in q0.replace("{fix}", "").split("\n") if not re.fullmatch(r"About \d+ to \d+ shots\..*", x))

    def names(x):
        if x.get("kind") == "talk":
            return str(x.get("speaker") or "").strip() or "nobody"
        return ", ".join(str(p.get("name")) for p in x.get("people") or [] if isinstance(p, dict) and p.get("name"))

    def prow(p_):
        return (f"{p_.get('name')} ({p_.get('side')}, {p_.get('pose')}, {p_.get('at')}, facing {p_.get('facing')}, "
                f"holds {p_.get('holds') or 'nothing'})")
    sl = "\n".join(f"{n}. {float(x.get('start') or 0):.1f} s {x.get('kind')}: {names(x)}" for n, x in enumerate(shots, 1))
    stg = "\n".join(f"{n}. " + "; ".join(prow(p_) for p_ in x.get("people") or [] if isinstance(p_, dict))
                    + (f"; setting: {x.get('setting')}" if x.get("setting") else "")
                    for n, x in enumerate(shots, 1) if x.get("kind") != "talk")
    lk = "\n".join(f"{w} = {v}" for w, v in looks.items())
    return CHAIN_ASK.replace("{shot_list}", sl).replace("{staging}", stg).replace("{looks}", lk).replace("{q0}", q0b)


def _chain_faults(reply: str, shots: list, cast: list, named_in, looks: dict) -> tuple:
    """P47's C4 format faults -> (all faults, per-chain faults, the chains or None)."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except ValueError:
        d = None
    if not isinstance(d, dict) or not isinstance(d.get("chains"), list):
        return ["the reply is not JSON with a \"chains\" list"], [], None

    def looked(t):
        return [w for w in cast if looks.get(w) and looks[w].lower() in str(t or "").lower()]
    out, per, seen = [], [], {}
    for j, c in enumerate(d["chains"], 1):
        f = []
        if not isinstance(c, dict):
            f.append(f"chain {j} is not an object")
            out += f
            per.append(f)
            continue
        sh = c.get("shots")
        mem = []
        if not isinstance(sh, list) or not sh or not all(isinstance(x, int) for x in sh):
            f.append(f"chain {j}: \"shots\" is not a list of shot numbers")
        else:
            if any(x < 1 or x > len(shots) for x in sh):
                f.append(f"chain {j}: shots {sh} are out of range (1-{len(shots)})")
            if sh != list(range(sh[0], sh[0] + len(sh))):
                f.append(f"chain {j}: shots {sh} are not consecutive")
            tk = [x for x in sh if 1 <= x <= len(shots) and str(shots[x - 1].get("kind")) == "talk"]
            if tk:
                f.append(f"chain {j}: shot(s) {tk} are talk shots")
            ov = sorted({x for x in sh if x in seen})
            if ov:
                f.append(f"chain {j}: shot(s) {ov} are also in chain {seen[ov[0]]}")
            for x in sh:
                seen.setdefault(x, j)
            mem = list(dict.fromkeys(w for x in sh if 1 <= x <= len(shots) for w in shots[x - 1].get("who") or []))
        hd = c.get("head")
        if hd not in (None, {}):
            if not isinstance(hd, dict):
                f.append(f"chain {j}: \"head\" is not an object")
            else:
                pp = hd.get("people")
                if not isinstance(pp, list) or not all(isinstance(p_, dict) and all(isinstance(v_, str) for v_ in p_.values())
                                                       for p_ in pp):
                    f.append(f"chain {j}: \"head\" people must be a list of objects with string fields")
                else:
                    bad = [str(p_.get("name")) for p_ in pp if p_.get("name") not in cast]
                    if bad:
                        f.append(f"chain {j}: \"head\" people {', '.join(bad)} are not names from the cast "
                                 f"({', '.join(cast)})")
                if not isinstance(hd.get("setting", ""), str):
                    f.append(f"chain {j}: \"head\" setting must be a string")
                elif named_in(hd.get("setting") or "", cast) or looked(hd.get("setting")):
                    f.append(f"chain {j}: \"head\" setting has a person in it: the setting holds things and light only")
        th = c.get("things")
        if th is not None:
            if not isinstance(th, dict) or not all(isinstance(k_, str) and isinstance(v_, str) for k_, v_ in th.items()):
                f.append(f"chain {j}: \"things\" must be an object of name to look")
            else:
                long_ = [k_ for k_, v_ in th.items() if len(v_.split()) > 16]
                if long_:
                    f.append(f"chain {j}: the look of {', '.join(long_)} is over 16 words (at most 12)")
        ln = c.get("lines")
        if not isinstance(ln, list) or not ln:
            f.append(f"chain {j}: \"lines\" is empty")
        else:
            if len(ln) > 4:
                f.append(f"chain {j} has {len(ln)} lines (at most 4)")
            if len(ln) == 1:                    # (the ask's own rule: a single move is not a chain)
                f.append(f"chain {j} has one line: a single move is not a chain, leave it out")
            for i, l in enumerate(ln, 1):
                if not isinstance(l, str):
                    f.append(f"chain {j} line {i} is not a sentence")
                    continue
                if CHAIN_OPEN.match(l.strip()):
                    f.append(f"chain {j} line {i} begins with {CHAIN_OPEN.match(l.strip()).group(0)}")
                o_ = [w for w in cast if w not in mem and (w in named_in(l, cast) or w in looked(l))]
                if o_ and mem:
                    f.append(f"chain {j} line {i} has {', '.join(o_)}, who is not in the shots it takes the place of")
                nm = named_in(l, cast)
                if nm:
                    f.append(f"chain {j} line {i} names {', '.join(nm)}")
                pr = sorted({x.group(0) for x in CHAIN_PRON.finditer(l)})
                if pr:
                    f.append(f"chain {j} line {i} has the pronoun {', '.join(pr)}")
                if len(l.split()) > 30:
                    f.append(f"chain {j} line {i} has {len(l.split())} words (at most 25)")
        out += f
        per.append(f)
    return out, per, d["chains"]


def ask_chains(q0: str, shots: list, cast: list, named_in, looks: dict, ask, cache: Path, log=print) -> list:
    """The chain ask for one passage (as P47 ran it: one re-ask on format faults; a chain still faulted is dropped,
    every chain when the re-ask came back the same). Cached by the message in `cache`. -> the kept chains."""
    msg = _chain_message(q0, shots, looks)
    k = MF._h(msg + "|faults 2")                # (the fault rules are part of what was kept)
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if got.get("k") == k and isinstance(got.get("chains"), list):
        return got["chains"]
    msgs = [{"role": "user", "content": msg}]
    r = ask(msgs)
    f1, per, ch = _chain_faults(r, shots, cast, named_in, looks)
    calls = [{"reply": r, "faults": f1}]
    if f1:
        fix = "Your last answer broke the rules: " + "; ".join(f1) + ". Write it again, all the chains."
        r2 = ask(msgs + [{"role": "assistant", "content": r}, {"role": "user", "content": fix}])
        f2, per, ch = _chain_faults(r2, shots, cast, named_in, looks)
        calls.append({"ask": fix, "reply": r2, "faults": f2, "same_reply": r2 == r})
        if r2 == r:
            ch = None
    kept = [c for c, f in zip(ch or [], per) if not f and isinstance(c, dict)]
    log(f"  chains: {len(kept)} kept of {len(ch or [])}" + (f" (faults: {calls[-1]['faults'][:3]})" if calls[-1]["faults"] else ""))
    cache.write_text(json.dumps({"k": k, "message": msg, "calls": calls, "chains": kept}, indent=1))
    return kept


# 11-06 (CHANGES 73, loop E15): a chain only when its shot moves. On the_long_dark_between ~6 of 18 chains were a
# still view split into lines (a hull, bunks, plants, welds...): their 3 takes per line came out alike, ~40 takes
# spent for nothing. One short yes/no ask per chain the chain ask kept, on the chain's own lines; "no" leaves the
# director's shots as they were (single shots, as without the chain). An answer that is neither keeps the chain.
CHAIN_MOVES = os.environ.get("BOOKCASTER_CHAIN_MOVES", "1") != "0"
MOTION_ASK = ("A shot of a film, written for a video model as lines played one after another:\n{lines}\n"
              "Does this shot show a person, creature or object actually moving or acting (not a static view, "
              "lighting, or a held pose)? Answer yes or no.")


def chain_moves(chain: dict, ask, cache: Path, log=print) -> bool:
    """The motion ask for one chain -> True to keep it a chain. Cached in `cache` by the ask's text."""
    lines = [str(l.get("line") if isinstance(l, dict) else l).strip() for l in chain.get("lines") or []]
    msg = MOTION_ASK.replace("{lines}", "\n".join(f"{i}. {l}" for i, l in enumerate(lines, 1)))
    k = MF._h(msg)
    got = json.loads(cache.read_text()) if cache.exists() else {}
    if k not in got:
        r = ask([{"role": "user", "content": msg}])
        m = re.search(r"\b(yes|no)\b", str(r or ""), re.I)
        got[k] = {"lines": lines, "reply": r, "moves": not (m and m.group(1).lower() == "no")}
        cache.write_text(json.dumps(got, indent=1))
    if not got[k]["moves"]:
        log(f"  chain over shots {chain.get('shots')} left as single shots (no motion): {lines[0][:80]}")
    return got[k]["moves"]


def chain_heads(shots: list, chains: list, cast: list, crs: list, sides: dict, resolve) -> list:
    """Each chain's head shot: the first replaced shot's staging row composed (or the chain's mended `head`, composed
    the same way), `who` from that row only, the key from that picture (keyshot) with the things' looks.
    -> [(the replaced shot numbers, the head shot)]."""
    out = []
    for c in chains:
        sh = [x for x in c["shots"] if 1 <= x <= len(shots)]
        if not sh:
            continue
        x = shots[sh[0] - 1]
        hd = c.get("head") if isinstance(c.get("head"), dict) and c.get("head") else None
        if hd:
            row = {k_: v_ for k_, v_ in x.items() if k_ not in ("people", "setting", "who", "pose", "placed", "pose_end",
                                                                  "picture")}
            row.update(people=hd.get("people") or [], setting=hd.get("setting") or "")
            comp = compose(row, cast, crs, dict(sides), resolve, None)
        else:
            comp = dict(x)
        for k_ in ("moment", "keyshot", "key_kind", "_chain", "start", "speaker", "listener"):
            comp.pop(k_, None)
        lines = [str(l).strip() for l in c["lines"]]
        th = {k_: v_ for k_, v_ in (c.get("things") or {}).items() if str(k_).strip() and str(v_).strip()}
        comp.update(kind="action", keyshot=comp["picture"], action=lines[0], things=th,
                    chain={"lines": lines, "shots": sh, "head_amended": bool(hd)},
                    pose_end=shots[sh[-1] - 1].get("pose_end") or comp.get("pose_end"))
        out.append((sh, comp))
    return out


def apply_chains(es: list, by: dict, log=print) -> list:
    """After the set sheets (11-05: everything the director planned outside a chain stays exactly as it planned it,
    set sheets and later passages included): the moments cut from one chain's replaced shots - and only those, every
    moment carrying that chain's tag - become ONE moment with the chain's head shot, from the first one's start to
    the next moment's start. The first moment's id is kept (its set sheet). -> the moments; `by` changed in place."""
    out, done, i = [], set(), 0
    sp = _spans(es)
    while i < len(es):
        e = es[i]
        tag = ((by.get(e["id"]) or [{}])[0]).get("_chain")
        if not tag or tag["key"] in done:
            out.append(e)
            i += 1
            continue
        j = i
        while j < len(es) and (((by.get(es[j]["id"]) or [{}])[0]).get("_chain") or {}).get("key") == tag["key"]:
            j += 1
        grp = es[i:j]
        d = sum(sp[x["id"]] for x in grp)
        s0 = by[e["id"]][0]
        cs = dict(tag["shot"])
        cs.update(id=s0["id"], dur=d, place=s0.get("place"), kind="action",
                  framing=cs.get("framing") if cs.get("framing") in ("wide", "medium", "close") else "medium")
        for x in grp[1:]:
            by.pop(x["id"], None)
        by[e["id"]] = [cs]
        out.append(dict(e, kind="action", dur=d, who=cs.get("who") or []))
        done.add(tag["key"])
        log(f"{cs['id']} ({d:.1f} s): chain of {len(cs['chain']['lines'])} line(s) over {len(grp)} moment(s) of the "
            f"director's shots {cs['chain']['shots']}")
        i = j
    for e in out:                       # a single action shot keyed from its opening staging (CHANGES 70), also
        for x in by.get(e["id"]) or []:     # after the sheets: they and every talk and quiet shot see the director's
            if x.get("_open"):
                x.update(json.loads(json.dumps(x.pop("_open"))))     # (each moment cut from the shot: its own)
                e["who"] = x["who"]
    for v in by.values():
        for x in v:
            x.pop("_chain", None)
            x.pop("_open", None)
    return out


# 11-06 (CHANGES 70, loop E6-E8; user OK to build): a single action shot's key opens BEFORE its action. The director's
# row is a placement record, and on the row route (63) keys drew the action's end (the poker already in hand), lacked
# what it uses (the bag, the book's drawer) or who it needs (the onlookers' actor). One ask per shot after the
# director, in the row's own fields; its reply only keys that shot (apply_chains), the director's history untouched.
# On E8's 22 shots: better keys on 10, worse on 1, cockpit 15/15 kept. Asked as the loop asked it (2 tries, one
# re-ask when the setting names someone, then the director's setting; not JSON twice: the director's row)
OPENING = os.environ.get("BOOKCASTER_OPENING", "1") != "0"
OPENING_ASK = (
    'One shot of a film. What happens in it: "{action}". The director staged its opening picture as: {people}; setting: "{setting}". '
    'Give the staging of the picture at the instant just before this action changes anything: everyone the action needs is in the picture; '
    'each one is where the action can start from, in the pose they have before it, holding what they will use as they will use it; every '
    'thing the action uses is already there, within reach, in the state it has before the action; whoever moves is ready to move, the moving '
    'part short of what it acts on; nothing is yet touched, struck, taken, fallen, broken, opened, emptied, worn or changed by this action. '
    'Keep everyone\'s place, side and facing as the director gave them unless the action cannot start from it. Add only someone the action '
    'needs, from these names: {cast}. Anyone the action needs who has none of these names goes in "others": a short look (what kind of person, '
    'their clothes, at most 12 words, no name), with side, pose, at, facing, holds. Give each person a "state": how anything they wear or hold '
    'sits on them before the action, a few words, or empty. Write the setting again under the same rule: every thing the action takes, opens, '
    'moves, uses or changes is where and as it is before the action, even where the director\'s setting says otherwise. Things and light only, '
    'never a person. "before": for every thing the action uses, where it is and in whose hands just before the action, one short line each; '
    'then "people", "others" and "setting", written to agree with "before". A thing the action takes from inside or under something is there, out of '
    'sight, and not in the setting; a thing someone in the action uses is in that one\'s hands or within their reach, not anyone else\'s. '
    'Reply with JSON only: {{"before": ["..."], "people": [{{"name": "", "side": "", "pose": "", "at": "", "facing": "", "holds": "", "state": ""}}], '
    '"others": [{{"look": "", "side": "", "pose": "", "at": "", "facing": "", "holds": ""}}], "setting": "..."}}.')
OPENING_LOOK = ("In one shot of a film: {action}. Describe {name} as a painter would see them: what kind of person, their "
                "clothes, at most 12 words, no name.")
_ROW = ("name", "side", "pose", "at", "facing", "holds")
_OTHER = ("look", "side", "pose", "at", "facing", "holds")


def opening_staging(action: str, row: dict, cast: list, resolve, named_in, ask) -> dict:
    """One shot's opening ask -> its record: "mended" ({"before", "people", "others", "setting"}, or None: the
    director's row), and what the checks did. `ask(messages, max_tokens)` -> the reply."""
    ppl = json.dumps([{k: str(p_.get(k) or "") for k in _ROW} for p_ in row.get("people") or [] if isinstance(p_, dict)])
    q = OPENING_ASK.format(action=action, people=ppl, setting=row.get("setting") or "", cast=", ".join(cast))
    rec = {"q": q, "tries": [], "moved_to_others": [], "dropped": [], "fallback": None, "mended": None}
    d = None
    for _ in range(2):
        rep = ask([{"role": "user", "content": q}], 1500)
        m = re.search(r"\{.*\}", rep or "", re.S)
        try:
            d = json.loads(m.group(0)) if m else None
        except ValueError:
            d = None
        d = d if isinstance(d, dict) and isinstance(d.get("people"), list) else None
        bad = bool(d) and (not isinstance(d.get("setting", ""), str) or bool(named_in(d.get("setting"), cast)))
        rec["tries"].append({"raw": rep, "json": bool(d), "setting_names_person": bad})
        if d and not bad:
            break
    if not d:
        rec["fallback"] = "no JSON twice: the director's row"
        return rec
    if rec["tries"][-1]["setting_names_person"]:
        rec["fallback"] = "setting named a person twice: the director's setting"
        d["setting"] = row.get("setting") or ""
    people, others = [], [o for o in d.get("others") or [] if isinstance(o, dict)]
    for p_ in d["people"]:
        if not isinstance(p_, dict):
            continue
        w = resolve(p_.get("name"))
        if w:
            people.append(dict(p_, name=w))
            continue
        lk = ask([{"role": "user", "content": OPENING_LOOK.format(action=action, name=p_.get("name"))}], 60)
        lk = str(lk or "").strip().strip('"').rstrip(".")
        rec.setdefault("look_asks", []).append({"name": p_.get("name"), "look": lk})
        if lk and len(lk.split()) <= 12:
            others.append(dict({k: p_.get(k, "") for k in _OTHER}, look=lk))
            rec["moved_to_others"].append(p_.get("name"))
        else:
            rec["dropped"].append(p_.get("name"))
    rec["mended"] = {"before": d.get("before"),
                     "people": [{k: str(p_.get(k) or "") for k in _ROW + ("state",)} for p_ in people],
                     "others": [{k: str(o.get(k) or "") for k in _OTHER} for o in others],
                     "setting": str(d.get("setting") or "")}
    return rec


def opening_keys(shots: list, actions: list, cast: list, crs: list, sides: dict, resolve, named_in, ask, cache: Path,
                 log=print) -> int:
    """Each single action shot (not in a chain) of one passage: its opening ask (opening_staging, asked 4 at a time,
    cached in `cache` by the ask), the mended row composed as a chain head's is (the scene's sides, no carry), and the
    shot tagged "_open" with that staging and its key, for apply_chains. `actions`: the director's own action lines.
    -> how many shots were tagged."""
    got = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [(i, x) for i, x in enumerate(shots) if x.get("kind") == "action" and not x.get("_chain")]
    jobs = []
    for i, x in todo:
        ppl = json.dumps([{k: str(p_.get(k) or "") for k in _ROW} for p_ in x.get("people") or [] if isinstance(p_, dict)])
        jobs.append((i, x, MF._h(OPENING_ASK.format(action=actions[i], people=ppl, setting=x.get("setting") or "",
                                                    cast=", ".join(cast)))))
    new = [(i, x, k) for i, x, k in jobs if k not in got]
    if new:
        with ThreadPoolExecutor(4) as ex:
            for (i, x, k), rec in zip(new, ex.map(lambda j: opening_staging(actions[j[0]], j[1], cast, resolve,
                                                                            named_in, ask), new)):
                got[k] = rec
        cache.write_text(json.dumps(got, indent=1))
    n = 0
    for i, x, k in jobs:
        rec, m = got[k], got[k].get("mended")
        if rec.get("fallback") or rec.get("moved_to_others") or rec.get("dropped"):
            log(f"  shot {i + 1}: opening: {rec.get('fallback') or 'mended'}; moved to others "
                f"{rec.get('moved_to_others')}, dropped {rec.get('dropped')}")
        if not m:
            continue
        row = {k_: v_ for k_, v_ in x.items() if k_ not in ("people", "setting", "others", "who", "pose", "placed",
                                                            "pose_end", "picture", "keyshot", "_open")}
        row.update(people=m["people"], others=m["others"], setting=m["setting"])
        comp = compose(row, cast, crs, dict(sides), resolve, None)
        if comp.get("picture") and comp["picture"] != x.get("keyshot"):     # (an empty mend: as planned)
            x["_open"] = {k_: comp[k_] for k_ in ("people", "others", "setting", "who", "pose", "placed", "picture")}
            x["_open"]["keyshot"] = comp["picture"]
            n += 1
    return n


# 11-06 (CHANGES 71/72, loop E9-E10; user: "lock in E10"): a told-place (flashback) shot - one at a told place of
# the breakdown's cutaways while its teller tells it (direct's `others`/at_key) - shows the recalled event, not the
# teller standing in it. No new casting (USER_TASTE 11-06): one ask per told shot picks who was IN the event from the
# row's people plus every cast person with a LoRA; a returned person is kept only if resolved to a LoRA'd person AND
# named in the shot's own action words (Tier A, main's name-token rule: E10 wrong keeps 10->0 and 30->0). Everyone
# else is drawn from the words: the key gets the shot's action appended. Not a valid list twice: nobody kept (the
# user's default). Runs after the opening ask (CHANGES 70), so that ask cannot put the teller back; only the key
# (apply_chains' "_open") changes: talk, quiet and present-place shots, and the director's history, are untouched
TOLD_PEOPLE = os.environ.get("BOOKCASTER_TOLD_PEOPLE", "1") != "0"
TOLD_ASK = ('This shot shows what {teller} tells of: {action} at {place}. Which of these people were themselves IN what '
            'is shown (not only telling it or listening now)? {names}. For each one, give where they are in the '
            'picture, as the staging fields: name, side, pose, at, facing, holds. JSON list only.')


def _told_q(action: str, row: dict, teller: str, offered: list) -> str:
    return TOLD_ASK.format(teller=teller or "the narration", action=str(action or "").strip().rstrip("."),
                           place=re.sub(r"\s*\((inside|outside)\)$", "", str(row.get("place") or "")),
                           names=", ".join(offered))


def told_people(action: str, row: dict, teller: str, offered: list, loraed: list, resolve, named_in, ask) -> dict:
    """One told shot's ask -> its record: "kept" (staging rows of the LoRA'd people the ask put in the event and the
    action names), what was returned and why it went. `resolve`: name -> a LoRA'd person or None; `ask(messages,
    max_tokens)` -> the reply."""
    q = _told_q(action, row, teller, offered)
    rec = {"q": q, "tries": [], "kept": [], "no_lora": [], "not_named": [], "fallback": None}
    lst = None
    for _ in range(2):
        rep = ask([{"role": "user", "content": q}], 800)
        m = re.search(r"\[.*\]", rep or "", re.S)
        try:
            lst = json.loads(m.group(0)) if m else None
        except ValueError:
            lst = None
        rec["tries"].append({"raw": rep, "ok": isinstance(lst, list)})
        if isinstance(lst, list):
            break
    if not isinstance(lst, list):
        rec["fallback"] = "no JSON list twice: nobody kept"
        return rec
    for p_ in lst:
        if not isinstance(p_, dict):
            continue
        w = resolve(p_.get("name"))
        if not w or w not in loraed:
            rec["no_lora"].append(p_.get("name"))
        elif w in [z["name"] for z in rec["kept"]]:
            continue
        elif not named_in(action, [w]):
            rec["not_named"].append(w)
        else:
            rec["kept"].append(dict({k: str(p_.get(k) or "") for k in _ROW[1:]}, name=w))
    return rec


def told_keys(shots: list, actions: list, tellers: list, cast: list, crs: list, sides: dict, resolve_lora, resolve_in,
              named_in, loraed: list, ask, cache: Path, log=print) -> int:
    """Each told-place shot of one passage (tellers[i] not None; not talk, not in a chain): its ask (told_people,
    4 at a time, cached in `cache` by the ask), its staging (the opening's, else the director's row) cut to the kept
    people (a kept one the staging lacks takes the ask's row), composed as opening_keys does, the shot's action words
    appended to its key, and the shot tagged "_open" for apply_chains. `resolve_lora`: an asked name -> a LoRA'd
    person or None; `resolve_in(cast)` -> name -> that cast's name.
    -> how many shots were tagged."""
    got = json.loads(cache.read_text()) if cache.exists() else {}
    jobs = []
    for i, x in enumerate(shots):
        if tellers[i] is None or x.get("kind") == "talk" or x.get("_chain"):
            continue
        offered = list(dict.fromkeys([str(p_.get("name")) for p_ in x.get("people") or []
                                      if isinstance(p_, dict) and p_.get("name")] + list(loraed)))
        jobs.append((i, x, offered, MF._h(_told_q(actions[i], x, tellers[i], offered))))
    new = [j for j in jobs if j[3] not in got]
    if new:
        with ThreadPoolExecutor(4) as ex:
            for (i, x, _, k), rec in zip(new, ex.map(lambda j: told_people(actions[j[0]], j[1], tellers[j[0]], j[2],
                                                                           loraed, resolve_lora, named_in, ask), new)):
                got[k] = rec
        cache.write_text(json.dumps(got, indent=1))
    n = 0
    for i, x, _, k in jobs:
        rec = got[k]
        keep = [z["name"] for z in rec.get("kept") or []]
        base = x.get("_open") or x
        c2 = list(dict.fromkeys(list(cast) + keep))
        res = resolve_in(c2)
        ppl = [p_ for p_ in base.get("people") or [] if isinstance(p_, dict) and res(p_.get("name")) in keep]
        have = {res(p_.get("name")) for p_ in ppl}
        ppl += [z for z in rec.get("kept") or [] if z["name"] not in have]
        row = {k_: v_ for k_, v_ in x.items() if k_ not in ("people", "setting", "others", "who", "pose", "placed",
                                                            "pose_end", "picture", "keyshot", "_open")}
        row.update(people=ppl, others=base.get("others") or [], setting=base.get("setting") or "")
        comp = compose(row, c2, crs, dict(sides), res, None)
        pic, a = str(comp.get("picture") or "").rstrip(), str(actions[i] or "").strip()
        op = {k_: comp.get(k_) for k_ in ("people", "others", "setting", "who", "pose", "placed")}
        op.update(who=op["who"] or [], pose=op["pose"] or {}, placed=op["placed"] or [])
        if x.get("kind") == "action":
            op.update(picture=pic, keyshot=(pic + " " + a).strip())
        else:
            op["picture"] = (pic + " " + a).strip()
        x["_open"] = op
        log(f"  shot {i + 1}: told by {tellers[i]}: kept {keep}; dropped "
            f"{[w for w in (x.get('who') or []) if w not in keep]}"
            f"{'; ' + rec['fallback'] if rec.get('fallback') else ''}")
        n += 1
    return n


def _length_hint(i: int, a_: float, b: float, d: float, n: int) -> str:
    """How to mend a shot's length, in the director's own terms (start times). 11-01: "shot 3 lasts 6.9 s" left it to
    work out which start to move, and length was 12 of the 26 faults still there after three tries."""
    if d > SHOT_MAX:
        lo, hi = a_ + SHOT_MIN, b - SHOT_MIN
        add = f"start another shot between {lo:.1f} and {hi:.1f} s" if hi >= lo else f"start another shot near {(a_ + b) / 2:.1f} s"
        return add + (f", or start shot {i + 1} earlier" if i < n else "")
    # too short: the next shot starts later; or this one earlier, or it goes (11-01: shot 1 at 0.0 was told to
    # "start it earlier", which it can't)
    opts = ([f"start shot {i + 1} later"] if i < n else []) + \
           ([f"start it earlier", f"drop it and let shot {i - 1} run on"] if i > 1 else [])
    return ", or ".join(opts) or "make it longer"


START_GIVE = 0.6                 # the most a start is moved to make a short shot long enough


def _mend_starts(shots: list, sec: float) -> int:
    """A shot a little too short takes the time it lacks from a neighbour that has it to spare: the next shot starts
    later, or this one earlier. Only between shots that are not talk (a talk shot sits on its line), and only by
    START_GIVE at most. -> how many starts moved. (11-29: "shot 2 runs 1.7 s" sent three passages of a song back to
    the director twice each, who wrote the same starts again.)"""
    try:
        st = [float(x.get("start")) for x in shots]
    except (AttributeError, TypeError, ValueError):
        return 0
    if len(st) < 2 or any(b <= a_ for a_, b in zip(st, st[1:])) or st[-1] >= sec:
        return 0
    free = [x.get("kind") != "talk" for x in shots]
    moved = 0
    for i in range(len(st) - 1):                         # (the last shot runs to the passage's end: as it is)
        ends = st[1:] + [sec]
        lack = SHOT_MIN - (ends[i] - st[i])
        if not free[i] or lack <= 0.05 or lack > START_GIVE:
            continue
        if free[i + 1] and ends[i + 1] - st[i + 1] - lack >= SHOT_MIN:
            st[i + 1] = round(st[i + 1] + lack, 2)
        elif i > 0 and free[i - 1] and st[i] - st[i - 1] - lack >= SHOT_MIN:
            st[i] = round(st[i] - lack, 2)
        else:
            continue
        moved += 1
    if moved:
        for x, t in zip(shots, st):
            x["start"] = t
    return moved


def boundary_runs(shots: list, before: str = "", after: str = "") -> dict:
    """{index: place} of a boundary passage's shots that belong to the neighbouring scene (E26): the run of non-talk
    shots it OPENS with at `before` (the scene before's place) and the run it CLOSES with at `after` (the next one's).
    A shot there between this scene's own shots is not on the boundary and stays outside the scene."""
    out = {}
    for w, order in ((before, range(len(shots))), (after, range(len(shots) - 1, -1, -1))):
        for i in order if w else ():
            x = shots[i]
            if not isinstance(x, dict) or x.get("kind") == "talk" or RG.place_key(x.get("place")) != RG.place_key(w):
                break
            out[i] = w
    return out


# what the engine's staging says of a shot whose named person no view held (assets/scenes/speakers.py)
NOT_SEEN = "(named for the shot) is not in the picture"


def staged_lost(sd: Path, pa: float, pb: float) -> list:
    """The shots of the passage pa-pb whose last staging in the engine left out someone the director named for them
    (each place's keys.json beside the shots). 12-18: a song's director stood four people across a whole deck, the
    foreground table, the back wall, the far side: 8 of 11 wide shots were keyed with someone outside the frame, and
    a rule on standing together, added for it, changed nothing, its cached passages breaking no rule the code knew.
    What the staging found is such a rule: the passage is asked once more."""
    out = []
    for kp in sorted((Path(sd).parent.parent / "engine").glob("*/keys.json")):
        try:
            rows = json.loads(kp.read_text())
        except (OSError, ValueError):
            continue
        for r in rows if isinstance(rows, list) else []:
            m = re.search(r"-(\d{6})$", str((r or {}).get("shot") or "")) if isinstance(r, dict) else None
            if m and round(pa * 10) <= int(m.group(1)) < round(pb * 10) and any(
                    NOT_SEEN in str(x) for x in r.get("staging_miss") or []):
                out.append(r["shot"])
    return sorted(set(out))


def _talk_voices(shots: list, sec: float, lines: list, cast: list) -> int:
    """A talk shot's speaker is a fact of the sound, not a thing to ask for: the one whose line the shot sits on
    (12-20, a song's chorus: 13 of 23 sung shots came with "speaker" blank - "ALL SING" - and each was thrown out for
    a filler of the first of the cast alone). Where the shot names nobody, or someone silent then, and exactly one
    voice is heard in it, that voice is its speaker. Returns how many were set."""
    try:
        st = [float(s.get("start")) for s in shots]
    except (TypeError, ValueError):
        return 0
    n = 0
    for s, a_, b in zip(shots, st, st[1:] + [sec]):
        if s.get("kind") != "talk" or b <= a_:
            continue
        heard = {}
        for x0, x1, w in lines:
            if w in cast and min(b, x1) - max(a_, x0) >= 0.6 * min(b - a_, x1 - x0) > 0:
                heard[w] = heard.get(w, 0.0) + min(b, x1) - max(a_, x0)
        if len(heard) == 1 and MF._cast_name(s.get("speaker"), cast, []) not in heard:
            s["speaker"] = next(iter(heard))
            n += 1
    return n


def _shot_faults(a: dict, cast: list, sec: float, lines: list, places=()) -> list:
    """The director's passage answer against the rules: starts in order, lengths, talk shots on their own speaker's
    line, and the one-shot checks (_faults) on the rest."""
    shots = a.get("shots") if isinstance(a.get("shots"), list) else []
    if not shots:
        return ["no shots"]
    out = []
    try:
        st = [float(s.get("start")) for s in shots]
    except (TypeError, ValueError):
        return ["every shot needs a number \"start\""]
    if abs(st[0]) > 0.3 or any(b <= a_ for a_, b in zip(st, st[1:])) or st[-1] >= sec:
        out.append(f"the starts must begin at 0.0 and rise, each before {sec:.1f}")
    ends = st[1:] + [sec]
    rest = []
    for i, (s, a_, b) in enumerate(zip(shots, st, ends), 1):
        d = b - a_
        if s.get("kind") == "talk":
            who = MF._cast_name(s.get("speaker"), cast, [])
            mine = [(x0, x1) for x0, x1, w in lines if w == who]
            if not who:
                out.append(f"shot {i} is a talk shot without a \"speaker\" from {', '.join(cast)}")
            elif not any(min(b, x1) - max(a_, x0) >= 0.6 * min(d, x1 - x0) for x0, x1 in mine):
                out.append(f"shot {i} is a talk shot of {who} at {a_:.1f}-{b:.1f} s, but {who} is not speaking then")
            elif d > 8.5:
                out.append(f"shot {i} is a talk shot of {d:.1f} s: at most 8 (cut to the listener and back)")
        else:
            if d > SHOT_MAX + 0.6 or (d < SHOT_MIN - 0.2 and b < sec):     # (10-28: 1.5 s slivers passed at - 0.6)
                out.append(f"shot {i} runs {a_:.1f}-{b:.1f} s ({d:.1f} s): other shots are {SHOT_MIN:.0f} to "
                           f"{SHOT_MAX:.0f} s. " + _length_hint(i, a_, b, d, len(shots)))
            rest.append(dict(s, dur=d))
    if rest:
        out += [f for f in _faults({"shots": rest}, cast, sum(r["dur"] for r in rest)) if not f.startswith("the lengths")
                and not (f.endswith(f"who must be names from {', '.join(cast)}") and
                         not rest[int(f.split()[1].rstrip(':')) - 1].get("who"))]  # a thing alone: nobody in it
        for i, s in enumerate(shots, 1):
            if s.get("kind") != "talk" and WRITTEN.search(str(s.get("picture", ""))):
                out.append(f"shot {i}'s picture has writing ({WRITTEN.search(s['picture']).group(0)}): the video model "
                           "can't write; show the people or a place instead")
            if s.get("kind") != "talk" and CAMERA.search(str(s.get("action", ""))):
                out.append(f"shot {i}'s action moves the camera ('{CAMERA.search(s['action']).group(0)}'): only the "
                           "people and things move")
            have = {pose_cat(v) for v in (s.get("pose") or {}).values()} - {""}
            said = {c for c, rx in POSE_CAT if rx.search(_people_words(_no_place_words(
                s.get("picture", ""), [*places, s.get("place")]), cast))} & \
                {"sit", "stand", "lie"}     # (10-28: "Baker Street Sitting Room" read as someone sitting, 3 asks;
                                            #  "a case-book sits on the surface" as someone sitting)
            if s.get("kind") != "talk" and have and said - have:   # 10-27: "Holmes stands by the desk", pose sitting
                out.append(f"shot {i}'s picture has someone {POSE_WORDS[sorted(said - have)[0]].split()[0]} but its "
                           f"\"pose\" has nobody so: the picture shows each one in their pose")
    return out


SONG_TALK_MOST = 0.5             # of a song's passage, the most its talk shots take together
SONG_TALK_FROM = 8.0             # (a passage shorter than this may be one sung line, shown whole)


def _song_faults(shots: list, sec: float) -> list:
    """A music video's own rules on a passage's shots (SONG_RULES): two talk shots never back to back, and the talk
    shots together at most SONG_TALK_MOST of the passage. (11-26: the rules said "never to every line" and no check
    held them: six passages of a song came back as nothing but the singer's talk shots, the same people in the same
    spots, and the film was one framing of the singer for two minutes.)"""
    try:
        st = [float(s.get("start")) for s in shots]
    except (TypeError, ValueError):
        return []                       # (_shot_faults says so)
    talk = [s.get("kind") == "talk" for s in shots]
    out = [f"shot {i + 1} is a talk shot right after another talk shot: in a music video two talk shots never run "
           f"back to back. Make one of them a shot of the others there, or of what its line sings of"
           for i in range(1, len(shots)) if talk[i] and talk[i - 1]]
    sung = sum(b - a for a, b, t in zip(st, st[1:] + [sec], talk) if t)
    if sec >= SONG_TALK_FROM and sung > SONG_TALK_MOST * sec + 0.5:
        out.append(f"the talk shots take {sung:.1f} of the passage's {sec:.1f} s: at most half of it. Keep the talk "
                   f"shots where seeing the singer matters most and show the others, the place and what the lines "
                   f"sing of in the rest")
    return out + _hands_faults(shots)


def _people_rows(s: dict) -> list:
    return [p_ for p_ in s.get("people") or [] if isinstance(p_, dict) and p_.get("name")]


def _twice_faults(shots: list) -> list:
    """A person is in a picture once. (12-25: with a crew to show and only the singer among the place's names, the
    director listed "Old Finn" twice in a shot, the second one "facing toward Old Finn"; the stage stood two of him
    there and the key drew him twice.)"""
    out = []
    for i, s in enumerate(shots, 1):
        names = [str(p_["name"]) for p_ in _people_rows(s)]
        for n_ in dict.fromkeys(n for n in names if names.count(n) > 1):
            out.append(f"shot {i} lists {n_} {names.count(n_)} times in its \"people\": one person is in a picture "
                       f"once. Whoever else is there is another of the scene's named people, under their own name, "
                       f"or one of the place's unnamed people, who are not listed")
    return out


def _hands_faults(shots: list) -> list:
    """EMPTY HANDS, counted over a song's passage: of its shots that show people, at most half have a thing in
    anyone's hand. (12-25: under the rule alone a song's plan had a lantern or a mug in a hand in 40 of its 62 shots,
    every shot that was not the singer's own; 12-18, the user: "there doesn't need to be something in everyone's
    hands every shot".)"""
    rows = (lambda s: [p_ for p_ in s.get("placed") or [] if isinstance(p_, dict)] or _people_rows(s))   # (compose's)
    seen = [(i, s) for i, s in enumerate(shots, 1) if s.get("kind") != "talk" and rows(s)]
    held = [i for i, s in seen if any(str(p_.get("holds") or "").strip().lower() not in ("", "nothing", "none")
                                      for p_ in rows(s))]
    if len(held) <= max(1, len(seen) // 2):
        return []
    return [f"{len(held)} of this passage's {len(seen)} shots of people have a thing in someone's hand (shots "
            f"{', '.join(map(str, held))}): at most {max(1, len(seen) // 2)}. EMPTY HANDS: keep a thing in a hand only "
            f"in the shots where it is being used; in the others its holder has put it away, or put it down at one "
            f"named fixed thing, which that shot's \"setting\" says, and their \"holds\" is empty"]


HELD_ASK = """A film is made of each shot below by playing it forward from its opening picture. That picture shows only
the people listed for the shot, what is in each one's hands, and the place's fixed things, standing bare: nothing lies
or stands on them, but for a thing that was in someone's hand in an earlier shot and was put down there, which the
shot then lists as "put down in the picture". Whatever else the action calls for, the film has to make up on the
spot, and it comes out wrong.

The place's fixed things: {room}
How things stood before the first of these shots: {before}

{shots}

For each shot, list what its action needs that its opening picture does not show:
- a thing someone takes, lifts, opens, passes, eats, drinks, lights, plays or handles in any way that is not in that
  same person's hands when the shot opens (a thing lying on a table or bench is not in the picture, unless the shot
  lists it as put down in the picture AND it was in a hand in an earlier shot or in how things stood before);
- a person who is not listed and does something or has something done to them (is held, carried, lifted, embraced,
  led, handed a thing or spoken to: a baby in a listed woman's arms is a person who must be listed), or anyone
  arriving or coming into view;
- the unnamed people around them moving from where they stand, or doing more than swaying, clapping or singing;
- anything that is neither a listed person nor in a listed hand and that the action has moving, passing, rising,
  falling, opening or coming in (the tide rolling in, a wave breaking over the rail, snow beginning to fall, a sail
  filling, a door swinging, posts or houses passing by on either side as someone walks): the film draws it into
  the picture as it goes, wherever it fits.
These need nothing and are never listed: a look, a gesture, a step, a turn, an embrace or a touch among the listed
people; anything done with what is in one's own hands, which comes whole, with what belongs to it (a fiddle with its
bow, a lantern with its flame, a cup with its drink); sitting on, leaning on, standing at or touching a fixed thing;
pointing or looking at anything at all; the light, the weather and the sea where the action only says they are
there and has them do nothing.
Answer with JSON only, every shot's number with its list, [] when the action needs nothing more:
{{"1": [], "2": ["the candle picked up from the table"]}}"""


def _song_held(shots: list, said: list, room: str, ask, before: str = "") -> list:
    """A song's shots against their opening pictures (SONG_RULES, ONLY WHAT THE PICTURE HOLDS): one question of
    every action at once, what it needs that the people, their hands and the place's fixed things do not give.
    `ask`: a question -> the model's words. -> the faults, for the passage's re-ask. (12-22: under the rule alone 8
    of a song's 26 actions still took a parcel, a candle, a teacup from a table or bench, or sent the crew to a
    feast; the set held none of it and the video model made up the thing, with a laid table and guests around it.
    No answer or no JSON: no faults, the plan goes on as before.) `before`: how things stood as the passage began
    (the director's own "state_end" of the one before), and each shot's "setting" is given as what is put down in
    its picture: a thing a hand held earlier and put down may be taken up again (12-24, the user: the director
    decides shot to shot when a thing is put away or put down; the judge only held "in a hand or not there")."""
    rows = []
    for i, x in enumerate(shots, 1):
        act = str((said[i - 1] if i <= len(said) else x.get("action")) or "").strip()
        ppl = "; ".join(f"{p_.get('name')} ({'holds ' + str(p_['holds']) if p_.get('holds') else 'empty hands'})"
                        for p_ in x.get("people") or [] if isinstance(p_, dict) and p_.get("name"))
        if act:
            down = str(x.get("setting") or "").strip()
            rows.append(f"Shot {i}. In the picture: {ppl or 'nobody'}. Put down in the picture: {down or 'nothing'} "
                        f"The action: {act}")
    if not rows:
        return []
    m = re.search(r"\{.*\}", ask(HELD_ASK.format(room=room or "(as the place is described)",
                                                 before=before or "(nothing noted)",
                                                 shots="\n".join(rows))) or "", re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
    except ValueError:
        got = {}
    out = []
    for i in range(1, len(shots) + 1):
        need = got.get(str(i)) if isinstance(got, dict) else None
        need = [str(n_).strip() for n_ in need if str(n_).strip()] if isinstance(need, list) else []
        if need:
            out.append(f"shot {i}'s action {HELD_FAULT} ({'; '.join(need[:4])}): "
                       "the film would make it up. Write an action the people in its \"people\" do with empty hands "
                       "or with what is already in their own \"holds\", and name no such thing in its \"setting\" unless an "
                       "earlier shot had it in a hand and put it down there")
    return out


HELD_FAULT = "needs what its opening picture does not show"    # (_song_held's fault, as the passage's file keeps it)
SONG_ASK_REV = "9"           # 9 (12-26): every action is read again for anyone not listed whom it has held, carried
#                              or handed a thing (HELD_ASK: a woman "holding" a baby the shot did not list drew a
#                              second woman into her arms); 8 (12-24): the director decides shot to shot where each
#                              held thing is (in the hand, put down, put away); 7 (12-23): the director's server routes the requests itself (director.named);
#                              6 (12-23): rev 5's first passage was answered by the box's own model (the desktop
#                              did not answer for 5 s as the job started); 5 (12-23): the director's server was updated, the user: "a fresh run
#                              (director) for the three songs"; 4 (12-22): the place's furniture is bare, and every action is read against its opening
#                              picture (_song_held); 3 (12-21): a song's shots move only what their opening picture holds, few things in hands
#                              and kept (SONG_RULES); 2 (11-28): history of kept answers only, the server keeps it
SHOWN_MOST = 80              # the list of a song's shots so far the director reads: its last so many
SONG_SAME = 0.82             # two action lines this alike (difflib) are the same shot again


def _shown_note(shown: list, planned: bool = False) -> str:
    """The song's shots so far, as a list the director reads before writing the next passage: what is used up.
    planned: the passage has its beats of the song's plan too, and the list is what those beats must not come out
    as (the plan alone left the director blind to what its earlier passages had really shot)."""
    rows = [f"{'the singer: ' if x.get('kind') == 'talk' else ''}{str(x.get('action')).strip()[:110]}"
            for x in shown if str(x.get("action") or "").strip()]
    if not rows:
        return ""
    if planned:
        return ("\nALREADY SHOT in the passages before this one (" + str(len(rows)) + " shots of this song, in the "
                "words you gave them). Each is used up. Before you write a shot, read this list: where a beat of "
                "your plan would come out as one of these again, keep its person and give them another thing to "
                "do, or show it on someone else:\n" + "\n".join(f"- {r}" for r in rows[-SHOWN_MOST:]) + "\n")
    return ("\nSHOWN SO FAR in this song (" + str(len(rows)) + " shots; each is used up: no shot of this passage "
            "shows the same person doing the same thing in the same spot again):\n" +
            "\n".join(f"- {r}" for r in rows[-SHOWN_MOST:]) + "\n")


SONG_BOARD_ASK = """You are planning the music video of a whole song before any of it is shot, so that no two shots
of it show the same thing. The video is filmed later passage by passage; this plan says what each passage shows.
{direction}
THE PLACE and its fixed things (all there is of it: the film's set is built from exactly this):
{places}
THE PEOPLE: {people}. The singer is {singer}.
WHAT HAPPENS in the scene: {what}

THE SONG, in its passages (the time of each, its section of the song, its lines, and how many shots it gets):
{passages}

For every passage write its shots as short "beats", exactly as many as it asks for. One beat is one sentence: WHO
(a person by name, or a group), WHERE in the place (a spot of it: at a thing, by a person), and the ONE thing they
are seen doing there. A beat shows what that passage's lines sing of, or what the story gives that person to do.
- Every beat of the whole song differs from every other beat: another person, or another spot, or another thing
  done. Read your earlier beats before you write the next one.
- A section heard again (a chorus) gets new beats: the story has moved on since it was last heard.
- A beat of the singer singing starts with "{singer} sings"; at most half of a passage's beats are such beats, and
  each has the singer at another spot, with other people, or doing another thing with their hands than the ones
  before it.
- Each of the people gets beats of their own across the song, and people move: nobody stays at one spot for the
  whole song.
- WHERE is always at or by one of the place's fixed things listed above, in the words used there, or beside
  another person. No other spot exists: never a part of the place, a piece of furniture or a thing that the
  list does not have (a plan that sent people to spots of its own left the set unbuildable). What people hold
  is what the lines and the story give them.
Answer with JSON only: {{"passages": [{{"n": 1, "beats": ["...", "..."]}}, {{"n": 2, "beats": ["..."]}}]}}"""
BEAT_S = 3.0                 # a passage's beats in the song's plan: one per so many seconds


def _board_ask(rows: list, people: list, singer: str, places: str, what: str, direction: str) -> str:
    """The question for a whole song's plan. rows: [(start, end, section, [its lines])], one per passage."""
    want = _board_want(rows)
    ps = "\n".join(f"PASSAGE {i}: {a:.0f}-{b:.0f} s, {sec_ or 'no section'}, {want[i - 1]} "
                   f"beat(s)\n" + ("\n".join(f"    {z}" for z in ls) or "    (music, no singing)")
                   for i, (a, b, sec_, ls) in enumerate(rows, 1))
    return SONG_BOARD_ASK.format(direction=direction.strip(), places=places, people=", ".join(people) or "nobody",
                                 singer=singer, what=what or "(as the lines say)", passages=ps)


def _board_want(rows: list) -> list:
    """How many beats each passage of a song's plan gets."""
    return [max(1, round((b - a) / BEAT_S)) for a, b, *_ in rows]


BOARD_FILLS = 2              # how often a plan short of beats is handed back to be filled up
SONG_BOARD_FILL = """Your plan as it stands. Beats that said what an earlier beat said (the same person doing the
same thing: another spot alone is not another beat) were left out:
{plan}

These passages are still short of beats:
{short}
Write only the missing beats, under the same rules. Before each one, read every beat above: it has another person
than the beats like it, or the person does another thing (with their hands, with a thing they hold, with someone
else, or moving from one spot to another). What people do comes from the lines of that passage and from what the
story gives each of them.
Answer with JSON only, the short passages alone: {{"passages": [{{"n": 3, "beats": ["...", "..."]}}]}}"""


def _board_fill_ask(beats: list, want: list) -> str:
    """The question that hands a plan short of beats back ("" when no passage is short)."""
    short = [(i, w - len(b)) for i, (b, w) in enumerate(zip(beats, want), 1) if len(b) < w]
    if not short:
        return ""
    plan = "\n".join(f"PASSAGE {i}:\n" + ("\n".join(f"  - {x}" for x in b) or "  (none yet)")
                     for i, b in enumerate(beats, 1))
    return SONG_BOARD_FILL.format(plan=plan, short="\n".join(f"PASSAGE {i}: {k} more beat(s)" for i, k in short))


def _board_parse(reply: str, n: int, have: list | None = None, want: list | None = None) -> list:
    """The plan's beats per passage ([[beat, ...]] * n) from the model's answer; a beat that says what an earlier
    one said (SONG_SAME) is left out, so the plan itself never asks for a shot twice. [] when unusable. have: the
    plan so far, which the answer's beats are added to; want: the most beats each passage takes."""
    import difflib
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        ps = json.loads(m.group(0)).get("passages") if m else None
    except (ValueError, AttributeError):
        ps = None
    if not isinstance(ps, list):
        return [list(b) for b in have] if have else []
    out = [list(b) for b in have] if have else [[] for _ in range(n)]
    seen = [b.lower() for bs in out for b in bs]
    for j, x in enumerate(ps):
        if not isinstance(x, dict):
            continue
        try:
            i = int(x.get("n") or j + 1) - 1
        except (TypeError, ValueError):
            i = j
        for b in x.get("beats") or [] if 0 <= i < n else []:
            b = " ".join(str(b).split())
            if want and len(out[i]) >= want[i]:
                break
            if b and not any(difflib.SequenceMatcher(None, b.lower(), e).ratio() >= SONG_SAME for e in seen):
                out[i].append(b)
                seen.append(b.lower())
    return out if any(out) else []


def _board_note(beats: list) -> str:
    """A passage's own beats of the song's plan, as the director reads them before writing its shots."""
    if not beats:
        return ""
    return ("\nYOUR PLAN FOR THIS PASSAGE, from the plan you made of the whole song so that nothing in it is shown "
            "twice. Its shots are these, in this order, one shot each (the timing fitted to the lines; who is "
            "where and doing what as the beat says):\n" + "\n".join(f"- {b}" for b in beats) + "\n")


SCENE_BOARD_ASK = """You are the director of a film of a book, planning ONE WHOLE SCENE before any of it is shot. The
scene is filmed later passage by passage; this plan says where everyone is through the scene and what each passage
shows, so that the scene plays as one piece of staging and no two shots of it look the same.
{direction}
THE PLACE and its fixed things (all there is of it: the film's set is built from exactly this):
{place}
THE PEOPLE of the scene: {people}
WHAT HAPPENS in the scene: {what}
{opens}
THE SCENE, in its passages (the time of each, its narration and spoken lines, and how many shots it gets):
{passages}

First the BLOCKING: for each person, where they are when the scene opens (at or by one of the place's fixed things,
in the words used above; sitting, standing or lying), which way they face (towards whom or what), and every move
they make in the scene, with the passage it happens in. People who talk face each other, never the camera. Nobody
moves unless the story moves them.
One of the scene's people who is only SPOKEN OF in these passages, or who comes in later than they reach, is NOT in
the room: they stand nowhere and are in no beat before the passage whose narration brings them in. Say under
"enters", for each of the people, the number of the passage in which they are first in the room: 1 for those there
as the scene opens, null for one who is never in the room in these passages.
Then every passage's shots as short "beats", exactly as many as it asks for. One beat is one sentence: the VIEW
(wide on the room; two people together; over one person's shoulder at another; close on a face; close on hands or a
thing), WHO is in it, WHERE they are as the blocking has them, and the ONE thing they are seen doing: what the
narration of that passage tells, said as something a camera sees (a gesture, a look, a thing handled, a step), or,
while someone speaks, the speaker speaking or a listener's reaction to it.
- A beat shows only what its own passage tells, never what comes later in the scene.
- No two beats next to each other have the same view of the same person; across the scene the views change: the
  scene opens wide enough to show where everyone is, and comes in closer as it tightens.
- Someone listening does something a listener does (leans in, looks down, grips a chair arm, glances at another):
  nobody only stands and waits.
- WHERE is always at or by one of the place's fixed things listed above, or beside another person. No other spot,
  piece of furniture or thing exists.
Answer with JSON only: {{"blocking": "...", "enters": {{"<name>": 1, "<name>": null}}, "passages": [{{"n": 1, "beats": ["...", "..."]}}, {{"n": 2, "beats": ["..."]}}]}}"""
SCENE_BEAT_S = 3.5           # a passage's beats in a scene's plan: one per so many seconds (shots are 2-5 s)


def _scene_board_ask(rows: list, people: str, place: str, what: str, opens: str, direction: str) -> str:
    """The question for one scene's plan. rows: [(start, end, [its lines as the passage reads them])]."""
    ps = "\n".join(f"PASSAGE {i}: {a:.0f}-{b:.0f} s, {max(1, round((b - a) / SCENE_BEAT_S))} beat(s)\n" +
                   ("\n".join(f"    {z}" for z in ls) or "    (silence)") for i, (a, b, ls) in enumerate(rows, 1))
    return SCENE_BOARD_ASK.format(direction=direction.strip(), place=place or "(as the narration says)",
                                  people=people or "nobody", what=what or "(as the narration says)",
                                  opens=f"AS IT OPENS: {opens}\n" if opens else "", passages=ps)


def _scene_blocking(reply: str) -> str:
    """The blocking a scene's plan gives ("" when it gives none)."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        b = json.loads(m.group(0)).get("blocking") if m else ""
    except (ValueError, AttributeError):
        return ""
    return " ".join((json.dumps(b) if not isinstance(b, str) else b).split())[:2500] if b else ""


def _scene_enters(reply: str, names: list) -> dict:
    """{person: the passage (1..) in which they are first in the room, or None for never} from a scene's plan, for
    the names it answers for; a name it leaves out is not in it (and stays in the scene from its start). The
    breakdown's people of a scene are everyone who is ever in it: a man who bursts in twenty minutes on, spoken of
    until then, was stood behind the woman's chair from the scene's first shot (the user's key sheet, 12-09)."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        e = json.loads(m.group(0)).get("enters") if m else None
    except (ValueError, AttributeError):
        e = None
    out = {}
    for k, v in (e.items() if isinstance(e, dict) else []):
        w = next((n for n in names if n.lower() == str(k).strip().lower()), None) or \
            next((n for n in names if str(k).strip().lower() in n.lower() or n.lower() in str(k).strip().lower()), None)
        if w:
            out[w] = int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1 else None
    return out


def _scene_note(beats: list, blocking: str) -> str:
    """A passage's own beats of its scene's plan, and the scene's blocking, as the director reads them before it
    writes the passage's shots."""
    if not beats and not blocking:
        return ""
    return ("\nYOUR PLAN OF THIS SCENE, made before any of it was shot." +
            (f" Its blocking (where everyone is, which way they face, when they move): {blocking}" if blocking else "") +
            ("\nThis passage's shots, as you planned them, in this order (the timing fitted to the lines; a spoken "
             "line still gets its speaker's shot; who is where, seen how and doing what as each beat says):\n" +
             "\n".join(f"- {b}" for b in beats) if beats else "") + "\n")


def _retry_worth(best, n: int) -> bool:
    """Is the director asked again after a try with `n` faults? `best`: (faults, reply) of its best try so far, or
    None after the first. Yes after the first try, and after a later one only when it has fewer faults than the
    best before it: a try that mends nothing says the next one will not either."""
    return best is None or n < best[0]


def _trim_turns(turns: list, limit: int) -> list:
    """The director's conversation as whole turns (a question, its tries, the answer kept): over `limit` characters
    the older half goes at once, so the turns left stay what the server last read and its cached state serves
    them (a history rewritten after every passage is read again from the top every time)."""
    size = lambda ts: sum(len(m["content"]) for t in ts for m in t)
    while len(turns) > 1 and size(turns) > limit:
        turns = turns[max(1, len(turns) // 2):]
    return turns


def _song_repeats(shots: list, shown: list, said: list | None = None) -> list:
    """A music video never shows the same thing twice: a shot whose action says what an earlier shot's did, in this
    passage or any passage before it, is another shot to write. `shown`: the action lines of the song's shots so
    far. Talk shots count among themselves (the singer in the same spot doing the same again). (11-28: a song of
    nine passages came back as three shots over and over, one line of a toast ten times word for word; the rule
    "a section heard again is never the same shots again" had no check to hold it.)"""
    import difflib
    out, seen = [], [(str(x.get("kind")), str(x.get("action")).lower()) for x in shown if x.get("action")]
    for i, s_ in enumerate(shots, 1):
        # (the director's own words: with the names swapped for what each one wears, two shots of one person
        # were alike whatever they did, and most of a song's shots were sent back for nothing, 11-28)
        act = str((said[i - 1] if said and i <= len(said) else s_.get("action")) or "").strip().lower()
        if not act:
            continue
        kind = "talk" if s_.get("kind") == "talk" else "other"
        if any((k == "talk") == (kind == "talk") and difflib.SequenceMatcher(None, act, e).ratio() >= SONG_SAME
               for k, e in seen):
            out.append(f"shot {i} shows again what an earlier shot of the song showed (\"{act[:70]}\"): show "
                       + ("the singer somewhere else in the place, with other people, doing something else"
                          if kind == "talk" else
                          "someone else of the scene doing what the story gives them to do, or another thing the "
                          "lines sing of, or the same person doing something new"))
        seen.append((str(s_.get("kind")), act))
    return out


LAYOUT_ASK = ("In one or two plain sentences, say where each piece of furniture and each fixture of this room is in the "
              "picture: on the left, in the centre or on the right, and in the foreground or against the back wall. "
              "Furniture and fixtures only, no colours, no light.")


def _layouts_cached(book: Path, places: dict) -> dict | None:
    """{place: layout} when every place's hero is settled and its layout cached for that picture's bytes, else None
    (then the heroes are drawn or judged, or a layout asked: the vision model's work, on the iGPU)."""
    import hashlib
    out = {}
    for w, fx in places.items():
        hp = MF._hero_state(book, w, lambda *_: None, tuple(fx or ()))
        if not isinstance(hp, Path):
            return None
        if not hp.exists():
            continue                    # (settled with no picture: room_layouts skips it too)
        cp = hp.with_suffix(".layout.json")
        try:
            got = json.loads(cp.read_text())
        except (OSError, ValueError):
            return None
        if got.get("k") != hashlib.sha1(hp.read_bytes()).hexdigest()[:12] or not got.get("layout") or got.get("n") != 120:
            return None
        out[w] = got["layout"]
    return out


def room_layouts(book: Path, stem: str, log=print) -> dict:
    """{place: where its things are in its picture}: every described place of the chapter's scenes has its picture
    drawn BEFORE the director, and the vision model says where the bed, desk and fireplace stand in it (10-29 user:
    Watson in a chair across the room - the director put the bed on the right; the picture every key is drawn from has
    it on the left; the director had only "a single bed, a mantelpiece with a clock, and a window"). Cached by the
    picture's bytes beside it (heroes/<name>.layout.json)."""
    import hashlib
    import characters as CH
    R_ = RG.Book(book)
    sd = shot_dir(book, stem) / "scenes"
    places = {}
    # 11-09 (E34): the places the scenes CUT to as well (a telling's place), and each side its own picture: keyed by
    # place only, a house's inside got its outside's layout ("no furniture ... only the exterior of a stone house")
    for w in [p_ for sc in scene_list(book, stem, log) for p_ in [sc.get("place") or ""] +
              [c.get("place") or "" for c in sc.get("cutaways") or [] if isinstance(c, dict)]]:
        if w and R_.place_look(w) and R_.place_id(w) not in {R_.place_id(x) for x in places}:
            sid = "set_" + re.sub(r"[^a-z0-9]+", "_", w.lower()).strip("_")      # the fixtures its keys will ask
            try:                                                                 # for (the last set sheet's)
                fx = tuple(json.loads((sd / f"{sid}.json").read_text())["sheet"].get("fixtures") or ())
            except (OSError, ValueError, KeyError):
                fx = ()
            places[w] = fx
    if not places:
        return {}
    cached = _layouts_cached(book, places)
    if cached is not None:              # 11-06: every hero settled and its layout read before: no vision work, so the
        return cached                   # language model is not stopped (a rerun stopped it here, then restarted it)
    from tts_reader import animate
    subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)   # the iGPU's to judge
    heroes = MF.heroes_for(book, places, log)
    out, ask = {}, []
    for w, hp in heroes.items():
        if not hp or not Path(hp).exists():
            continue
        cp, k = Path(hp).with_suffix(".layout.json"), hashlib.sha1(Path(hp).read_bytes()).hexdigest()[:12]
        got = json.loads(cp.read_text()) if cp.exists() else {}
        if got.get("k") == k and got.get("layout") and got.get("n") == 120:     # (10-29: 8 tokens cut them off)
            out[w] = got["layout"]
        else:
            ask.append((w, hp, cp, k))
    if ask:
        try:
            a_ = CH.vl_ask([{"id": str(i), "image": str(hp), "ask": {"layout": LAYOUT_ASK}, "max_new_tokens": 120}
                            for i, (w, hp, cp, k) in enumerate(ask)])
        finally:
            CH.vl_close()
        for i, (w, hp, cp, k) in enumerate(ask):
            ly = re.sub(r"\s+", " ", str((a_.get(str(i)) or {}).get("layout") or "")).strip()
            if ly:
                cp.write_text(json.dumps({"k": k, "layout": ly, "n": 120}, indent=1))
                out[w] = ly
                log(f"room layout {w}: {ly}")
    return out


def narration_len(book: Path, stem: str) -> float | None:
    """The chapter's narration audio, in seconds (None when it cannot be read)."""
    a = book / "work" / f"{stem}.mp3"
    try:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(a)], capture_output=True, text=True).stdout.strip())
    except (OSError, ValueError):
        return None


def direct(book: Path, stem: str, es: list, log=print, sheets: dict | None = None, keep_llm: bool = False,
           layouts: dict | None = None, end: float | None = None) -> tuple:
    """The director makes the film's shots itself, a PASSAGE at a time (10-27 user: "the whole point of the director
    is to break up the story into individual shots"): narration and spoken lines together, every sentence timed with
    who says it, the story before and after, where the people are, how things stand (carried passage to passage) and
    the last shot before. Its shots become the moments: -> (moments, {mid: [shot]}, {mid: sheet}). The planner's
    moments give the spoken lines' voice audio and where each place's sheet is; passages are cached by their question
    in shots/passages/."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    from tts_reader import bookcaster as BC
    from tts_reader.score import _chat
    RGB = RG.Book(book)                 # who, their looks and the places: the registry (no planner context needed)
    sd = shot_dir(book, stem)
    (sd / "passages").mkdir(parents=True, exist_ok=True)
    sheets = sheets or {}
    span = _spans(es)
    t_a, t_b = float(es[0]["t"]), float(es[-1]["t"]) + span[es[-1]["id"]]
    # the passages run to the end of the stretch asked for (as far as the narration goes), not to the end of the
    # planner's last moment: that moment's own length (a few seconds) left the last 88 s of a chapter, its closing
    # conversation and ending, without a shot (11-16)
    if end is not None:
        n_ = narration_len(book, stem)
        t_b = max(t_b, min(float(end), n_) if n_ else float(end))
    plan = json.loads((MF.paths(book, stem)[0] / "plan.json").read_text())
    chars = list(dict.fromkeys(p_ for p_ in (RGB.person(x) for x in ((plan.get("look") or {}).get("characters") or {}))
                               if p_)) or RGB.people()
    tl = load_timeline(book, stem, chars)
    sents = sentences(tl)
    nar = RGB.narrator() or ""
    song = song_of(book)                # song mode: sung lines with their sections, the singer the one on camera
    talks = [e for e in es if e["route"] == "talk" and e.get("wav")]
    real = list(dict.fromkeys(e["where"] for e in es if e.get("where") and not NO_PLACE.search(e["where"])))

    lay_ = {RGB.place_id(k_): v for k_, v in (layouts or {}).items()}     # (by place AND side: E34)

    class _Rooms(dict):                 # each place's fixed things: the book's one description of it (the registry;
        def get(self, w, d=None):       # 10-27 audit: the director got "(as the narration says)" for every main place)
            r = RGB.place_look(w) if w else ""
            ly = lay_.get(RGB.place_id(w)) if w else ""    # and where they stand in its picture (10-29)
            r = r + (f" As every picture of it is drawn: {ly.rstrip('.')}. People stand and sit only where these "
                     f"things allow." if r and ly else "")
            return {"room": r} if r else d
    place_sheet = _Rooms()

    def cast_of(v, cast):               # a name as one of this passage's cast (the registry), else a creature in it
        p_ = RGB.person(v)
        if p_ in cast:
            return p_
        return MF._cast_name(v, [c for c in cast if c in crs], crs) if crs and v else None

    def tokens(w):                      # the words that name `w` alone ("Holmes", not "Stoner" for Helen or Julia)
        return [w] + [x for x in re.findall(r"[A-Z][a-z'\-]+", w) if len(x) > 2 and RGB.person(x) == w]

    def named_in(text, cast):
        return [w for w in cast if any(re.search(rf"\b{re.escape(x)}\b", str(text or "")) for x in tokens(w))]
    # every spoken line's span, by speaker (the voices of the others are silenced in a talk shot's audio)
    spans = {}
    for x, y in zip(tl, tl[1:] + [{"t": float(tl[-1]["t"]) + 0.4 * len(tl[-1]["text"].split())}]):
        if x.get("kind") == "quote" and x.get("speaker") not in (None, "", "narrator"):
            spans.setdefault(x["speaker"], []).append((float(x["t"]), float(y["t"]), x))
    voices = book / "work" / f"{stem}.mp3"
    pts = cut_points(book, stem, voices)    # sentence and word breaks: where a cut inside speech may fall (10-29)
    (sd / "audio").mkdir(parents=True, exist_ok=True)

    def unname(txt, cast, dress, who=()):   # the video model reads looks, not names: the one description of each,
        for w in sorted(cast, key=len, reverse=True):      # and where they are in the picture (on_side)
            txt = re.sub(r"\b(" + "|".join(map(re.escape, tokens(w))) + r")\b",
                         (describe(RGB, w, dress) + on_side(list(who), w)).replace("\\", "\\\\"), txt)
        return txt

    def talk_moment(mid, who, t, d, creature=False):   # a talk moment for the line `who` speaks at t
        mine = [(a_, b_, x) for a_, b_, x in spans.get(who, []) if b_ > t and a_ < t + d]
        keep = "+".join(f"between(t,{max(0.0, a_ - t):.3f},{b_ - t:.3f})" for a_, b_, _ in mine) or "0"
        # the voice clip is named by everything it is cut from (10-27 audit: named by the shot's id alone, 15 of 66
        # talk shots reused an earlier run's cut of another length - their lips would have run out of sync)
        vs = voices.stat()
        wav = sd / "audio" / f"{mid}_{MF._h(f'{vs.st_size}|{vs.st_mtime_ns}|{t:.3f}|{d:.3f}|{keep}')}_speech.wav"
        if not wav.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-t", f"{d:.3f}", "-i", str(voices),
                            "-ac", "1", "-ar", "16000", "-af", f"volume=0:enable='not({keep})'", str(wav)], check=True)
        x = mine[0][2] if mine else {}
        # built from scratch: the planner's moment fields (another line's pic/first/emotion) no longer leak in
        return {"id": mid, "kind": "talk", "route": "talk", "t": t, "dur": d, "speaker": who, "line": x.get("text", ""),
                "words": spoken_words(book, stem, tl, mine, t, d),
                "emotion": x.get("emotion") or "", "creature": bool(creature), "speech_s": d, "frames": _frames(d),
                "chunks": [[0, _frames(d)]], "wav": str(wav)}

    def at(t):                          # the planner moment at time t
        return next((e for e in reversed(es) if float(e["t"]) <= t + 1e-6), es[0])
    # the chapter's opening place, unless the planner opened on no place (a title card): then the director picks
    home = "" if es[0].get("where") and NO_PLACE.search(es[0]["where"]) else (real[0] if real else "")
    where_of = {}                       # where each one was last shown: a talk shot is there
    state, prev_shot, people_here = "(the start of the chapter)" if t_a < 1 else "", None, []
    new_es, by, new_sheets = [], {}, {}
    system, talk_, turns_ = SHOT_RULES.format(maxp=MAX_PEOPLE, closemax=CLOSE_MAX), [], []
    blocking_, enters_ = "", ({}, [])
    if song:
        system += SONG_RULES.format(singer=RGB.person(song["singer"]["name"]) or song["singer"]["name"],
                                    beat=SONG_BEAT if BEAT_DRIVE else "")
    sec_of = (lambda t: next((x.get("section") or "" for x in reversed(tl) if float(x["t"]) <= t + 1e-3), "")) \
        if song else None
    grp_of = (lambda t: next((bool(x.get("group")) for x in reversed(tl) if float(x["t"]) <= t + 1e-3), False)) \
        if song else None              # (a song's line sung by many: song.py's "group")
    pics_before, pics_scene, screen, last_pose, last_at, carry = [], [], {}, {}, {}, {}
    song_shown = []                          # a song's shots so far (kind, action): none is shown again
    pair, lasts, cut_where, holding = None, {}, {}, {}
    animate_up = False
    loraed = None                       # the book's people with a built LoRA (told-place shots; asked once)
    scenes = scene_list(book, stem, log)     # the chapter's scenes (shared, cached: the wardrobe reads them too)
    animate_up = subprocess.run(["systemctl", "--user", "is-active", "-q", animate.STRATA_UNIT]).returncode == 0
    if SHOTS_AS and BC.director_llm(log)[0] != BC.LLM_URL:
        animate_up = True               # (a plan beside the book's is asked of the director's own server alone: the
        #                                 box's model is not started for it)
    # (a side variant's sheet is its own side's description and picture, never its base place's: E34)
    cur = None
    forced = tuple(x["start"] for x in scenes) + (tuple(section_starts(tl)) if song else ())   # (a song: per section)
    spans_ = list(passages(tl, t_a, t_b, forced=tuple(sorted(set(forced))), sent=pts[0]))
    board = {}
    if song and len(spans_) > 1:
        # the whole song planned once, before its passages are written one by one: each passage is then given its
        # own beats of that plan. (11-28: told only what the passages before had shown, as a list, the director
        # handed the list's own lines in again - 107 shots sent back in one song, and no retry mended one.)
        rows_ = [(a_, b_, sec_of(a_ + 0.1), [z for x0, x1, spk, k_, z in sents if a_ - 0.05 <= x0 < b_ - 0.05
                                              and k_ == "quote"]) for a_, b_ in spans_]
        who_ = list(dict.fromkeys(w for s_ in scenes for w in s_.get("who") or [])) or list(RGB.people())
        qb = _board_ask(rows_, who_, RGB.person(song["singer"]["name"]) or song["singer"]["name"],
                        "\n".join(f"{w_}: {(place_sheet.get(w_) or {}).get('room') or '(as the lines say)'}"
                                  for w_ in dict.fromkeys(str(s_.get("place") or home) for s_ in scenes) if w_)
                        or home,
                        " ".join(dict.fromkeys(str(s_.get("what") or "") for s_ in scenes)).strip(), RGB.direction())
        bp, bk = sd / "passages" / "board.json", MF._h(qb + DIRECT_EFFORT + str(BC.LLM_MODEL) + "fill/1")
        got_b = json.loads(bp.read_text()) if bp.exists() else {}
        if got_b.get("k") != bk:
            if not animate_up:
                animate.igpu("strata", log)
                animate_up = True
            rb = _direct(log, [{"role": "user", "content": qb}],
                           max_tokens=2 * 4000 + THINK_TOKENS * bool(DIRECT_EFFORT), effort=DIRECT_EFFORT)[0]
            got_b = {"k": bk, "reply": rb, "ask": qb, "fills": []}
            # a plan short of beats is handed back with what it has: the passages it leaves short are the ones
            # the director then fills with what the song has shown already (18 beats of 51 kept, and 90 shots
            # sent back as repeats, 11-28)
            want_ = _board_want(rows_)
            beats_ = _board_parse(rb, len(spans_), want=want_)
            talk_b = [{"role": "user", "content": qb}, {"role": "assistant", "content": rb}]
            for _ in range(BOARD_FILLS):
                qf = _board_fill_ask(beats_, want_) if beats_ else ""
                if not qf:
                    break
                rf = _direct(log, talk_b + [{"role": "user", "content": qf}],
                               max_tokens=2 * 4000 + THINK_TOKENS * bool(DIRECT_EFFORT), effort=DIRECT_EFFORT)[0]
                got_b["fills"].append(rf)
                beats_ = _board_parse(rf, len(spans_), have=beats_, want=want_)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(json.dumps(got_b, indent=1))
        want_ = _board_want(rows_)
        beats_ = _board_parse(got_b.get("reply") or "", len(spans_), want=want_)
        for rf in got_b.get("fills") or []:
            beats_ = _board_parse(rf, len(spans_), have=beats_, want=want_)
        board = {round(a_ * 10): bs for (a_, _), bs in zip(spans_, beats_)}
        log(f"the song's plan: {sum(len(v) for v in board.values())} beats over {len(spans_)} passages"
            if board else "the song's plan could not be read: each passage is told what was shown so far")
    for pa, pb in spans_:
        sec = pb - pa
        si = max([i for i, x in enumerate(scenes) if x["start"] <= pa + 0.5] or [0])
        sc_ = scenes[si] if scenes else {"place": home, "who": [], "what": "", "cutaways": [], "opens": "",
                                         "start": t_a, "end": t_b}
        if si != cur:                   # a new scene: its place; the conversation starts again (no old shots to copy)
            cur, home = si, sc_["place"] or home
            pair, people_here, where_of, talk_, screen, last_pose, last_at = None, [], {}, [], {}, {}, {}
            turns_ = []
            carry = {}                  # each one's pose as left: nothing carried into a new scene
            lasts, cut_where = {}, {}   # the same, in each told place; who was last shown in which told place
            holding = {}                # what each one holds now, per place (at_key): talk shots say it (E22)
            # 10-28: the scene's side map starts from the director's own blocking (it put Watson right of Holmes;
            # the two-shot code, with no map yet, put him on the left - in Helen's place)
            screen.update(_blocking_sides(sc_.get("blocking"), RGB.people()))
            pics_before, pics_scene = pics_before + pics_scene, []
            if sc_.get("opens"):
                state = (f"{state} Now, as this scene opens: {sc_['opens']}" if state and not state.startswith("(")
                         else sc_["opens"])[-700:]
            blocking_, enters_ = "", ({}, [])
            if SCENE_PLAN and not song and scenes:
                # the scene planned whole before its passages are written (12-08 user: the director through the whole
                # scene; a song has had its plan since 11-28): the blocking and each passage's beats
                mine_ = [(a_, b_) for a_, b_ in spans_ if max([i for i, x in enumerate(scenes) if x["start"] <= a_ + 0.5]
                                                              or [0]) == si]
                rows_ = [(a_, b_, [(f'{spk} SAYS ALOUD: "{z}"' if k_ == "quote" and spk not in (None, "", "narrator")
                                    else z) for x0, x1, spk, k_, z in sents if a_ - 0.05 <= x0 < b_ - 0.05])
                         for a_, b_ in mine_]
                who_ = "; ".join(f"{w} ({MF._brief(MF._appearance(RGB.look(w)))})" for w in sc_.get("who") or [])
                qs = _scene_board_ask(rows_, who_, (place_sheet.get(home) or {}).get("room") or "", sc_.get("what", ""),
                                      sc_.get("opens") or "", RGB.direction())
                sp_, sk_ = sd / "passages" / f"scene_{si:02d}.json", MF._h(qs + DIRECT_EFFORT + str(BC.LLM_MODEL))
                got_s = json.loads(sp_.read_text()) if sp_.exists() else {}
                if got_s.get("k") != sk_ or not got_s.get("reply"):
                    if not animate_up:
                        animate.igpu("strata", log)
                        animate_up = True
                    got_s = {"k": sk_, "q": qs, "reply": _direct(
                        log, [{"role": "user", "content": qs}], max_tokens=2 * 6000 + THINK_TOKENS * bool(DIRECT_EFFORT),
                        effort=DIRECT_EFFORT)[0]}
                    sp_.write_text(json.dumps(got_s, indent=1))
                beats_ = _board_parse(got_s["reply"], len(mine_),
                                      want=[max(1, round((b_ - a_) / SCENE_BEAT_S)) for a_, b_ in mine_])
                blocking_ = _scene_blocking(got_s["reply"])
                enters_ = (_scene_enters(got_s["reply"], list(sc_.get("who") or [])), [a_ for a_, _ in mine_])
                if any(v != 1 for v in enters_[0].values()):
                    log(f"scene {si + 1}: not in the room from its start: "
                        + ", ".join(f"{w} (" + (f"from passage {v}" if v else "never in these passages") + ")"
                                    for w, v in enters_[0].items() if v != 1))
                board.update({round(a_ * 10): bs for (a_, _), bs in zip(mine_, beats_)})
                log(f"scene {si + 1}'s plan: {sum(len(b) for b in beats_)} beats over {len(mine_)} passages"
                    + ("" if blocking_ else " (no blocking given)") if beats_ else
                    f"scene {si + 1}'s plan could not be read: its passages are directed without one")
        nxt = scenes[si + 1] if si + 1 < len(scenes) else None
        scene_txt = (f"THE SCENE: scene {si + 1} of the chapter ({sc_['start']:.0f}-{sc_['end']:.0f} s of it), at "
                     f"{home}, with {', '.join(sc_['who']) or 'nobody'}. The whole scene, for context (show only what "
                     f"THIS passage tells, never what comes later in it): {sc_.get('what', '')}"
                     + "{CUTS}"
                     + ((f"\nTHE BLOCKING where this scene OPENS (yours, from the scene breakdown): {sc_['blocking']}\n"
                         f"A song's people do not stay there: in every passage after the first, each person is at "
                         f"another spot of the place than in the passage before, near another person or another "
                         f"thing, doing something new with what they hold; say where in \"people\" (\"at\")."
                         if song else
                         f"\nTHE BLOCKING of this scene (yours, from the scene breakdown; every shot keeps it - the same "
                         f"people in the same places and order, unless a shot shows someone move): {sc_['blocking']}")
                        if sc_.get("blocking") else "")
                     + (f"\nThe scene after it (not this one): at {nxt['place']}: {nxt.get('what', '')}" if nxt else ""))
        lines_ = [x for x in sents if x[1] > pa + 0.05 and x[0] < pb - 0.05]
        quotes = [(max(0.0, x0 - pa), min(sec, x1 - pa), _who_full(spk, chars)) for x0, x1, spk, k, _ in lines_
                  if k == "quote" and spk != "narrator"]
        txt, sec_was = [], None
        for x0, x1, spk, k, z in lines_:
            who = _who_full(spk, chars) or ("narrator" + (f" ({nar}, telling it as 'I')" if nar else ""))
            cont = " (continuing)" if x0 < pa - 0.3 else ""
            if song:                    # each section headed once; sung lines SING, the music between has no words
                if (sl := sec_of(x0)) != sec_was:
                    txt.append(f"SECTION: {sl or '(unlabelled)'}")
                    sec_was = sl
                if k == "music":
                    txt.append(f"[{max(0.0, x0 - pa):.1f}-{min(sec, x1 - pa):.1f}] (music, no singing)")
                else:
                    txt.append(f"[{max(0.0, x0 - pa):.1f}-{min(sec, x1 - pa):.1f}] "
                               + (f"ALL SING, led by {who}{cont}" if grp_of(x0) else f"{who} SINGS{cont}") + f": {z}")
            elif k == "quote" and spk != "narrator":
                txt.append(f"[{max(0.0, x0 - pa):.1f}-{min(sec, x1 - pa):.1f}] {who} SAYS ALOUD{cont}: {z}")
            else:
                txt.append(f"[{max(0.0, x0 - pa):.1f}] {who}{cont}: {z}")
        before = " ".join(z for x0, x1, spk, k, z in sents if x1 <= pa + 0.05)[-500:] or "(the chapter's start)"
        after = " ".join(z for x0, x1, spk, k, z in sents if x0 >= pb - 0.05)[:250] or "(the chapter's end)"
        ms = [e for e in es if float(e["t"]) < pb - 0.05 and float(e["t"]) + span[e["id"]] > pa + 0.05]
        wheres = list(dict.fromkeys(e.get("where") for e in ms if e.get("where") and not NO_PLACE.search(e["where"])))
        # a cutaway only while its teller is telling it, in this passage (prevention, not a check: no other passage is
        # offered the place at all)
        tellers = {w for _, _, w in quotes}
        open_ = [c for c in sc_["cutaways"] if c["from"] - 2 < pb and c["to"] + 2 > pa and
                 (not c["teller"] or c["teller"] in tellers or (c["teller"] == nar and len(quotes) < len(lines_)))]
        others = list(dict.fromkeys(c["place"] for c in open_ if c["place"] != home)) if scenes else \
            [w for w in wheres or real if w != home]
        # 11-08 (E26): a scene starts where the breakdown guessed, snapped to a line (Long Dark scene 3 at 170.0 s, its
        # patrol at 174.8 s), and the passage cut there opened on Family Quarters' last two lines. The director kept
        # them there, the rule check called it outside the scene, and the cut moved the shot to the cockpit with its
        # bunk-side people (Sena beside Daven in the cockpit). A passage on a scene boundary may open on the scene
        # before's place and close on the next one's: those runs of shots are at that place, with its own poses
        edge = (scenes[si - 1]["place"] if scenes and si > 0 and pa <= sc_["start"] + 0.5 else "",
                nxt["place"] if scenes and nxt and pb >= sc_["end"] - 0.5 else "")
        edge = tuple("" if RG.place_key(w) in {RG.place_key(v) for v in [home] + others} else w for w in edge)

        def at_key(p):                  # whose state a shot reads and moves: "" the scene's own place, else a told place's
            w = next((w for w in others + [v for v in edge if v]                  # (or a boundary place's: E26)
                      if RG.place_key(w) == RG.place_key(p)), None) if home else None
            return RG.place_key(w) if w else ""

        # 10-31 user ("Helen is often in bed while talking to Sherlock"): poses were ONE state per person for the whole
        # scene, so young Helen in bed in the telling (Helen's Bedroom) put the Helen telling it in a bed at Baker
        # Street (17 of 160 shots, 600-1381 s; "Helen Stoner lies by the fire"). The present and each told place keep
        # their own poses
        def state_at(p):
            k_ = at_key(p)
            return (last_pose, last_at) if not k_ else lasts.setdefault(k_, ({}, {}))

        def told_at(t, who, lis):       # a line inside the telling (Julia to young Helen): at the told place, not home
            if not (scenes and sc_who and any(w and w not in sc_who for w in (who, lis))):
                return None
            open_t = [c["place"] for c in open_ if c["from"] - 2 <= t <= c["to"] + 2 and c["place"] != home]
            return next((cut_where[w] for w in (who, lis) if cut_where.get(w) in open_t), None) or \
                (open_t[0] if open_t else None)

        scene_txt = scene_txt.replace("{CUTS}", (" In this passage it may cut to: " + "; ".join(
            f"{c['place']} (as {c['teller'] or 'the narration'} tells of it)" for c in open_) + ".") if open_ else
            " In this passage it stays there.")
        cast = list(dict.fromkeys(people_here + sc_["who"] + [w for e in ms for w in _cast(book, stem, e)[0]] +
                                  [w for _, _, w in quotes if w] +
                                  [w for e in ms for w in (sheets.get(e["id"]) or {}).get("present", [])]))
        cast = [w for w in cast if w in chars] or cast
        if enters_[0]:                  # (the scene's plan: who is not in the room yet; who speaks here is)
            n_ = 1 + max([i for i, a_ in enumerate(enters_[1]) if a_ <= pa + 0.05] or [0])
            away = [w for w in cast if w in enters_[0] and (enters_[0][w] is None or enters_[0][w] > n_)
                    and w not in [q for _, _, q in quotes if q] and w not in people_here]
            cast = [w for w in cast if w not in away] or cast
        crs = [w for e in ms for w in _cast(book, stem, e)[1]]
        mid_t = round(pa * 10)
        dress = MF._dress(book, stem, shot_mid("quiet", mid_t / 10), cast)
        looks = {w: MF._brief(MF._appearance(RGB.look(w))) for w in cast}
        people = "; ".join(f"{w} ({looks.get(w, '')}{'; wears ' + dress[w] if dress.get(w) else ''})" for w in cast)
        hs = place_sheet.get(home) or {}
        narr = " ".join(z for *_, k_, z in lines_ if k_ != "quote" or song)    # (a song: its words are its story)
        extra = "".join(r for rx, r in RULE_EXTRA if rx.search(narr))     # the narration's own events only
        if song:        # its beats of the song's plan; with no plan, what the song has shown so far
            plan_ = _board_note(board.get(round(pa * 10)) or [])
            extra = plan_ + _shown_note(song_shown, planned=bool(plan_)) + extra
        elif SCENE_PLAN:
            extra = _scene_note(board.get(round(pa * 10)) or [], blocking_) + extra
        extra = RGB.direction() + extra    # (a song's author's direction, every passage; the chains read it too)
        told = RULE_TOLD.format(others="; ".join(f"{w} (its fixed things: {(place_sheet.get(w) or {}).get('room') or 'as the narration says'})"
                                                  for w in others)) if others else ""
        pv = ("(none: the chapter starts here)" if prev_shot is None else
              f"at {prev_shot.get('place')}: {prev_shot.get('picture') or ', '.join(prev_shot.get('who') or [])}"
              + (f" Postures at its end: {json.dumps(prev_shot.get('pose_end'))}" if prev_shot.get("pose_end") else ""))
        q0 = (PASSAGE_ASK if not song else PASSAGE_ASK.replace(
            'Spoken lines say\n"SAYS ALOUD" with their start and end.',
            'Sung lines say\n"SINGS" with their start and end, under a SECTION heading.')).format(scene=scene_txt, before=before, sec=sec, text="\n".join(txt) or "(silence)", after=after,
                               narrator=(f"The narrator is {nar}, telling the story as 'I'. When the narration is {nar} "
                                         f"musing, explaining or judging rather than telling what happens, show {nar} "
                                         f"where the story has them NOW, doing what they are doing there (listening, "
                                         f"watching, getting dressed); only before the story itself begins, {nar} "
                                         f"writing at a desk among old notes. Never an empty background.\n"
                                         if nar else ""),     # 10-27: a mid-story musing cut back to the desk
                               home=home or "(as the narration says)", room=hs.get("room") or "(as the narration says)",
                               told=told, people=people or "nobody", now=state or hs.get("now") or "(nothing noted)",
                               prev=pv, nmin=max(1, math.ceil(sec / SHOT_MAX)), nmax=max(1, math.floor(sec / SHOT_MIN)),
                               extra=extra,
                               places="; ".join([home] + others) if home else "; ".join(others) or "(as the narration says)",
                               names=", ".join(cast) or "(nobody: the place alone)", fix="{fix}")
        cp = sd / "passages" / f"p{mid_t:06d}.json"
        # (a song's answers also hang on how its passages are asked: what the conversation holds and when a try
        # is the last. SONG_ASK_REV says which way; a book's passages are keyed as they were)
        k = MF._h(system + q0 + DIRECT_EFFORT + str(BC.LLM_MODEL) + (SONG_ASK_REV if song else ""))

        def process(reply):
            """The director's words -> (answer, faults, its screen sides). Runs on every use, a cached answer too: the
            cache holds the model's words only (10-27 audit: code fixes never reached cached passages)."""
            m = re.search(r"\{.*\}", reply or "", re.S)
            try:
                a = json.loads(m.group(0)) if m else {}
            except ValueError:
                a = {}
            a = a if isinstance(a, dict) else {}
            scr = dict(screen)
            crr = {p_: {w: dict(v) for w, v in c_.items()} for p_, c_ in carry.items()}     # (by place: at_key)
            res = (lambda v: cast_of(v, cast))
            a["shots"] = [compose(x, cast, crs, scr, res, crr.setdefault(at_key(x.get("place")), {}))
                          if isinstance(x, dict) and x.get("kind") != "talk"
                          else x for x in a.get("shots") or []] if isinstance(a.get("shots"), list) else []
            _mend_starts([x for x in a["shots"] if isinstance(x, dict)] if all(
                isinstance(x, dict) for x in a["shots"]) else [], sec)
            a["_carry"] = crr
            a["_said"] = [str(x.get("action") or "") for x in a["shots"] if isinstance(x, dict)]
            for x in a["shots"]:
                if isinstance(x, dict):
                    x["who"] = list(dict.fromkeys(w for w in (cast_of(v, cast) for v in (x.get("who") or [])) if w))
                    if x.get("action"):
                        x["action"] = unname(str(x["action"]), cast, dress, x["who"])
            a["shots"] = [x for x in a["shots"] if isinstance(x, dict)]
            _talk_voices(a["shots"], sec, quotes, cast)
            ends_ = boundary_runs(a["shots"], *edge)
            faults = _shot_faults(a, cast, sec, quotes, RGB.places() + [home] + others) + _twice_faults(a["shots"]) + _repeats(a, pics_before, pics_scene) + (
                _song_faults(a["shots"], sec) + _song_repeats(a["shots"], song_shown, a["_said"]) if song else []) + [
                f"shot {i} is at {x.get('place')}: this scene is at {home}" + (f" and may cut to {', '.join(others)}"
                                                                               if others else "")
                for i, x in enumerate(a["shots"], 1) if x.get("kind") != "talk" and scenes and i - 1 not in ends_ and
                not any(RG.place_key(x.get("place")) == RG.place_key(w) for w in [home] + others)] + [
                f"shot {i}'s setting names {', '.join(n_)}: where people are, their posture and clothes go only in "
                f"\"people\"" for i, x in enumerate(a["shots"], 1)
                if x.get("kind") != "talk" and (n_ := named_in(x.get("setting"), cast))]
            return a, faults, scr

        got = json.loads(cp.read_text()) if cp.exists() else {}
        hit = got.get("k") == k and bool(got.get("reply"))
        regroup_ = False
        # 12-03 user ("make it smarter so it doesn't remake things unless there's something new"): an answer to the
        # same passage (the same question of the story, its people and what came before) is kept when only the
        # instructions' words, the effort or the model changed, as long as it passes every rule of today
        same_in = not hit and bool(got.get("reply")) and (got.get("ask") or {}).get("q") == q0 \
            and got.get("song_rev", "") == (SONG_ASK_REV if song else "")
        if hit or same_in:
            reply = got["reply"]
            a, faults, scr = process(reply)
            faults += [f for f in got.get("faults") or [] if HELD_FAULT in f and song]   # (_song_held: asked once)
            new = [f for f in faults if f not in (got.get("faults") or [])]
            if new:         # 10-28: a rule added since (the desk shot's three verbs in one sentence) only logged on
                hit = False     # a cached answer; the passage that breaks it now is asked again, the others replay
                log(f"  passage {pa:.1f} s: asked again: its cached shots break a newer rule: {new[:2]}")
            elif not got.get("regrouped") and (lost_ := staged_lost(sd, pa, pb)):
                hit, regroup_ = False, True     # (once: the answer that comes back is kept whatever its staging)
                log(f"  passage {pa:.1f} s: asked again: the staging lost people named for {len(lost_)} of its "
                    f"shots {lost_[:3]}")
            elif same_in:
                hit = True
                log(f"  passage {pa:.1f} s: kept: the same passage, and its shots pass every rule "
                    f"({_what_changed(got.get('ask'), system, q0)})")
                cp.write_text(json.dumps(dict(got, k=k, ask={"system": system, "q": q0},
                                              song_rev=SONG_ASK_REV if song else ""), indent=1))
        if not hit:
            if got.get("reply") and got.get("k") != k:
                log(f"  passage {pa:.1f} s: asked again: {_what_changed(got.get('ask'), system, q0)}")
            if not animate_up:
                animate.igpu("strata", log)
                animate_up = True
            a, faults, scr, reply = {}, [], dict(screen), ""
            # too long (decode slows with context); WHOLE_SCENE: all of the scene stays, on a server that holds it
            turns_[:] = _trim_turns(turns_, HISTORY_CHARS if not WHOLE_SCENE else 10 ** 9)
            talk_[:] = [m_ for t_ in turns_ for m_ in t_]
            turn = [{"role": "user", "content": q0.replace("{fix}", "")}]
            best_ = None
            for try_ in range(3):
                # the conversation so far (the system prompt, the passages before and their answers) is marked as
                # what goes on: the questions asked between two passages (chains, opening keys, a mended sentence)
                # no longer push its state out of the server, and the next passage reads only what is new
                reply, cached = _direct(log, [{"role": "system", "content": system}] + talk_ +
                                          turn, max_tokens=2 * 5000 + THINK_TOKENS * bool(DIRECT_EFFORT), effort=DIRECT_EFFORT,
                                          prefix=1 + len(talk_))
                log(f"  passage {pa:.1f} s: {cached} of the prompt's tokens cached")
                a, faults, scr = process(reply)
                if song and a.get("shots"):
                    held_ = _song_held(a["shots"], a.get("_said") or [], hs.get("room") or "", lambda q_: _direct(
                        log, [{"role": "user", "content": q_}], max_tokens=1500)[0],
                        before=state or hs.get("now") or "")
                    faults = faults + held_
                else:
                    held_ = []
                if not a.get("shots") and (ASKED.get(threading.get_ident()) or {}).get("end") == "length" and try_ < 2:
                    # cut off before its answer (a server that ended it mid-thought): no answer is not the
                    # director having nothing to show. Asked again as it was; two such passages were filled with
                    # the same quiet shot six times over (12-09)
                    log(f"  passage {pa:.1f} s: try {try_ + 1} was cut off before its answer: asked again")
                    continue
                if not faults:
                    break
                log(f"  passage {pa:.1f} s: try {try_ + 1} broke {len(faults)} rule(s): {faults}")   # (11-01: which rules
                if not _retry_worth(best_, len(faults)):
                    # (11-28: nine passages of a song each took all three tries and kept every fault of the first,
                    # five of them the same answer word for word three times: 18 of the director's 27 calls)
                    log(f"  passage {pa:.1f} s: no fewer faults than the try before: not asked again")
                    if best_ and best_[0] < len(faults):
                        reply, held_ = best_[1], best_[2]
                        a, faults, scr = process(reply)
                        faults = faults + held_
                    break
                best_ = (len(faults), reply, held_)
                turn += [{"role": "assistant", "content": reply or ""},
                         {"role": "user", "content": "Your last answer broke the rules: " + "; ".join(faults) +
                          ". Write it again, the whole passage."}]
            if faults:                  # 11-01 user: one sentence asked again, as an extra last step after the retries
                r2 = _mend(reply, faults, cast, lambda q_: _direct(log,
                                                                     [{"role": "user", "content": q_}], max_tokens=400)[0], named_in)
                if r2:
                    a2, f2, s2 = process(r2)
                    f2 = f2 + held_         # (what the opening picture lacks is not a sentence to mend)
                    if len(f2) < len(faults):
                        log(f"  passage {pa:.1f} s: mended {len(faults) - len(f2)} fault(s) one sentence at a time")
                        a, faults, scr, reply = a2, f2, s2, r2
            if a.get("shots"):          # kept with its own key, faults and all (10-27 audit: a faulted passage was
                cp.write_text(json.dumps({"k": k, "reply": reply, "faults": faults,   # re-asked every run)
                                          "ask": {"system": system, "q": q0},   # (what a miss changed)
                                          "song_rev": SONG_ASK_REV if song else "",
                                          **({"regrouped": True} if regroup_ else {})},
                                         indent=1))
        said_ = a.pop("_said", None) or []
        if song:
            song_shown += [{"kind": x.get("kind"), "action": w_ or x.get("action")}
                           for x, w_ in zip(a.get("shots") or [], said_ + [""] * 99)]
        if faults:
            _problem(book, log, f"passage {pa:.1f}-{pb:.1f} s: the director's shots still break the rules: {faults}")
            for i_, x in enumerate(a.get("shots") or [], 1):
                # (a song's action that still needs what its picture lacks after every try is not played: the shot
                # holds as its opening picture, the people moving a little, rather than a thing made up in it)
                if x.get("kind") != "talk" and any(f.startswith(f"shot {i_}'s action {HELD_FAULT}") for f in faults):
                    log(f"  passage {pa:.1f} s: shot {i_} plays without its action ({str(x.get('action'))[:80]})")
                    x.update(action="", kind="quiet")
            for x in a.get("shots") or []:      # what would contradict "people" in the picture leaves the setting
                if x.get("kind") != "talk" and named_in(x.get("setting"), cast):
                    x["setting"] = " ".join(z for z in re.split(r"(?<=[.;])\s+", str(x["setting"]))
                                            if not named_in(z, cast))
            scr, crr = dict(screen), {p_: {w: dict(v) for w, v in c_.items()} for p_, c_ in carry.items()}
            a["shots"] = [compose(x, cast, crs, scr, lambda v: cast_of(v, cast), crr.setdefault(at_key(x.get("place")), {}))
                          if x.get("kind") != "talk" else x for x in a.get("shots") or []]
            a["_carry"] = crr
        row_keys(a.get("shots") or [])
        screen.update(scr)
        carry = a.pop("_carry", None) or carry
        if a.get("shots"):               # the conversation goes on with this passage and its answer (the bad tries dropped)
            # (11-28: kept with its bad tries, "so the next prompt starts with what is cached", the history taught
            # the director to hand in an earlier passage's answer again, whole, and nothing more was cached: what
            # pushed the conversation out of the server were the questions between two passages. See `prefix`.)
            turns_.append([{"role": "user", "content": q0.replace("{fix}", "")},
                           {"role": "assistant", "content": reply or json.dumps(a)}])
            talk_[:] = [m_ for t_ in turns_ for m_ in t_]
        if CHAINS and any(x.get("kind") == "action" for x in a.get("shots") or []):
            def ask_(msgs):
                nonlocal animate_up
                if not animate_up:
                    animate.igpu("strata", log)
                    animate_up = True
                return _direct(log, msgs, max_tokens=3000)[0]
            chs = ask_chains(q0, a["shots"], cast, named_in, {w: describe(RGB, w, dress) for w in cast}, ask_,
                             sd / "passages" / f"p{mid_t:06d}.chains.json", log)
            if CHAIN_MOVES:
                chs = [c for c in chs if chain_moves(c, ask_, sd / "passages" / f"p{mid_t:06d}.motion.json", log)]
            for j_, (nums, head) in enumerate(chain_heads(a["shots"], chs, cast, crs, screen,
                                                          lambda v: cast_of(v, cast))):
                tag = {"key": f"{mid_t}:{j_}", "shot": head}
                for n_ in nums:         # (the cut below copies it onto every moment made from these shots)
                    a["shots"][n_ - 1] = dict(a["shots"][n_ - 1], _chain=tag)
                log(f"  passage {pa:.1f} s: chain over shots {nums}: " + " | ".join(head["chain"]["lines"]))
        up_ = threading.Lock()          # (asked 4 at a time: the model started once)

        def ask_open(msgs, n_):
            nonlocal animate_up
            with up_:
                if not animate_up:
                    animate.igpu("strata", log)
                    animate_up = True
            return _direct(log, msgs, max_tokens=n_)[0]
        try:                            # the director's own action lines (the shots carry them with looks for names)
            raw = [x for x in json.loads(re.search(r"\{.*\}", reply, re.S).group(0))["shots"] if isinstance(x, dict)]
        except (AttributeError, ValueError, KeyError, TypeError):
            raw = []
        acts = [str(x.get("action") or "") for x in (raw if len(raw) == len(a.get("shots") or []) else
                                                      a.get("shots") or [])]
        if OPENING and any(x.get("kind") == "action" and not x.get("_chain") for x in a.get("shots") or []):
            n_open = opening_keys(a["shots"], acts, cast, crs, screen, lambda v: cast_of(v, cast), named_in, ask_open,
                                  sd / "passages" / f"p{mid_t:06d}.opening.json", log)
            log(f"  passage {pa:.1f} s: {n_open} single action key(s) from the opening staging")
        tellers = [None if x.get("kind") == "talk" or not (pk_ := at_key(x.get("place"))) or   # (a boundary place
                   pk_ in {RG.place_key(v) for v in edge if v} else                          # is no telling)
                   next((c["teller"] for c in open_ if RG.place_key(c["place"]) == pk_), "") or "the narration"
                   for x in a.get("shots") or []]
        if TOLD_PEOPLE and any(w is not None and not x.get("_chain") for w, x in zip(tellers, a.get("shots") or [])):
            if loraed is None:
                loraed = [w for w in RGB.people() if RGB.lora(w)[0]]
            n_told = told_keys(a["shots"], acts, tellers, cast, crs, screen, lambda v: MF._cast_name(v, loraed, [], RGB),
                               lambda c_: (lambda v: cast_of(v, c_)), named_in, loraed, ask_open,
                               sd / "passages" / f"p{mid_t:06d}.told.json", log)
            log(f"  passage {pa:.1f} s: {n_told} told-place key(s) with the event's own people")
        shots = a.get("shots") or []
        if not shots:                   # nothing usable at all: said so, and the people here, still
            _problem(book, log, f"passage {pa:.1f}-{pb:.1f} s: no usable shots from the director (quiet shots instead)")
            n = max(1, math.ceil(sec / SHOT_MAX))
            shots = [compose({"people": [dict(name=w, side=["left", "right"][j % 2], pose=last_pose.get(w, "standing"),
                                              at=last_at.get(w, "")) for j, w in enumerate(cast[:2])],
                              "setting": "", "start": i * sec / n, "kind": "quiet", "place": home, "framing": "medium",
                              "action": "They listen and look at one another."}, cast, crs, screen,
                             lambda v: cast_of(v, cast)) for i in range(n)]
        at_edge = {id(shots[i]): w for i, w in boundary_runs(shots, *edge).items()}     # (E26: kept at their place)
        st = [float(x.get("start") or 0) for x in shots]
        st[0] = 0.0
        for i in range(1, len(st)):     # starts in order, and at least 1 s apart
            st[i] = min(max(st[i], st[i - 1] + 1.0), sec - 0.5)
        if TOLD_SCENERY and len(tellers) == len(shots):
            shots, st, n_back = told_scenery(shots, st, sec, pa, tellers, spans, lambda v: cast_of(v, cast))
            if n_back:
                log(f"  passage {pa:.1f} s: {n_back} told-place shot(s) with nobody in them showed a picture already "
                    f"shown: back on the teller")
        shots, st = _talk_cuts(shots, st, sec, pa, spans, voices, lambda v: cast_of(v, cast), pts)
        keep_ = [i for i in range(len(st)) if i == 0 or (st[i + 1] if i + 1 < len(st) else sec) - st[i] >= SHOT_SHORT]
        shots, st = [shots[i] for i in keep_], [st[i] for i in keep_]     # a too-short shot: the one before runs on
        cuts_ = []
        for x0, x, b in zip(shots, st, st[1:] + [sec]):
            after = None
            if x0.get("kind") == "talk":    # (10-27: 10 of 74 talk shots ran on into the narration after their line)
                who_ = cast_of(x0.get("speaker"), cast)
                ends = [b_ for a_, b_, _ in spans.get(who_, []) if a_ < pa + b and b_ > pa + x]
                end = min(b, max(ends) - pa) if ends else b
                if b - end >= SHOT_SHORT and end - x >= SHOT_SHORT:     # the rest: the listener's reaction
                    after = ({"kind": "reaction", "of": x0.get("listener") or x0.get("speaker"),
                              "to": x0.get("speaker")}, end, b)
                    b = end
            # 10-30 user ("remove the cutaways"): a long line cut to the listener every 8 s - 11 close-ups of Holmes
            # while Helen spoke. A line stays on its speaker to its end (the talk clip chains its pieces)
            cuts_.append((x0, x, b))
            if after:
                cuts_.append(after)
        # 10-30 user ("some pauses in the video while audio is delivered"): a quiet clip is at most SHOT_MAX + 0.5 s,
        # and a longer slot froze its last frame (1.4-3.5 s, five times in ten minutes): it is cut in even pieces
        cuts_ = [(p_, a_ + (b_ - a_) * j / k_, a_ + (b_ - a_) * (j + 1) / k_)
                 for p_, a_, b_ in cuts_
                 for k_ in [1 if p_.get("kind") == "talk" else max(1, math.ceil((b_ - a_) / (SHOT_MAX + 0.5)))]
                 for j in range(k_)]

        def held(w):                    # how someone is in the scene now: from the last shot that placed them
            pz = lp.get(w, "")          # (lp, la: the poses in the place this shot is at - state_at)
            return f"{w} {POSE_VERB[pz]}{' ' + la[w] if la.get(w) else ''}" if pz else ""

        def talk_held(w):               # held() and what they hold now: a talk shot's picture leads with it (E22)
            hd = holding.get(at_key(tp), {}).get(w, "")
            return (held(w) or w) + (f", holding {hd}" if hd else "")

        def lead(order):                # a talk shot with others in it: the speaker first, nearest the viewer (E22)
            lay = talk_layout({"kind": "talk", "who": order, "speaker": who})
            pos = {w: lb for w, (_, lb) in zip(order, lay)}
            return TALK_LEAD.format(held=talk_held(who), where=pos[who], who=who, rest="; ".join(
                f"{talk_held(w)}, {pos[w]}, head turned to look at {who}" for w in order if w != who))

        def abed(w):                    # in bed now (the last shot that placed them): stays there until a shot moves them
            return lp.get(w) in BED_POSE and bool(IN_BED.search(la.get(w, "")))

        sc_who = [w for w in (cast_of(v, cast) for v in sc_.get("who") or []) if w]   # everyone in the scene
        for x0, x, b in cuts_:
            t, d = pa + x, b - x
            if d < 0.4:
                continue
            place = at_edge.get(id(x0)) or \
                next((w for w in [home] + others if RG.place_key(w) == RG.place_key(x0.get("place"))), home)
            lp, la = state_at(place)
            if x0.get("kind") == "reaction":          # the listener's reaction during a long line
                lis, spk = cast_of(x0.get("of"), cast), cast_of(x0.get("to"), cast)
                if not lis:
                    continue
                rp = told_at(t, spk, lis) or where_of.get(lis) or home     # (a reaction inside the telling: there)
                lp, la = state_at(rp)
                # 10-29: "eyes on the speaker" drew the speaker into the close-up - a second man in the listener's
                # own nightshirt (27 of 74 quiet clips, retakes the same): the one spoken to looks off the picture's
                # edge, on the speaker's side of the scene, and is said to be alone. 10-30: looking off the edge drew a
                # second Helen in from that side too: eyes lowered, inside the picture
                x0 = {"kind": "quiet", "framing": "close", "place": rp, "who": [lis],
                      "pose": {lis: POSE_WORDS.get(lp.get(lis, "stand"), "standing").split()[0]},
                      "picture": ((f"a close view of {lis}'s head and shoulders, " if abed(lis) else "")   # (10-29: in
                                  + (held(lis) or f"{lis} listens")          # bed, drawn as a wide of the whole room)
                                  + (f", facing toward {spk}" if spk else "") + "."),
                      "action": f"{describe(RGB, lis, dress)}, alone in the picture, listens closely with eyes "
                                f"lowered, then gives a small nod."}
                place = x0["place"]
            if x0.get("kind") == "talk":
                who = cast_of(x0.get("speaker"), cast)
                if who and any(min(t + d, b_) - max(t, a_) > 0.3 for a_, b_, _ in spans.get(who, [])):
                    mid = shot_mid("talk", t)
                    e = talk_moment(mid, who, t, d, creature=who in crs)
                    tp = where_of.get(who) or home or place    # 10-27: talk shots on the title card / back in the bedroom
                    lis = cast_of(x0.get("listener"), cast)
                    lis = lis if lis and lis != who else None
                    # 10-31: Julia's lines to young Helen were drawn in the Baker Street sitting room (8 of them,
                    # 673-710 s): a line between people of the telling is at the told place, with its poses
                    tp = told_at(t, who, lis) or tp
                    lp, la = state_at(tp)
                    if song:            # (a song: the director stages each talk shot; 11-08, every sung shot carried
                        for pl in x0.get("people") or []:     # one early pose - the singer at the helm, all song)
                            w_ = cast_of(pl.get("name"), cast) if isinstance(pl, dict) else None
                            if w_:
                                lp[w_] = pose_cat(pl.get("pose")) or lp.get(w_) or "stand"
                                if str(pl.get("at") or "").strip():
                                    la[w_] = str(pl["at"]).strip().rstrip(".")
                                h_ = str(pl.get("holds") or "").strip().rstrip(".")
                                holding.setdefault(at_key(tp), {})[w_] = "" if h_.lower() in ("nothing", "none") \
                                    else re.sub(r"^holding\s+", "", h_)
                    fr = str(x0.get("framing") or "").lower()
                    sh = {"id": f"{mid}_s0", "dur": d, "who": [who], "framing": "close" if fr.startswith("close")
                          else "medium", "kind": "talk", "place": tp, "action": "",
                          "picture": (TALK_CREATURE if who in crs else TALK_PICTURE).format(who=who)}
                    if abed(who) and who not in crs:      # a close-up in bed: the pillows behind the face, not a chair
                        sh["picture"] += f", {BED_POSE[lp[who]]} in bed, against the pillows, the covers at the chest"
                    if song and fr.startswith("group") and who not in crs and any(
                            x_.get("group") for a_, b_, x_ in spans.get(who, []) if b_ > t and a_ < t + d):
                        chor = [w for w in (sc_who or []) if w in cast and w not in crs
                                and (w in people_here or w in where_of or w == who)]
                        if len(chor) >= 2 and who in chor:     # (11-08 user: "a chorus of multiple people singing ...
                            for w in chor:                     # many people all singing")
                                screen.setdefault(w, max(screen.values(), default=-1) + 1)
                            gr = sorted(chor, key=lambda w: screen[w])
                            sh.update(who=gr, speaker=who, chorus=True, picture=lead(gr).replace(
                                f", head turned to look at {who}", ", singing along, mouth open on a vowel").replace(
                                ", listening", ", everyone singing together"))
                    if not sh.get("chorus") and lis and who not in crs and lis not in crs and not fr.startswith("close"):
                        # the scene's ONE side map, the same the other shots use (10-27 audit: talk shots kept their
                        # own, and Helen and Holmes swapped sides at every cut between a talk shot and the others)
                        if who not in screen and lis not in screen:
                            screen.update({who: 0, lis: 2})
                        screen.setdefault(who, 2 if screen.get(lis, 0) <= 1 else 0)
                        screen.setdefault(lis, 2 if screen[who] <= 1 else 0)
                        lr = sorted((who, lis), key=lambda w: (screen[w], w != who))
                        side = "left" if lr[0] == who else "right"
                        # (10-27 user: the seated/lying variant without "waist up, close to the viewer" broke the lip
                        # sync - one two-shot template again, the one that worked)
                        # (10-30: a group shot drew everyone in the scene's list - Roylott at Baker Street before
                        # he came in, taken for a second Watson): only those already shown here, and the two talking
                        group = [w for w in (sc_who or []) if w in cast and w not in crs
                                 and (w in people_here or w in where_of or w in (who, lis))]
                        if fr.startswith("group") and len(group) >= 3 and who in group:
                            for w in group:     # (10-28 user: Holmes's aside to Watson as a three-shot, Watson never
                                screen.setdefault(w, max(screen.values(), default=-1) + 1)   # in Helen's place)
                            gr = sorted(group, key=lambda w: screen[w])
                            sh.update(who=gr, listener=lis, speaker=who, picture=lead(gr))
                        # the director's over-the-shoulder kept for a pair's first line too (10-28 user: Helen in
                        # the armchair, Holmes at the desk - apart, so a two-shot side by side broke the blocking)
                        elif fr.startswith("two") or (pair != {who, lis} and not fr.startswith("over")):
                            sh.update(who=lr, listener=lis, speaker=who, picture=lead(lr))
                        elif abed(lis):         # over the shoulder of someone in bed: his back drawn standing (10-29,
                            sh["framing"] = "close"     # 1092) - the speaker's close-up instead
                        else:
                            sh.update(who=lr, listener=lis, ots=lis, picture=TALK_OTS.format(
                                who=who, side=side, other="right" if side == "left" else "left", listener=lis))
                            if abed(who):       # past the one at the bedside onto the one in bed
                                sh["picture"] = sh["picture"].replace("seen from the chest up", f"{BED_POSE[lp[who]]} "
                                                                      "in bed under the covers, propped against the "
                                                                      "pillows, seen from the chest up", 1)
                        pair = {who, lis}
                    hs_ = [held(w) for w in sh["who"] if held(w)] if sh.get("ots") else []   # (a close-up:
                    if hs_:                       # none - "beside the bed" put an empty bed and his whole stance in it)
                        sh["picture"] += ". " + "; ".join(hs_)
                    sh["pose_held"] = {w: lp[w] for w in sh["who"] if lp.get(w)}
                    new_es.append(e)
                    by[mid] = [sh]
                    new_sheets[mid] = dict(place_sheet.get(tp) or {}, elsewhere="")
                    continue
                # a talk shot when its speaker isn't speaking: the people listening, never "speaking" (said so)
                _problem(book, log, f"{t:.1f} s: a talk shot of {who or x0.get('speaker')} while they are not speaking")
                ppl_ = [w for w in [who, cast_of(x0.get("listener"), cast)] if w] or cast[:1]
                place = home
                lp, la = state_at(place)
                x0 = {"kind": "quiet", "framing": "medium", "who": ppl_, "place": home,
                      "pose": {w: POSE_WORDS.get(lp.get(w, "stand"), "standing").split()[0] for w in ppl_},
                      "picture": "; ".join(held(w) or w for w in ppl_) + ".", "action": "They look at one another."}
            kind_ = x0.get("kind") if x0.get("kind") in ("action", "quiet") else "quiet"
            mid = shot_mid(kind_, t)
            new_es.append({"id": mid, "kind": "action", "t": t, "dur": d, "route": "shot", "where": place,
                           "who": x0.get("who") or []})
            sh = {k_: v for k_, v in x0.items() if k_ not in ("start", "speaker", "listener")}
            sh.update(id=f"{mid}_s0", dur=d, place=place, framing=x0.get("framing") if x0.get("framing") in
                      ("wide", "medium", "close") else "medium",
                      kind=kind_)
            if sh["framing"] == "close" and len(sh.get("who") or []) == 1 and \
                    len([w for w in sc_who if w not in crs]) > 1:
                sh["tight"] = True
                if not sh.get("picture", "").startswith("a close view of"):
                    sh["picture"] = f"a close view of {sh['who'][0]}'s head and shoulders: " + sh.get("picture", "")
            by[mid] = [sh]
            new_sheets[mid] = dict(place_sheet.get(place) or {}, elsewhere="")
            prev_shot = sh
            lp, la = state_at(place)
            for pl in sh.get("placed") or []:  # how each one is now, for the talk and reaction shots that follow
                end = pose_cat((sh.get("pose_end") or {}).get(pl["name"])) or pl["pose"]
                lp[pl["name"]] = end    # (in the place it shows: the telling's poses stay in the telling)
                if pl.get("at"):
                    la[pl["name"]] = pl["at"]
                holding.setdefault(at_key(place), {})[pl["name"]] = pl.get("holds") or ""   # ("" = set down)
            if place and (place == home or not home):
                where_of.update({w: place for w in sh.get("who") or []})
            elif place:
                cut_where.update({w: place for w in sh.get("who") or []})
        pics_scene += [by[m_["id"]][0].get("picture", "") for m_ in new_es if float(m_["t"]) >= pa - 1e-6
                       and by[m_["id"]][0].get("kind") != "talk"]
        people_here = list(dict.fromkeys(people_here + [w for m_ in new_es if by.get(m_["id"]) and
                                                         by[m_["id"]][0].get("place") == home
                                                         and float(m_["t"]) >= pa for w in by[m_["id"]][0]["who"]]))
        state = str(a.get("state_end") or state)[:600]
        for m_ in new_es:
            if float(m_["t"]) >= pa - 1e-6:
                s_ = by[m_["id"]][0]
                log(f"{s_['id']} ({s_['dur']:.1f} s, {s_['kind']}, {s_.get('framing')}, {', '.join(s_['who'])}, "
                    f"{s_.get('place')}): {s_.get('picture', '')} || {s_.get('action', '')}")
    if animate_up and not keep_llm:     # (the set sheets come next and ask it too: no reload)
        subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
    for mid, sh in new_sheets.items():   # the place's "as it is now" comes from the director's own state now
        sh.pop("now", None)
    # 10-28 user: "Farintosh," and the next line jittered between them - two close-ups of Holmes, each from its own
    # key, because a passage boundary fell between them (the same-speaker merge works inside a passage only). Across
    # the whole stretch now: back-to-back talk shots of one speaker in one framing and place are ONE shot - one key,
    # one chained render; the narration between them is silent in its voice cut, so the lips rest there
    merged = []
    for e in new_es:
        p_ = merged[-1] if merged else None
        if p_ and e.get("kind") == p_.get("kind") == "talk" and e.get("speaker") == p_.get("speaker") and \
                len(by.get(e["id"]) or []) == len(by.get(p_["id"]) or []) == 1:
            sp, se = by[p_["id"]][0], by[e["id"]][0]
            if all(sp.get(k) == se.get(k) for k in ("framing", "place", "who")) and \
                    abs(float(p_["t"]) + float(p_["dur"]) - float(e["t"])) < 0.05:
                d = float(p_["dur"]) + float(e["dur"])
                merged[-1] = talk_moment(p_["id"], p_["speaker"], float(p_["t"]), d, creature=p_.get("creature"))
                sp["dur"] = d
                by.pop(e["id"], None)
                new_sheets.pop(e["id"], None)
                continue
        merged.append(e)
    new_es = merged
    carry_poses(new_es, by, tuple(x["start"] for x in scenes[1:]))
    return new_es, by, new_sheets


PLACE_ASK = """Describe the place "{where}" as a painter would see it {side}, empty: no people and no animals. One sentence
of under 35 words: the ground, the buildings or the landscape, what stands there, the light. {period} Use what this
passage says and things that belong in such a place. Only the place itself: nothing the story's people carry, make
or bring, and no light without its source.

Passage: {text}

Answer with the sentence only."""


# 10-24: the scene room hung "a dark blue sword above the door" (the sword the story makes) despite the rule
# and (10-24 King's Hall) "a massive black dragon silhouette" in its windows in every key
# 10-27 user: "what's the right way to prevent [going back to a shot from a previous scene] in the first place?": a
# SCENE BREAKDOWN first, over the whole chapter (like a screenplay's scene headings), then every passage is directed
# inside its scene. The director's conversation starts again at each scene (an old scene's shots can't be copied in);
# what carries across (clothes, props, how things stand) carries in the breakdown and the passage-to-passage state.
BREAKDOWN_ASK = """You are a film's director, breaking a chapter of a book into its SCENES before you plan any shots,
like the scene headings of a screenplay. A new scene starts when the people of the story go somewhere else, or when
time jumps. Someone TELLING of another place or time (a story, a memory) stays in the scene where they tell it: list
the places the telling may cut to as "cutaways". {narrator}

The places already known (use these names when it is one of them; else name a new place plainly, with "(inside)" or
"(outside)"): {places}
The people of the book: {people}

THE CHAPTER, each line [seconds from its start] who: the words:
{text}

Reply with JSON only: {{"scenes": [{{"start": 0.0, "place": "...", "who": ["the people there, also the silent ones, each by their own name: someone the chapter gives no name is written in the chapter's own words for them, never under another person's name"],
"what": "one sentence: what happens in the scene", "cutaways": [{{"place": "...", "teller": "the one who tells of it",
"from": <the second the telling starts>, "to": <the second it ends>}}],
"opens": "how things stand as it opens, for a painter: what each one holds, postures, the time of day and the
light; their clothes ONLY as the text says them (nothing about clothes the text does not tell), at most 60 words",
"blocking": "how YOU stage the scene for the camera, kept for all of it: everyone present, left to right as the camera
sees them, where each one is and their posture, each by name with their side of the picture and what they are at;
who talks with whom most; and the lines one of them says
to someone else, which you will shoot with everyone in the picture. At most 70 words"}}]}}
Block each scene like a stage director: count everyone present (also the silent ones), give them their places, and
keep those places - nobody changes side or stands in someone else's place unless the story moves them.
The first scene starts at 0.0; each later one after the one before; scenes in story order."""


def scene_list(book: Path, stem: str, log=print) -> list:
    """The chapter's scene breakdown from the same inputs wherever it is asked for (the director, the wardrobe), so
    it is made once and shared from its cache: the whole chapter's cast, places and timeline, whatever the span."""
    sys.path.insert(0, str(HERE.parent))
    R_ = RG.Book(book)
    plan = json.loads((MF.paths(book, stem)[0] / "plan.json").read_text())
    chars = list(dict.fromkeys(p_ for p_ in (R_.person(x) for x in ((plan.get("look") or {}).get("characters") or {}))
                               if p_)) or R_.people()
    tl = load_timeline(book, stem, chars)
    fp = MF.paths(book, stem)[0] / "flow3d" / "plan.json"       # the planner's places, when it has planned
    real = [e["where"] for e in (MF.entries(book, stem, 0, 1e9) if fp.exists() else [])
            if e.get("where") and not NO_PLACE.search(e["where"])]
    known = list({RG.place_key(w): w for w in R_.places() + real}.values())   # each place once, by its one name
    lp = book / "work" / "video" / "look.json"
    # (a side described for a place the book already had - "X (inside)" - is not a place a run invented: E34)
    ours = {RG.place_key(w) for w in (json.loads(lp.read_text()).get("_described") or {} if lp.exists() else {})
            if not RG.side_of(w)}
    stable = [w for w in known if RG.place_key(w) not in ours]
    return breakdown(book, stem, tl, chars, known, R_.narrator() or "", log, stable=stable)


def scene_notes(book: Path, stem: str, log=print) -> str:
    """How each scene opens, by the chapter paragraph it opens in: "[from paragraph 3] Watson in a nightshirt ..."."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader.score import paragraphs
    paras = [re.sub(r"\s+", " ", p) for p in paragraphs((book / "chapters" / f"{stem}.txt").read_text())]
    tl = load_timeline(book, stem)
    out = []
    for sc in scene_list(book, stem, log):
        x = min(tl, key=lambda y: abs(float(y["t"]) - float(sc["start"])))
        k = re.sub(r"\s+", " ", str(x.get("text") or ""))[:40]
        i = next((j for j, p in enumerate(paras) if k and k in p), None)
        if i is not None and sc.get("opens"):
            out.append(f"[from paragraph {i}] at {sc['place']}: {sc['opens']}")
    return "\n".join(out)


def _unnamed_there(sc: list, tl: list, chars: list, end: float) -> list:
    """Scenes that list a cast person whom none of the scene's own lines names or has speaking."""
    out = []
    ss = sorted((x for x in sc if isinstance(x, dict)), key=lambda x: float(x.get("start") or 0))
    for a_, b_ in zip(ss, ss[1:] + [{"start": end}]):
        t0, t1 = float(a_.get("start") or 0), float(b_.get("start") or end)
        txt = " ".join(f"{x.get('text') or ''} {x.get('speaker') or ''}" for x in tl if t0 <= float(x["t"]) < t1)
        for w in a_.get("who") or []:
            nm = MF._cast_name(w, chars, [])
            parts = [p_ for p_ in re.findall(r"[A-Za-z]{3,}", nm or "") if p_.lower() not in _TITLE_WORDS]
            if nm and parts and not any(re.search(rf"\b{re.escape(p_)}\b", txt, re.I) for p_ in parts):
                out.append(f"the scene from {t0:.0f} s lists {nm}, but none of its lines ({t0:.0f}-{t1:.0f} s) names {nm}")
    return out


BREAKDOWN_CHECKS = "named-there/1"       # the checks an answer goes through (a cached answer is one that passed them)
_TITLE_WORDS = {"old", "young", "the", "mrs", "miss", "doctor", "sir", "lady", "lord", "captain", "father", "mother"}


def breakdown(book: Path, stem: str, tl: list, chars: list, places: list, nar: str, log=print,
              stable: list | None = None) -> list:
    """The chapter's scenes [{"start", "end", "place", "who", "what", "cutaways", "opens"}], by the director over the
    whole chapter at once (cached in shots/scenes/breakdown.json by its question)."""
    from tts_reader import animate
    from tts_reader import bookcaster as BC
    song = song_of(book)
    end = float(song["seconds"]) if song else float(tl[-1]["t"]) + 0.4 * len(tl[-1]["text"].split())
    text = "\n".join(f"[{float(x['t']):.0f}] {_who_full(x.get('speaker') or 'narrator', chars) or 'narrator'}: "
                     f"{x['text']}" if not song else
                     f"[{float(x['t']):.0f}] ({x.get('section') or 'song'}) " + (
                         "(music)" if x.get("kind") == "music" else
                         f"{_who_full(x.get('speaker'), chars) or x.get('speaker')} sings: {x['text']}") for x in tl)
    q = BREAKDOWN_ASK.format(narrator=(f"The narrator, {nar}, tells the story as 'I'; a stretch where {nar} looks "
                                       f"back before the story begins is a scene of its own." if nar else "") + (
        SONG_BREAKDOWN.format(singer=RG.Book(book).person(song["singer"]["name"]) or song["singer"]["name"]) + SIDES_RULE
        if song else "") + ("\n" + RG.Book(book).direction() if RG.Book(book).direction() else ""),
                             places="; ".join(places) or "(none yet)", people=", ".join(chars), text=text)
    cp = shot_dir(book, stem) / "scenes" / "breakdown.json"
    cp.parent.mkdir(parents=True, exist_ok=True)
    k = MF._h(q + BREAKDOWN_EFFORT + BREAKDOWN_CHECKS)
    # 10-30: describe_places adds the places a run invented to look.json, which changed this question and re-asked
    # the whole breakdown on the next run (a 4-hour re-plan and re-render): k2 leaves those places out
    k2 = MF._h(q.replace("; ".join(places) or "(none yet)", "; ".join(stable if stable is not None else places)
                         or "(none yet)", 1) + BREAKDOWN_EFFORT + BREAKDOWN_CHECKS)
    got = json.loads(cp.read_text()) if cp.exists() else {}
    if got.get("k") == k or (got.get("k2") and got.get("k2") == k2):
        sc = got["scenes"]
        if got.get("k2") != k2:
            cp.write_text(json.dumps(dict(got, k2=k2), indent=1))
    else:
        animate.igpu("strata", log)
        sc, turn, _n_asked = [], [{"role": "user", "content": q}], False
        for _ in range(4):
            # (at the director's temperature too: the user, 12-09, "switch it"; 0.3 before)
            reply, _c = _converse(BC.LLM_URL, BC.LLM_MODEL, turn, max_tokens=8000 + 16000 * bool(BREAKDOWN_EFFORT),
                                  effort=BREAKDOWN_EFFORT)
            m = re.search(r"\{.*\}", reply or "", re.S)
            try:
                sc = (json.loads(m.group(0)) if m else {}).get("scenes") or []
            except ValueError:
                sc = []
            faults = _breakdown_faults(sc, end)
            if not faults and not _n_asked:
                # once: a named person listed in a scene whose lines never name them (the chapter's unnamed father
                # asleep in an alcove was listed, and then shown, as the one old man of the cast). The director
                # looks again and decides; the answer to this one question is taken as it comes
                _n_asked = True
                faults = _unnamed_there(sc, tl, chars, end)
                if faults:
                    turn += [{"role": "assistant", "content": reply or ""},
                             {"role": "user", "content": "Look again at who is in each scene: " + "; ".join(faults) +
                              ". Someone the chapter gives no name is never one of the named people. Keep a person "
                              "listed only where the chapter itself puts that very person; write the whole list again."}]
                    faults = []
                    continue
            if not faults:
                break
            turn += [{"role": "assistant", "content": reply or ""},
                     {"role": "user", "content": "Your scene list broke the rules: " + "; ".join(faults) +
                      ". Write it again, the whole list."}]
        if faults:
            log(f"!!! the scene breakdown still breaks the rules: {faults}")
        if sc:
            cp.write_text(json.dumps({"k": k if not faults else "", "k2": k2 if not faults else "", "scenes": sc},
                                     indent=1))
    sc = [x for x in sc if isinstance(x, dict) and x.get("place")]
    sc.sort(key=lambda x: float(x.get("start") or 0))
    starts = sorted(float(x["t"]) for x in tl)
    for x in sc[1:]:                    # a scene starts where a paragraph or a spoken line starts (10-27: a scene cut
        x["start"] = min(starts, key=lambda t: abs(t - float(x.get("start") or 0)))  # at 130.0 split Watson's line)
    sc = [x for i, x in enumerate(sc) if i == 0 or x["start"] > sc[i - 1]["start"]]
    if sc:
        sc[0]["start"] = 0.0
    for a, b in zip(sc, sc[1:] + [{"start": end}]):
        a["start"], a["end"] = float(a.get("start") or 0), float(b["start"])
        # (who the scene lists that is no one of the cast: a group, "the whole crew", "every deckhand": kept, for
        # the place's set sheet to stand them there as its crowd, place_sheets. Dropped, a song's chorus on deck
        # written as "the whole crew takes the chorus" was cast and drawn as its lead alone, 12-13)
        a["others"] = [str(x).strip() for x in a.get("who") or [] if str(x).strip()
                       and not MF._cast_name(x, chars, [])]
        a["who"] = [w for w in (MF._cast_name(x, chars, []) for x in a.get("who") or []) if w]
        a["cutaways"] = [c for c in a.get("cutaways") or [] if isinstance(c, dict) and c.get("place")
                         and c["place"] != a["place"]]
        for c in a["cutaways"]:         # a telling: who tells it, and when (10-27: offered for the whole scene, the
            c["teller"] = MF._cast_name(c.get("teller"), chars, []) or ""   # director cut to Stoke Moran while Watson dressed)
            try:
                c["from"], c["to"] = float(c.get("from") or a["start"]), float(c.get("to") or a["end"])
            except (TypeError, ValueError):
                c["from"], c["to"] = a["start"], a["end"]
    for i, a in enumerate(sc, 1):
        log(f"scene {i} {a['start']:.0f}-{a['end']:.0f} s at {a['place']} ({', '.join(a['who'])}): {a.get('what', '')}"
            + (f" | cutaways {[c['place'] for c in a['cutaways']]}" if a["cutaways"] else ""))
    return sc


def _breakdown_faults(sc: list, end: float) -> list:
    if not sc:
        return ["no scenes"]
    out = []
    try:
        st = [float(x.get("start")) for x in sc]
    except (TypeError, ValueError, AttributeError):
        return ["every scene needs a number \"start\""]
    if st[0] > 1.0 or any(b <= a for a, b in zip(st, st[1:])) or st[-1] >= end:
        out.append(f"the starts must begin at 0.0 and rise, each before {end:.0f}")
    out += [f"scene {i} has no place" for i, x in enumerate(sc, 1) if not str(x.get("place") or "").strip()]
    out += [f"scene {i}'s place is no place ({x['place']}): name where the people are" for i, x in enumerate(sc, 1)
            if NO_PLACE.search(str(x.get("place") or ""))]
    return out


SET_ASK = """You design the SET of one place in a film made from a book: what a painter needs so that every picture of it
looks the same.

The place: {place}
{period}The people of the book: {people}
What happens there (the director's shots, in order):
{shots}
The story's words there: {said}{others}

Reply with JSON only:
{{"room": "two sentences: the FIXED things of this place and where each stands (the hearth with its chimney hood at
the back wall, the bellows on its left, ...). Never a person or creature, nothing the story's people carry, make or
bring; no weather or sky; for a place indoors, nothing seen outside it.",
 "fixtures": ["2 to 5 short names of things BUILT INTO this place a viewer must see in every wide picture of it"],
 "crowd": "the UNNAMED people always there (about twenty courtiers in dark robes along both walls), or \"\" when none"}}"""


def scene_groups(book: Path, stem: str, log=print) -> dict:
    """{place key: the groups the director's scenes there list that are no one of the cast ("the whole crew")}."""
    try:
        sc = scene_list(book, stem, log)
    except Exception as exc:             # noqa: BLE001  (no breakdown: no groups, the sheets as before)
        log(f"the scenes' groups were not read ({type(exc).__name__}: {str(exc)[:100]})")
        return {}
    out = {}
    for a in sc:
        for g in a.get("others") or []:
            k = RG.place_key(a.get("place") or "")
            if g.lower() not in {x.lower() for x in out.setdefault(k, [])}:
                out[k].append(g)
    return out


def place_sheets(book: Path, stem: str, es: list, by: dict, log=print, keep_llm: bool = False) -> dict:
    """{mid: {"scene", "room", "fixtures", "crowd"}}: one set sheet per place the DIRECTOR's shots use, made after it
    (10-27 user: should the scenes be an output of the director? Yes: the planner's places and the scene step's
    who's-here / how-things-stand made the title card, the talk back in the bedroom and ch2's lasting flames; the
    director now says where every shot is and carries how things stand itself). Cached by input in shots/scenes/."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    from tts_reader import bookcaster as BC
    from tts_reader.score import _chat
    vd, _, _ = MF.paths(book, stem)
    plan = json.loads((vd / "plan.json").read_text())
    chars = sorted(((plan.get("look") or {}).get("characters") or {}))
    tl = load_timeline(book, stem, chars)
    pf = book / "period.txt"
    period = f"The time and place of the story: {pf.read_text().strip()}\n" if pf.exists() else ""
    at = {}
    for e in es:
        sh = (by.get(e["id"]) or [{}])[0]
        if sh.get("place"):
            at.setdefault(sh["place"], []).append((e, sh))
    sd = shot_dir(book, stem) / "scenes"
    sd.mkdir(parents=True, exist_ok=True)
    groups = scene_groups(book, stem, log)
    got_all, todo = {}, []
    for w, xs in at.items():
        shots = "\n".join(f"- {sh.get('picture') or ', '.join(sh.get('who') or [])}" for _, sh in xs
                          if sh.get("kind") != "talk")[:3000] or "(people talking)"
        said = " ".join(z for e, _ in xs for _, z in timed(tl, float(e["t"]), float(e["dur"])))[:2500]
        og = groups.get(RG.place_key(w)) or []
        q = SET_ASK.format(place=w, period=period + RG.Book(book).direction(), people=", ".join(chars), shots=shots,
                           said=said,    # (the author's direction, a song's: the set and its crowd may follow it)
                           others=("\nBesides the book's people, the director's scenes there also list: " +
                                   "; ".join(og) + ". Those of them that are a number of unnamed people there (a "
                                   "crew, guests, soldiers) are the place's crowd; an animal or one single person "
                                   "is not.") if og else "")
        sid = "set_" + re.sub(r"[^a-z0-9]+", "_", w.lower()).strip("_")
        cp, k = sd / f"{sid}.json", MF._h(q)
        got = json.loads(cp.read_text()) if cp.exists() else {}
        if got.get("k") == k:
            got_all[w] = (sid, got["sheet"])
        else:
            todo.append((w, sid, q, k, cp))
    if todo:
        animate.igpu("strata", log)

        def ask(t):
            w, sid, q, k, cp = t
            a = {}
            for _ in range(2):
                m = re.search(r"\{.*\}", _chat(BC.LLM_URL, BC.LLM_MODEL, q, max_tokens=1500) or "", re.S)
                try:
                    a = json.loads(m.group(0)) if m else {}
                except ValueError:
                    a = {}
                if a.get("room"):
                    break
            a = {"room": str(a.get("room") or "").strip(), "fixtures": [str(x) for x in (a.get("fixtures") or [])][:5],
                 "crowd": str(a.get("crowd") or "").strip()}
            if a["room"]:
                cp.write_text(json.dumps({"k": k, "sheet": a}, indent=1))
            log(f"set {sid}: {a['room']} | fixtures {a['fixtures']} | crowd {a['crowd'] or '-'}")
            return w, sid, a
        try:
            with ThreadPoolExecutor(DIRECT_WORKERS) as ex:
                for w, sid, a in ex.map(ask, todo):
                    got_all[w] = (sid, a)
        finally:
            if not keep_llm:            # (the run's describe_places may ask next: it stops the model after)
                subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
    out = {}
    for w, xs in at.items():
        sid, a = got_all.get(w, ("", {}))
        for e, _ in xs:
            out[e["id"]] = {"scene": sid, "room": a.get("room", ""), "fixtures": list(a.get("fixtures") or []),
                            "crowd": a.get("crowd") or "", "elsewhere": ""}
    return out


def wardrobe(book: Path, stem: str, log=print) -> None:
    """The chapter's wardrobe, planned again when its rules changed (video.ensure_wardrobe; 10-24: Edric wore the
    armor he was forging, in the forge). Each key's dress comes from it (MF._dress)."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate, video
    from tts_reader import bookcaster as BC
    vd, _, _ = MF.paths(book, stem)
    pp = vd / "plan.json"
    plan = json.loads(pp.read_text())
    text = (book / "chapters" / f"{stem}.txt").read_text()
    R_ = RG.Book(book)                  # the narrator in the plan's own spelling of them (the "I" of the text)
    nar = R_.key_in(R_.narrator(), video.looks(plan)[0]) if R_.narrator() else ""
    dr = R_.direction()                 # (a song's author's direction: the outfits may follow it too)
    if plan.get("wardrobe_k") == video.wardrobe_inputs_key(plan, text, nar or "", direction=dr):
        return                          # current for these rules, looks, chapter and narrator: nothing to ask
    notes = scene_notes(book, stem, log)          # the breakdown (cached; it brings up the language model if not)
    animate.igpu("strata", log)
    if video.ensure_wardrobe(plan, text, BC.LLM_URL, BC.LLM_MODEL, log, narrator=nar or "", notes=notes, direction=dr):
        pp.write_text(json.dumps(plan, indent=1, ensure_ascii=False))


def _desc_key(places: dict, R_, w: str) -> str:
    """The key a place's description is marked under in look.json's "_described" (what describe_places wrote): its
    one name, or for a name with its side ("X (inside)") the entry of that side (11-09, E34: the inside of a house
    shared the mark - and the description - of its outside)."""
    base = R_.place(w) or re.sub(r"\s*\((inside|outside)\)$", "", w)
    return RG.place_slot(places, w)[0] if RG.side_of(w) else base


def describe_places(book: Path, stem: str, es: list, shots: list, log=print) -> None:
    """A description for every place the shots use that the looks never described (10-24: Outside Hulda's Forge,
    the Barley Fields, the Barren Lands and the Tower had none; their hero pictures were drawn from the name alone and
    filled with people in every seed, and the keys copied them): the director writes one from the passages there,
    kept in look.json. A place whose hero is already judged empty keeps it (its shots stay cached)."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    from tts_reader import bookcaster as BC
    from tts_reader.score import _chat
    vd = book / "work" / "video"
    lp = vd / "look.json"
    look = json.loads(lp.read_text()) if lp.exists() else {}
    places = look.setdefault("places", {})
    tlp = book / "work" / f"{stem}.timeline.json"
    tl = json.loads(tlp.read_text()) if tlp.exists() else []
    span, t_of = _spans(es), {e["id"]: float(e["t"]) for e in es}
    ask_k = MF._h(PLACE_ASK)
    # the scene sheet's ROOM is the place's description wherever the looks have none (or only one of ours): the hero
    # is drawn with its fixtures and every key there shares them (10-24: The Old Forge, undescribed, came out a
    # tavern - wall fireplace, glass windows, chandelier - with no anvil, bellows or hearth)
    done = set()
    R_ = RG.Book(book)                  # a place is described ONCE, under its one name (10-27 audit: "Baker Street
    for s in shots:                     # Bedroom (inside)" had a description, so this wrote a second, contradicting one)
        w, room = s.get("place") or "", s.get("room") or ""
        base = _desc_key(places, R_, w)
        mine = (look.get("_described") or {}).get(base)
        if not w or not room or base in done or R_.place_look(w):
            continue            # 10-28: described once, kept (rewritten from each run's set sheet, it changed the
                                # director's passage prompts and his cached answers were asked again)
        done.add(base)
        for k_, v_ in GLOSS.items():        # (the bellows drawn as a lute in the place picture, 10-24)
            room = re.sub(k_, v_, room, count=1, flags=re.I)
        rk = "room:" + MF._h(room)
        if mine != rk:
            wj = vd / "worlds" / re.sub(r"[^a-z0-9]+", "_", w.lower()).strip("_") / "world.json"
            kind = json.loads(wj.read_text()).get("kind") if wj.exists() else ""
            m = re.search(r"\((inside|outside)\)$|^(outside|inside)\b", w, re.I)
            sd_ = (next(g for g in m.groups() if g).lower() if m else
                   {"interior": "inside", "exterior": "outside"}.get(kind, "outside"))
            room = RG.SIDE_PREFIX.sub("", room)        # its own side word only (10-29: they stacked up)
            slot, _ = RG.place_slot(places, w, f"{sd_.capitalize()}: {room}")   # its one entry (10-27 audit)
            places[slot] = f"{sd_.capitalize()}: {room}"
            look.setdefault("_described", {})[slot if RG.side_of(w) else base] = rk
            log(f"place described (scene sheet): {slot}: {places[slot]}")
    if done:
        lp.write_text(json.dumps(look, indent=1))
    todo = {}
    R_ = RG.Book(book)
    for s in shots:
        w = s.get("place") or ""
        base = _desc_key(places, R_, w)
        slug = re.sub(r"[^a-z0-9]+", "_", w.lower()).strip("_")
        # a description this step wrote with older rules is written again (10-24: "a dark blue sword hanging above
        # the door" of Outside Hulda's Forge put the story's sword in every shot there)
        mine = (look.get("_described") or {}).get(base)
        if not w or base in done or (R_.place_look(w) and (mine in (None, ask_k) or str(mine).startswith("room:"))) or \
                (not R_.place_look(w) and (vd / "heroes" / f"{slug}.empty").exists()):
            continue
        mid = s["id"].rsplit("_s", 1)[0]
        todo.setdefault(w, set()).add(mid)
    if not todo:
        return
    animate.igpu("strata", log)
    try:
        for w, mids in todo.items():
            base = re.sub(r"\s*\((inside|outside)\)$", "", w)
            wj = vd / "worlds" / re.sub(r"[^a-z0-9]+", "_", w.lower()).strip("_") / "world.json"
            kind = json.loads(wj.read_text()).get("kind") if wj.exists() else ""
            m = re.search(r"\((inside|outside)\)$|^(outside|inside)\b", w, re.I)
            sd_ = (next(g for g in m.groups() if g).lower() if m else
                   {"interior": "inside", "exterior": "outside"}.get(kind, "outside"))
            text = " ".join(x["text"] for x in tl for mid in sorted(mids, key=t_of.get)
                            if t_of[mid] - 0.5 <= x["t"] < t_of[mid] + span[mid] - 0.5)[:1500]
            reply = (_chat(BC.LLM_URL, BC.LLM_MODEL, PLACE_ASK.format(where=base, side=f"from {sd_}", text=text,
                                                                        period=MF.period_line(book, "everything there"))
                           + ("\n\n" + R_.direction() if R_.direction() else ""),
                           max_tokens=300) or "").strip().strip('"')
            reply = re.sub(r"(?s)<think>.*?</think>", "", reply).strip().splitlines()[0:1]
            if reply and reply[0].strip():
                d_ = f"{sd_.capitalize()}: {reply[0].strip()}"
                # its own side's entry (E34: written under the base name, an inside replaced the house's outside)
                slot = RG.place_slot(places, w, d_)[0] if RG.side_of(w) else base
                places[slot] = d_
                look.setdefault("_described", {})[slot] = ask_k
                log(f"place described: {slot}: {places[slot]}")
    finally:
        subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
    lp.write_text(json.dumps(look, indent=1))


# armor on a body the wardrobe hasn't dressed in it (10-24: "He made the breastplate first, curved to his own chest" =
# Edric pressing it to his chest, then wearing the arm and leg plates, in the forge)
STYLE_CONTENT = re.compile(r"\b(cathedral|church|chapel|temple|castle|spire|arch\w*|stone|iron|window|sky|skies|"
                           r"candle\w*|ruins?|tower)\b", re.I)


def _key_style(style: str) -> str:
    """The art style's TECHNIQUE (10-23: "Gothic dark fantasy ...: ..., cathedral-like stone and iron" put a carved
    church behind the dragon fight at 4:12, 4:17 and 6:16): architecture words out of its head, content clauses out."""
    head, _, rest = (style or "").partition(":")
    head = re.sub(r"(?i)\b(gothic|baroque|romanesque|victorian|byzantine|rococo|renaissance|medieval)\b\s*", "", head)
    keep = [re.sub(r"(?i)\bgothic\s*", "", c).strip() for c in re.split(r",", rest) if c.strip() and not STYLE_CONTENT.search(c)]
    return (head.strip(" ,.") + (": " + ", ".join(keep) if keep else "")).rstrip(".") + "." if head.strip() else ""


HOLDING = re.compile(r",\s*holding\s+(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+)?([^,;.]+)", re.I)


def fixed_holds(pic: str, s: dict) -> str:
    """A key's picture with no fixture of the set "held" (11-08: "The Captain stands behind the helm, holding helm" -
    every key put the wheel in his hands and LTX lifted it off its post): a held thing that is one of the place's
    fixtures (its set sheet's), or the very thing the person stands at, is a hand resting on it, fixed in place. Only
    the key's words change (the director's own words, and so his cached asks, are left as they are)."""
    heads = {_norm(f.split()[-1]) for f in s.get("fixtures") or [] if str(f).split()}

    def one(part):
        def rep(m):
            thing = m.group(1).strip()
            head = _norm(thing.split()[-1]) if thing.split() else ""
            before = {_norm(w) for w in part[:m.start()].split(",")[0].split()}     # (where they are: the clause before the first comma)
            words = {_norm(w) for w in thing.split()} - {"", "the", "a", "an"}
            if head and (head in heads or (words and words <= before and not re.search(r"\w[’']s\b", thing))):  # (not a person's)
                return f", one hand resting on the {thing}, which stays fixed in its place"
            return m.group(0)
        return HOLDING.sub(rep, part)
    return "; ".join(one(p) for p in str(pic).split("; "))


def _key_prompt(book: Path, stem: str, mid: str, s: dict) -> str:
    vd, _, _ = MF.paths(book, stem)
    R_ = RG.Book(book)                  # the looks and the style have one owner each (10-27 audit: the plan's copies
    looks = {w: no_pose(MF._appearance(R_.look(w))) for w in s["who"]}      # of the looks, art_style.txt only)
    style = _key_style(R_.picture_style())     # the picture's style (10-27: realistic unless `bookcaster art`)
    dress = MF._dress(book, stem, mid, s["who"])
    if s.get("kind") == "action" and str(s.get("keyshot") or "").strip():
        # the written picture leads; each one in a line (face + clothes, nothing carried stripped: the paragraph says
        # what is held); one line of the place; ~150 words (11-01: the hand-written fight keys; the layout prompt was
        # ~300 words of wardrobe, room and "fills the whole picture" around a one-line moment)
        ids = []
        for w in s["who"]:
            lk = looks.get(w, "")
            parts = [z.strip() for z in re.split(r",", re.split(r",?\s*\bwearing\b", lk)[0])
                     if z.strip() and z.strip().lower() != "no clothing"]
            if not re.search(r"\b(dragon|creature|beast|wyrm|horse|wolf)\b", lk, re.I):
                parts = parts[:4]       # a person: age, face, hair; a creature keeps its wings and tail
            cl = worn_outer(dress.get(w) or clothes_of(lk))     # (whole garments: E33, the helm)
            ids.append(f"{MF._lora(book, w)[1] or ''} {w}: {', '.join(parts)}{', wearing ' + cl if cl else ''}".strip())
        room = re.sub(r"^\s*(inside|outside)\s*:\s*", "", str(s.get("room") or ""), flags=re.I)
        room1 = (re.split(r"(?<=[.;])\s+", room) or [""])[0].rstrip(".")
        place = re.sub(r"\s*\((inside|outside)\)$", "", s.get("place") or "")
        pic = str(s["keyshot"]).strip().rstrip(".")
        th = s.get("things") or {}          # a chain head: each thing's look from the chain ask (CHANGES 56), in
        for k_, v_ in GLOSS.items():        # place of a hand-written gloss for the same word
            if not any(re.search(k_, nm, re.I) for nm in th):
                pic = re.sub(k_, v_, pic, count=1, flags=re.I)
        for nm in sorted(th, key=len, reverse=True):
            pic = gloss_once(pic, nm, th[nm])
        return (f"{pic}. {'. '.join(ids)}. In {place}{': ' + room1 if room1 else ''}. "
                f"{MF.period_line(book)} {style} No text.").replace("..", ".").replace("  ", " ")
    people = []
    for w in s["who"]:
        lk = looks.get(w, "")
        if w in dress:
            lk = re.split(r",?\s*\bwearing\b", lk)[0] + ", wearing " + dress[w]
        lk = uncarried(lk, s.get("picture", ""))
        lay = talk_layout(s)
        side = f" {lay[s['who'].index(w)][1]}" if len(s["who"]) > 1 and not moment(s) else ""
        legs = ", " + FOUR_LEGS if "four-legged" in lk and not MF.DOWN.search(s["picture"]) and not moment(s) else ""
        if moment(s):                   # the moment says where each one is and how they move: the look only
            people.append(f"{MF._lora(book, w)[1] or ''} {w}: {lk.rstrip('.')}".strip())
            continue
        if w == s.get("ots"):           # over the shoulder: the back of the head, out of focus
            hair = next((x.strip() for x in re.split(r",|;", lk) if re.search(r"\bhair\b", x, re.I)), "")
            cl = garments(uncarried(dress.get(w) or clothes_of(lk)))
            people.append(f"{w}, seen from behind{side}: {re.split(r',', lk)[0]}"   # (10-27: the back of a stranger
                          f"{', ' + hair if hair else ''}{', wearing ' + cl if cl else ''}")   # in green, not Helen)
            continue
        pz = POSE_WORDS.get((s.get("pose_held") or {}).get(w, ""), "")
        people.append(f"{MF._lora(book, w)[1] or ''} {w}{side}{', ' + pz if pz else ''}"
                      f"{', whole body visible' if s.get('framing') == 'wide' else ''}: {lk.rstrip('.')}{legs}".strip())
    place = re.sub(r"\s*\((inside|outside)\)$", "", s.get("place") or "")
    pic = fixed_holds(figurative(moment(s) or s["picture"]), s)
    if s.get("tight") and set((s.get("pose") or {}).values()) == {"standing"}:
        # 10-29: "Holmes stands beside the bed" in a close shot drew an empty bed behind him (743, 834: all 5 seeds
        # failed the chair check). Where a standing one stands by a seat is the director's, kept in his words; the
        # close key only leaves the seat out (here, not in the picture: that text is quoted to the next passage)
        pic = SEAT_NEAR.sub("", pic)
    for k_, v_ in GLOSS.items():
        pic = re.sub(k_, v_, pic, count=1, flags=re.I)
    room = s.get("room") or ""
    for k_, v_ in GLOSS.items():
        room = re.sub(k_, v_, room, count=1, flags=re.I)
    crowd = (f" In the background, small and still: {s['crowd'].rstrip('.')}." if s.get("crowd") else "")
    cont = crowd + (f" The room: {room.rstrip('.')}." if room else "") + \
           (f" As it is now: {s['now'].rstrip('.')}." if s.get("now") else "")
    if closeup(s) and not moment(s):    # 10-27: three close-ups came out medium shots beside an empty bed
        people = [re.sub(r", (standing|sitting|lying down|kneeling|crouching low)(?=[,:])", "", x) for x in people]
        bits = [z for z in (_no_seats(z) for z in re.split(r"(?<=[.;])\s+", room)) if z][:2]   # (10-28: the
        cont, setting = "", ((f" Behind the face, softly out of focus, a glimpse of {place}"   # window showed fields:
                              + (f": {' '.join(bits).rstrip('.')}" if bits else "") + ".")   # the set's own room now,
                             if place else "")                                            # seats left out)
        held = set((s.get("pose_held") or {}).values())     # 10-28 user: "Holmes is sitting then standing"
        # 10-28 A/B (4 wordings x 6 seeds, chair judged): the posture in the subject took chairs from 3/6 to 1/6
        # (the chair check rejects the rest); leaving the room's name out too gave 0/6 - not a clear difference on 6
        # seeds, and the user keeps the real background: the posture only
        # every held posture stated in the subject (10-28 user: a place's title implies one - "Sitting Room" sat
        # Holmes down, "Bedroom" would lay someone down - so the director's pose is said outright, whatever the room)
        word = {"stand": "standing upright", "sit": "seated", "lie": "lying down", "kneel": "kneeling",
                "crouch": "crouching low"}.get(next(iter(held)) if len(held) == 1 else "")
        if word:
            pic = re.sub(r"^(a close-up of .+? alone)(:)", rf"\1, {word}\2", pic, count=1)
        # the wall/curtains/chair-back lines are a ROOM's (10-29: Baker Street); outdoors they split the picture in
        # two - a gothic window beside the ash mountain behind Edric, an armchair under Maren on the rock ledge
        # (11-01: 30 of the knight's 55 one-person close-ups were outdoors)
        out_ = bool(re.search(r"^\s*outside\b", str(s.get("room") or ""), re.I) or
                    re.search(r"\(outside\)$", str(s.get("place") or ""), re.I))
        if held == {"stand"}:
            setting += (f" Standing upright, seen from the chest up; behind the shoulders only the open land and sky of "
                        f"{place or 'the place'}, at standing height." if out_ else
                        " Standing upright, seen from the chest up; behind the shoulders only the bare wall, curtains "
                        "and window, at standing height.")
        elif held == {"sit"}:
            setting += (" Seated low, the ground and the sky behind the shoulders." if out_ else
                        " Seated: the top of a chair back behind the shoulders.")
    else:
        setting = SETTING.format(place=place) if place else ""
    return (f"{str(s.get('framing') or 'medium').capitalize()} shot{' in ' + place if place else ''}. {pic}. "
            f"{'. '.join(people)}.{cont}{setting} "
            f"{MF.period_line(book)} {style} No text."
            ).replace("..", ".").replace("  ", " ")


_GLOSS_NEXT = re.compile(r"\s+([A-Za-z-]+)(\W*)(\S*)")
_FUNC = re.compile(r"^(?:a|an|the|on|in|at|of|by|to|with|from|into|onto|over|under|above|below|beside|near|and|or|as|"
                   r"that|which|resting|lying|toward|towards|across|through|behind|before|is|are|was|were)$", re.I)


def gloss_once(pic: str, nm: str, look: str) -> str:
    """A thing's look after the FIRST place its name stands as a noun of its own (E33: the river's look went inside
    "river bank" - "at the river (cold clear water ...) bank" - and again after every later "river"). A name followed
    by one more word that ends the phrase ("river bank,", "river bank on the left") is that word's modifier: passed
    over; with no such place, the look follows the whole phrase, named."""
    rx = re.compile(rf"\b{re.escape(nm)}\b(?!\s*\()", re.I)
    first = None
    for m in rx.finditer(pic):
        nx = _GLOSS_NEXT.match(pic, m.end())
        if nx and not _FUNC.match(nx.group(1)) and (nx.group(2).strip() or not nx.group(3) or _FUNC.match(nx.group(3))):
            first = first or (m, nx)    # a modifier: "river bank"
            continue
        return pic[:m.end()] + f" ({look})" + pic[m.end():]
    if first:
        m, nx = first
        e = m.end() + len(nx.group(0)) - len(nx.group(2)) - len(nx.group(3))
        return pic[:e] + f" ({m.group(0)}: {look})" + pic[e:]
    return pic


def _talk_prompt(R, cx, e: dict, here: str, s: dict | None = None) -> str:
    """The mannequin flow's talk words (motion_prompts): short, "lips and jaw moving clearly", no style paragraph and
    no "everyone else ... mouth closed" (10-24: R.talk_prompt's long prompt with that sentence froze the lips again in
    most of the chapter's talk clips, as it had on 10-22; a talk shot has one person, so it closed the speaker's mouth)."""
    s = s or {}
    # 10-27 user: "it's almost as if Holmes and her are switched, his lips move when she talks": the timeline's label
    # ("Stoner") was not the cast name ("Helen Stoner"), so her prompt had no look, the wrong side and "Helen Stoner
    # listens with a closed mouth" - the model moved Holmes's lips. The speaker is the shot's own name for them.
    R_ = RG.Book(cx.book)
    who = R_.person(e["speaker"]) or MF._cast_name(e["speaker"], s.get("who") or [], []) or e["speaker"]
    dr = _shot_dress(cx, dict(s, who=[who]))        # the one look, in the clothes of the moment, nothing carried
    lk = R_.look(who) or ""
    if dr.get(who):
        lk = re.split(r",?\s*\bwearing\b", lk)[0] + ", wearing " + dr[who]
    look = MF._brief(uncarried(lk))
    emo = f", sounding {e['emotion']}," if e.get("emotion") else ","
    place = re.sub(r"\s*\((inside|outside)\)$", "", here)
    at = f" at {place}" if place else ""
    if e.get("creature"):
        return (f"Static camera, the framing does not change. {who}, {look}{at}, speaks{emo} its great jaws opening and "
                f"closing clearly in sync with its voice, the lower jaw dropping on each syllable. "
                f"No text anywhere in the picture.")
    g = R.gender_of(look)
    pron = "her" if g == "woman" else "his" if g == "man" else "their"
    lst = ""
    other = next((w for w in s.get("who") or [] if w != who), None)
    # (10-28: "Sherlock Holmes, standing, ..." here made LTX pull a close-up back to the waist to show the posture -
    # SyncNet 9.0 -> 1.0; the key carries the posture, so the talk words name none)
    if s.get("chorus"):                           # (a song's line sung by many: all of them sing it, 11-08)
        rest = [w for w in s.get("who") or [] if w != who]
        lst = f" {', '.join(rest)} and everyone around sing along, their mouths moving with the song." if rest else ""
        other = None
    if other and not s.get("ots"):                # a two-shot: the other face is in the picture, never the speaker's
        rest = [w for w in s.get("who") or [] if w != who]
        lst = (f" {other} listens with a closed mouth." if len(rest) == 1 else
               f" {', '.join(rest[:-1])} and {rest[-1]} listen with closed mouths.")    # (a group: 10-28)
    n_ = len(s.get("who") or [])
    pos = f" {talk_layout(s)[s['who'].index(who)][1]}" if n_ > 1 and who in s["who"] else ""
    if str(s.get("id") or "") in KEY_SIDES:     # a supplied key: where IT shows the speaker, no "nearest the viewer"
        pos = _side(s, who)
    says = (f' {dict(his="He says", her="She says").get(pron, "They say")}, "{e["words"]}"'
            if e.get("words") else "")      # the line itself, as LTX's captions quote it (10-29)
    return (f"Static camera, the framing does not change. {who}{pos}, {look}{at}, speaks{emo} lips and jaw moving "
            f"clearly in sync with {pron} voice.{says}{lst} No text anywhere in the picture.{NOTHING_NEW}")


WHO_NOUN = r"\b(man|woman|boy|girl|child|lady|gentleman|creature|dragon|horse|dog|wolf|beast)\b"


def who_phrase(lk: str) -> str:
    """The few words a judge is asked to find someone by: a look up to its first comma, "with", "wearing" or age.
    11-24: a look that opens with a list of adjectives ("a tall, slim young man of 28 with ...") gave "a tall", so
    every seed was asked "is there a tall in this picture?": such a look is read on to the part that names what
    they are."""
    lk = (lk or "").strip()
    first = re.sub(r"\s+of about \d+.*$", "", re.split(r",| with | wearing ", lk, maxsplit=1)[0]).strip().rstrip(".")
    if re.search(WHO_NOUN, first, re.I):
        return first
    head = re.sub(r"\s+of (?:about )?\d+.*$", "", re.split(r" with | wearing ", lk, maxsplit=1)[0])
    parts = [x.strip() for x in head.split(",")]
    for i, x in enumerate(parts):
        if re.search(WHO_NOUN, x, re.I):
            return ", ".join(parts[:i + 1]).strip().rstrip(".")
    return first


FACE_CUT = (0.5, 0.65)     # of a photograph sheet's width and height: its large portrait, above the collar


def face_ref(book: Path, stem: str, R_, w: str) -> Path | None:
    """The face a key of someone drawn from photographs (`bookcaster look --photo`) is given as a reference picture:
    the portrait of their sheet, cut above the collar. None for everyone else.
    11-24: a LoRA trained on the sheet did not carry the face into a key - one close-up, one seed each: not the
    person at LoRA weight 0.8 or 1.0 or with a later step; the person with the sheet as a reference. The WHOLE sheet
    as the reference also gave the key the sheet's drawing style, and the model copies a reference's layout (11-01),
    so only the face is given."""
    from tts_reader import video
    if not video.face_photos(R_, w):
        return None
    p_ = R_.person(w) or w
    pr = video.sheet_prompt(R_.look(p_), R_.ref_style(), True)
    sh = next((f for f in (video.ref_path(R_.vd / "refs", a_, pr) for a_ in [p_, *R_.aliases(p_)]) if f.exists()), None)
    if sh is None:
        return None
    out = shot_dir(book, stem) / "faces" / sh.name       # (named by the sheet: a new look's sheet is a new face)
    if not out.exists():
        from PIL import Image
        im = Image.open(sh)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.crop((0, 0, int(im.width * FACE_CUT[0]), int(im.height * FACE_CUT[1]))).save(out)
    return out


def _key_questions(cx, s: dict) -> tuple:
    """The vision questions for a shot's opening picture, and how many people it should hold."""
    # (10-24: no "does it show the words" question - it only chose between near-identical clean seeds)
    # 10-27: "...letters, a page, a panel..." said yes to the papers, books and frames of Holmes's study (250 of 276
    # Speckled Band keys failed it): only writing laid OVER the picture
    q = {"text": "Answer yes or no: is there a caption, title, lettering or a border laid over this picture, like text "
                 "added on top of a painting (books, papers and framed pictures in the scene don't count)?"}
    hum = 0
    for i, w in enumerate(s["who"]):
        lk = RG.Book(cx.book).look(w)    # the one look (10-27 audit: cx.look at t=0, other spellings)
        if w == s.get("ots"):           # the back of a head: counted, not asked for by face
            hum += 1
            continue
        first = who_phrase(lk)
        if first:
            q[f"who{i}"] = f"Answer yes or no: is there {first} in this picture?"
        m_ = re.search(r"-(\d{4,})", s.get("id") or "")     # the shot's time (ids carry it in tenths of a second)
        cl = key_clothes(cx.book, getattr(cx, "stem", ""), str(s.get("id") or "").rsplit("_s", 1)[0], w, lk,
                         lambda: clothes_of(video_dress(cx, w, int(m_.group(1)) / 10 if m_ else 0.0)))
        if first and cl and s.get("framing") != "close":    # 10-26 user: "outfit changes between clips"
            q[f"who{i}w"] = f"Answer yes or no: is {first} wearing {worn_outer(cl, 2)}?"   # (what the key draws, E33)
        pz = "" if moment(s) else (s.get("pose_held") or {}).get(w, "")   # (a roll, a lunge: not a held pose)
        if first and pz in ("sit", "lie", "kneel", "crouch"):
            q[f"pose{i}"] = f"Answer yes or no: is {first} {POSE_WORDS[pz]} (not standing)?"
        elif first and pz == "stand" and closeup(s):       # (10-28: close-ups of a standing Holmes read as seated;
            q[f"chair{i}"] = (f"Answer yes or no: is {first} sitting or lying on a chair, sofa or bed?")
            # "does he look like he is standing" can't be seen in a head-and-shoulders picture: "No" for every seed;
            # 10-30: "a bed right behind or under him" failed all 10 seeds of Holmes standing BESIDE Watson's bed -
            # on 45 close-ups this asks right for 43 (seated 22/22, standing 21/23) vs 31 before)
        if "four-legged" in MF._appearance(lk) and not MF.DOWN.search(s["picture"]) and not moment(s):
            q[f"legs{i}"] = (f"Answer yes or no: is the {'dragon' if 'dragon' in lk else 'creature'}'s body "
                             f"horizontal like a lizard's, with its front feet on the ground (not rearing upright "
                             f"on its hind legs)?")
        hum += not re.search(r"^\W*(?:an?|the)?\s*(?:\w+\s+){0,3}(dragon|beast|creature|wyrm|wolf|horse|monster)\b", lk, re.I)
    hum += len(s.get("others") or [])  # (CHANGES 70: the people drawn from words count too)
    if hum and not s.get("crowd"):
        q["count"] = "How many people are in this picture? Answer with a number."
    if s.get("kind") == "talk" and len(s.get("who") or []) == 1:   # a one-person talk shot is a close-up (10-27)
        q["close"] = "Answer yes or no: is this a close-up, the person's head and shoulders filling most of the picture?"
    return q, hum


ALL_SEEDS = KEY_SEEDS[:1] + KEY_SEEDS[1:] + MORE_SEEDS     # tried in this order, one at a time
# 11-07 (loop E24, E21's option 2): the main hold's keys are drawn on the cards before LTX as before, the quiet hold's
# on the iGPU while the main hold renders (_QuietKeys); BOOKCASTER_QUIET_IGPU=0 draws every key on the cards first
QUIET_IGPU = os.environ.get("BOOKCASTER_QUIET_IGPU", "1") != "0"
IGPU_PY = Path.home() / "tts-ab" / ".venv-charlora-igpu" / "bin" / "python"    # (the iGPU's torch, as vl_judge)
QUIET_LOAD_WAIT, QUIET_KEY_GRACE = 180, 90     # s: LTX waits for the iGPU drawer's load; its last draw at the quiet hold


def key_places(shots: list) -> dict:
    """{place: the fixtures its picture must hold} of these shots (the first shot there that names any)."""
    places = {}
    for s in shots:
        if s.get("place") and s.get("place") not in places:
            places[s.get("place")] = next((tuple(x.get("fixtures") or ()) for x in shots
                                           if x.get("place") == s.get("place") and x.get("fixtures")), ())
    return places


def key_tasks(book: Path, stem: str, shots: list, log=print, heroes: dict | None = None) -> list:
    """The shots whose key is still to draw or judge, as keys_judged's tasks (their place pictures made first, on
    both cards; a shot whose words, LoRAs or place picture changed has its old pictures removed). heroes: the
    place pictures already settled (keys_judged's gate: settled for the whole hold's places, not these shots')."""
    _, cx = _ctx(book, stem)
    sd = shot_dir(book, stem)
    if heroes is None:
        heroes = MF.heroes_for(book, key_places(shots), log)   # all places at once, both cards, judged as they land
    heroes = dict(heroes)
    heroes.setdefault(None, None)
    tasks = []
    for s in shots:
        d = sd / s["id"].rsplit("_s", 1)[0] / s["id"]
        d.mkdir(parents=True, exist_ok=True)
        lw = LORA_W.get(len(s["who"]), min(LORA_W.values()))
        boxes = [b for b, _ in talk_layout(s)]
        if moment(s) and len(boxes) <= 2:   # a moment shares the space (the tail over him, a hand on a wrist): each
            boxes = [[0.0, 0.0, 1.0, 1.0]] * len(boxes)   # LoRA on the whole frame (11-01: 10 fight keys, no bleed;
            # with three - Roylott, Holmes, Watson - two came out the same face: three keep their boxes)
        crs = _cast(book, stem, {"id": s["id"].rsplit("_s", 1)[0], "who": s["who"]})[1]
        R_ = RG.Book(book)
        miss = [w for w in s["who"] if w != s.get("ots") and not R_.lora(w)[0]]
        # 11-05: as flow3d.ensure_loras (#133): only a PERSON without a LoRA stops the key; a creature, craft or object
        # whose LoRA failed is drawn from its sheet and words (a spacecraft passed 2-3 of 80 pictures: no LoRA)
        import flow3d as F3
        miss = [w for w in miss if F3._is_person(book, w)]
        if miss:                        # never a key drawn from words alone (10-27: Watson had no LoRA, nobody said)
            raise RuntimeError(f"{s['id']}: no LoRA for {miss} (bookcaster trains them before the keys)")
        loras = [[R_.lora(w)[0], min(lw, CREATURE_LORA) if w in crs else lw, bx]
                 for w, bx in zip(s["who"], boxes) if w != s.get("ots") and R_.lora(w)[0]]
        p = _key_prompt(book, stem, s["id"].rsplit("_s", 1)[0], s)
        # an action key written as its own picture takes no place picture: the image model copies a reference's
        # layout (11-01: every fight key was the hero's wide cave view with the two pasted in; Vorgrath's sheet pose 39/39)
        hero = None if closeup(s) or s.get("keyshot") else heroes.get(s.get("place") or None)
        if s.get("keyshot") and not CROP_OFF:   # ... but a CUT of the set at the shot's scale: the same room behind them
            hero = _set_crop(heroes.get(s.get("place") or None), d, s)
        # each LoRA's BUILD is in the sig (10-27 audit: a retrain keeps the file name, so its old keys were kept)
        faces = [str(f) for f in (face_ref(book, stem, R_, w) for w in s["who"] if w != s.get("ots")) if f]
        # (the faces are in the sig only where there are any: everyone else's keys are kept as they were)
        sig = MF._h(json.dumps([p, loras, [R_.lora(w)[2] for w in s["who"]], str(hero)] + ([faces] if faces else [])))
        # a place picture drawn again (10-24: the people-free hero redraws left every key there cached, so the
        # rerun changed nothing): the keys drawn before it are drawn again
        older = hero is not None and hero.exists() and any(k.stat().st_mtime < hero.stat().st_mtime
                                                          for k in d.glob("key_*.png"))
        if older or ((d / "key.sig").exists() and (d / "key.sig").read_text() != sig):
            for k in d.glob("key*.png"):    # the shot changed: its pictures drawn again
                k.unlink()
        (d / "key.sig").write_text(sig)
        ks0 = MF._seed_keys(d)
        q, need = _key_questions(cx, s)
        qk = MF._h(json.dumps([q, need], sort_keys=True))
        if ks0 and (d / "key.png").exists() and (d / "key.png").stat().st_mtime >= max(k.stat().st_mtime for k in ks0) \
                and (d / "key.q").exists() and (d / "key.q").read_text() == qk:
            continue                        # picked before against the same questions, no seed newer: kept
        (d / "key.q").write_text(qk)        # (10-27 audit: new questions never re-judged an old key)
        if s.get("crowd_behind") and closeup(s):
            need = 0    # 11-24: a close-up at a place with a crowd has the crowd blurred behind it: 3 close-ups at a
            # ball failed all 5 seeds on "10 people", "5", "6". The head count is not held against it (the question
            # stays as asked, so the pictures picked before are kept)
        t = {"s": s, "d": d, "q": q, "need": need, "seeds": list(ALL_SEEDS), "tried": [],
             "job": {"prompt": p, "refs": ([str(hero)] if hero else []) + faces, "loras": loras, "size": [W, H]}}
        tasks.append(t)
    return tasks


def keys_judged(book: Path, stem: str, shots: list, log=print, tasks: list | None = None, side=None,
                gate=None) -> list:
    """Each shot's opening picture: ONE seed drawn, judged on the iGPU the moment it lands, the next seed only if it
    fails (up to ALL_SEEDS), by kept-loaded drawers on both cards (qwen_image.py --serve) (10-24 user: one seed, the
    image model kept loaded, checked as it is ready; before, 2 seeds were drawn for every shot, then all judged:
    the first seed passed for 142 of 149). key.png = the first clean seed, else the nearest head count.
    tasks: key_tasks' (made here when None). side: a _QuietKeys - ONE drawer on the iGPU instead (no card lock), which
    stops drawing at side.stop. A drawer that dies stops; its shot goes back to the others (none left: unsettled).
    gate: a _Loras still training - a shot's key is drawn once its people's LoRAs have landed (feed()), on the iGPU
    from the start and on each card as it has no more LoRAs to train.
    -> the shots with no clean seed."""
    import contextlib
    import queue
    tasks = [] if gate else key_tasks(book, stem, shots, log) if tasks is None else tasks
    q_, dirty, lock = queue.Queue(), [], threading.Lock()
    for t in tasks:
        q_.put(t)
    left = {t["s"]["id"] for t in tasks} | ({FEEDING} if gate else set())

    def settle(t, best, clean):
        if best is not None and not ((t["d"] / "key.png").exists() and
                                     (t["d"] / "key.png").read_bytes() == best.read_bytes()):
            shutil.copy(best, t["d"] / "key.png")
        with lock:
            if not clean:
                dirty.append(t["s"])
            left.discard(t["s"]["id"])
        log(f"{t['s']['id']}: key = {best.name if best else None} ({len(t['tried']) - bool(clean)} of "
            f"{len(t['tried'])} seeds failed)")

    def judge(t, k):
        """True = settled."""
        ans = {}
        _judge([{"id": f"{t['s']['id']}|{k.stem}", "image": str(k), "ask": t["q"]}], ans, first=False)
        a = ans.get(f"{t['s']['id']}|{k.stem}") or {}
        t["tried"].append((k, a))
        if _clean(a, k, t["need"]):
            settle(t, k, True)
            return True
        while t["seeds"] and (t["d"] / f"key_{t['seeds'][0]}.png").exists():
            if judge(t, t["d"] / f"key_{t['seeds'].pop(0)}.png"):     # drawn before: judged first
                return True
        if t["seeds"]:
            q_.put(t)
            return False

        def off(x):
            c = re.search(r"\d+", str(x[1].get("count") or ""))
            return abs(int(c.group(0)) - t["need"]) if c and t["need"] else 0
        # none clean: the nearest head count, then the fewest failed questions (E33: the first seed shipped, whatever
        # else it failed)
        settle(t, min(t["tried"], key=lambda x: (off(x), _misses(x[1])))[0], False)
        return True

    def drawer(card):
        held = []                           # (this drawer holds `loading`)
        hip = subprocess.run([os.path.expanduser("~/bin/hip-index"), card], capture_output=True, text=True).stdout.strip()
        proc = None
        try:
            while True:
                with lock:
                    if not left or (side and side.stop.is_set()):
                        return
                try:
                    t = q_.get(timeout=5)
                except queue.Empty:
                    continue
                if gate and proc is None and card != "igpu" and \
                        subprocess.run(["flock", "-n", f"/tmp/gpu-{card}.lock", "true"]).returncode:
                    q_.put(t)               # the card is someone else's: polled, never queued on
                    time.sleep(10)
                    continue
                seed = t["seeds"].pop(0)
                k = t["d"] / f"key_{seed}.png"
                if not k.exists():
                    if proc is None:
                        cmd, env = ["flock", f"/tmp/gpu-{card}.lock", MF.QWEN_PY], dict(os.environ, HIP_VISIBLE_DEVICES=hip)
                        if card == "igpu":      # (one CU left for the desktop, as every iGPU job)
                            cmd, env = [str(IGPU_PY)], dict(env, HSA_CU_MASK=f"{hip}:0-38")
                        if gate:                # one drawer loads at a time (a charlora build beside it
                            loading.acquire()   # needs 20 GB free; two loads at once left 9 GiB)
                            held.append(1)
                        proc = subprocess.Popen(cmd + ["-I", str(HERE / "qwen_image.py"), "--serve"],
                                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
                        if side:
                            side.procs.append(proc)
                    job = dict(t["job"], id=f"{t['s']['id']}_key_{seed}", seed=seed + shot_seed(t["s"]["id"]), path=str(k))
                    with contextlib.suppress(OSError):
                        proc.stdin.write(json.dumps(job) + "\n")
                        proc.stdin.flush()
                    while True:
                        ln = proc.stdout.readline()
                        if side:
                            side.up.set()       # (its load line, or its end)
                        if held:
                            held.pop()
                            loading.release()   # (loaded, or ended)
                        if not ln:
                            break
                        try:
                            if json.loads(ln).get("id") == job["id"]:
                                break
                        except ValueError:
                            pass
                    if not ln and not k.exists():    # it died: its shot to the other drawer
                        log(f"!!! the {card} key drawer died (rc {proc.wait()}): {t['s']['id']} seed {seed} not drawn")
                        t["seeds"].insert(0, seed)
                        q_.put(t)
                        return
                if k.exists():
                    jq.put((t, k))          # judged on the iGPU while this card draws the next one
                elif t["seeds"]:
                    log(f"!!! {t['s']['id']}: seed {seed} not drawn")
                    q_.put(t)
                else:
                    settle(t, (t["tried"] or [(None, {})])[0][0], False)
        finally:
            if held:
                loading.release()
            if proc is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()

    jq = queue.Queue()

    def judger():
        while True:
            with lock:
                if not left:
                    return
            try:
                t, k = jq.get(timeout=5)
            except queue.Empty:
                with lock:
                    gone = FEEDING not in left and not any(th.is_alive() for th in ths)
                if gone and jq.empty():
                    return                  # no drawer left (stopped or died): what is left stays unsettled
                continue
            judge(t, k)

    def start(c):
        th = threading.Thread(target=drawer, args=(c,))
        with lock:
            ths.append(th)
        th.start()

    def feed():
        """The gate's shots as they become ready, each card's drawer as that card has no LoRA left to train, the
        iGPU's at once (the language model is down). The place pictures come first: all of them settled already,
        or drawn on the first card that is free (as heroes_for always has, on the cards), before its drawer."""
        try:
            places, fed, heroes = key_places(shots), set(), None
            sys.path.insert(0, str(HERE.parent))
            from tts_reader import animate
            if QUIET_IGPU and subprocess.run(["systemctl", "--user", "is-active", "-q",
                                              animate.STRATA_UNIT]).returncode:
                animate._flush()            # (the language model's pages, before the drawer loads)
                start("igpu")
            while True:
                with gate.cond:
                    done, free = gate.done(), list(gate.free)
                cards = ["05", "65"] if done else free
                if heroes is None:
                    # (only its said-once "!!!" lines: heroes_for says the rest, once, as it always has)
                    st = {w: MF._hero_state(book, w, lambda m_: m_.startswith("!!!") and log(m_), m)
                          for w, m in places.items()}
                    open_ = [c for c in cards if not subprocess.run(["flock", "-n", f"/tmp/gpu-{c}.lock",
                                                                     "true"]).returncode]   # (polled, never queued)
                    if open_ or all(isinstance(v, Path) for v in st.values()):
                        with loading:           # (its drawers load too: not beside the iGPU's load)
                            heroes = MF.heroes_for(book, places, log, cards=tuple(open_) or MF.HERO_CARDS)
                    have = heroes if heroes is not None else {w: v for w, v in st.items() if isinstance(v, Path)}
                if heroes is not None:
                    for c in cards:
                        if c not in started:
                            started.add(c)
                            log(f"keys: card {c} has no LoRA left to train: drawing keys")
                            start(c)
                ready = [s for s in shots if s["id"] not in fed and (s.get("place") or None) in have | {None: 0}
                         and gate.ready(s)]
                if ready:
                    fed.update(s["id"] for s in ready)
                    new = key_tasks(book, stem, ready, log, heroes=have)
                    with lock:
                        left.update(t["s"]["id"] for t in new)
                    for t in new:
                        q_.put(t)
                    log(f"keys: {len(ready)} more shots ready ({len(new)} to draw), {len(shots) - len(fed)} waiting")
                if done and heroes is not None:
                    return                  # (a person whose LoRA failed: never fed; the gate's wait() says so)
                with gate.cond:
                    gate.cond.wait(10)
        finally:
            with lock:
                left.discard(FEEDING)

    ths, started, loading = [], set(), threading.Lock()
    if tasks or gate:
        for c in () if gate else ("igpu",) if side else ("05", "65"):
            start(c)
        jt = threading.Thread(target=judger)
        jt.start()
        if gate:
            feed()
        while True:
            with lock:
                live = [th for th in ths if th.is_alive()]
            if not live:
                break
            for th in live:
                th.join()
        jt.join()
    return dirty


FEEDING = "\0feeding"      # keys_judged's `left` while a gate's shots are still to come


def quiet_later(shots: list) -> list:
    """The quiet hold's shots, whose keys the iGPU draws while the main hold renders (only when
    there is a main hold to draw them beside); [] = every key on the cards first."""
    q = [s for s in shots if s["kind"] not in ("talk", "action") and not s.get("chain")]    # (ltx's quiet route)
    return q if QUIET_IGPU and q and len(q) < len(shots) else []


class _QuietKeys:
    """The quiet hold's keys drawn on the iGPU while the main hold renders (E21 option 2, built in E24). Made before
    the encode: the place pictures are settled on the cards first (key_tasks), and the drawer loads before LTX does
    (loaded(); E18: an iGPU allocation after LTX found the page cache unreclaimed). finish(), as the quiet hold is due:
    the drawer stops after the picture it is drawing (killed after QUIET_KEY_GRACE s), and the cards draw what it did
    not settle (main's keys_judged: the seeds it drew are judged first, not drawn again)."""

    def __init__(self, book: Path, stem: str, shots: list, log=print):
        self.book, self.stem, self.shots, self.log = book, stem, shots, log
        self.ids = {s["id"] for s in shots}
        self.stop, self.up, self.procs = threading.Event(), threading.Event(), []
        tasks = key_tasks(book, stem, shots, log)
        log(f"{len(tasks)} of {len(shots)} quiet keys to draw on the iGPU during the main hold")
        self.th = threading.Thread(target=self._draw, args=(tasks,), daemon=True)
        self.th.start()

    def _draw(self, tasks):
        try:
            for s in keys_judged(self.book, self.stem, self.shots, self.log, tasks=tasks, side=self):
                self.log(f"!!! {s['id']}: no clean picture in {len(ALL_SEEDS)} seeds")
        except Exception as e:              # noqa: BLE001  (said; the cards draw what is left at finish)
            self.log(f"!!! quiet keys on the iGPU: {e!r}")

    def loaded(self) -> None:
        t0 = time.time()
        while not self.up.wait(1) and self.th.is_alive() and time.time() - t0 < QUIET_LOAD_WAIT:
            pass
        if time.time() - t0 > 1:
            self.log(f"LTX waited {time.time() - t0:.0f} s for the iGPU key drawer to load")

    def finish(self) -> None:
        t0 = time.time()
        self.stop.set()
        self.th.join(QUIET_KEY_GRACE)
        if self.th.is_alive():
            for p in self.procs:
                p.kill()
            self.th.join()
        self.log(f"the quiet hold waited {time.time() - t0:.0f} s for the iGPU's quiet keys")
        for s in keys_judged(self.book, self.stem, self.shots, self.log):     # (what it left: on the cards)
            self.log(f"!!! {s['id']}: no clean picture in {len(ALL_SEEDS)} seeds")


def _clean(a: dict, k: Path, need: int) -> bool:
    """A seed's answers pass: no text, no white sheet at the edges, everyone there, legs right, the head count."""
    import characters as CH
    c = re.search(r"\d+", str(a.get("count") or ""))
    return bool(a) and (not CH._yes(a.get("text")) and not MF._blank_edges(k)
                        and all(CH._yes(a.get(x)) for x in a if x.startswith(("who", "legs", "pose", "close")))
                        and not any(CH._yes(a.get(x)) for x in a if x.startswith("chair"))      # (must be "no")
                        and not (need and c and int(c.group(0)) != need))


def _misses(a: dict) -> int:
    """How many of a seed's answers fail (_clean's questions; the head count and the edges aside)."""
    import characters as CH
    return (CH._yes(a.get("text")) + sum(not CH._yes(a.get(x)) for x in a
                                         if x.startswith(("who", "legs", "pose", "close")))
            + sum(CH._yes(a.get(x)) for x in a if x.startswith("chair")))


def _judge(items: list, ans: dict, first: bool) -> None:
    """Vision answers for the items not answered yet, kept beside each picture; first=True: each shot's first
    seed only."""
    import characters as CH
    if first:
        seen = set()
        items = [it for it in items if not (it["id"].split("|")[0] in seen or seen.add(it["id"].split("|")[0]))]
    todo = []
    for it in items:
        if it["id"] in ans:
            continue
        jf = Path(it["image"]).with_suffix(".judge.json")
        got = json.loads(jf.read_text()) if jf.exists() else {}
        if got.get("q") == it["ask"] and jf.stat().st_mtime >= Path(it["image"]).stat().st_mtime:
            ans[it["id"]] = got["a"]
        else:
            todo.append(it)
    for k0 in range(0, len(todo), JUDGE_BATCH):   # (10-23: the whole chapter's 300 pictures in one call hit its 15 min)
        got = CH.vl_ask(todo[k0:k0 + JUDGE_BATCH])
        ans.update(got)
        for it in todo[k0:k0 + JUDGE_BATCH]:
            if got.get(it["id"]):
                Path(it["image"]).with_suffix(".judge.json").write_text(json.dumps({"q": it["ask"], "a": got[it["id"]]}))


def sheet(book: Path, stem: str, shots: list, out: Path, takes: bool = False) -> Path:
    """The review sheet: per shot its key (or its two takes' middle frames) with the shot's id and action."""
    from PIL import Image, ImageDraw, ImageFont
    sd = shot_dir(book, stem)
    tw, th = 384, 214
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    cols = 4
    rows = math.ceil(len(shots) / cols)
    img = Image.new("RGB", (cols * tw, rows * (th + 60)), "black")
    dr = ImageDraw.Draw(img)
    for n, s in enumerate(shots):
        d = sd / s["id"].rsplit("_s", 1)[0] / s["id"]
        x, y = (n % cols) * tw, (n // cols) * (th + 60)
        src = d / "key.png"
        if takes and (sd / "ltx" / "out" / f"{s['id']}.mp4").exists():
            fr = d / "mid.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s['dur'] / 2:.2f}", "-i",
                            str(sd / "ltx" / "out" / f"{s['id']}.mp4"), "-frames:v", "1", str(fr)])
            src = fr if fr.exists() else src
        if src.exists():
            img.paste(Image.open(src).convert("RGB").resize((tw, th)), (x, y))
        txt = f"{s['id']} {s['dur']:.1f}s {s['kind']}: {s.get('action') or s['picture']}"
        lines = [txt[i:i + 58] for i in range(0, min(len(txt), 232), 58)]
        dr.multiline_text((x + 4, y + th + 2), "\n".join(lines), fill="white", font=font)
    img.save(out, quality=85)
    return out


def talk_pieces(total: int, env, mx: int = 193, overlap: int = 1, mn: int = TALK_PIECE_MIN) -> list:
    """A long line's chained pieces [(start, frames)], each 8m+1 frames in [mn, mx], cut where the voice pauses.
    10-30 user ("a decent chunk in all segments, but also divide in natural breaks"): the old cut looked for the
    quietest frames in the last second of each 8 s window only - 19 of 28 cuts fell mid-word, and 5 lines ended in a
    0.4-2.7 s tail (talk-002477: 8 s + 9 frames, lip sync 0.3). Now the whole line is cut at once (dynamic
    programming over the piece lengths): each cut costs the loudness there less a bonus for a long pause, each piece
    costs TALK_PIECE_COST plus its distance from an even split, so an extra piece is only worth a mid-word cut
    avoided. On the 19 long lines of 10-30: 8 mid-word cuts, no tails, 45 pieces (was 46)."""
    import numpy as np
    env = np.asarray(env, float)
    loud = float(np.percentile(env[env > 0], 75)) if (env > 0).any() else 1.0
    quiet = env < 0.12 * loud
    run = np.zeros(len(env))                    # how long the quiet stretch each frame sits in lasts
    i = 0
    while i < len(env):
        j = i
        while j < len(env) and quiet[j]:
            j += 1
        run[i:j] = j - i
        i = max(j, i + 1)
    k0 = max(1, math.ceil((total - 1) / (mx - overlap)))
    even = min(mx, (total + (k0 - 1) * overlap) / k0)

    def piece(n):
        return TALK_PIECE_COST + 1.5 * abs(n - even) / mx

    def cut(c):                                 # c: a piece's last frame (the next one starts on it)
        return float(env[max(0, c - 2):c + 2].mean() / loud) - 0.6 * min(run[c], 12) / 12
    lengths = [n for n in range(mn, mx + 1) if (n - 1) % 8 == 0]
    best, out = {0: (0.0, [])}, None             # start frame -> (cost, pieces so far)
    for s in range(total):
        if s not in best:
            continue
        cost, ch = best[s]
        rest = 8 * math.ceil((total - s - 1) / 8) + 1
        if rest <= mx and (rest >= mn or not ch):           # the last piece
            if out is None or cost + piece(rest) < out[0]:
                out = (cost + piece(rest), ch + [(s, rest)])
        for n in lengths:
            c = s + n - 1
            if c >= total - mn // 2:
                break
            s2, cc = s + n - overlap, cost + cut(c) + piece(n)
            if s2 not in best or cc < best[s2][0]:
                best[s2] = (cc, ch + [(s, n)])
    return out[1] if out else _even_pieces(total, mx, overlap)


def _even_pieces(total: int, mx: int, overlap: int) -> list:
    """Even pieces when no cut plan fits (cannot happen for mn <= mx / 2; kept so a line is never dropped)."""
    k = max(1, math.ceil((total - 1) / (mx - overlap)))
    n = 8 * math.ceil(((total + (k - 1) * overlap) / k - 1) / 8) + 1
    return [(i * (n - overlap), n) for i in range(k)]


def voice_pitch(wavs: list, sr: int = 16000) -> float | None:
    """Median pitch (Hz) over the voiced frames of all these wavs pooled (autocorrelation, 60-400 Hz)."""
    import numpy as np
    f0 = []
    for w in wavs:
        a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(w), "-ac", "1", "-ar", str(sr), "-f",
                                          "f32le", "-"], capture_output=True).stdout, np.float32)
        n = 1024
        if len(a) < n * 2:
            continue
        fr = np.lib.stride_tricks.sliding_window_view(a, n)[::256]
        e = np.sqrt((fr ** 2).mean(1))
        v = fr[e > max(e.max() * 0.1, 1e-4)]
        ac = np.fft.irfft(np.abs(np.fft.rfft(v * np.hanning(n), 2 * n)) ** 2)[:, :n]
        lo, hi = sr // 400, sr // 60
        lag = lo + ac[:, lo:hi].argmax(1)
        ok = ac[np.arange(len(ac)), lag] > 0.4 * ac[:, 0]
        f0 += list(sr / lag[ok])
    return float(np.median(f0)) if len(f0) >= 20 else None


def drive_af(pitch: float | None) -> str:
    """What LTX hears (TALK_DRIVE_AF), a low voice first lifted toward TALK_SHIFT_TO (TALK_SHIFT_BELOW)."""
    if not pitch or pitch >= TALK_SHIFT_BELOW:
        return TALK_DRIVE_AF
    r = min(TALK_SHIFT_MAX, TALK_SHIFT_TO / pitch)
    return f"rubberband=pitch={r:.3f}:formant=preserved,{TALK_SHIFT_TREBLE},{TALK_DRIVE_AF}"


def ltx(book: Path, stem: str, es: list, shots: list, log=print, redo: set | None = None,
        retake: set | None = None, quiet_keys: _QuietKeys | None = None) -> None:
    """The clips, pipelined over both XTXs: action = two-stage in TAKES, quiet = distilled, talk = A2Vid.
    quiet_keys: the quiet shots' keys still being drawn on the iGPU (their jobs wait for them until the quiet hold)."""
    import flow3d as F
    R, cx = _ctx(book, stem)
    sd = shot_dir(book, stem)
    L = sd / "ltx"
    for d_ in ("out", "emb", "audio"):
        (L / d_).mkdir(parents=True, exist_ok=True)
    # (11-05: the runner imports its fused kernels from its own folder - vae_conv3d #125, eager_fuse #128; a copy
    # without them died at import: "No module named 'vae_conv3d'")
    for f in ("ltx_split.py",) + R.RUNNER_NEXT:
        shutil.copy(HERE / "ltx_runner" / f, L / f)
    neg = subprocess.run([str(R.LTX_PY), "-c", "import sys; sys.path.insert(0, '/home/jrouth/src/LTX-2/packages/ltx-pipelines/src');"
                          "from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT as N; print(N)"],
                         capture_output=True, text=True).stdout.strip() + R.NEG_EXTRA
    byid = {e["id"]: e for e in es}
    pitch = {k: voice_pitch([e["wav"] for e in es if e.get("speaker") == k and e.get("wav")])
             for k in {e.get("speaker") for e in es if e.get("speaker")}}
    for k, v in sorted(pitch.items()):
        log(f"voice {k}: pitch {v and round(v)} Hz -> LTX hears {drive_af(v).split(',')[0]}")
    enc_dev, enc_dist, two, quiet, talk, chains = [], [], [], [], [], []
    for s in shots:
        mid = s["id"].rsplit("_s", 1)[0]
        key = sd / mid / s["id"] / "key.png"
        if not key.exists() and not (quiet_keys and s["id"] in quiet_keys.ids):
            log(f"{s['id']}: no key")
            continue
        img = [{"path": str(key), "frame": 0, "strength": 1.0}]
        n = _frames(min(s["dur"], SHOT_MAX + 0.5))
        if s["kind"] == "talk":
            e = dict(byid[mid])
            # 10-28 user: "Holmes lips do not move at all in the Farintosh line" - a line spoken from the clip's
            # first frame got lips ~0.4 s late (closed for 10 frames, then moving into the silence after). Each talk
            # clip now starts TALK_PRE frames of silence early, the mouth live when the words come; the assembly
            # drops them (talk_pre)
            lead = L / "audio" / f"{mid}_lead.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", e["wav"], "-af",
                            f"adelay={TALK_PRE / 24 * 1000:.0f}:all=1", str(lead)], check=True)
            n_all = max(st + nn for st, nn in e["chunks"]) + TALK_PRE
            e["chunks"] = talk_pieces(n_all, R.audio_env(lead, n_all + TALK_PIECE), TALK_PIECE,
                                      TALK_CHAIN_OVERLAP)
            pad = L / "audio" / f"{mid}_pad.wav"
            n_all = max(st + nn for st, nn in e["chunks"])
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(lead), "-ac", "2", "-ar", "48000", "-af",
                            f"apad=whole_dur={n_all / 24:.4f}", str(pad)], check=True)
            drv = L / "audio" / f"{mid}_drv.wav"        # what LTX hears; the clip keeps `pad` (TALK_DRIVE_AF)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(pad), "-af", drive_af(pitch.get(e.get("speaker"))),
                            str(drv)], check=True)
            p_ = with_facts(_talk_prompt(R, cx, e, s.get("place") or "", s), s)
            emb = f"t_{mid}_{MF._h(p_)}"
            enc_dev += [{"name": emb, "prompt": p_}, {"name": emb + "__neg", "prompt": neg}]
            for k, (st, nn) in enumerate(e["chunks"]):
                talk.append({"name": s["id"] if len(e["chunks"]) == 1 else f"{s['id']}_c{k}", "emb": emb, "prompt": p_,
                             "width": W, "height": H, "fps": FPS, "frames": nn, "audio": str(drv), "audio_mux": str(pad),
                             "seed": (int((sd / mid / s["id"] / "talk_seed").read_text())
                                      if (sd / mid / s["id"] / "talk_seed").exists() else 42) + shot_seed(s["id"]),
                             "audio_start": round(st / 24, 4), "line": mid, "speaker": e.get("speaker"),
                             "audio_src": e["wav"],
                             "people": None if s.get("chorus") or s.get("crowd") else len(s.get("who") or []) or None,   # (11-24: a
                             # talk clip before the set's crowd was faulted "5 people, not 2", as no other clip is)
                             **({"chorus": True} if s.get("chorus") else {}),
                             "speaker_box": _speaker_box(s, e.get("speaker")),
                             "speech_s": e.get("speech_s"), "chunk": [k, len(e["chunks"]), st, nn], "pre": TALK_PRE,
                             "steps": TALK_STEPS, "guider": dict(TALK_GUIDER), "lock_end": None,
                             "images": [dict(img[0], strength=TALK_KEY)]})
                if k:       # 10-24 user: the pieces didn't join - each restarted from the key; now each starts on
                    pst, pn = e["chunks"][k - 1]    # the frame of the piece before where their overlap begins
                    talk[-1].update(chain_from=talk[-2]["name"], chain_frame=st - pst, overlap=pst + pn - st,
                                    seam_tries=0,      # user: chained, no re-renders, no checks
                                    images=[])
        elif BEAT_DRIVE and s.get("beat") and key.exists() and (BEAT_DRUMS(book)).exists():
            # 11-08 (clap A/B, loop_state/scratch/song/clap_ab): a song's clap/stomp shot driven by the song's
            # PERCUSSION stem through A2Vid, so the motion locks to the beat; LTX's own sound is never used (the cut
            # is muxed on the song itself)
            e = byid.get(mid) or {}
            t0_, nn = float(e.get("t") or 0.0), n + TALK_PRE
            pad = L / "audio" / f"{mid}_beat.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0_:.3f}", "-t", f"{n / FPS:.3f}", "-i",
                            str(BEAT_DRUMS(book)), "-ac", "2", "-ar", "48000", "-af",
                            f"adelay={int(TALK_PRE / FPS * 1000)}:all=1,apad=whole_dur={nn / FPS:.4f}", str(pad)],
                           check=True)
            bp = _offscreen(cx, s, figurative(s.get("action") or "") + _pose_hold(cx, s), only=False).strip()   # (no
            # "the crowd stays still": the crowd moves to the beat too)
            bp = f"Static camera, the framing does not change. {bp} No text anywhere in the picture."
            emb = f"b_{mid}_{MF._h(bp)}"
            enc_dev += [{"name": emb, "prompt": bp}, {"name": emb + "__neg", "prompt": neg}]
            talk.append({"name": s["id"], "emb": emb, "prompt": bp, "width": W, "height": H, "fps": FPS, "frames": nn,
                         "audio": str(pad), "audio_mux": str(pad), "seed": 42 + shot_seed(s["id"]), "audio_start": 0.0,
                         "line": mid, "speaker": None, "audio_src": f"{pad}|{t0_:.3f}|{n}", "beat": True,
                         "people": None if s.get("crowd") else len(s.get("who") or []) or None, "speaker_box": None,
                         "speech_s": n / FPS, "chunk": [0, 1, 0, nn], "pre": TALK_PRE, "steps": TALK_STEPS,
                         "guider": dict(TALK_GUIDER), "lock_end": None, "images": [dict(img[0], strength=TALK_KEY)]})
        elif s.get("chain"):                # an action chain: its own jobs, line by line (_chains_as_they_land)
            if not (retake and s["id"] not in retake):
                CHAIN_HOLD[s["id"]] = _chain_hold(cx, s)
                _chain_state(L, s, key)
                chains.append(s["id"])
        elif s["kind"] == "action":
            act = with_facts(_offscreen(cx, s, figurative(s.get("action") or "") + _pose_hold(cx, s), only=False) +
                             STILL_CROWD * bool(s.get("crowd")), s)
            emb = f"x_{s['id']}_{MF._h(act + MF.FIGHT_NEG)}"
            enc_dev += [{"name": emb, "prompt": act}, {"name": emb + "__neg", "prompt": neg + MF.FIGHT_NEG}]
            hd = None
            if s.get("who") and not s.get("crowd"):      # the narrowed prompt, encoded now for a retake on the loaded model
                hp = with_facts(_held(cx, s), s)
                hd = {"emb": f"xh_{s['id']}_{MF._h(hp + MF.FIGHT_NEG)}", "prompt": hp}
                enc_dev += [{"name": hd["emb"], "prompt": hp}, {"name": hd["emb"] + "__neg", "prompt": neg + MF.FIGHT_NEG}]
            # (11-12: the given take seeds, as for quiet shots, to tell a prompt change from seed noise)
            ts_ = QUIET_SEEDS or TAKES
            for t, seed in enumerate(ts_ + ((next(x for x in (RETAKE + 101 * i for i in range(len(ts_) + 1))
                                                 if x not in ts_),) if s["id"] in (retake or ()) else ())):
                two.append({"name": s["id"] + ("" if t == 0 else f"_t{t + 1}"), "emb": emb, "prompt": act,
                            "width": W, "height": H, "fps": FPS, "seed": seed + 7 * bool(s["id"] in (redo or ())) + shot_seed(s["id"]),
                            "frames": n, "line": s["id"], "neg_extra": MF.FIGHT_NEG, "route": "ti2v", "steps": STEPS,
                            "guider": GUIDER, "aguider": GUIDER, "images": img, "held": hd,
                            "people": None if s.get("crowd") else len(s.get("who") or []) + len(s.get("others") or [])})
        else:
            p_ = _offscreen(cx, s, figurative(s.get("action") or "Small, natural movements; the camera holds still.") +
                            _pose_hold(cx, s)) + STILL_CROWD * bool(s.get("crowd"))
            p_ = with_facts(p_, s)
            emb = f"qd_{s['id']}_{MF._h(p_)}"     # (10-28: the dev model's connector - "q_" were the distilled's)
            enc_dev.append({"name": emb, "prompt": p_})          # (no negative: the distilled pipeline has no CFG)
            hd = None
            if s.get("who") and not s.get("crowd"):
                hp = with_facts(_held(cx, s), s)
                hd = {"emb": f"qh_{s['id']}_{MF._h(hp)}", "prompt": hp}
                enc_dev.append({"name": hd["emb"], "prompt": hp})
            qs_ = quiet_take_seeds(False)
            if len(qs_) > 1 and not all((L / "out" / f"{s['id']}{'' if t == 0 else f'_t{t + 1}'}.mp4").exists()
                                        for t in range(len(qs_))):
                (L / "out" / f"{s['id']}.judged").unlink(missing_ok=True)     # (the seeds' takes are judged together)
            for t, seed in enumerate(quiet_take_seeds(s["id"] in (retake or ()))):
                quiet.append({"name": s["id"] + ("" if t == 0 else f"_t{t + 1}"), "emb": emb, "prompt": p_, "base": "dev",
                              "width": W, "height": H, "fps": FPS, "seed": seed + shot_seed(s["id"]), "frames": n, "line": s["id"],
                              "route": "i2v", "images": img, "held": hd,
                              "people": None if s.get("crowd") else len(s.get("who") or [])})
    def drop_stale(j):                  # a clip from another key or other words is drawn again
        c, rj = L / "out" / f"{j['name']}.mp4", L / "out" / f"{j['name']}.json"
        src = L / "out" / f"{j.get('chain_from')}.mp4"
        key = Path(j["images"][0]["path"]) if j["images"] else src
        stale = c.exists() and (not key.exists() or c.stat().st_mtime < key.stat().st_mtime or j["line"] in (redo or ()))
        if rj.exists() and c.exists():
            old = json.loads(rj.read_text())
            stale = stale or old.get("prompt") != j["prompt"] or old.get("seed") != j["seed"] or \
                old.get("frames") != j["frames"] or old.get("chain_from") != j.get("chain_from") or \
                old.get("audio_src") != j.get("audio_src") or \
                any(old.get(k) != j.get(k) for k in ("steps", "guider", "lock_end", "base"))
            # (10-27: a new voice cut is a new clip; 10-28: so are other render settings)
            if not stale and j.get("route") != "a2v" and "people" in j and "people" in old and \
                    old["people"] != j["people"] and not re.search(r"_t\d+$", j["name"]):
                # (11-12 review) the key's people are not the plan's: the take is the same, its verdict was for
                # another head count - judged again against this one
                (L / "out" / f"{j['name']}.judged").unlink(missing_ok=True)
                rj.write_text(json.dumps(dict(old, people=j["people"]), indent=1))
            if not stale and "speaker_box" in j and old.get("speaker_box") != j["speaker_box"]:
                # SyncNet's zone measures, it draws nothing: a kept clip takes the plan's zone (E29: the over-the-
                # shoulder zone was wrong) and _sync_offsets measures it again there
                rj.write_text(json.dumps(dict(old, speaker_box=j["speaker_box"]), indent=1))
        if stale:
            c.unlink()
            if not re.search(r"_t\d+$", j["name"]):    # (10-27 audit: an old _t2 or .judged outlived a new take)
                for x in [L / "out" / f"{j['name']}_t{k}.mp4" for k in range(2, 3 + max(DUPE_TAKES, TALK_TAKES))] + \
                        [L / "out" / f"{j['name']}.judged", L / "out" / f"{j['name']}.synced"]:
                    x.unlink(missing_ok=True)
            if len(j.get("chunk") or []) == 4 and j["chunk"][1] > 1:
                # E30: a piece drawn again makes its line new - its lip-sync record (<line>.synced) would stop the
                # new line's retakes, and the old retakes' pieces are not chains of it
                b_ = j["name"].rsplit("_c", 1)[0]
                (L / "out" / f"{b_}.synced").unlink(missing_ok=True)
                for k in range(2, 1 + TALK_TAKES):
                    (L / "out" / f"{b_}_t{k}_c{j['chunk'][0]}.mp4").unlink(missing_ok=True)
    for j in talk + two + ([] if quiet_keys else quiet):    # (the quiet ones' keys may change: at the quiet hold)
        drop_stale(j)
    for sid in chains:                  # every chain line's words, known in advance: encoded with the rest
        st = json.loads((L / "chains" / f"{sid}.json").read_text())
        for t_ in ([] if st["done"] else dict.fromkeys(st["lines"])):
            t_ = _chain_words(st, t_)
            e_ = _chain_emb(sid, t_)
            enc_dev += [{"name": e_, "prompt": t_}, {"name": e_ + "__neg", "prompt": neg + MF.FIGHT_NEG}]
    for nm, x in (("enc_dev", enc_dev), ("enc_dist", enc_dist), ("talk_jobs", talk), ("two_jobs", two),
                  ("quiet_jobs", quiet), ("two_talk_jobs", two + talk)):
        (L / f"{nm}.json").write_text(json.dumps(x, indent=1))
    from types import SimpleNamespace
    # ONE long hold per batch (10-23: 15-minute holds reloaded the DiT every 3 clips, +35 s a clip); the runner still
    # yields to a waiting GPU job (LTX_YIELD)
    R.HOLD_TIMEOUT = 4 * 3600
    R.PP = True                         # the fast runner set itself (lanes, stagger, pool, decode-b, split) = R.LTX_PP_ARGS
    if not PP_POOL:
        os.environ.setdefault("REMAKE_LTX_PP_ARGS", R.LTX_PP_ARGS.replace(" --pp-pool", ""))
    cxl = SimpleNamespace(OUT=sd)

    def step(args, name):
        rc = R.ltx_step(cxl, name, args)
        log(f"ltx {name}: rc {rc}")
        return rc

    def gen(kind, jobs, args, split):
        os.environ["REMAKE_LTX_SPLIT_TALK"] = os.environ["REMAKE_LTX_SPLIT_ACT"] = str(split)
        for _ in range(3):                  # a hold that died part-way: again for the rest
            if all((L / "out" / f"{j['name']}.mp4").exists() for j in jobs):
                return
            step(["gen", f"{kind}_jobs.json", *args, "--out", "out", "--budget", str(R.HOLD_TIMEOUT - 600)], f"gen_{kind}")
        left = [j["name"] for j in jobs if not (L / "out" / f"{j['name']}.mp4").exists()]
        if left:
            log(f"!!! ltx {kind}: {len(left)} clip(s) not made: {left[:6]}")
    if enc_dev:
        R.encode_all(cxl, L / "enc_dev.json", "enc_dev", ["--dev"])
    if enc_dist:
        R.encode_all(cxl, L / "enc_dist.json", "enc_dist", [])
    if quiet_keys:
        quiet_keys.loaded()
    def chain_firsts():
        """Each unfinished chain's current line: its takes not made yet (their words encoded)."""
        out = []
        for sid in chains:
            st = json.loads((L / "chains" / f"{sid}.json").read_text())
            if st["done"]:
                continue
            k = next(i for i, p in enumerate(st["picks"], 1) if not p)
            out += [j for j in _chain_jobs(st, k) if not (L / "out" / f"{j['name']}.mp4").exists()
                    and (L / "emb" / f"{j['emb']}.pt").exists()]
        return out
    first = True
    for rnd in range(4):                # 11-05: a chain line overridden in review needs its words encoded: another hold
        firsts = []
        if chains:
            if not first:
                enc_c = []
                for sid in chains:
                    st = json.loads((L / "chains" / f"{sid}.json").read_text())
                    if not st["done"]:
                        for t_ in st["lines"]:
                            t_ = _chain_words(st, t_)
                            e_ = _chain_emb(sid, t_)
                            enc_c += [{"name": e_, "prompt": t_}, {"name": e_ + "__neg", "prompt": neg + MF.FIGHT_NEG}]
                if enc_c:
                    (L / "enc_chain.json").write_text(json.dumps(list({x["name"]: x for x in enc_c}.values()), indent=1))
                    R.encode_all(cxl, L / "enc_chain.json", "enc_chain", ["--dev"])
            for sid in chains:
                st = json.loads((L / "chains" / f"{sid}.json").read_text())
                if st.pop("blocked", None):
                    _chain_save(L, st)
            # what is rendered already (a resumed render): judged, picked, joined before the hold
            _chains_as_they_land(sd, chains, None, set(), threading.Event(), log, REVIEW)
            firsts = chain_firsts()
        h_two, h_talk = (two, talk) if first else ([], [])
        if not (h_two or h_talk or firsts):
            if rnd == 3 or all(json.loads((L / "chains" / f"{sid}.json").read_text())["done"] for sid in chains):
                break
            # only review cards left (a resumed render): their answers, then the next round renders what they asked
            _chains_as_they_land(sd, chains, None, set(), threading.Event(), log, REVIEW, True)
            first = False
            continue
        # 10-28 user: action and talk in ONE hold (the same dev DiT, loaded once). On the iGPU meanwhile: each action
        # take judged as it lands (10-24: a faulted one's retake joins the loaded runner's queue), and each talk shot
        # measured by SyncNet and body-checked as it lands (a faulted one-piece talk shot retaken the same way).
        # 11-05 user: every action chain in this same hold, each advancing as soon as its pick lands, first in the
        # queue; the talk and single action shots fill the cards meanwhile ("so the evaluation of which is best
        # doesn't let the cards go idle")
        more, done = L / "two_more.json", L / "two_more.done"
        more.write_text("[]")
        done.unlink(missing_ok=True)
        stop = threading.Event()
        ths = []
        if h_two:
            ths.append(threading.Thread(target=_judge_as_they_land, daemon=True,
                                        args=(L / "out", h_two, more, L / "two_more.adone", stop, log)))
        if h_talk:
            ths.append(threading.Thread(target=_sync_as_they_land, daemon=True,
                                        args=(book, R, L, h_talk, stop, log, True, more)))
        if firsts:
            ths.append(threading.Thread(target=_chains_as_they_land, daemon=True,
                                        args=(sd, chains, more, {j["name"] for j in firsts}, stop, log, REVIEW)))
        for th in ths:
            th.start()

        def closer():                   # no more retakes once every checker is through its first takes
            for th in ths:
                th.join()
            done.write_text("done")
        tc = threading.Thread(target=closer, daemon=True)
        tc.start()
        kind = "two_talk" if h_two and h_talk else "two" if h_two else "talk"
        if firsts:
            kind = "hold"
            (L / "hold_jobs.json").write_text(json.dumps(firsts + h_two + h_talk, indent=1))
        try:
            gen(kind, firsts + h_two + h_talk, ["--ti2v"] * bool(h_two or firsts) + ["--a2vid"] * bool(h_talk) +
                ["--fa-amd", "--blaslt", "--more", more.name, "--more-done", done.name],
                F._pp_split(sd, "a2vid" if h_talk else "ti2v", 25 if h_talk else 24))
        finally:
            stop.set()
            for th in ths:
                th.join(600)
        if h_talk:
            _stitch_talk(book, R, L, h_talk, log)             # what the thread didn't get to (cached: seconds)
            _sync_offsets(book, L, sorted({j["name"].rsplit("_c", 1)[0] for j in h_talk}), log)
        first = False
    left_ = [sid for sid in chains if not json.loads((L / "chains" / f"{sid}.json").read_text())["done"]]
    if left_:
        log(f"!!! chains not finished: {left_} (their key is held)")
    if quiet_keys:                      # the quiet keys: the iGPU's, and the cards' for what it did not settle
        quiet_keys.finish()
        for j in [j for j in quiet if not Path(j["images"][0]["path"]).exists()]:
            log(f"{j['line']}: no key")
            quiet.remove(j)
        for j in quiet:
            drop_stale(j)
        (L / "quiet_jobs.json").write_text(json.dumps(quiet, indent=1))
    if quiet:
        # 10-26 user: quiet clips judged as they land too (the same body checks as action, on the idle iGPU), a
        # faulted one's retake queued on the loaded runner
        more, done = L / "quiet_more.json", L / "quiet_more.done"
        more.write_text("[]")
        done.unlink(missing_ok=True)
        stop = threading.Event()
        th = threading.Thread(target=_judge_as_they_land, args=(L / "out", quiet, more, done, stop, log), daemon=True)
        th.start()
        try:
            # 10-28 user: "drop the distilled model altogether" - quiet clips on the dev DiT (the internal-NVMe fp8
            # copy every other route loads) with the distilled LoRA always on, at full strength: the same 8 steps and
            # one pass (~0.64 s/frame), no second 42 GB model, no second Gemma encode
            gen("quiet", quiet, ["--fa-amd", "--blaslt", "--base", "dev", "--dlora-strength", str(QUIET_DLORA),
                                 *(["--decode-b"] if DECODE_B else []),
                                 "--more", more.name, "--more-done", done.name], F._pp_split(sd, "distilled", 17))
        finally:
            stop.set()
            th.join(60)


TAKE_CHECKS = os.environ.get("BOOKCASTER_TAKE_CHECKS", "off") == "on"     # off until measured on shipped clips


def _take_faults(mp4: Path, people: int | None = None, kind: str | None = None) -> list:
    """A take's faults: the vision judge's (bodies, the head count) and, with BOOKCASTER_TAKE_CHECKS=on, the
    mechanical ones the judge does not see (the camera leaving the opening picture's framing, the room changing in
    a shot where nobody moves about, a framing change at a seam). Each is a sentence; a faulted take is taken again
    the same way whichever check found it (_next_take)."""
    fa = MF.fight_clip_ok(mp4, people)
    if TAKE_CHECKS:
        try:
            fa = fa + TC.clip_faults(mp4, kind or TC.kind_of(Path(mp4).name))["faults"]
        except Exception as e:              # noqa: BLE001  (a check that cannot read the clip never fails the take)
            print(f"!!! take checks on {Path(mp4).name}: {e!r}", flush=True)
    return fa


def BEAT_DRUMS(book: Path) -> Path:
    """A song's percussion stem (tts_reader/song.py separate: work/song/drums.wav); a book has none."""
    return Path(book) / "work" / "song" / "drums.wav"


def _crowded(faults: list) -> bool:
    """A take whose fault is a head count (more people than the shot has)."""
    return any(re.search(r"\d+ people, not \d+", f) for f in faults)


def _next_take(j: dict, n: str, k: int, faults: list) -> dict | None:
    """The job for take k (2, 3, ...) of shot `n` after a take with `faults`: an extra person -> the HELD prompt and a
    new seed, up to 1 + DUPE_TAKES takes; any other fault -> one retake as it was (seed RETAKE)."""
    if _crowded(faults) and j.get("held") and k <= 1 + DUPE_TAKES:
        return dict(j, name=f"{n}_t{k}", seed=RETAKE + shot_seed(n) + 101 * (k - 2), **j["held"])
    if k == 2:
        return dict(j, name=f"{n}_t2", seed=RETAKE + shot_seed(n))
    return None


def _queue_more(more: Path, job: dict) -> None:
    """Append a job to the loaded runner's --more queue (atomically: the runner reads it whenever it runs dry)."""
    with _MORE_LOCK:
        extra = json.loads(more.read_text())
        extra.append(job)
        tmp = more.with_suffix(".tmp")
        tmp.write_text(json.dumps(extra, indent=1))
        os.replace(tmp, more)


def _sync_conf(L: Path, name: str) -> float:
    try:
        return float(json.loads((L / "out" / f"{name}.sync.json").read_text()).get("conf") or 0.0)
    except (OSError, ValueError):
        return 0.0


def _talk_score(L: Path, name: str, pieces: int = 1) -> float:
    """A talk take's lip-sync score: SyncNet's confidence, or for a line in pieces its worst piece's (a piece with no
    face found scores 0) - the joined clip's one reading took its best stretch and hid a bad piece."""
    if pieces > 1:
        return min(_sync_conf(L, f"{name}_c{i}") for i in range(pieces))
    return _sync_conf(L, name)


def _keep_best_talk(L: Path, n: str, k: int, log, pieces: int = 1) -> None:
    """Of shot n's k talk takes (<n>.mp4, <n>_t2.mp4, ...) the best SyncNet becomes <n>.mp4, its sync record with it
    (a tie keeps the earlier). The job file stays the shot's own, so the next run finds the clip current. A line in
    pieces swaps its pieces too (E29: only the join was swapped, so <n>_c*.mp4 stayed take 1's under another take's
    join - 4 of the books' 8 retaken lines - and a stitch again, or a piece's own shift, read the wrong take)."""
    names = [n] + [f"{n}_t{i}" for i in range(2, k + 1)]
    cs = [_talk_score(L, x, pieces) for x in names]
    best = max(range(len(names)), key=lambda i: (cs[i], -i))
    if best:
        _swap_take(L, n, names[best], (".mp4", ".sync.json", ".join.json"))
        for i in range(pieces if pieces > 1 else 0):
            _swap_take(L, f"{n}_c{i}", f"{names[best]}_c{i}", (".mp4", ".sync.json"))
    (L / "out" / f"{n}.synced").write_text(json.dumps({x: c for x, c in zip(names, cs)} |
                                                      ({"_pieces": names[best]} if pieces > 1 else {})))
    log(f"{n}: lip sync take {best + 1} of {k} kept ({' / '.join(f'{c:.1f}' for c in cs)})")


def _swap_take(L: Path, a_: str, b_: str, exts: tuple) -> None:
    for ext in exts:
        a, b = L / "out" / f"{a_}{ext}", L / "out" / f"{b_}{ext}"
        if a.exists() and b.exists():
            tmp = a.with_name(a.name + ".swap")
            os.replace(a, tmp)
            os.replace(b, a)
            os.replace(tmp, b)


def _piece_chains(tree: dict, P: int) -> list:
    """Every whole line a pieced shot's renders make: one piece per position, each starting on the piece before it.
    `tree`: piece name -> (position, the piece it starts from; None at position 0), in the order they were rendered
    (so the chains come earliest-rendered first)."""
    kids = {}
    for x, (_, p) in tree.items():
        kids.setdefault(p, []).append(x)
    out = []

    def walk(path):
        if len(path) == P:
            out.append(path)
            return
        for x in kids.get(path[-1] if path else None, []):
            walk(path + [x])
    walk([])
    return out


def _piece_retake(chains: list, score) -> tuple | None:
    """E30 (11-08): which pieces of a pieced line to render again - (the chain to build on, its first piece under
    TALK_SYNC_BAR), None when a chain passes. The chain built on: the one whose first failing piece comes latest (the
    fewest pieces left to redo), then the best worst piece, then the earliest. Every piece from the failing one on is
    redone: a new piece k has a new last frame, so the old pieces after it no longer start where it ends."""
    def bad(c):
        return next((i for i, x in enumerate(c) if score(x) < TALK_SYNC_BAR), len(c))
    best = max(range(len(chains)), key=lambda i: (bad(chains[i]), min(map(score, chains[i])), -i))
    f = bad(chains[best])
    return None if f == len(chains[best]) else (chains[best], f)


def _keep_best_pieces(book: Path, R, L: Path, n: str, js: list, tree: dict, log) -> None:
    """E30: of a pieced line's chains (_piece_chains) the one with the best worst piece (a tie: the earliest) becomes
    the line: its pieces are swapped into <n>_c0.. (clip, sync record, last frame) and the line joined again from
    them, so the kept pieces and the join always belong together (E29)."""
    P = len(js)
    chains = _piece_chains(tree, P)
    sc = [min(_talk_score(L, x) for x in c) for c in chains]
    best = max(range(len(chains)), key=lambda i: (sc[i], -i))
    moved = False
    for i, x in enumerate(chains[best]):
        if x != f"{n}_c{i}":
            _swap_take(L, f"{n}_c{i}", x, (".mp4", ".sync.json", "_last.png"))
            moved = True
    (L / "out" / f"{n}.synced").write_text(json.dumps({",".join(c): s for c, s in zip(chains, sc)} |
                                                      {"_pieces": chains[best]}))
    if moved:
        for ext in (".mp4", ".join.json", ".sync.json"):
            (L / "out" / f"{n}{ext}").unlink(missing_ok=True)
        _stitch_talk(book, R, L, js, log, only={n}, quiet=True)
        if (L / "out" / f"{n}.mp4").exists():
            _sync_offsets(book, L, [n], log, quiet=True)
    renders = len(tree) - P
    log(f"{n}: lip sync line {best + 1} of {len(chains)} kept ({' / '.join(f'{s:.1f}' for s in sc)}; "
        f"{renders} piece(s) rendered again, kept {sum(x != f'{n}_c{i}' for i, x in enumerate(chains[best]))})")


def _kept_pieces(L: Path, n: str, pieces: int) -> None:
    """A line retaken before E29 has the kept take's join as <n>.mp4 over take 1's pieces: the kept take's pieces
    (the best score in <n>.synced, a tie the earlier, as _keep_best_talk chose) are swapped in, once."""
    f = L / "out" / f"{n}.synced"
    try:
        sc = json.loads(f.read_text())
    except (OSError, ValueError):
        return
    if "_pieces" in sc or pieces < 2:
        return
    names = [x for x in sc if not x.startswith("_")]
    best = max(range(len(names)), key=lambda i: (sc[names[i]], -i)) if names else 0
    if best and all((L / "out" / f"{names[best]}_c{i}.mp4").exists() for i in range(pieces)):
        for i in range(pieces):
            _swap_take(L, f"{n}_c{i}", f"{names[best]}_c{i}", (".mp4", ".sync.json"))
    f.write_text(json.dumps(dict(sc, _pieces=names[best] if names else n)))


def _judge_as_they_land(out_: Path, jobs: list, more: Path, done: Path, stop, log) -> None:
    """Judge each action or quiet shot's takes as soon as each clip exists (the vision judge stays loaded); a faulted
    take gets its next take (_next_take: the held prompt for an extra person, until one is clean) appended to `more`;
    `done` once every chain is through (or the render stopped). judge_takes() afterwards keeps the best take."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)   # the judge's iGPU
    try:
        firsts = [j for j in jobs if not re.search(r"_t\d+$", j["name"])]
        names = {j["name"] for j in jobs}
        left = {j["name"]: (j, j["name"], 1) for j in firsts}     # take name -> (shot job, shot id, take number)
        while left and not stop.is_set():
            ready = [t for t in left if (out_ / f"{t}.mp4").exists()]
            if not ready:
                time.sleep(10)
                continue
            for t in ready:
                j, n, k = left.pop(t)
                if k == 1 and ((out_ / f"{n}.judged").exists() or f"{n}_t2" in names):
                    continue
                fa = _take_faults(out_ / f"{t}.mp4", j.get("people"))
                if not fa:
                    if k == 1:
                        (out_ / f"{n}.judged").write_text(json.dumps({"take1": fa}))
                    continue
                nx = _next_take(j, n, k + 1, fa)
                if not nx:
                    log(f"{n}: take {k}: {fa}: no more takes (the best is kept)")
                    continue
                log(f"{n}: take {k}: {fa}: taken again{' held still' if nx.get('emb') != j.get('emb') else ''} "
                    f"(queued on the loaded model)")
                _queue_more(more, nx)
                left[nx["name"]] = (j, n, k + 1)
    except Exception as e:                  # noqa: BLE001  (the render goes on; judge_takes catches up after)
        log(f"!!! take judge while rendering: {e!r}")
    finally:
        done.write_text("done")


# ---- action chains: each line in CHAIN_TAKES seeds; the next line starts on the picked take's last frame (11-05)
CHAIN_FRAMES = 97                       # every chain line is one 4 s clip (P48)
CHAIN_SEEDS = (42, 1042, 2042)
# 11-10 user: agent review is the default (the judge alone picked poorly); `off` leaves every pick to the judge
REVIEW = os.environ.get("BOOKCASTER_REVIEW", "agent")     # off | agent | user (run(review=...) sets it)
REVIEW_TIMEOUT = 600.0                  # a review card unanswered this long takes the judge's pick
CHAIN_POLL = 3.0


def chain_frames(n_lines: int) -> int:
    """A chain's joined length: each line 97 frames, the first frame of every chained line dropped (overlap 1)."""
    return n_lines * CHAIN_FRAMES - (n_lines - 1)


def _chain_emb(sid: str, text: str) -> str:
    return f"c_{sid}_{MF._h(text + MF.FIGHT_NEG)}"


def _chain_take(sid: str, k: int, v: int, i: int) -> str:
    """Line k (1-based), version v (an override's re-render), take i (0-2)."""
    return f"{sid}_x{k}{f'v{v}' if v else ''}{'abc'[i]}"


def _chain_state(L: Path, s: dict, key: Path) -> dict:
    """A chain's progress (L/chains/<id>.json): its lines (an override replaces one), each line's version and pick.
    Started again (its takes deleted) when the director's lines or the key changed."""
    f = L / "chains" / f"{s['id']}.json"
    f.parent.mkdir(exist_ok=True)
    lines = list(s["chain"]["lines"])
    sig = [lines, key.stat().st_mtime_ns if key.exists() else 0]
    # 11-12 review: with a key left in place between runs, the same lines under other options (the camera sentence,
    # the key's people) kept the old takes and a finished chain was skipped. What a supplied-keys run changes is part
    # of the chain: the words its clips are made of, and how many people its key shows. Nothing more without one.
    words = [_chain_words({"id": s["id"]}, x) for x in lines]
    if words != lines or s["id"] in KEY_PEOPLE:
        sig += [words, KEY_PEOPLE.get(s["id"])]
    if s["id"] in NO_KEY:
        sig += ["no key"]
    sig = MF._h(json.dumps(sig))
    st = json.loads(f.read_text()) if f.exists() else {}
    if st.get("sig") != sig:
        for x in (L / "out").glob(f"{s['id']}_x*"):
            x.unlink()
        (L / "out" / f"{s['id']}.mp4").unlink(missing_ok=True)
        rv = L.parent / "review" / s["id"]      # (11-05: an old choice.json answered the new takes' card)
        if rv.exists():
            os.replace(rv, rv.with_name(f"{s['id']}.old-{time.strftime('%m%d-%H%M%S')}"))
        st = {"sig": sig, "id": s["id"], "director_lines": lines, "lines": list(lines), "ver": [0] * len(lines),
              "picks": [None] * len(lines), "judge": {}, "done": False,
              "people": None if s.get("crowd") else len(s.get("who") or []) or None,
              "key": str(key)}
        f.write_text(json.dumps(st, indent=1))
    return st


def _chain_save(L: Path, st: dict) -> None:
    f = L / "chains" / f"{st['id']}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, f)


def _chain_jobs(st: dict, k: int) -> list:
    """The CHAIN_TAKES jobs of line k (1-based) at its current version: line 1 from the key, the others from the
    pick before (its last frame at full strength, overlap 1, no seam re-renders); first in the runner's queue."""
    sid, v, text = st["id"], st["ver"][k - 1], _chain_words(st, st["lines"][k - 1])
    out = []
    for i, sd_ in enumerate(CHAIN_SEEDS):
        j = {"name": _chain_take(sid, k, v, i), "emb": _chain_emb(sid, text), "prompt": text, "width": W, "height": H,
             "fps": FPS, "seed": sd_ + shot_seed(sid) + 10 * k + 100 * v, "frames": CHAIN_FRAMES, "line": sid,
             "neg_extra": MF.FIGHT_NEG, "route": "ti2v", "steps": STEPS, "guider": GUIDER, "aguider": GUIDER,
             "people": st.get("people"), "priority": 1}
        if k == 1:
            j["images"] = [] if sid in NO_KEY else [{"path": st["key"], "frame": 0, "strength": 1.0}]
        else:
            j.update(chain_from=st["picks"][k - 2], chain_frame=CHAIN_FRAMES - 1, overlap=1, seam_tries=0,
                     chain_strength=1.0, images=[])
        out.append(j)
    return out


def _take_sheet(mp4: Path, out: Path) -> Path:
    """Six frames of a take (10/30/50/70/85/97 %) in a 2x3 sheet, time order left to right, top to bottom (P48)."""
    from PIL import Image
    if out.exists() and out.stat().st_mtime >= mp4.stat().st_mtime:
        return out
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True).stdout
            .strip() or 0)
    idx = [min(max(n - 1, 0), round(f * (n - 1))) for f in (0.10, 0.30, 0.50, 0.70, 0.85, 0.97)]
    tmp = out.with_name(out.stem + "_f")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vf",
                    "select='" + "+".join(f"eq(n\\,{i})" for i in idx) + "'", "-vsync", "vfr", f"{tmp}_%d.png"],
                   check=True)
    fr = [Path(f"{tmp}_{i + 1}.png") for i in range(len(idx))]
    ims = [Image.open(f).convert("RGB") for f in fr if f.exists()]
    w, h = ims[0].size
    w2, h2 = w // 2, h // 2
    sh = Image.new("RGB", (w2 * 3, h2 * 2))
    for i, im in enumerate(ims):
        sh.paste(im.resize((w2, h2)), ((i % 3) * w2, (i // 3) * h2))
    sh.save(out, quality=90)
    for f in fr:
        f.unlink(missing_ok=True)
    return out


def _side_by_side(sheets: list, out: Path) -> Path:
    """The takes' sheets side by side, labelled A / B / C above each (the review card's picture)."""
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(x).convert("RGB") for x in sheets]
    w, h = ims[0].size
    lab = 70
    im = Image.new("RGB", (w * len(ims) + 20 * (len(ims) - 1), h + lab), "white")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=56)
    except TypeError:
        font = None
    for i, x in enumerate(ims):
        im.paste(x, (i * (w + 20), lab))
        d.text((i * (w + 20) + w // 2 - 20, 5), "ABC"[i], fill="black", font=font)
    im.save(out, quality=88)
    return out


CHAIN_PICK_ASK = ("These pictures are three takes of one video clip: take {A} is the first picture, take {B} the "
                  "second, take {C} the third. Each picture is six frames of its take in time order, left to right, "
                  "top to bottom. Which take best shows this happen: \"{line}\", with the same people and creatures "
                  "as at its start still there, nobody extra, and nobody changed into someone or something else? "
                  "Answer with one letter.")
CHAIN_NEXT_ASK = ("These pictures are three takes of one video clip: take {A} is the first picture, take {B} the "
                  "second, take {C} the third. Each picture is six frames of its take in time order, left to right, "
                  "top to bottom. The next clip starts from the last frame of the chosen take and must show this: "
                  "\"{line}\". Which take ends in the best picture to start it from? Answer with one letter.")


def _judge_chain_line(st: dict, k: int, takes: list, J: Path, log) -> dict:
    """The vision judge RANKS the three takes against each other and always returns one (11-05 user: "we really
    only need the judge to pick the best or least bad of the 3"). Each take's sheet is its own picture at its own
    resolution, shown in an order shuffled per line and mapped back (11-05 JT: the stacked picture reached the model
    at ~512x640, and it answered B in 16 of 32 groups). -> {"pick": 0-2, "order", "answers", "sheets"}."""
    import random
    import characters as CH
    sheets = [_take_sheet(t, J / f"{t.stem}_sheet.jpg") for t in takes]
    order = list(range(len(takes)))
    random.Random(f"{st['id']}|{k}|{st['ver'][k - 1]}").shuffle(order)       # shown position p = take order[p]
    lab = dict(zip("ABC", "ABC"))
    nxt = st["lines"][k] if k < len(st["lines"]) else None
    ask = {"best": CHAIN_PICK_ASK.format(line=st["lines"][k - 1], **lab)}
    if nxt:
        ask["next"] = CHAIN_NEXT_ASK.format(line=nxt, **lab)
    t0 = time.time()
    a = CH.vl_ask([{"id": "pick", "images": [str(sheets[i]) for i in order], "ask": ask, "max_new_tokens": 4}]).get("pick") or {}

    def letter(x):
        m = re.search(r"\b([ABC])\b", str(x or "").upper())
        return order["ABC".index(m.group(1))] if m else None
    best, nx = letter(a.get("best")), letter(a.get("next"))
    pick = best if best is not None else nx if nx is not None else 0
    log(f"{st['id']} line {k}: judge picks take {'ABC'[pick]} (best {a.get('best')!r}, next {a.get('next')!r}, "
        f"shown {''.join('ABC'[i] for i in order)}) in {time.time() - t0:.0f} s")
    # a take with more people than the key shows is not picked while another has the right number: the judge ranks
    # pictures against the line and passed such takes (11-15, a cabin's close shots: it picked a take with a second
    # man on three cards; the head count caught 9 of the 10 crowded takes of 24 and faulted none of the 13 clean)
    crowd = None
    people = KEY_PEOPLE.get(st["id"])
    if people:
        try:
            crowd = [[f for f in MF.fight_clip_ok(t, people) if re.search(r"\d+ people, not \d+", f)] for t in takes]
            if crowd[pick] and not all(crowd):
                clean = [i for i in ([nx] if nx is not None else []) + list(range(len(takes))) if not crowd[i]]
                log(f"{st['id']} line {k}: take {'ABC'[pick]} {crowd[pick]}: take {'ABC'[clean[0]]} instead")
                pick = clean[0]
        except Exception as e:              # noqa: BLE001  (a count that cannot be made never stops the chain)
            log(f"!!! head count on {st['id']} line {k}: {e!r}")
    checks = None
    if TAKE_CHECKS:                         # the mechanical checks per take: a take they fault is not picked while
        try:                                # another is clean (the judge ranks pictures; it does not see the camera move)
            checks = [TC.clip_faults(t, "action")["faults"] for t in takes]
            if checks[pick] and not all(checks):
                clean = [i for i in ([nx] if nx is not None else []) + list(range(len(takes))) if not checks[i]]
                log(f"{st['id']} line {k}: take {'ABC'[pick]} {checks[pick]}: take {'ABC'[clean[0]]} instead")
                pick = clean[0]
        except Exception as e:              # noqa: BLE001
            log(f"!!! take checks on {st['id']} line {k}: {e!r}")
    return {"pick": pick, "best": best, "next": nx, "order": order, "answers": a, "ask": ask,
            "sheets": [str(x) for x in sheets], "fallback": best is None, "checks": checks, "crowd": crowd}


def _join_chain(L: Path, st: dict, log) -> Path:
    """The picked takes joined into the chain shot's clip (<id>.mp4): the first frame of each chained take dropped
    (it is the overlap frame, the last frame of the take before)."""
    clips = [L / "out" / f"{p}.mp4" for p in st["picks"]]
    ins = sum([["-i", str(c)] for c in clips], [])
    fl = ";".join(f"[{i}:v]{'trim=start_frame=1,' if i else ''}setpts=PTS-STARTPTS[v{i}]" for i in range(len(clips)))
    fl += ";" + "".join(f"[v{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0[out]"
    out = L / "out" / f"{st['id']}.mp4"
    part = out.with_name(out.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", fl, "-map", "[out]", "-an", "-c:v",
                    "libopenh264", "-b:v", "8M", "-pix_fmt", "yuv420p", "-r", str(FPS), str(part)], check=True)
    os.replace(part, out)
    log(f"{st['id']}: chain of {len(clips)} line(s) joined ({', '.join(st['picks'])})")
    return out


def _chains_as_they_land(sd: Path, chains: list, more: Path | None, queued: set, stop, log, review: str = "off",
                         wait_cards: bool = False) -> None:
    """Every chain of the hold advances on its own: when a line's takes exist the judge ranks them (and, with
    --review agent|user, a review card waits for its choice.json while the other chains and shots go on); the pick's
    last frame starts the next line, queued first on the loaded model. Returns once every chain is joined or waits
    for a new line's words to be encoded (an override: the next hold)."""
    L = sd / "ltx"
    J = L / "chain_judge"
    J.mkdir(exist_ok=True)
    R = sd / "review"
    try:
        while not stop.is_set():
            live = 0
            for sid in chains:
                st = json.loads((L / "chains" / f"{sid}.json").read_text())
                if st["done"] or st.get("blocked"):
                    continue
                live += 1
                k = next(i for i, p in enumerate(st["picks"], 1) if not p)
                v = st["ver"][k - 1]
                names = [_chain_take(sid, k, v, i) for i in range(len(CHAIN_SEEDS))]
                jobs = _chain_jobs(st, k)
                for j in jobs:          # a take from another source (a re-pick upstream) is made again
                    jf = L / "out" / f"{j['name']}.json"
                    if jf.exists() and json.loads(jf.read_text()).get("chain_from") != j.get("chain_from"):
                        for x in (jf, jf.with_suffix(".mp4")):
                            x.unlink(missing_ok=True)
                        queued.discard(j["name"])
                if not all((L / "out" / f"{n}.mp4").exists() and (L / "out" / f"{n}.json").exists() for n in names):
                    if more is None:            # (no hold: only what is rendered already)
                        live -= 1
                        continue
                    if not all(n in queued for n in names):
                        if not (L / "emb" / f"{jobs[0]['emb']}.pt").exists():
                            st["blocked"] = "encode"
                            log(f"{sid} line {k}: its new words wait for the next hold (encode)")
                            _chain_save(L, st)
                            continue
                        for j in jobs:
                            if j["name"] not in queued:
                                _queue_more(more, j)
                                queued.add(j["name"])
                        log(f"{sid}: line {k} x{len(jobs)} queued (from {jobs[0].get('chain_from') or 'the key'})")
                    continue
                jk = f"{k}.{v}"
                if jk not in st["judge"]:
                    st["judge"][jk] = _judge_chain_line(st, k, [L / "out" / f"{n}.mp4" for n in names], J, log)
                    _chain_save(L, st)
                jd = st["judge"][jk]
                pick, how = jd["pick"], "judge"
                if review != "off":
                    cd = R / sid / (f"{k}" if not v else f"{k}.{v}")
                    cd.mkdir(parents=True, exist_ok=True)
                    card, ch = cd / "card.json", cd / "choice.json"
                    if not card.exists():
                        sbs = _side_by_side(jd["sheets"], cd / "takes.jpg")
                        card.write_text(json.dumps({
                            "chain": sid, "line_no": k, "lines": st["lines"], "line": st["lines"][k - 1],
                            "director_line": st["director_lines"][k - 1],
                            "takes": {"ABC"[i]: str(L / "out" / f"{n}.mp4") for i, n in enumerate(names)},
                            "sheet": str(sbs), "judge_pick": "ABC"[jd["pick"]], "review": review,
                            "answer_with": str(ch), "answers": ['{"pick": "A|B|C", "why": "<a few words>"}',
                                                                '{"accept": true}', '{"override": "<new line>"}'],
                            "take_checks": jd.get("checks"),
                            "timeout_s": REVIEW_TIMEOUT, "at": time.time()}, indent=1))
                        log(f"REVIEW card ready: {card} (judge picks {'ABC'[jd['pick']]}; answer in {ch} within "
                            f"{REVIEW_TIMEOUT:.0f} s)")
                    c_ = None
                    if ch.exists():
                        try:
                            c_ = json.loads(ch.read_text())
                        except ValueError:
                            c_ = None           # (being written: the next poll)
                    elif time.time() - json.loads(card.read_text())["at"] > REVIEW_TIMEOUT:
                        c_ = {"timeout": True}
                    if c_ is None:
                        live -= more is None and not wait_cards     # (no hold: the card waits for the hold)
                        continue
                    picked_ = str(c_.get("pick", "")).upper()
                    rec = {"t": time.strftime("%F %T"), "chain": sid, "line_no": k, "ver": v,
                           "director_line": st["director_lines"][k - 1], "line": st["lines"][k - 1],
                           "judge_pick": "ABC"[jd["pick"]], "choice": c_, "review": review,
                           # the reviewer against the judge (take_checks.review_agreement counts these)
                           "agree": (picked_ == "ABC"[jd["pick"]]) if picked_ in ("A", "B", "C") else
                                    (True if c_.get("accept") else None),
                           "why": c_.get("why") or "", "judge_answers": jd.get("answers"),
                           "take_checks": jd.get("checks")}
                    with open(R / "log.jsonl", "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if isinstance(c_.get("override"), str) and c_["override"].strip():
                        st["lines"][k - 1] = " ".join(c_["override"].split())
                        st["ver"][k - 1] = v + 1
                        _chain_save(L, st)
                        log(f"{sid} line {k}: override -> {st['lines'][k - 1]!r} (3 new takes)")
                        continue
                    if str(c_.get("pick", "")).upper() in ("A", "B", "C"):
                        pick, how = "ABC".index(str(c_["pick"]).upper()), review
                    else:
                        how = "timeout" if c_.get("timeout") else f"{review} accepted the judge"
                st["picks"][k - 1] = names[pick]
                st.setdefault("how", {})[jk] = how
                log(f"{sid} line {k}: take {'ABC'[pick]} kept ({how})")
                if all(st["picks"]):
                    _join_chain(L, st, log)
                    st["done"] = True
                _chain_save(L, st)
            if not live:
                return
            time.sleep(CHAIN_POLL)
    except Exception as e:                  # noqa: BLE001  (said; the hold goes on, the next round resumes)
        import traceback
        log(f"!!! chains while rendering: {e!r} {traceback.format_exc()[-600:]}")


def judge_takes(book: Path, stem: str, shots: list, log=print) -> set:
    """Each action or quiet shot (quiet too since 10-26): its takes judged (melted / merged bodies, more people than
    the shot has); the take with the fewest faults becomes <id>.mp4 (a tie keeps the earlier), the others stay as
    <id>_t<k>.mp4. -> the shots whose only take is faulted (to be taken once more)."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)   # the judge's iGPU
    out_ = shot_dir(book, stem) / "ltx" / "out"
    again = set()
    for s in shots:
        if s["kind"] not in ("action", "quiet") or s.get("chain"):     # (a chain's clip is its joined picks)
            continue
        a = out_ / f"{s['id']}.mp4"
        if not a.exists() or (out_ / f"{s['id']}.judged").exists():
            continue
        n_ = None if s.get("crowd") else len(s.get("who") or [])
        takes = [a] + [x for x in (out_ / f"{s['id']}_t{k}.mp4" for k in range(2, 3 + max(DUPE_TAKES, len(QUIET_SEEDS))))
                       if x.exists()]
        fs = [_take_faults(x, n_, s["kind"]) for x in takes]
        if len(takes) == 1:
            if fs[0]:
                log(f"{s['id']}: {fs[0]}: taken once more")
                again.add(s["id"])
            else:
                (out_ / f"{s['id']}.judged").write_text(json.dumps({"take1": fs[0]}))
            continue
        best = min(range(len(takes)), key=lambda i: (len(fs[i]), i))
        if best:                            # swap: the best take under the shot's own name
            tmp = a.with_suffix(".swap.mp4")
            os.replace(a, tmp)
            os.replace(takes[best], a)
            os.replace(tmp, takes[best])
        (out_ / f"{s['id']}.judged").write_text(json.dumps({f"take{i + 1}": f for i, f in enumerate(fs)}))
        log(f"{s['id']}: take {best + 1} of {len(takes)} kept ({' / '.join(map(str, fs))})")
    return again


NOT_VERB = {"his", "hers", "its", "this", "was", "is", "has", "as", "us", "yes", "always", "towards", "less",
            # plural nouns that open a clause ("sits still, hands in her lap")
            "hands", "eyes", "arms", "legs", "lips", "fingers", "shoulders", "papers", "books", "boots", "clothes",
            "curtains", "flames", "shadows", "candles", "windows", "tears", "brows", "knees", "palms", "others"}


def _beats(act: str) -> int:
    """The actions in a shot's action text: its sentences, and within a sentence each clause that starts with a verb
    (10-28: "turns away toward the desk, unlocks the drawer, and takes out a small case-book" was one sentence, so
    one beat by the sentence count, and the director put three actions in 2.5 s)."""
    n = 0
    for sent in re.split(r"(?<=[.!?;])\s+", act.strip()):
        if len(sent.split()) <= 2:
            continue
        parts = re.split(r",\s*(?:and\s+|then\s+)?|\s+(?:and|then)\s+(?:then\s+)?", sent)
        verbs = [p_ for p_ in parts[1:] if _verbish((p_.split() or [""])[0])]
        lead = any(_verbish(w) for w in parts[0].split()[1:])   # "The man ..., with his hat, stands" = one action
        n += max(1, len(verbs) + lead)
    return n


def _verbish(w: str) -> bool:
    """A present-tense verb, roughly: "unlocks", "takes" - not "dress", "glasses", "his"."""
    w = w.lower().strip(",.;:")
    return len(w) > 2 and w.endswith("s") and not w.endswith(("ss", "ous", "'s")) and w not in NOT_VERB


_ENV = {}


def _envelope(wav: Path):
    """The voice track's loudness, 100 values a second (cached per file)."""
    import numpy as np
    k = (str(wav), wav.stat().st_mtime_ns if wav.exists() else 0)
    if k not in _ENV:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-ac", "1", "-ar", "4000", "-f", "f32le", "-"],
                             capture_output=True).stdout if wav.exists() else b""
        x = np.frombuffer(raw, np.float32)
        x = x[:len(x) // 40 * 40].reshape(-1, 40)
        _ENV.clear()
        _ENV[k] = np.sqrt((x ** 2).mean(1)) if len(x) else np.zeros(0)
    return _ENV[k]


def _pause_near(env, t: float, lo: float, hi: float, reach: float = 0.6) -> float:
    """The middle of the quietest 120 ms within `reach` of t (inside [lo, hi]) when it is a real pause - under a
    third of the voice's typical loudness around it; else t (no pause there: the cut stays put)."""
    import numpy as np
    a, b = int(max(lo, t - reach) * 100), int(min(hi, t + reach) * 100)
    if b - a < 12 or b > len(env):
        return t
    w = np.convolve(env[a:b], np.ones(12) / 12, mode="valid")
    ctx = env[max(0, int((t - 3) * 100)):int((t + 3) * 100)]
    i = int(np.argmin(w))
    return (a + i + 6) / 100 if w[i] < 0.33 * float(np.median(ctx)) else t


# 12-29 (Acts 2, a sermon: 66 of 300 s were five runs of one unpeopled picture - "the cracked pale earth lies still"
# for 15 s, the open tomb for 18 s; also Acts 1, 23 s, and The Raven, 16 s). A told place shows what the teller tells
# of; when none of the story's people are in it the shot is scenery, and the director repeated it for as long as the
# teller went on. Scenery is shown once: a told-place shot with nobody in it whose picture this passage has shown
# already, or the part of one that runs past a clip's length, is the teller speaking instead (10-30: a line stays on
# its speaker). Only while the teller's own voice covers it: the narration's telling has nobody to cut back to
TOLD_SCENERY = os.environ.get("BOOKCASTER_TOLD_SCENERY", "1") != "0"
TOLD_SCENERY_VOICED = 0.6           # the share of the slot the teller's lines must cover


def told_scenery(shots: list, st: list, sec: float, pa: float, tellers: list, spans: dict, who_of) -> tuple:
    """-> (shots, starts, how many went back to the teller). tellers[i]: who tells of shot i's place (None: not a
    told-place shot). Times in st are from the passage's start, the spans' from the chapter's."""
    def voiced(who, a_, b_):
        return sum(max(0.0, min(pa + b_, y) - max(pa + a_, x)) for x, y, _ in spans.get(who, []))

    def words(x):
        return (str(x.get("place") or "").strip().lower(),
                " ".join(re.findall(r"[a-z0-9]+", str(x.get("action") or x.get("picture") or "").lower())))

    out, starts, seen, n = [], [], set(), 0
    for i, x in enumerate(shots):
        a_, b_ = st[i], (st[i + 1] if i + 1 < len(st) else sec)
        who = who_of(tellers[i]) if tellers[i] else None
        if not who or x.get("kind") == "talk" or x.get("_chain") or x.get("people") or x.get("who"):
            out.append(x), starts.append(a_)
            continue
        talk = {"kind": "talk", "speaker": who, "framing": "medium", "start": a_}
        if words(x) in seen:
            if voiced(who, a_, b_) >= TOLD_SCENERY_VOICED * (b_ - a_):
                out.append(talk), starts.append(a_)
                n += 1
                continue
        seen.add(words(x))
        out.append(x), starts.append(a_)
        cut = a_ + SHOT_MAX
        if b_ - cut >= SHOT_MIN and voiced(who, cut, b_) >= TOLD_SCENERY_VOICED * (b_ - cut):
            out.append(dict(talk, start=cut)), starts.append(cut)
            n += 1
    return out, starts, n


def _talk_cuts(shots: list, st: list, sec: float, pa: float, spans: dict, voices: Path, who_of,
               pts: tuple | None = None) -> tuple:
    """10-28 user: a line was chopped into four ~2 s close-ups of the same speaker, cut mid-phrase ("opal |
    tee-ar-uh"), and "Watson" got a sliver before the cut. The talk shots' cuts follow the voice now: back-to-back
    shots of one speaker in one framing are one shot (its clip is chained pieces, seamless), and a cut still inside
    someone's line moves to the nearest real pause."""
    def fr(x):
        return "close" if str(x.get("framing") or "").lower().startswith("close") else str(x.get("framing") or "")
    keep = [0]
    for i in range(1, len(shots)):
        p, x = shots[keep[-1]], shots[i]
        if p.get("kind") == x.get("kind") == "talk" and who_of(p.get("speaker")) == who_of(x.get("speaker")) and \
                fr(p) == fr(x):
            continue
        keep.append(i)
    shots, st = [shots[i] for i in keep], [st[i] for i in keep]
    lines = [(a_, b_) for v in spans.values() for a_, b_, _ in v]
    if len(st) > 1 and lines:
        env = _envelope(voices)
        for i in range(1, len(st)):
            t = pa + st[i]
            if any(a_ + 0.2 < t < b_ - 0.2 for a_, b_ in lines):        # inside a spoken line
                lo = pa + st[i - 1] + SHOT_SHORT
                hi = pa + (st[i + 1] if i + 1 < len(st) else sec) - SHOT_SHORT
                st[i] = snap_cut(t, lo, hi, pts, env) - pa
    return shots, st


def _what_changed(old, system: str, q: str) -> str:
    """Why a cached passage missed (10-28: 43 passages were asked again and nothing said why): the first words that
    differ between what it was asked then and now."""
    if not old:
        return "the cache has no record of the old question (written before 10-28)"
    import difflib
    for part, a_, b_ in (("the system prompt", old.get("system") or "", system), ("the passage", old.get("q") or "", q)):
        if a_ != b_:
            sm = difflib.SequenceMatcher(None, a_, b_, autojunk=False)
            op = next(o for o in sm.get_opcodes() if o[0] != "equal")
            return (f"{part} changed: {a_[max(0, op[1] - 40):op[2] + 40]!r} -> {b_[max(0, op[3] - 40):op[4] + 40]!r}")[:400]
    return "the effort or the model changed"


SYNCNET = Path.home() / "src" / "syncnet_python"     # joonson/syncnet_python + its weights, deps in _deps/
SYNCNET_PY = Path.home() / "tts-ab" / ".venv-charlora-igpu" / "bin" / "python"    # ROCm torch for the iGPU
SYNC_MIN_CONF = 3.0             # SyncNet's usual bar; a weaker reading moves nothing (10-28: the two weak ones read
SYNC_MAX_SHIFT = 12             # 0.3-0.5 s, a confident shift was 1-2 frames - the user picked confident-only)
SYNC_VSHIFT = 15                # run_syncnet.py's search range (+-15 frames at 25 fps)


def talk_pre(clip: Path) -> int:
    """The silent lead-in frames a talk clip was rendered with (its job's "pre"; a stitched line's first piece's);
    0 for clips from before the lead-in."""
    for j in (clip.with_suffix(".json"), clip.with_name(clip.stem + "_c0.json")):
        try:
            return int(json.loads(j.read_text()).get("pre") or 0)
        except (OSError, ValueError):
            continue
    return 0


def _shift_reading(m: dict) -> tuple:
    """(confidence, offset) the assembly's shift goes by. A record of the voiced-frames measure keeps the whole-clip
    reading of the best track beside it ("old": what the measure before it read), and the shift stays on that one
    (11-12): over the line's voiced frames the confidence reads higher, so SYNC_MIN_CONF (set for whole-clip
    readings) let weak readings move clips (2 noise-level ones by -7 and -9 frames, of 395 measured) and 7 more
    moved by a frame; on the whole-clip reading no clip's shift changes. BOOKCASTER_SYNC_SHIFT=voiced takes the
    voiced-frames reading instead (it must then pass the bar, not SYNC_MIN_CONF)."""
    o = m.get("old")
    if SYNC_SHIFT_FROM == "voiced" and m.get("measure") == SYNC_MEASURE:
        c = m.get("conf")
        return (c if c is not None and c >= TALK_SYNC_BAR else None), m.get("offset", 0)
    if isinstance(o, dict) and o.get("conf") is not None:
        return o["conf"], o.get("offset", 0)
    return m.get("conf"), m.get("offset", 0)


def measured_shift(clip: Path) -> int | None:
    """The frames (24 fps) to show a talk clip earlier (+) or later (-) so its lips meet its voice: SyncNet's
    measured offset when it is confident and current, else None."""
    f = clip.with_suffix(".sync.json")
    try:
        m = json.loads(f.read_text())
        st = clip.stat()
    except (OSError, ValueError):
        return None
    if m.get("sig") != f"{st.st_size}:{st.st_mtime_ns}":
        return None
    conf, off = _shift_reading(m)
    if conf is None or off is None or conf < SYNC_MIN_CONF:
        return None
    if abs(off) >= SYNC_VSHIFT - SYNC_LOCK_EDGE:    # at the edge of the search: the real offset may lie beyond it,
        return None                                 # or the match is degenerate (10-28: one read -15 of 15)
    sh = round(off * FPS / 25)                      # SyncNet counts 25 fps frames; + = the picture lags the sound
    return max(-SYNC_MAX_SHIFT, min(SYNC_MAX_SHIFT, sh))


def _join_shifts(clip: Path) -> list | None:
    """The per-piece shifts a joined line was stitched with (<name>.join.json, stitch_talk.py), None for a clip
    that is not such a join."""
    try:
        return json.loads(clip.with_suffix(".join.json").read_text()).get("shifts")
    except (OSError, ValueError, AttributeError):
        return None


def sync_shift(clip: Path) -> int:
    """The shift the assembly gives a talk clip (measured_shift, else 0). A line joined from pieces each shifted to
    its own voice (E29, 11-08: one shift for the whole line left a part of 13 of 37 lines 3+ frames off) takes none:
    its pieces carry their own; only a join none of whose pieces read confidently falls back to its own reading."""
    if any(x is not None for x in _join_shifts(clip) or []):
        return 0
    return measured_shift(clip) or 0


def _speaker_box(s: dict, speaker) -> list | None:
    """The speaker's zone of the picture [x0, y0, x1, y1] (0-1) when others share the shot: the layout box the key
    drew them in (group_layout, left to right in "who" order) - for any number of people (10-28 user: crop to the
    speaker's own zone, not a half, once talk shots hold more than two). None for a close-up."""
    who = s.get("who") or []
    speaker = s.get("key_speaker") or speaker       # (a supplied key's talk shot: the cast name of the line's speaker)
    if len(who) < 2 or speaker not in who:
        return None
    bx = KEY_BOXES.get(str(s.get("id") or ""), {}).get(speaker)
    if bx:      # a supplied key says where the speaker is: their own box, a little wider, the picture's whole height
        return [round(max(0.0, bx[0] - KEY_BOX_PAD), 3), 0.0, round(min(1.0, bx[2] + KEY_BOX_PAD), 3), 1.0]
    if s.get("ots") and s["ots"] != speaker and len(who) == 2:
        # E29 (11-08): an over-the-shoulder shot has no side-by-side halves (talk_layout gives it group_layout's, its
        # key's LoRA boxes, a zone from x 0.42): its picture (TALK_OTS) puts the listener's back in the outer third
        # on their side and the speaker, turned toward them, anywhere in the rest - Acts ch.1's Jesus at x 0.34-0.47
        # (no face found: SyncNet 0); the listeners' heads ended at x 0.30. The zone: all but the listener's third
        return [1 / 3, 0.0, 1.0, 1.0] if who.index(speaker) == 1 else [0.0, 0.0, 2 / 3, 1.0]
    return talk_layout(s)[who.index(speaker)][0]


def _job_speaker_box(L: Path, name: str) -> list | None:
    """A talk clip's speaker zone from its job (one piece, or a joined line's first piece)."""
    for j in (L / "out" / f"{name}.json", L / "out" / f"{name}_c0.json"):
        try:
            return json.loads(j.read_text()).get("speaker_box")
        except (OSError, ValueError):
            continue
    return None


SYNC_MEASURE = 2                # the measure a sync record was made by (records without it: the whole-clip measure)
SYNC_LOCK_EDGE = 1              # a best offset at the search edge (|offset| >= SYNC_VSHIFT - this: 14, 15) is no lock -
#                                 the same edge the assembly's shift has always refused; 13 is shifted (clamped to 12)
SYNC_MIN_VOICED = 10            # fewer voiced windows than this: the whole clip is scored, as before
SYNC_ROWS_SURE = int(os.environ.get("BOOKCASTER_SYNC_ROWS_SURE", "44"))
#                                 a voiced span shorter than this many windows is too few independent samples to trust
#                                 alone (windows overlap 4 frames in 5): its reading counts only when its offset agrees
#                                 with the whole clip's and the whole clip itself reads SYNC_MIN_CONF or more.
#                                 44 = from the wrong-voice check (sync_null_check.py, 11-12, 20 strong clips each
#                                 given the next one's sound): the voiced reading alone still read over the bar
#                                 at 30 windows (2 of 20; 5.7 the highest) and never at 44 (4.8 the highest) or 60.
#                                 The 395 measured clips agree: the longest noise-level span that held a lock among
#                                 them was 36 windows
SYNC_AGREE = 2                  # ...within this many frames
SYNC_BAND = tuple(int(x) for x in os.environ.get("BOOKCASTER_SYNC_BAND", "-8,4").split(","))
#                                 the offsets a voiced-frames reading is believed at. Every clip that passes the bar
#                                 (304 of 395) reads -5..+1; the band is that with 3 frames each side (the agreement
#                                 tolerance and one more). Outside it the whole-clip reading decides, as before the
#                                 voiced-frames measure - so a strong, steady offset further out still passes and is
#                                 shifted, and a weak one (4.9 at -9 over 34 windows) does not
SYNC_ENERGY_VOICED = 0.08       # no voice cut to read: a 40 ms window is voiced above this share of the clip's peak
SYNC_SHIFT_FROM = os.environ.get("BOOKCASTER_SYNC_SHIFT", "whole")      # whole | voiced (_shift_reading)
SYNC_REMEASURE = os.environ.get("BOOKCASTER_SYNC_REMEASURE", "0") == "1"
#                                 BOOKCASTER_SYNC_REMEASURE=1: measure again every talk clip whose record was made by
#                                 the whole-clip measure (each costs a SyncNet run on the iGPU, rewrites the clip's
#                                 .sync.json, and a line's join is stitched again when a piece's shift moves). Off
#                                 (the default): a record of the old measure is used as it is; only new or changed
#                                 clips are measured, by the voiced-frames measure


def voiced_frames(src, n: int, shift: float, fps: int = 25) -> list:
    """Which of a clip's n frames (fps) carry its line's voice: those whose span holds a sample of the voice cut
    that is not silenced. The cut is the line's own voice with every other voice and the narration set to digital
    zero (direct's talk_moment), so its unsilenced samples are the line's span from the timeline, no threshold.
    src: (samples, rate) of the cut; shift: the cut's time at the clip's frame 0 (minus the talk lead-in, plus a
    piece's start in the line)."""
    import numpy as np
    a, sr = src
    a = np.asarray(a)
    out = []
    for f in range(n):
        i0, i1 = int(round((f / fps + shift) * sr)), int(round(((f + 1) / fps + shift) * sr))
        i0, i1 = max(0, i0), min(len(a), i1)
        out.append(bool(i1 > i0 and np.any(a[i0:i1] != 0)))
    return out


def energy_frames(a, sr: int, n: int, share: float = SYNC_ENERGY_VOICED, fps: int = 25) -> list:
    """The fallback when a clip's voice cut is gone: a frame is voiced when its RMS is above `share` of the peak."""
    import numpy as np
    a = np.asarray(a, dtype=float)
    w = int(sr / fps)
    m = min(n, len(a) // w)
    r = np.sqrt((a[: m * w].reshape(m, w) ** 2).mean(1)) if m else np.zeros(0)
    peak = float(r.max()) if m else 0.0
    return [bool(peak and x > max(share * peak, 1e-9)) for x in r] + [False] * (n - m)


def _curve(d) -> tuple:
    """(offset, raw confidence) of a block of per-window distances: the mean curve's minimum and how far under the
    curve's median it lies, as run_syncnet computes them."""
    import numpy as np
    m = d.mean(0)
    i = int(m.argmin())
    return (m.shape[0] - 1) // 2 - i, float(np.median(m) - m[i])


def sync_score(dists, rows_voiced=None, vshift: int = SYNC_VSHIFT) -> dict:
    """SyncNet's reading of one face track from its per-window distances (rows: 5-frame windows; columns: the
    offsets -vshift..+vshift), as run_syncnet computes it (confidence = the median of the mean-distance curve minus
    its minimum), over the voiced windows only: the silent frames of a short line in a longer clip compare a moving
    or smiling mouth with silence and pulled in-sync clips under the bar (11-12: a line voiced in 43% of its clip
    read 2.7 over the clip, 5.3 over its voice).
    The voiced reading is believed when it is not at the search edge, lies in SYNC_BAND, and - over a span shorter
    than SYNC_ROWS_SURE windows - agrees with the whole clip's offset within SYNC_AGREE frames (a few windows of an
    unsynced face read 5+ by chance: 16% of 10-window stretches, none of 30+) with a whole-clip confidence of
    SYNC_MIN_CONF or more (a noise-level whole clip confirms nothing). Otherwise the whole-clip reading
    stands, as before the voiced measure ("basis": voiced | whole, "why" says which rule sent it back). A best
    offset at the edge of the search is no lock: the bar then sees 0. Nothing to score: conf None."""
    import numpy as np
    try:
        d = np.asarray(dists, dtype=float)
    except (TypeError, ValueError):
        d = np.zeros((0, 0))
    if d.ndim != 2 or not d.shape[0] or d.shape[1] != 2 * vshift + 1 or not np.isfinite(d).all():
        return {"offset": 0, "conf_raw": None, "conf": None, "lock": False, "voiced_rows": 0, "rows": 0,
                "all_rows": True, "basis": "none", "why": "no distances to score (none, misshapen or not finite)"}
    on = np.zeros(len(d), dtype=bool)
    if rows_voiced is None:
        on[:] = True
    else:
        rv = np.asarray(list(rows_voiced), dtype=bool)[: len(d)]      # (a shorter list: the rest are not voiced)
        on[: len(rv)] = rv
    nv = int(on.sum())
    edge = vshift - SYNC_LOCK_EDGE
    w_off, w_raw = _curve(d)
    out = {"voiced_rows": nv, "rows": int(len(d)), "all_rows": nv < SYNC_MIN_VOICED,
           "whole": {"offset": w_off, "conf": round(w_raw, 3)}}
    why = None
    if nv < SYNC_MIN_VOICED:
        why = "too few voiced windows"
    else:
        v_off, v_raw = _curve(d[on])
        out["voiced"] = {"offset": v_off, "conf": round(v_raw, 3)}
        if abs(v_off) >= edge:
            why = "the voiced reading is at the search edge"
        elif not SYNC_BAND[0] <= v_off <= SYNC_BAND[1]:
            why = "the voiced reading is outside the believed offsets"
        elif nv < SYNC_ROWS_SURE and (abs(v_off - w_off) > SYNC_AGREE or w_raw < SYNC_MIN_CONF):
            # (11-12 wrong-voice check, 20 pairs: a noise-level whole-clip curve sits within 2 frames of a short
            # span's chance peak often enough - 4 of 20 pairs passed at 10-15 windows, 1 of 20 at 20-30 - so the
            # whole clip must itself read a lock worth the name; every such pair's whole clip read under 2.0, the
            # real short lines' 3.1+)
            why = "a short voiced span whose offset the whole clip does not confirm"
    off, raw = (w_off, w_raw) if why else (v_off, v_raw)
    lock = abs(off) < edge
    out.update(offset=off, conf_raw=round(raw, 3), conf=round(raw if lock else 0.0, 3), lock=lock,
               basis="whole" if why else "voiced")
    if why:
        out["why"] = why
    return out


def speaker_track(bboxes: list, width: float, at: float | None = None) -> int | None:
    """Which face track is the speaker's, inside the speaker's zone (the plan's speaker box the clip was cropped to).
    Faces cut by the zone's edge (a listener's face sliced by the crop) are left out when any other is there. Of the
    rest: with `at` (where the speaker's face is in the zone, 0-1 across it - a clip made from a supplied key says
    where its people stand) the track nearest that place; without it the track nearest the zone's middle (the zone
    is the speaker's own box, so they are drawn about its middle; the largest face is whoever stands nearest the
    viewer, which need not be the speaker - 11-12). Ties: the larger. bboxes: per track, its boxes
    [x0, y0, x1, y1] in the zone's pixels."""
    import numpy as np
    if not bboxes or not width:
        return None
    med = [np.median(np.asarray(b, dtype=float).reshape(-1, 4), 0) for b in bboxes]
    area = [float((m[2] - m[0]) * (m[3] - m[1])) for m in med]
    cx = [float((m[0] + m[2]) / 2) for m in med]
    edge = 0.05 * width
    inner = [k for k, m in enumerate(med) if edge <= cx[k] <= width - edge and m[0] > 0 and m[2] < width]
    pool = inner or list(range(len(med)))
    want = (0.5 if at is None else min(1.0, max(0.0, float(at)))) * width
    return min(pool, key=lambda k: (round(abs(cx[k] - want) / width, 2), -area[k]))


def _job_speaker_at(L: Path, name: str, bx) -> float | None:
    """Where a clip's job says its speaker's face is, across the speaker's zone (0-1): the job's optional
    "speaker_x" (0-1 across the whole picture; a flow that knows where its key's people stand writes it)."""
    for j in (L / "out" / f"{name}.json", L / "out" / f"{name}_c0.json"):
        try:
            x = json.loads(j.read_text()).get("speaker_x")
        except (OSError, ValueError):
            continue
        if x is None:
            return None
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        x0, x1 = (bx[0], bx[2]) if bx else (0.0, 1.0)
        return min(1.0, max(0.0, (x - x0) / max(1e-6, x1 - x0)))
    return None


def _clip_voiced(L: Path, name: str, clip: Path, n: int) -> tuple:
    """(voiced per 25 fps frame of the clip, where from: "cut" or "energy")."""
    import numpy as np

    def pcm(f):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                             capture_output=True).stdout
        return np.frombuffer(raw, np.int16)
    job, joined = None, False
    for k, j in enumerate((L / "out" / f"{name}.json", L / "out" / f"{name}_c0.json")):
        try:                            # (a joined line has no job of its own: its first piece's, from the line's start)
            job, joined = json.loads(j.read_text()), k == 1
            break
        except (OSError, ValueError):
            continue
    src = Path(job["audio_src"]) if job and job.get("audio_src") else None
    if src is not None and src.exists():
        shift = (0.0 if joined else float(job.get("audio_start") or 0.0)) - int(job.get("pre") or 0) / 24
        return voiced_frames((pcm(src), 16000), n, shift), "cut"
    return energy_frames(pcm(clip), 16000, n), "energy"


def _syncnet_run(clip: Path, bx, work: Path, ref: str, env: dict) -> str:
    """SyncNet on a clip as the flow runs it: cropped to the speaker's zone when there is one, faces tracked
    (run_pipeline), every track scored (run_syncnet); its tracks and per-offset distances are left in work/pywork/ref.
    -> run_syncnet's printout."""
    v = clip
    if bx:                 # 10-28 user: SyncNet sees the speaker's own zone only (never a listener's face)
        work.mkdir(parents=True, exist_ok=True)
        v = work / f"zone_{ref}.mp4"
        x0, y0, x1, y1 = bx
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf",
                        f"crop=trunc(iw*{x1 - x0:.4f}/2)*2:trunc(ih*{y1 - y0:.4f}/2)*2:iw*{x0:.4f}:ih*{y0:.4f}",
                        "-c:v", "libopenh264", "-b:v", "6M", "-c:a", "copy", str(v)], capture_output=True)
    subprocess.run([str(SYNCNET_PY), "run_pipeline.py", "--videofile", str(v), "--reference", ref, "--data_dir",
                    str(work), "--min_track", "25", "--min_face_size", "60", "--overwrite"], cwd=SYNCNET, env=env,
                   capture_output=True)
    r = subprocess.run([str(SYNCNET_PY), "run_syncnet.py", "--videofile", str(v), "--reference", ref, "--data_dir",
                        str(work)], cwd=SYNCNET, env=env, capture_output=True, text=True)
    return r.stdout + r.stderr


def sync_read(work: Path, ref: str, voiced: list, width: float, at: float | None = None) -> dict:
    """The reading of one SyncNet run: the speaker's track (speaker_track) scored over the voiced windows
    (sync_score); with the old reading beside it (the best track over the whole clip: the assembly's shift goes by
    it, _shift_reading). A window is SyncNet's row i of a track = the track's frames i..i+4, so it is voiced when
    its middle frame (the track's frame i, + 2) is. Anything that cannot be read (no run, a broken or mismatched
    pickle) is "not measured" with the reason, never an exception: this runs in the as-they-land thread."""
    import pickle
    none = {"conf": None, "offset": 0, "lock": False, "faces": 0}
    pw = work / "pywork" / ref
    try:
        with open(pw / "tracks.pckl", "rb") as fh:
            tracks = pickle.load(fh)
        with open(pw / "activesd.pckl", "rb") as fh:
            dists = pickle.load(fh)
    except Exception as e:      # noqa: BLE001 - whatever the files hold (a pickle of another numpy, a cut file...)
        return dict(none, why=f"not measured: SyncNet's output could not be read ({type(e).__name__})")
    try:
        if not tracks or not len(dists):
            return dict(none, why="not measured: no face track")
        n = min(len(tracks), len(dists))                   # (one more of either: read the pairs there are)
        k = speaker_track([tracks[i]["track"]["bbox"] for i in range(n)], width, at)
        fr = list(tracks[k]["track"]["frame"])[: len(dists[k])]
        rows = [0 <= int(f) + 2 < len(voiced) and bool(voiced[int(f) + 2]) for f in fr]
        out = dict(sync_score(dists[k], rows), track=k, faces=n)
        olds = [sync_score(dists[i]) for i in range(n)]
        scored = [i for i in range(n) if olds[i].get("whole")]      # (a track with nothing to score has none)
        if scored:
            best = max(scored, key=lambda i: olds[i]["whole"]["conf"])
            out["old"] = {"conf": olds[best]["whole"]["conf"], "offset": olds[best]["whole"]["offset"], "track": best}
        return out
    except Exception as e:      # noqa: BLE001 - tracks and distances that do not fit each other
        return dict(none, why=f"not measured: SyncNet's tracks and distances do not fit ({type(e).__name__})")


def _sync_record(sig: str, bx, rd: dict, voiced: list, how: str) -> dict:
    """The record kept beside a talk clip (<name>.sync.json): finite numbers or null, never NaN (a strict JSON
    reader refuses it), with the reason when there is no reading."""
    def num(x):
        return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None
    lock = bool(rd.get("lock")) and num(rd.get("conf")) is not None
    old = rd.get("old") if isinstance(rd.get("old"), dict) and num(rd["old"].get("conf")) is not None else None
    rec = {"sig": sig, "measure": SYNC_MEASURE, "offset": (num(rd.get("offset")) or 0) if lock else 0,
           "conf": num(rd.get("conf")), "box": bx, "lock": lock, "conf_raw": num(rd.get("conf_raw")),
           "offset_raw": num(rd.get("offset")), "faces": rd.get("faces", 0), "track": rd.get("track"),
           "basis": rd.get("basis"), "voiced_rows": rd.get("voiced_rows"), "rows": rd.get("rows"),
           "voiced_from": how, "voiced_share": round(sum(map(bool, voiced)) / max(1, len(voiced)), 3), "old": old}
    for k in ("voiced", "whole"):
        if isinstance(rd.get(k), dict):
            rec[k] = {a: num(b) for a, b in rd[k].items()}
    why = rd.get("why") or (None if rec["conf"] is not None else "not measured")
    if why:
        rec["why"] = why
    return rec


def _sync_current(m: dict, sig: str, bx) -> bool:
    """Whether a clip's sync record stands: made of this clip in this zone, and by the present measure - or by the
    whole-clip measure before it, which is used as it is unless BOOKCASTER_SYNC_REMEASURE=1 asks for every such
    clip to be measured again (11-12: without the option the first run of any chapter after the change measured all
    its talk clips again, 400 across the books, and rewrote their records unasked). A record of the first
    voiced-frames version ("lock" but no "measure") is measured again."""
    if m.get("sig") != sig or not (m.get("box") == bx or (bx is None and "box" not in m)):
        return False
    if m.get("measure") == SYNC_MEASURE:
        return True
    return "lock" not in m and not SYNC_REMEASURE


def _sync_offsets(book: Path, L: Path, names: list, log=print, quiet: bool = False) -> None:
    """SyncNet on each talk clip against its own voice (on the iGPU), kept beside the clip as <name>.sync.json and
    measured again only when the clip changes; the assembly shifts by it (sync_shift). 11-12: the speaker's own
    face track, scored over the frames where the line is voiced, no lock at the search edge (sync_read)."""
    if not (SYNCNET / "data" / "syncnet_v2.model").exists() or not SYNCNET_PY.exists():
        _problem(book, log, f"lip-sync offsets not measured: no SyncNet at {SYNCNET}")
        return
    ig = subprocess.run([str(Path.home() / "bin" / "hip-index"), "igpu"], capture_output=True, text=True).stdout.strip()
    env = {**os.environ, "PYTHONPATH": str(SYNCNET / "_deps"), "HIP_VISIBLE_DEVICES": ig, "HSA_CU_MASK": f"{ig}:0-38"}
    work = L / "syncnet"
    done = shifted = 0
    for n in names:
        c = L / "out" / f"{n}.mp4"
        if not c.exists():
            continue
        f, st = c.with_suffix(".sync.json"), c.stat()
        sig = f"{st.st_size}:{st.st_mtime_ns}"
        bx = _job_speaker_box(L, n)
        try:                    # measured again when the clip or its zone changed (E29: a reading from before the
            if _sync_current(json.loads(f.read_text()), sig, bx):   # zone was kept with it is measured once more
                continue
        except (OSError, ValueError, AttributeError):
            pass
        out = _syncnet_run(c, bx, work, n, env)
        try:
            n25 = int(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                            "csv=p=0", str(c)], capture_output=True, text=True).stdout) * 25) + 1
        except ValueError:
            n25 = 0
        voiced, how = _clip_voiced(L, n, c, n25) if n25 else ([], "none")
        rd = sync_read(work, n, voiced, W * ((bx[2] - bx[0]) if bx else 1.0), _job_speaker_at(L, n, bx))
        if rd.get("conf") is None:      # no tracks or distances left to read: run_syncnet's own printout, as before
            offs = [int(x) for x in re.findall(r"AV offset:\s*(-?\d+)", out)]
            confs = [float(x) for x in re.findall(r"Confidence:\s*([\d.]+)", out)]
            if confs and len(confs) == len(offs):
                i = max(range(len(confs)), key=confs.__getitem__)
                lk = abs(offs[i]) < SYNC_VSHIFT - SYNC_LOCK_EDGE
                rd.update(offset=offs[i], conf_raw=confs[i], conf=confs[i] if lk else 0.0, lock=lk, faces=len(confs),
                          basis="whole", old={"conf": confs[i], "offset": offs[i], "track": i},
                          why="SyncNet's printout (its tracks and distances were not readable)")
        f.write_text(json.dumps(_sync_record(sig, bx, rd, voiced, how), allow_nan=False))
        done += 1
        shifted += bool(sync_shift(c))
    if done and not quiet:
        log(f"lip sync: {done} talk clip(s) measured, {shifted} shifted")
    elif done:
        log(f"lip sync: {names[0]} measured" + (", shifted" if shifted else ""))
    shutil.rmtree(work, ignore_errors=True)


def _sync_as_they_land(book: Path, R, L: Path, talk: list, stop, log=print, check: bool = False,
                       more: Path | None = None) -> None:
    """While the talk clips render on the XTXs: each finished shot (a one-piece clip, or a line whose pieces are all
    there, joined first) is measured by SyncNet on the iGPU at once, so nothing waits for it after the render; and
    body-checked like action and quiet clips (10-28 user: talk clips had no clip check) - a fault is a counted defect
    (a job problem) to remove at its cause, not a retake (lean: fewer defects, not more catching). With `more`
    (10-30 user): a shot under TALK_SYNC_BAR is taken again with a new seed, up to TALK_TAKES takes, and the best
    kept (_keep_best_talk); a line in pieces by its worst piece (11-02). E30 (11-08): a line in pieces is taken again
    from its first failing piece on, the passing pieces before it kept (E29: bad pieces are per take - Long Dark
    02m32s went 5.6/1.5 then 6.0/1.0, its whole-line retakes threw a good first piece away twice); the new first
    piece starts on the kept piece's last frame. TALK_TAKES still caps the takes per line; the kept line is the chain
    of pieces with the best worst piece (_keep_best_pieces)."""
    talk = [j for j in talk if not j.get("beat")]     # (a song's beat clip: driven by the drums, nobody sings)
    shots, takes = {}, {}               # takes: take name -> (shot, take number)
    trees = {}                          # a pieced line's renders: piece -> (position, the piece it starts from)
    for j in talk:
        shots.setdefault(j["name"].rsplit("_c", 1)[0] if len(j.get("chunk") or []) == 4 and j["chunk"][1] > 1
                         else j["name"], []).append(j)
    left = dict(shots)

    def measure(n: str, js: list) -> None:     # a take's clip, and each piece of a line in pieces
        _sync_offsets(book, L, [n] + ([j["name"] for j in js] if len(js) > 1 else []), log, quiet=True)

    def again(n: str, k: int) -> bool:  # take k + 1 of shot n, when take k missed the bar and takes are left
        js = sorted(shots[n], key=lambda j: (j.get("chunk") or [0])[0])
        tn = f"{n}_t{k + 1}"
        if any(j.get("chorus") for j in js):    # (a song's chorus: many mouths, one measured box; logged, not gated)
            log(f"{n}: chorus shot, lip sync {_talk_score(L, n, len(js)):.1f} on the lead's face (not gated)")
            return False
        if len(js) > 1:
            return again_pieces(n, k, js, tn)
        c = _talk_score(L, n if k == 1 else f"{n}_t{k}", len(js))
        if not more or k >= TALK_TAKES or c >= TALK_SYNC_BAR or \
                (k == 1 and (L / "out" / f"{n}.synced").exists()):
            return False
        nx = [dict(js[0], name=tn, seed=js[0]["seed"] + 7919 * k)]
        for x in nx:
            _queue_more(more, x)
        left[tn] = nx
        takes[tn] = (n, k + 1)
        log(f"{n}: lip sync {c:.1f} < {TALK_SYNC_BAR}: take {k + 1} (new seed, queued on the loaded model)")
        return True

    def again_pieces(n: str, k: int, js: list, tn: str) -> bool:
        tree = trees.setdefault(n, {j["name"]: (i, js[i - 1]["name"] if i else None) for i, j in enumerate(js)})
        nxt = _piece_retake(_piece_chains(tree, len(js)), lambda x: _talk_score(L, x))
        if not more or k >= TALK_TAKES or nxt is None or (k == 1 and (L / "out" / f"{n}.synced").exists()):
            return False
        path, f = nxt
        nx = []
        for j in js[f:]:                # the failing piece and every one after it, a new seed each (as a whole take)
            i = j["chunk"][0]
            x = dict(j, name=f"{tn}_c{i}", seed=j["seed"] + 7919 * k, line=tn)
            if i:                       # starts on the kept piece before it, or on this take's own (piece 0 keeps
                x["chain_from"] = path[i - 1] if i == f else nx[-1]["name"]  # its own start: the key or a chain pick)
            nx.append(x)
        for x in nx:
            for ext in (".mp4", ".sync.json", "_last.png", "_first.png"):   # (a name left by an earlier run)
                (L / "out" / f"{x['name']}{ext}").unlink(missing_ok=True)
            tree[x["name"]] = (x["chunk"][0], x.get("chain_from") if x["chunk"][0] else None)
            _queue_more(more, x)
        left[tn] = nx
        takes[tn] = (n, k + 1)
        log(f"{n}: lip sync {min(_talk_score(L, p_) for p_ in path):.1f} < {TALK_SYNC_BAR} (worst of {len(js)} "
            f"pieces; piece {f + 1} the first under): take {k + 1} of piece{'s' if f < len(js) - 1 else ''} "
            f"{', '.join(str(i + 1) for i in range(f, len(js)))} (new seed, from "
            f"{path[f - 1] if f else 'the start'}, queued on the loaded model)")
        return True
    try:
        while left and not stop.is_set():
            ready = [n for n, js in left.items() if all((L / "out" / f"{j['name']}.mp4").exists() for j in js)]
            if not ready:
                time.sleep(10)
                continue
            for n in ready:
                js = left.pop(n)
                if n in takes:          # a lip-sync retake landed: measured, then again or the best kept
                    s_, k = takes[n]
                    if len(shots[s_]) > 1:      # its new pieces only (a take of some pieces is not a line to join)
                        _sync_offsets(book, L, [j["name"] for j in js], log, quiet=True)
                        if not again(s_, k):
                            _keep_best_pieces(book, R, L, s_, sorted(shots[s_], key=lambda j: j["chunk"][0]),
                                              trees[s_], log)
                        continue
                    measure(n, js)
                    if not again(s_, k):
                        _keep_best_talk(L, s_, k, log, len(shots[s_]))
                    continue
                if len(shots[n]) > 1:
                    _stitch_talk(book, R, L, talk, log, only={n}, quiet=True)
                measure(n, shots[n])
                if (L / "out" / f"{n}.mp4").exists():
                    again(n, 1)
                c = L / "out" / f"{n}.mp4"
                if not check or not c.exists():
                    continue
                fa = _take_faults(c, shots[n][0].get("people")) + MF.new_thing_faults(c)
                (L / "out" / f"{n}.judged").write_text(json.dumps({"take1": fa}))
                if fa:                  # lean (10-28 user): counted as a defect to fix upstream, not re-rendered
                    _problem(book, log, f"{n}: talk clip defect {fa}")
    except Exception as e:                  # noqa: BLE001  (the render goes on; the pass after it catches up)
        log(f"lip sync as clips land stopped: {e!r}")


def _piece_shifts(sh: list) -> list:
    """Each piece's shift for the join: its own reading; a piece with no confident reading takes the nearest piece's
    that has one (the one before on a tie: the chain carries on from it), so its stretch is not moved apart from the
    rest on no evidence. All None when no piece read confidently (the join's own reading is used then)."""
    got = [i for i, x in enumerate(sh) if x is not None]
    return [x if x is not None or not got else sh[min(got, key=lambda g: (abs(g - i), g))] for i, x in enumerate(sh)]


def _stitch_talk(book: Path, R, L: Path, talk: list, log=print, only: set | None = None, quiet: bool = False,
                 jobs_file: str = "talk_stitch.json") -> None:
    """Join each pieced talk shot (10-28: the gate read the moment's OLD pieces - the new ones were on a copy - so no
    line was stitched all night, and yesterday's joins of other words were assembled). A join older than any of its
    pieces is dropped and made again; one made from tonight's pieces stays (lines are joined as their pieces land,
    _sync_as_they_land); a line that didn't come out is a problem, not a silent gap. `only`: these shots.
    E29 (11-08): each piece is measured first and joined shifted to its own voice (measured_shift; stitch_talk.py
    ramps between the pieces' shifts at each seam); a join made with other shifts (or before them) is made again."""
    pieces = {}
    for j in talk:
        if len(j.get("chunk") or []) == 4 and j["chunk"][1] > 1:
            pieces.setdefault(j["name"].rsplit("_c", 1)[0], []).append(j)
    names = sorted(n for n in pieces if only is None or n in only)
    for n in names:
        pieces[n].sort(key=lambda j: j["chunk"][0])
        _kept_pieces(L, n, len(pieces[n]))
    have = [j["name"] for n in names for j in pieces[n] if (L / "out" / f"{j['name']}.mp4").exists()]
    if have:
        _sync_offsets(book, L, have, log, quiet=True)
    shifts = {n: _piece_shifts([measured_shift(L / "out" / f"{j['name']}.mp4") for j in pieces[n]]) for n in names}
    todo = []
    for n in names:
        c = L / "out" / f"{n}.mp4"
        pm = [L / "out" / f"{j['name']}.mp4" for j in pieces[n]]
        newest = max((p_.stat().st_mtime for p_ in pm if p_.exists()), default=float("inf"))
        if c.exists() and c.stat().st_mtime >= newest and all(p_.exists() for p_ in pm) and \
                _join_shifts(c) == shifts[n]:
            continue
        c.unlink(missing_ok=True)
        c.with_suffix(".join.json").unlink(missing_ok=True)
        todo.append(n)
    if not todo:
        return
    lines = ",".join(sorted({pieces[n][0]["line"] for n in todo}))
    # 11-07: the pieces always go in their own list - a chained talk shot's pieces are queued late (--more, #148),
    # so they are in neither talk_jobs.json nor hold_jobs.json; reading those, the stitcher found no lines and the
    # shot's key was held as a still (4 talk shots in knight_forged_v3, 1 in Acts ch.3)
    (L / jobs_file).write_text(json.dumps([dict(j, sync_shift=sh) for n in todo for j, sh in zip(pieces[n], shifts[n])],
                                          indent=1))
    r = subprocess.run([str(R.LTX_PY), str(HERE / "ltx_runner" / "stitch_talk.py"), jobs_file, "out", lines],
                       cwd=str(L), capture_output=True, text=True)
    names = todo
    bad = [n for n in names if not (L / "out" / f"{n}.mp4").exists()]
    if r.returncode or bad:
        _problem(book, log, f"talk stitch: {len(bad)} of {len(names)} lines not joined ({', '.join(bad[:4])})"
                 f"{': ' + r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}")
    elif not quiet:
        log(f"talk stitch: {len(names)} lines joined")


def beat_times(wav: Path) -> list:
    """The onsets of a percussion track (s): each a sharp rise of its loudness (10 ms frames) over the half second
    before it, at least 0.15 s apart (a clap or stomp in a song's drums stem, 11-08)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    x = x[:len(x) // 80 * 80].reshape(-1, 80)
    env = np.sqrt((x ** 2).mean(1)) if len(x) else np.zeros(0)
    if len(env) < 60:
        return []
    flux = np.maximum(np.diff(env, prepend=env[0]), 0)
    thr = 3.0 * float(np.median(flux[flux > 0])) if (flux > 0).any() else 1.0
    out, last = [], -99
    for i in range(1, len(flux) - 1):
        if flux[i] >= thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and \
                env[i] > 1.5 * float(np.mean(env[max(0, i - 50):i] + 1e-9)) and i - last >= 15:
            out.append(round(i / 100, 3))
            last = i
    return out


def on_beat(impacts: list, beats: list, fps: int = FPS, tol: int = 2) -> tuple:
    """(impact frames within `tol` frames of a beat, all impact frames): how well a clip's hits follow the music."""
    bf = [b * fps for b in beats]
    hit = sum(1 for f in impacts if any(abs(f - b) <= tol for b in bf))
    return hit, len(impacts)


def _impacts_in_clip(mp4: Path, fps: int = FPS) -> list:
    """Frames where a fast motion stops dead (a hammer landing): the picture's own frame-to-frame change rises to a
    peak and falls by most of it within two frames."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf", "scale=96:54,format=gray", "-f", "rawvideo",
                          "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, 54, 96).astype(np.float32)
    if len(a) < 6:
        return []
    m = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
    base = float(np.median(m)) + 1e-3
    hits, last = [], -99
    for i in range(1, len(m) - 2):
        if m[i] >= m[i - 1] and m[i] > 2.5 * base and min(m[i + 1], m[i + 2]) < 0.4 * m[i] and i - last >= fps // 3:
            hits.append(i + 1)
            last = i
    return hits


# 10-31 user: "sound effects have silently dropped out of the flow" - 145 clips, 0 effects: the shots flow never
# planned them (only `bookcaster sfx` / make --level pictures did) and the mux said nothing. Now: planned with the
# director (its language model is up), generated after the LTX holds (MOSS on the music card), each spot on the words
# that tell it, an impact moved onto its clip's motion peak, mixed into the cut's sound (beds ducked under the voices)
SNAP_S = 1.0                            # an impact moves onto a motion peak at most this far from its words


def sfx_plan(book: Path, stem: str, log=print) -> None:
    """The chapter's sound effects planned (cached in work/sfx/<stem>/plan.json); needs the language model up."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate, bookcaster as BC, sfx as SX, video as V
    try:
        p = book / "work" / "sfx" / stem / "plan.json"
        if not (p.exists() and json.loads(p.read_text()).get("version") == SX.PLAN_VERSION) and \
                subprocess.run(["systemctl", "--user", "is-active", "-q", animate.STRATA_UNIT]).returncode:
            animate.igpu("strata", log)                 # (every passage cached: the director never started it)
        plan = SX.ensure_plan(book / "work" / "sfx" / stem, book / "work" / f"{stem}.timeline.json",
                              V.audio_seconds(book / "work" / f"{stem}.mp3"), BC.LLM_URL, BC.LLM_MODEL, log)
        log(f"sound effects: {len(plan['beds'])} bed(s), {len(plan['spots'])} spot(s) planned")
    except Exception as exc:                            # noqa: BLE001 - said loudly; the cut goes on without them
        _problem(book, log, f"sound effects not planned: {exc}")


def spot_times(book: Path, stem: str, spots: list, log=print) -> int:
    """Each spot moved from its line's start onto the first of its cue words (Whisper's word times); -> how many."""
    f = book / "chapters" / f"{stem}.txt"
    if not f.exists():
        return 0
    bw = [_norm(w) for w in _WORD.findall(f.read_text(encoding="utf-8"))]
    times = word_times(book, stem, log=log)
    n = 0
    for sp in spots:
        cue = [w for w in (_norm(x) for x in _WORD.findall(sp.get("words") or "")) if w]
        a, b = float(sp["t"]) - 0.5, float(sp.get("t_end") or sp["t"] + 10) + 0.5
        if not cue or len(times) != len(bw):
            continue
        for i in range(len(bw) - len(cue) + 1):
            if times[i] is not None and a <= times[i] <= b and bw[i:i + len(cue)] == cue:
                sp["t"], n = round(float(times[i]), 2), n + 1
                break
    return n


def snap_impacts(spots: list, spans: list, log=print) -> int:
    """An impact sound (a slam, a knock, a clang) inside an action or quiet shot moves onto that clip's motion peak
    when one is within SNAP_S of it; -> how many moved. spans: [(t_start, t_end, clip, kind)] in chapter seconds."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import sfx as SX
    peaks, n = {}, 0
    for sp in spots:
        if not SX.IMPACT.search(sp.get("sound") or ""):
            continue
        t = float(sp["t"])
        hit = next(((a, c) for a, b, c, k in spans if a <= t < b and k != "talk" and c and Path(c).exists()), None)
        if not hit:
            continue
        a, c = hit
        if c not in peaks:
            peaks[c] = [a + f_ / FPS for f_ in _impacts_in_clip(Path(c))]
        near = [p_ for p_ in peaks[c] if abs(p_ - t) <= SNAP_S]
        if near:
            sp["t"], n = round(min(near, key=lambda p_: abs(p_ - t)), 2), n + 1
    return n


def effects_mix(book: Path, stem: str, mix: Path, spans: list, log=print, pauses: list | None = None) -> Path:
    """The cut's sound: the chapter mix with its planned effects (cached by what goes in); the plain mix when there
    are none (said so)."""
    import fcntl
    import hashlib
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import sfx as SX
    work = book / "work" / "sfx" / stem
    p = work / "plan.json"
    if not p.exists():
        _problem(book, log, "no sound effects: none were planned (the director's step plans them)")
        return mix
    plan = json.loads(p.read_text())
    try:
        with open("/tmp/gpu-65.lock", "w") as lk:      # MOSS runs on the music card, the LTX B card
            fcntl.flock(lk, fcntl.LOCK_EX)
            SX.generate(plan, work, log)
    except Exception as exc:                            # noqa: BLE001
        _problem(book, log, f"no sound effects: {exc}")
        return mix
    on_words = spot_times(book, stem, plan["spots"], log)
    if pauses:                                          # (the video's paused times: chain_pauses)
        for sp in plan["spots"]:
            for k_ in ("t", "t_end"):
                if sp.get(k_) is not None:
                    sp[k_] = round(pause_map(float(sp[k_]), pauses), 3)
        for bd in plan["beds"]:
            bd["t0"], bd["t1"] = pause_map(float(bd["t0"]), pauses), pause_map(float(bd["t1"]), pauses)
    snapped = snap_impacts(plan["spots"], spans, log)
    base = mix.with_name(mix.stem + ".nosfx" + mix.suffix)      # (`bookcaster sfx` mixed its own in: not twice)
    base = base if base.exists() else mix
    voice = voice_v(book, stem, pauses or [])
    bs = base.stat()
    k = hashlib.sha1(json.dumps([plan, str(base), bs.st_size, bs.st_mtime_ns], sort_keys=True).encode()).hexdigest()[:12]
    out = shot_dir(book, stem) / "audio" / f"fx_{k}.mp3"
    if not out.exists():
        SX.mix(base, voice, plan, out)
    log(f"sound effects: {len(plan['beds'])} bed(s), {len(plan['spots'])} spot(s) ({on_words} on their words, "
        f"{snapped} on the picture's impact)")
    return out


# ---- the narration gap (11-05, loop P48/audio_gap_proposal.md): an action chain plays n x 97 frames, longer than its
# slot; the VIDEO's narration pauses at a sentence break while the chain plays on, never inside a spoken line, and a
# chain is never cut to fit (11-05 user: "you don't cut to fit.. you wait at the end of the line"). One piecewise map
# moves every time after the break (apply_pace's form); the audiobook's own mp3 and timeline are never touched.
# Music: the score's cues are laid again on the paused voice, so the score runs on under the pause (ducking stops
# there); a cue holding a pause is not recomposed yet (it is cut to its file's length, fading inside it). Sound
# effects: their times through the same map.
def pause_point(a: float, b: float, sents: list, quotes: list, end: float) -> float:
    """Where the narration waits for a chain over the slot a-b (track s): the sentence break in the slot nearest its
    end, outside every spoken line; else the first sentence break after the spoken line (or the sentence) running
    at the slot's end has ended, however far; else the stretch's end."""
    def inside(t):
        return any(a_ + 0.05 < t < b_ - 0.05 for a_, b_ in quotes)
    ok = [c for c in sents if a + 0.5 <= c <= b + 1e-6 and not inside(c)]
    if ok:
        return min(ok, key=lambda c: abs(c - b))
    blk = max([b_ for a_, b_ in quotes if a_ + 0.05 < b < b_ - 0.05] or [b])
    after = [c for c in sents if c >= blk - 0.05 and c > b and not inside(c)]
    return min(after) if after else end


def chain_pauses(book: Path, stem: str, es: list, by: dict, log=print) -> list:
    """[{"t": the narration's break (track s), "t_pic": the chain slot's end, "g": the pause, "shot": id}] for every
    chain longer than its slot (its replaced shots' time). The chain plays its full length from its slot's start;
    every moment after the slot keeps its shot, its picture moved on by g. The narration waits g at the break: in the
    slot, or - the slot ends inside a spoken line or a sentence - after that line or sentence ends (then the moments
    between the slot's end and the break show g after their words, never a talk moment: the break comes before
    one)."""
    span = _spans(es)
    todo = [(i, e, s) for i, e in enumerate(es) for s in by.get(e["id"]) or [] if s.get("chain")]
    if not todo:
        return []
    voices = book / "work" / f"{stem}.mp3"
    pts = cut_points(book, stem, voices)
    tl = load_timeline(book, stem)
    quotes = [(float(x["t"]), float(y["t"])) for x, y in zip(tl, tl[1:] + [{"t": float(tl[-1]["t"]) + 0.4 * len(tl[-1]["text"].split())}])
              if x.get("kind") == "quote" and x.get("speaker") not in (None, "", "narrator")]
    end = float(es[-1]["t"]) + float(span[es[-1]["id"]])
    out = []
    for i, e, s in todo:
        a, d = float(e["t"]), float(span[e["id"]])
        b, T = a + d, chain_frames(len(s["chain"]["lines"])) / FPS
        g = T - d
        if g < 1.0 / FPS:
            continue
        p = pause_point(a, b, pts[0], quotes, end)
        for x in es[i + 1:]:
            if float(x["t"]) >= p - 1e-6:
                break
            if any(z.get("kind") == "talk" for z in by.get(x["id"]) or []):
                p = float(x["t"])       # (a talk moment's start: a line's start, so never inside one)
                break
        out.append({"t": round(p, 3), "t_pic": round(b, 3), "g": round(g, 3), "shot": s["id"]})
        log(f"{s['id']}: the narration pauses {g:.2f} s at {p:.2f} s (slot {a:.2f}-{b:.2f} s, chain "
            f"{chain_frames(len(s['chain']['lines']))} frames)")
    return out


def pause_map(t: float, pauses: list, key: str = "t") -> float:
    """A track second -> the paused video's second: the narration's (key "t", the break) or a picture's ("t_pic", the
    chain slot's end); a time at the break moves with what comes after it."""
    return t + sum(p["g"] for p in pauses or [] if t >= float(p.get(key, p["t"])) - 1e-6)


def apply_pauses(es: list, by: dict, pauses: list) -> None:
    """In place: each chain's moment and shot as long as its clip; every moment after it moved on by its pause
    (picture times). Nothing is dropped."""
    if not pauses:
        return
    of = {p["shot"]: p for p in pauses}
    for e in es:
        for s in by.get(e["id"]) or []:
            if s["id"] in of:
                s["dur"] = round(float(s["dur"]) + of[s["id"]]["g"], 4)
                e["dur"] = round(float(e.get("dur") or 0) + of[s["id"]]["g"], 4)
        e["t"] = round(pause_map(float(e["t"]), pauses, "t_pic"), 4)


def _with_silence(src: Path, pauses: list, out: Path) -> Path:
    """`src` with g seconds of silence at each break (PCM, sample-exact; the channels and rate kept)."""
    if out.exists():
        return out
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                         "stream=sample_rate,channels", "-of", "json", str(src)], capture_output=True, text=True).stdout
    st = json.loads(pr)["streams"][0]
    sr, ch = int(st["sample_rate"]), int(st["channels"])
    ps = sorted(pauses, key=lambda p: p["t"])
    n = len(ps) + 1
    fl = [f"[0:a]asplit={n}" + "".join(f"[a{i}]" for i in range(n))]
    edges = [0.0] + [p["t"] for p in ps]
    parts = []
    for i in range(n):
        lo = edges[i]
        hi = f":end={edges[i + 1]:.6f}" if i + 1 < n else ""
        fl.append(f"[a{i}]atrim=start={lo:.6f}{hi},asetpts=PTS-STARTPTS[s{i}]")
        parts.append(f"[s{i}]")
        if i + 1 < n:
            fl.append(f"anullsrc=r={sr}:cl={'mono' if ch == 1 else 'stereo'},atrim=duration={ps[i]['g']:.6f}[z{i}]")
            parts.append(f"[z{i}]")
    fl.append("".join(parts) + f"concat=n={len(parts)}:v=0:a=1[out]")
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", ";".join(fl), "-map", "[out]",
                    "-ar", str(sr), "-c:a", "pcm_s16le", str(tmp)], check=True)
    os.replace(tmp, out)
    return out


def voice_v(book: Path, stem: str, pauses: list) -> Path:
    """The narration with the chains' pauses in it (the video's; the audiobook's mp3 stays as it is)."""
    voice = book / "work" / f"{stem}.mp3"
    if not pauses:
        return voice
    vs = voice.stat()
    d = shot_dir(book, stem) / "audio"
    d.mkdir(parents=True, exist_ok=True)
    return _with_silence(voice, pauses, d / f"voice_v_{MF._h(json.dumps([pauses, vs.st_size, vs.st_mtime_ns]))}.wav")


def video_mix(book: Path, stem: str, mix: Path, pauses: list, log=print) -> Path:
    """The video's mix: `mix` itself with no pause; else the score's cues laid again under the paused voice (the
    music runs on through each pause), or - no cues to lay again - the mix with the silence in it, music too (said)."""
    if not pauses:
        return mix
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import score as SC, bookcaster as BC
    vv = voice_v(book, stem, pauses)
    ms = mix.stat() if mix.exists() else None
    out = shot_dir(book, stem) / "audio" / f"mix_v_{MF._h(json.dumps([pauses, str(vv), ms and ms.st_mtime_ns]))}.mp3"
    if out.exists():
        return out
    sw = book / "work" / "score" / stem
    cues = json.loads((sw / "plan.json").read_text()) if (sw / "plan.json").exists() else []
    files = [sw / f"cue{n:02d}.wav" for n in range(1, len(cues) + 1)]
    if cues and all(f.exists() for f in files) and not BC.has_nomusic(book, stem):
        cv = []
        for c, f in zip(cues, files):
            t0, t1 = pause_map(float(c["t0"]), pauses), pause_map(float(c["t1"]), pauses)
            t1 = min(t1, t0 + max(1.0, SC.audio_seconds(f) - 3.0))      # (fading inside the cue's own length)
            cv.append(dict(c, t0=t0, t1=t1, file=str(f)))
        SC.mix(vv, cv, out)
        log(f"video mix: the score's {len(cv)} cue(s) laid again under the narration with "
            f"{len(pauses)} pause(s) ({sum(p['g'] for p in pauses):.1f} s)")
    else:
        base = mix.with_name(mix.stem + ".nosfx" + mix.suffix)
        base = base if base.exists() else mix
        w = _with_silence(base, pauses, out.with_suffix(".wav"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(w), "-c:a", "libmp3lame", "-b:a", "192k", str(out)],
                       check=True)
        log(f"video mix: no score cues to lay again: the mix paused {len(pauses)} time(s), its music too")
    return out


def assemble(book: Path, stem: str, es: list, shots_by: dict, mix: Path, out: Path, log=print,
             pauses: list | None = None) -> Path:
    """The shots in time order: each moment's whole frames (counted from the stretch's start, so the picture never
    drifts from the voice) split over its shots by their lengths; a missing clip = its key held."""
    sd = shot_dir(book, stem)
    L = sd / "ltx"
    t0 = float(es[0]["t"])
    span = _spans(es)
    edge = [round((float(e["t"]) - t0) * FPS) for e in es] + [round((float(es[-1]["t"]) + span[es[-1]["id"]] - t0) * FPS)]
    segs, hits, f_at, spans = [], [], 0, []
    # a shot with neither clip nor key holds the key of the nearest shot of the same place that has one (the one
    # before it first): never black (11-16: eight shots of two people in one bunk had no key, 30 s of black)
    order = [(e, s) for e in es for s in (shots_by.get(e["id"]) or [])]
    key_of = {s["id"]: sd / e["id"] / s["id"] / "key.png" for e, s in order}
    stand_in = {}
    for j, (e, s) in enumerate(order):
        if (L / "out" / f"{s['id']}.mp4").exists() or key_of[s["id"]].exists():
            continue
        near = sorted((k for k in range(len(order)) if k != j and order[k][0].get("where") == e.get("where")
                       and key_of[order[k][1]["id"]].exists()), key=lambda k: (abs(k - j), k > j))
        if not near:                   # (no keyed shot of that place at all: the nearest of any place, 11-17)
            near = sorted((k for k in range(len(order)) if k != j and key_of[order[k][1]["id"]].exists()),
                          key=lambda k: (abs(k - j), k > j))
        if near:
            stand_in[s["id"]] = key_of[order[near[0]][1]["id"]]
    for i, e in enumerate(es):
        n_all = max(edge[i + 1] - edge[i], 1)
        shots = shots_by.get(e["id"]) or []
        tot = sum(s["dur"] for s in shots) or 1.0
        cum, prev_end = 0.0, 0
        for s in shots:
            cum += s["dur"]
            end = round(n_all * cum / tot)
            nf = max(end - prev_end, 1)
            prev_end = end
            c = L / "out" / f"{s['id']}.mp4"
            key = sd / e["id"] / s["id"] / "key.png"
            if not key.exists() and s["id"] in stand_in:
                key = stand_in[s["id"]]
            sg = L / f"seg_{s['id']}.mp4"
            spans.append((t0 + f_at / FPS, t0 + (f_at + nf) / FPS, str(c) if c.exists() else "", s.get("kind")))
            if c.exists():
                src, vf = ["-i", str(c)], "tpad=stop_mode=clone:stop_duration=120"
                # a talk clip: its silent lead-in dropped (talk_pre), and SyncNet's shift (10-28 user: "version 3
                # is definitely an improvement") trims a little more (lips late) or less (lips early) of it
                st_ = talk_pre(c) + sync_shift(c) if s.get("kind") == "talk" else 0
                if s.get("beat") and s.get("kind") != "talk":   # (a song's beat clip: its silent lead-in too)
                    st_ = talk_pre(c)
                if st_ > 0:
                    src = ["-ss", f"{st_ / FPS:.4f}", "-i", str(c)]
                elif st_ < 0:           # (a clip from before the lead-in, lips early: its first frame held)
                    vf = f"tpad=start_mode=clone:start_duration={-st_ / FPS:.4f}," + vf
            else:
                log(f"!!! {s['id']}: no clip: " + (f"{key.parent.name}'s key held" if s["id"] in stand_in else
                                                    "its key held" if key.exists() else "black"))
                src = ["-loop", "1", "-i", str(key)] if key.exists() else \
                    ["-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r=24"]
                vf = f"scale={W}:{H}"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-vf", vf + ",format=yuv420p", "-frames:v", str(nf),
                            "-an", "-c:v", "libopenh264", "-b:v", "6M", "-r", str(FPS), str(sg)], check=True)
            segs.append(sg)
            f_at += nf
    lst = L / "segs.txt"
    lst.write_text("".join(f"file '{sg}'\n" for sg in segs))
    vid = L / "video_only.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vid)],
                   check=True)
    got = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", str(vid)], capture_output=True, text=True).stdout or 0)
    if got != edge[-1]:
        log(f"!!! picture is {got} frames, the timeline {edge[-1]}: out of sync by {(got - edge[-1]) / FPS:+.2f} s")
    song = song_of(book)
    if song:                            # a music video: the picture on the song's own (lossless) recording, nothing added
        return song_mux(Path(song["audio"]), vid, t0, edge[-1] / FPS, out, len(segs), log,
                        kept=Path(book) / "work" / "final" / f"{stem}.mp3")
    fx = effects_mix(book, stem, mix, spans, log, pauses)
    return MF.mux(book, stem, vid, t0, edge[-1] / FPS, fx, out, hits, len(segs), log, planned=fx == mix)


def song_mux(audio: Path, vid: Path, t0: float, dur: float, out: Path, n: int, log=print,
             kept: Path | None = None) -> Path:
    """The cut on the song's own recording from t0, untouched (no limiter, no mix), swapped in whole. A recording
    that is gone from where it was given (12-24: an upload folder was cleared, and a two-hour render failed at its
    last step) gives way to `kept`, the book's own copy of the whole song (work/final, 320k mp3; never work/<stem>.mp3, the vocal stem)."""
    if not Path(audio).exists() and kept and Path(kept).exists():
        log(f"!!! the song's recording is gone ({audio}): the cut is on the book's own copy ({Path(kept).name})")
        audio = Path(kept)
    tmp = Path(out).with_name(f".{Path(out).stem}.{os.getpid()}{Path(out).suffix}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i",
                    str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-shortest", str(tmp)], check=True)
    os.replace(tmp, out)
    log(f"assembled {n} clips on the song ({audio.name}) -> {out}")
    return out


def out_path(book: Path, stem: str, t0: float, t1: float) -> Path:
    p = MF.out_path(book, stem, t0, t1)
    return p.with_name(p.name.replace("_mannequin", "_shots"))


def _step(book: Path, text: str) -> None:
    """The job's status line follows the flow's steps (10-27: it said "character LoRAs" through the whole render)."""
    if NO_STATUS:
        return
    try:
        sys.path.insert(0, str(HERE.parent))
        from tts_reader import bookcaster as BC
        BC._set_status(book, step=f"shots: {text}")
    except Exception:                                   # noqa: BLE001 - a status line never stops the job
        pass


def run(book: Path, stem: str, t0: float, t1: float, hero: Path | None, mix: Path, log=print,
        until: str | None = None, render: tuple | None = None,
        review: str | None = None) -> Path:
    """The whole stretch: shots (director) -> keys (both cards) -> pick (+3 seeds where none passed) -> [until=keys:
    the review sheet] -> LTX (pipelined) -> takes judged -> the takes sheet -> assembled. review: off | agent | user
    (each action chain line's pick waits on a review card, REVIEW_TIMEOUT). until="plan": the director's shots saved as
    the plan and nothing drawn -> the plan's file."""
    global REVIEW
    if review:
        if review not in ("off", "agent", "user"):
            raise ValueError(f"review {review!r}: off, agent or user")
        REVIEW = review
    es = MF.entries(book, stem, t0, t1)
    # --render a:b: the director plans the whole stretch (cached), only this window is drawn, rendered, assembled
    # (10-27 user: "shorten the clip to only a minute for now to increase the learning cycles")
    op = out_path(book, stem, *(render or (t0, t1)))
    # 10-24 user: "you should have gone right back to rendering" - a render that was stopped resumes on the plan it
    # had (shots + keys), nothing planned, drawn or checked again; the plan is dropped once the cut is assembled
    fz = shot_dir(book, stem) / f"plan_{op.stem}.json"
    sig = _plan_sig(book, stem)
    if until != "keys" and fz.exists() and json.loads(fz.read_text()).get("_sig") != sig:   # (no sig: older code)
        log(f"the saved plan is from other looks or LoRAs: planning again")
        fz.unlink()
    if until == "plan" and fz.exists():       # the plan alone is asked for (the 3D flow keys it in the engine)
        log(f"the saved plan is current: {fz}")
        return fz
    if until != "keys" and fz.exists():
        by = json.loads(fz.read_text())
        by.pop("_sig", None)
        es = by.pop("_es", None) or es
        pauses = by.pop("_pauses", None) or []
        shots = [s for e in es for s in by.get(e["id"], [])]
        log(f"resuming the stopped render on its saved plan ({len(shots)} shots; delete {fz} to plan again)")
        return _render(book, stem, es, by, shots, mix, op, fz, log, pauses)
    # the rooms as their pictures have them (10-29), first: their vision checks need the language model down (it is,
    # after the LoRAs), so the cover, wardrobe and director then start it once (11-06: two cold starts, ~40 s each)
    lays = room_layouts(book, stem, log)
    es = covered(book, stem, t0, t1, log)   # narrated stretches without a moment get theirs
    _step(book, "wardrobe and the director")
    wardrobe(book, stem, log)
    loras = loras_beside(book, stem, log, es)                 # the cast's LoRAs on both cards while the director runs
    es, by, _ = direct(book, stem, es, log, keep_llm=True, layouts=lays, end=t1)   # the director's shots are the moments
    song = song_of(book)
    if not song:                                              # (a song is its own whole sound: no effects)
        sfx_plan(book, stem, log)                             # (its language model is still up)
    sheets = place_sheets(book, stem, es, by, log, keep_llm=True)   # then one set sheet per place it used
    es = apply_chains(es, by, log)                            # (after the sheets: they see the director's own shots)
    from tts_reader import animate
    shots = [s for e in es for s in by.get(e["id"], [])]
    _migrate_ids(shot_dir(book, stem), shots, log)
    R_ = RG.Book(book)
    for s in shots:                     # each place's ONE room: the book's description, else its set sheet's (10-27
        sh = sheets.get(s["id"].rsplit("_s", 1)[0]) or {}        # audit: keys used the set sheet, the hero the book's)
        s.update(room=R_.place_look(s.get("place")) or sh.get("room", ""), fixtures=sh.get("fixtures") or [],
                 scene=sh.get("scene", ""),
                 crowd=(sh.get("crowd") or "") if s.get("framing") != "close" else "",   # the set sheet's crowd only
                 crowd_behind=bool(sh.get("crowd")))
    describe_places(book, stem, es, shots, log)     # an undescribed place gets its set sheet's room in the book
    subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)   # (11-06: after it, not
    # before: a place to describe restarted the model place_sheets had just stopped)
    if render:
        keep = {e["id"] for e in es if render[0] - 1e-6 <= float(e["t"]) < render[1]}
        es = [e for e in es if e["id"] in keep]
        by = {k: v for k, v in by.items() if k in keep}
        shots = [s for s in shots if s["id"].rsplit("_s", 1)[0] in keep]
        log(f"rendering {render[0]:.1f}-{render[1]:.1f} s only: {len(shots)} shots of the directed stretch")
        if not shots:
            raise RuntimeError(f"the render window {render[0]:g}-{render[1]:g} s has no shots of the directed stretch")
    # the narration's gaps for the chains (none: nothing moves); a song never waits: a chain plays to its slot's end
    pauses = chain_pauses(book, stem, es, by, log) if not song else []
    if pauses:                                           # (before the keys, so the plan saved has them)
        apply_pauses(es, by, pauses)
        shots = [s for e in es for s in by.get(e["id"], [])]
    if until == "plan":                       # the shots as directed, and the LoRAs they are keyed with; no key drawn
        log(f"{len(es)} moments -> {len(shots)} shots (the plan only)")
        if loras:
            loras()
        _save_plan(fz, _plan_sig(book, stem), es, pauses, shots)
        return fz
    _step(book, f"keyframes ({len(shots)} shots)")
    log(f"{len(es)} moments -> {len(shots)} shots ({sum(s['kind'] == 'action' for s in shots)} action, "
        f"{sum(s['kind'] == 'quiet' for s in shots)} quiet, {sum(s['kind'] == 'talk' for s in shots)} talk)")
    later = {s["id"] for s in quiet_later(shots)} if until != "keys" else set()    # (drawn in _render, E24)
    # 11-08 user: the keys start as the LoRAs land - a shot's once its people's LoRAs are built, on the iGPU at once
    # and on each card as it has no more to train (keys_judged's gate)
    for s in keys_judged(book, stem, [s for s in shots if s["id"] not in later], log, gate=loras):
        log(f"!!! {s['id']}: no clean picture in {len(ALL_SEEDS)} seeds")
    if loras:
        loras()                                               # a person's missing LoRA stops the job, as before
        sig = _plan_sig(book, stem)                           # (the saved plan is of the LoRAs it was keyed with)
    ks = sheet(book, stem, shots, op.with_name(op.stem + "_keys.jpg"))
    log(f"key sheet: {ks}")
    if until == "keys":
        return ks
    _save_plan(fz, sig, es, pauses, shots)
    return _render(book, stem, es, by, shots, mix, op, fz, log, pauses)


def shot_rows(es: list, by: dict) -> list:
    """A plan's shots as lines to read: start, length, kind, framing, who, and what is seen."""
    out = []
    for e in es:
        for s_ in by.get(e["id"], []):
            t_ = float(s_.get("t", e.get("t", 0.0)))
            out.append(f"{int(t_ // 60)}:{t_ % 60:04.1f}  {float(s_.get('dur', 0)):.1f}s  {s_.get('kind', ''):6} "
                       f"{str(s_.get('framing') or ''):7} [{', '.join(s_.get('who') or [])}]  "
                       f"{' '.join(str(s_.get('picture') or s_.get('action') or s_.get('line') or '').split())}")
    return out


def plan_beside(book: Path, stem: str, t0: float, t1: float, log=print) -> Path:
    """The director's shots for a stretch made BESIDE the book's plan, the way the settings of this run say
    (SHOTS_AS: the folder's name; SCENE_PLAN, WHOLE_SCENE, DIRECT_EFFORT), from the same moments, scenes and room
    layouts as the book's own plan: -> a text file of both shot lists, the book's and this one's. Nothing of the
    book's plan is written: no wardrobe, LoRA, sheet, description or key."""
    if not SHOTS_AS:
        raise RuntimeError("plan_beside needs BOOKCASTER_SHOTS_AS: it never writes into the book's own shots")
    sd, own = shot_dir(book, stem), MF.paths(book, stem)[0] / "shots"
    sd.mkdir(parents=True, exist_ok=True)
    if not (sd / "scenes").exists() and (own / "scenes").exists():      # the same scenes and layouts, not asked again
        shutil.copytree(own / "scenes", sd / "scenes")
    es = MF.entries(book, stem, t0, t1)             # the moments as they stand (none added to the book's list)
    lays = room_layouts(book, stem, log)
    t_ = time.time()
    es2, by2, _ = direct(book, stem, es, log, keep_llm=True, layouts=lays, end=t1)
    took = time.time() - t_
    mine = shot_rows(es2, by2)
    theirs = []
    for fz in sorted(own.glob("plan_*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        j = json.loads(fz.read_text())
        es1 = [e for e in j.get("_es") or [] if t0 - 1e-6 <= float(e.get("t", -1)) < t1]
        if es1:
            theirs = shot_rows(es1, j)
            break
    out = sd / f"beside_{int(t0)}-{int(t1)}.txt"
    out.write_text(f"THE BOOK'S PLAN ({len(theirs)} shots)\n" + "\n".join(theirs) +
                   f"\n\nAS '{SHOTS_AS}' ({len(mine)} shots; scene plan {'on' if SCENE_PLAN else 'off'}, whole scene "
                   f"{'kept' if WHOLE_SCENE else 'trimmed'}, thinking {DIRECT_EFFORT or 'off'}; directed in "
                   f"{took:.0f} s)\n" + "\n".join(mine) + "\n")
    log(f"beside the book's {len(theirs)} shots: {len(mine)} as '{SHOTS_AS}' in {took:.0f} s -> {out}")
    return out


def _save_plan(fz: Path, sig, es: list, pauses, shots: list) -> None:
    """The plan a stopped render resumes on, and the one the 3D flow keys in the engine: {moment id: its shots}."""
    mom = lambda s_: s_["id"].rsplit("_s", 1)[0]  # noqa: E731
    fz.write_text(json.dumps({"_sig": sig, "_es": es, **({"_pauses": pauses} if pauses else {}),
                              **{mom(s_): [x for x in shots if mom(x) == mom(s_)] for s_ in shots}}))


def loras_beside(book: Path, stem: str, log=print, es: list | None = None):
    """The chapter cast's missing LoRAs train on both XTX cards WHILE the director plans (11-06 user: both cards sat
    idle ~30 min under the director, after ~40 min of LoRAs before it): the language model goes up first (it needs
    ~96 GB free to start, so never after the builds), then the builds, each judging on its own card (charlora: the
    iGPU is the language model's). The one in the most of the stretch's moments (es) trains first (11-08 user: "the
    LoRA's in the most shots are made first"; the director's shots are not made yet, its moments are what they are
    cut from). -> a _Loras (the keys drawn as each lands); None when none is to do."""
    import flow3d
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate, video as V
    cast = set(V.looks(json.loads((book / "work" / "video" / stem / "plan.json").read_text()))[0])
    a_ = min((float(e["t"]) for e in es or []), default=0.0)
    b_ = max((float(e["t"]) + float(e.get("dur") or 0) for e in es or []), default=float("inf"))
    put_ = {RG.Book(book).person(n) or n for n in put_people(book, a_, b_)}
    todo = flow3d.lora_todo(book, cast | put_)
    if not todo:
        return None
    # (ranked over the whole cast: with only the LoRAs still to do ranked, a stretch whose people all had theirs
    # looked like one that names nobody, and the two who are in none of it were trained, 12-03)
    rank = lora_rank(book, stem, es or [], set(todo) | cast | put_)
    todo, later = stretch_todo(todo, rank)
    # (put into the stretch by hand: in it, whatever its moments say - added after the stretch's own choice, so they
    # never put anyone else off: ranked first, they left a shepherd the moments do not name for "later", 12-01)
    for n in put_ & set(flow3d.lora_todo(book, cast | put_)):
        if n in later:
            later.remove(n)
        todo.setdefault(n, flow3d.lora_todo(book, cast | put_)[n])
        rank[n] = max(rank.get(n, 0), 1)
    if later:
        log(f"LoRAs: {len(later)} of the chapter's cast are in none of this stretch's moments or lines and wait for "
            f"a stretch they are in: {later}")
    if not todo:                                # (everyone in the stretch has theirs)
        return None
    animate.igpu("strata", log)
    return _Loras(book, RG.Book(book), {n: w for n, w in todo.items() if w != flow3d.FAILED_BEFORE}, rank,
                  lambda landed: flow3d.ensure_loras(book, log, only=set(todo), rank=rank, landed=landed), log)


def put_people(book: Path, a: float = 0.0, b: float = float("inf")) -> set:
    """Who the book's own staging (put.json "put", `bookcaster put`) sets into the stretch a..b (seconds): someone the
    director's plan never names is in it all the same (12-01: an angel put by hand into one shot had no LoRA, the
    chapter's cast being the planner's, so it was never staged)."""
    p = Path(book) / "put.json"
    try:
        rows = json.loads(p.read_text()).get("put") or [] if p.exists() else []
    except (OSError, ValueError):
        rows = []
    return {str(r["who"]) for r in rows if r.get("who")
            and (r.get("from") is None or float(r["from"]) < b) and (r.get("to") is None or float(r["to"]) >= a)}


def stretch_todo(todo: dict, rank: dict) -> tuple:
    """The LoRAs to build for this stretch: those of the people in its moments or lines (11-25: five shots of two
    people waited on the builds of a chapter's cast of nineteen). When the moments name nobody at all (rank all
    zero) nothing can be told apart and everyone's is built, as before. -> (to build now, the names left for later)"""
    if not any(rank.values()):                  # (the stretch names nobody of the whole cast)
        return todo, []
    return {n: w for n, w in todo.items() if rank.get(n)}, sorted(n for n in todo if not rank.get(n))


def lora_rank(book: Path, stem: str, es: list, names) -> dict:
    """{name: the stretch's moments they are in + its lines they speak}: how many shots they will be in, before the
    director has made any (11-08, on the saved plans: the two together put the knight's, the Long Dark's and the
    Speckled Band's casts in their shot order but for one neighbouring pair; the moments alone missed Sherlock's,
    whose moments name nobody, and the lines alone put Hulda before Edric)."""
    R_ = RG.Book(book)
    a = min((float(e["t"]) for e in es), default=0.0)
    b = max((float(e["t"]) + float(e.get("dur") or 0) for e in es), default=float("inf"))
    tl = [x for x in load_timeline(book, stem) if x.get("kind") == "quote" and a <= float(x.get("t") or 0) < b] \
        if (book / "work" / f"{stem}.timeline.json").exists() else []
    # (and the scenes of the stretch that list them, when the breakdown is made: in a song only the singer has
    # lines, and one the scene has on stage all through, in none of the planner's moments, got no LoRA and so no
    # figure: every shot they were placed in was staged without them, 11-26)
    try:
        scenes = json.loads((shot_dir(book, stem) / "scenes" / "breakdown.json").read_text()).get("scenes") or []
    except (OSError, ValueError):
        scenes = []
    here = [sc for sc in scenes if isinstance(sc, dict) and es
            and float(sc.get("start") or 0) < b and float(sc.get("end") or 0) > a]
    return {n: sum(any(n == w or R_.same(n, w) for w in (e.get("who") or [])) for e in es)
            + sum(n == x.get("speaker") or R_.same(n, x.get("speaker")) for x in tl)
            + sum(any(n == w or R_.same(n, w) for w in (sc.get("who") or [])) for sc in here) for n in names}


class _Loras:
    """The LoRA builds beside the director (loras_beside), as the keys see them (11-08 user: "have the iGPU get to
    work on keyframes as soon as Strata/Director is done ... whenever the first XTX card is done with LoRA, kick that
    one off on key frames too"): who has landed and built, and which cards have no more to train. wait() (or a
    call): every build, raising on a person's missing LoRA as before."""

    def __init__(self, book, R_, todo: dict, rank: dict, build, log=print):
        self.book, self.R, self.log = book, R_, log
        self.todo = sorted(todo, key=lambda n: (-rank.get(n, 0), n))      # (ensure_loras' order)
        self.cond, self.ok, self.free, self.res = threading.Condition(), {}, [], {}
        if self.todo:
            log("LoRAs, the most moments first: " + ", ".join(f"{n} ({rank.get(n, 0)})" for n in self.todo))
        self.th = threading.Thread(target=self._build, args=(build,), daemon=True)
        self.th.start()

    def _build(self, build):
        try:
            self.res["left"] = build(self._landed)
        except Exception as exc:                        # noqa: BLE001 - raised in wait(), on the job's thread
            self.res["error"] = exc
        with self.cond:
            self.res["done"] = True
            self.cond.notify_all()

    def _landed(self, name=None, ok=None, card=None):
        with self.cond:
            if name is not None:
                self.ok[name] = ok
            if card is not None and card not in self.free:
                self.free.append(card)
            self.cond.notify_all()

    def done(self) -> bool:
        return bool(self.res.get("done"))

    def ready(self, s: dict):
        """True: everyone in the shot whose LoRA was to train has it (or is not a person: drawn as before without
        it); None: a person whose build failed (the key is never drawn; wait() says so, as it always has);
        False: still training."""
        import flow3d as F3
        for n in self.todo:
            if not any(n == w or self.R.same(n, w) for w in s.get("who") or []):
                continue
            if n not in self.ok:
                if not self.done():
                    return False
                self.ok[n] = n not in F3.lora_todo(self.book, [n])     # (the builds ended without a word on it)
            if not self.ok[n] and F3._is_person(self.book, n):
                return None
        return True

    def wait(self):
        if self.th.is_alive():
            self.log("waiting for the character LoRAs")
        self.th.join()
        if "error" in self.res:
            raise self.res["error"]
        if self.res["left"]:
            raise RuntimeError(f"no LoRA for {self.res['left']} (see work/video/charlora_build_*.log)")

    __call__ = wait


def _plan_sig(book: Path, stem: str) -> str:
    """What a saved plan's shots and keys were made from: this chapter's cast's looks and LoRA builds (10-25: a resume
    after `look --swap` would have rendered the old keys), the timeline and the mix (10-27 audit: a stopped render
    resumed after a pace change would have rebuilt the video on the old timings), and this code."""
    vd = book / "work" / "video"
    R_ = RG.Book(book)
    pp = vd / stem / "plan.json"
    cast = [R_.person(n) or n for n in ((json.loads(pp.read_text()).get("look") or {}).get("characters", {})
                                        if pp.exists() else {})]
    def stamp(f):
        return f"{f.stat().st_size}:{f.stat().st_mtime_ns}" if f.exists() else "-"
    return MF._h(json.dumps([{w: R_.look(w) for w in cast}, [R_.lora(w) for w in cast],
                             stamp(book / "work" / f"{stem}.timeline.json"), stamp(book / "work" / "final" / f"{stem}.mp3"),
                             (book / "pace.txt").read_text().strip() if (book / "pace.txt").exists() else "",
                             _plan_code()], sort_keys=True))


PLAN_ROOTS = ("run", "wardrobe", "direct", "place_sheets", "describe_places", "keys_judged", "sheet")
RENDER_SIDE = {"_render"}       # the render owns its own staleness (key, prompt, seed, frames, voice cut per clip)
# the stamp's own machinery and the file's text it reads from: never part of what a plan came from (12-03: the
# whole file's text, reached through them, would make every edit anywhere a new plan)
STAMP_SELF = {"_plan_code", "_plan_reach", "_source_of", "_SRC_AT_START", "_SRC_DEFS"}


def _plan_code() -> str:
    """The code a saved plan came from: what the planning steps reach in this file (functions and the prompts,
    rules and numbers they read), never the render's (10-28: a fix to the talk stitch changed the file's hash,
    the night's plan was dropped, the director asked again and 3 hours of clips were rendered a second time)."""
    g = globals()
    out = [_source_of(n) if callable(g[n]) else f"{n}={g[n]!r}" for n in _plan_reach()]
    return MF._h("\n".join(sorted(out)))


# this file as it was when the run began: a function's source is read from it, not from the disk at the time asked
# (12-03: the file was edited while a run went on; inspect read the new file at the old lines, a cut string, and the
# run failed)
_SRC_AT_START = Path(__file__).read_text()
_SRC_DEFS = None


def _source_of(name: str) -> str:
    """A top-level function's or class's source, decorators and all, as inspect.getsource gives it, from this
    file as it was imported."""
    import ast
    import inspect
    global _SRC_DEFS
    if _SRC_DEFS is None:
        lines = _SRC_AT_START.splitlines(keepends=True)
        _SRC_DEFS = {}
        for nd in ast.parse(_SRC_AT_START).body:
            if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = min([d.lineno for d in nd.decorator_list] + [nd.lineno])
                _SRC_DEFS[nd.name] = "".join(lines[first - 1:nd.end_lineno])
    got = _SRC_DEFS.get(name)
    return got if got is not None else inspect.getsource(globals()[name])


def _plan_reach() -> set:
    """The names of this file the planning steps reach (functions followed through their code, constants kept)."""
    import types as _t
    g, seen, todo, keep = globals(), set(), list(PLAN_ROOTS), set()
    while todo:
        n = todo.pop()
        if n in seen or n in RENDER_SIDE or n in STAMP_SELF or n not in g:
            continue
        seen.add(n)
        v = g[n]
        if isinstance(v, _t.FunctionType) and v.__module__ == __name__:
            keep.add(n)
            codes = [v.__code__]
            while codes:
                c = codes.pop()
                todo += list(c.co_names)
                codes += [k for k in c.co_consts if isinstance(k, _t.CodeType)]
        elif isinstance(v, (str, int, float, tuple, list, dict, set, frozenset)):
            keep.add(n)
    return keep

def _render(book, stem, es, by, shots, mix, op, fz, log, pauses=None) -> Path:
    """LTX (pipelined) -> takes judged -> the takes sheet -> assembled; the saved plan goes with the finished cut."""
    _clips(book, stem, es, shots, log, op)
    # 10-24: judge_talk no longer re-renders - it failed all 7 forge lines and the user judged every one good
    log(f"takes sheet: {sheet(book, stem, shots, op.with_name(op.stem + '_takes.jpg'), takes=True)}")
    _step(book, "assembling the cut")
    out = assemble(book, stem, es, by, video_mix(book, stem, mix, pauses or [], log), op, log, pauses)
    fz.unlink(missing_ok=True)
    return out


def _clips(book, stem, es, shots, log, op: Path | None = None) -> None:
    """The shots' clips: LTX (pipelined) -> takes judged -> one retake round. op None: every key is given (the quiet
    keys are not drawn beside the main hold)."""
    sys.path.insert(0, str(HERE.parent))
    from tts_reader import animate
    # the iGPU's language model holds ~90 GB the LTX memory floor needs (10-25: a resume found it restarted by the
    # stopped job's server restore and refused, "MemAvailable 14 GiB < 15"); the planning steps stop it, a resume didn't
    if subprocess.run(["systemctl", "--user", "is-active", "-q", animate.STRATA_UNIT]).returncode == 0:
        log("stopping the language model (the render needs its memory)")
        subprocess.run(["systemctl", "--user", "stop", animate.STRATA_UNIT], capture_output=True)
        time.sleep(5)
        animate._flush()
    _step(book, f"LTX video ({len(shots)} shots)")
    qs = quiet_later(shots) if op is not None else []
    ltx(book, stem, es, shots, log, quiet_keys=_QuietKeys(book, stem, qs, log) if qs else None)
    if qs:
        log(f"key sheet: {sheet(book, stem, shots, op.with_name(op.stem + '_keys.jpg'))}")
    again = judge_takes(book, stem, shots, log)
    if again:
        ltx(book, stem, es, [s for s in shots if s["id"] in again], log, retake=again)
        judge_takes(book, stem, shots, log)


SIDE_AFTER = (r"(?:(?:in front|behind), )?(?:on the (?:far )?(?:left|right)|in the cent(?:re|er))"
              r"(?:, (?:nearest the viewer|further back))?")
KEY_SIDES: dict = {}     # shot id -> {cast name: side words} from its supplied key (its boxes, else its order)
STOPPED: dict = {}       # shot id -> why a supplied-keys run did not render it


def _side(s: dict, w: str) -> str:
    """" on the left" for one of a shot's people: where its supplied key shows them (KEY_SIDES) when it has one, else
    the flow's own layout (on_side)."""
    ks = KEY_SIDES.get(str(s.get("id") or ""))
    if ks is None:
        return on_side(list(s.get("who") or []), w)
    return f" {ks[w]}" if w in ks and len(ks) > 1 else ""


def key_sides(vis: list, boxes: dict) -> dict:
    """{name: side words} for a key's people: from each one's box centre when every one has a box and the words tell
    them apart, else from their left-to-right order (group_layout's words)."""
    def word(c):
        return "on the left" if c < 0.4 else "in the centre" if c < 0.6 else "on the right"
    if vis and all(w in boxes for w in vis):
        out = {w: word((boxes[w][0] + boxes[w][2]) / 2) for w in vis}
        if len(set(out.values())) == len(vis):
            return out
        vis = sorted(vis, key=lambda w: boxes[w][0] + boxes[w][2])
    lay = group_layout(len(vis))
    return {w: lay[i][1] for i, w in enumerate(vis)}


def reside(R_, cx, s: dict, text: str) -> str:
    """The director's words for a shot with the side words that follow a person's description made to agree with the
    shot's supplied key (11-12 review: "the woman ... on the right ... the woman ... on the left" in one prompt, the
    plan's sides against the key's, and the clip grew a second woman): each "<description> <side>" becomes the
    description with the key's side for that person, or with none when the key does not show them, shows them alone,
    or two people share the description (the side cannot then say which). Unchanged for a shot without key people."""
    ks = KEY_SIDES.get(str(s.get("id") or ""))
    if ks is None or not text:
        return text
    people = R_.people()
    try:
        dress = MF._dress(cx.book, cx.stem, str(s.get("id") or "").rsplit("_s", 1)[0], people)
    except Exception:                                   # noqa: BLE001 - no wardrobe: the looks' own clothes
        dress = {}
    by = {}
    for w in people:
        for d in {describe(R_, w, dress), describe(R_, w), describe(R_, w, _shot_dress(cx, s))}:
            if d and d != "the figure":
                by.setdefault(d, set()).add(w)
    for d in sorted(by, key=len, reverse=True):
        w = next(iter(by[d])) if len(by[d]) == 1 else None
        new = d + (f" {ks[w]}" if w in ks and len(ks) > 1 else "")
        text = re.sub(re.escape(d) + r",?\s+" + SIDE_AFTER + r"(?![\w-])", lambda m, new=new: new, text, flags=re.I)
    return text


def _facts_file(keys: Path, s: dict) -> Path | None:
    mid = s["id"].rsplit("_s", 1)[0]
    return next((x for x in (Path(keys) / f"{s['id']}.shot_facts.json", Path(keys) / f"{mid}.shot_facts.json")
                 if x.exists()), None)


def key_people(book: Path, s: dict, facts: dict) -> list:
    """The people a supplied key shows (its scene tool's <id>.shot_facts.json "visible", left to right), as the
    shot's cast names; a name the book does not know stops the run."""
    R_ = RG.Book(book)
    out = []
    for v in facts.get("visible") or []:
        w = R_.person(v.get("name")) or next((x for x in s.get("who") or [] if R_.same(x, v.get("name"))), None)
        if not w:
            raise RuntimeError(f"{s.get('id')}: its key shows {v.get('name')!r}, not a person of the book")
        out.append(w)
    return list(dict.fromkeys(out))


def key_boxes(book: Path, s: dict, facts: dict) -> dict:
    """{cast name: [left, top, right, bottom]} (each 0-1, left < right, top < bottom) for the people of a key whose
    facts give a "box"; a box that is not four such numbers stops the run."""
    R_ = RG.Book(book)
    out = {}
    for v in facts.get("visible") or []:
        if v.get("box") is None:
            continue
        w = R_.person(v.get("name")) or next((x for x in s.get("who") or [] if R_.same(x, v.get("name"))), None)
        b = v["box"]
        ok = isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b) and \
            0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1
        if not ok or not w:
            raise RuntimeError(f"{s.get('id')}: the box of {v.get('name')!r} is {b!r}: not [left, top, right, bottom] "
                               f"in 0-1 for a person of the book")
        out[w] = [float(x) for x in b]
    return out


def check_supplied(book: Path, shots: list, keys: Path, facts: Path | None, quiet_seeds, key_people_: bool,
                   far_ok: bool = False) -> tuple:
    """Everything a supplied-keys run reads, checked before it writes anything (11-12 review: a wrong-size third key
    stopped a run after two shots' keys were already replaced). -> (problems, {shot id: (people, boxes)}, seeds)."""
    from PIL import Image
    bad, ppl, seeds = [], {}, ()
    try:
        seeds = tuple(int(x) for x in quiet_seeds)
    except (TypeError, ValueError):
        bad.append(f"quiet seeds {tuple(quiet_seeds)!r}: whole numbers")
    if facts is not None and not Path(facts).is_file():
        bad.append(f"scene facts {facts}: no such file")
    for s in shots:
        src = Path(keys) / f"{s['id']}.png"
        try:
            with Image.open(src) as im:
                if im.size != (W, H):
                    bad.append(f"{src}: {im.size[0]}x{im.size[1]}, the clips are {W}x{H}")
                if im.mode != "RGB":
                    bad.append(f"{src}: mode {im.mode}, a key is RGB")
        except OSError as x:
            bad.append(f"{src}: not a readable picture ({x.__class__.__name__})")
        if not key_people_:
            continue
        f = _facts_file(keys, s)
        if not f:
            bad.append(f"{s['id']}: no {s['id']}.shot_facts.json beside its key (--key-people needs one for every shot)")
            continue
        try:
            fj = json.loads(f.read_text())
            vis, bx = key_people(book, s, fj), key_boxes(book, s, fj)
        except (ValueError, RuntimeError, AttributeError, TypeError) as x:
            bad.append(f"{f}: {x}")
            continue
        # a picture of a place with nobody in it says so with an empty list, where the plan lists nobody either
        # (a cutaway to a house front could be given neither with facts nor without, 11-12)
        # (far_ok: the key's own facts count nobody, `"count": 0`: a wide picture its people are too small in to be
        # told apart is rendered as it is, with nobody named; one such key stopped a whole story's render, 11-29)
        if not vis and (s.get("who") or s.get("others")) and not (far_ok and fj.get("count") == 0):
            bad.append(f"{f}: no \"visible\" people, and the plan lists {(s.get('who') or []) + (s.get('others') or [])}")
            continue
        ppl[s["id"]] = (vis, bx)
        if fj.get("crowd") and not s.get("crowd"):   # (the key's place has a crowd behind its people: its words;
            s["crowd"] = str(fj["crowd"])            # no head count of its takes)
    return bad, ppl, seeds


WB_COPY_MAX = 300 * 2 ** 20     # a folder this small (bytes) is copied whole into a work root, never linked
WB_LINK_MIN = 0                 # a media file this large or more may be linked (by its own name); others are copied
WB_MEDIA = {".mp4", ".mp3", ".wav", ".png", ".jpg", ".safetensors", ".pt", ".glb", ".npy"}


def _tree_size(d: Path, cap: int) -> int:
    n = 0
    for x in d.rglob("*"):
        if x.is_file() and not x.is_symlink():
            n += x.stat().st_size
            if n > cap:
                break
    return n


def _wb_place(x: Path, y: Path, inner=None, keep: Path | None = None) -> None:
    """One entry of the book in a work root: a small folder copied whole; a large one made a real folder of its own
    entries (recursively); a file copied, unless it is a large media file (then linked: the flow only reads those
    under their own names, and a file it makes is a new name). `inner(x, y) -> bool`: a caller's own handling first;
    `keep`: a folder never copied whole as part of a bigger one (the caller handles it through `inner`)."""
    if inner and inner(x, y):
        return
    if y.is_symlink() and x.is_dir():            # (a reused root: a linked folder becomes a real one)
        y.unlink()
    if x.is_dir() and not x.is_symlink():
        if not y.exists() and not (keep and (x == keep or x in keep.parents)) and \
                _tree_size(x, WB_COPY_MAX) <= WB_COPY_MAX:
            shutil.copytree(x, y, symlinks=False)
            return
        y.mkdir(parents=True, exist_ok=True)
        for c in sorted(x.iterdir()):
            _wb_place(c, y / c.name, inner, keep)
        return
    if y.exists() or y.is_symlink():
        return
    if x.suffix.lower() in WB_MEDIA and x.stat().st_size >= WB_LINK_MIN:
        y.symlink_to(x)
    else:
        shutil.copy2(x, y)


def work_root_check(wb: Path, root: Path, book: Path, stem: str, ids: list) -> None:
    """Before any render: every place the flow writes for these shots is a real file or folder inside the work root
    (11-12: a reused root kept a link to the book's own folder of a shot it now rendered, and the render wrote its
    key and records into the book). Stops with the first offending path."""
    root, book = Path(root).resolve(), Path(book).resolve()
    sd = wb / "work" / "video" / stem / "shots"
    targets = [wb / "work" / "job.json", wb / "work" / "job.log", wb / "work" / "sfx", wb / "work" / "sfx" / stem,
               sd, sd / "log.jsonl", sd / "audio", sd / "review", sd / "ltx", sd / "ltx" / "out", sd / "ltx" / "chains",
               sd / "ltx" / "emb", sd / "ltx" / "audio", sd / "ltx" / "out" / "timeline.jsonl",
               sd / "ltx" / "out" / "pp_timing.jsonl"]
    for i in ids:
        mid = i.rsplit("_s", 1)[0]
        targets += [sd / mid, sd / mid / i, sd / "review" / i, sd / "ltx" / "chains" / f"{i}.json"]
        targets += list((sd / "ltx" / "out").glob(f"{i}*")) + list((sd / mid / i).glob("*") if (sd / mid / i).is_dir() else [])
    for t in targets:
        for q in [t] + [x for x in t.parents if root in x.parents or x == root]:
            if q.is_symlink():
                raise RuntimeError(f"work root: {q} is a link (to {q.resolve()}): the render would write through it")
        if t.exists():
            r = t.resolve()
            if r != root and root not in r.parents:
                raise RuntimeError(f"work root: {t} resolves to {r}, outside the work root")
            if r == book or book in r.parents:
                raise RuntimeError(f"work root: {t} resolves into the book itself ({r})")
    for x in wb.rglob("*"):                         # (and no linked folder anywhere: a folder may be written into)
        if x.is_symlink() and x.resolve().is_dir():
            raise RuntimeError(f"work root: {x} links a folder ({x.resolve()})")


def work_book(book: Path, stem: str, root: Path, ids: list, log=print) -> Path:
    """A book to render supplied keys in without touching the book itself: <root>/<book's name>. Safe by
    construction (11-12: a render under a reused root wrote into the book through a linked shot folder and linked
    logs): nothing in it is a link to a folder; small folders and every small file are real copies; only large media
    files are linked, by their own names (the flow reads those and writes new names). The given shots' folders and
    their clips and records are the run's own (a link left by an earlier run is replaced by a real folder); the other
    shots' clips are linked for a cut of the stretch. Checked before the render (work_root_check)."""
    book, root = Path(book).resolve(), Path(root).resolve()
    if root == book or book in root.parents:
        raise RuntimeError(f"work root {root}: inside the book itself")
    wb = root / book.name
    sd_real = book / "work" / "video" / stem / "shots"
    mids = {i.rsplit("_s", 1)[0] for i in ids}

    def inner(x: Path, y: Path) -> bool:
        if x == sd_real:                            # the chapter's shots: only what a cut or this run needs
            y.mkdir(parents=True, exist_ok=True)
            for c in sorted(x.iterdir()):
                yc = sd_real_in(c, y)
                if yc is None:
                    continue
            return True
        if x.parent == book and x.name == "out":    # the book's cuts: never needed, never linked
            y.mkdir(exist_ok=True)
            return True
        return False

    def sd_real_in(c: Path, y: Path):
        yc = y / c.name
        if c.name in mids:                          # a shot folder this run renders: real, its own shots fresh
            if yc.is_symlink():
                yc.unlink()
            yc.mkdir(exist_ok=True)
            for g in sorted(c.iterdir()):
                yg = yc / g.name
                if g.name in ids:
                    if yg.is_symlink():
                        yg.unlink()
                    yg.mkdir(exist_ok=True)
                else:
                    _wb_place(g, yg)
            return yc
        if c.name in ("review", "passages", "scenes"):  # records written by name: fresh / copied
            if c.name == "review":
                if yc.is_symlink():
                    yc.unlink()
                yc.mkdir(exist_ok=True)
            else:
                _wb_place(c, yc)
            return yc
        if c.name == "ltx":
            if yc.is_symlink():
                yc.unlink()
            yc.mkdir(exist_ok=True)
            for g in sorted(c.iterdir()):
                yg = yc / g.name
                if g.name == "out":
                    if yg.is_symlink():
                        yg.unlink()
                    yg.mkdir(exist_ok=True)
                    for f in sorted(g.iterdir()):
                        yf = yg / f.name
                        if any(f.name.startswith(i) for i in ids):
                            if yf.is_symlink():
                                yf.unlink()     # (a reused root: this run's shot, linked as another's before)
                            continue
                        if f.name in ("timeline.jsonl", "pp_timing.jsonl") or f.is_dir():
                            continue            # (appended to by every run: fresh here)
                        _wb_place(f, yf)
                elif g.name == "chains":
                    if yg.is_symlink():
                        yg.unlink()
                    yg.mkdir(exist_ok=True)
                    for f in sorted(g.iterdir()):
                        if not any(f.name.startswith(i) for i in ids):
                            _wb_place(f, yg / f.name)
                elif g.is_dir():
                    if yg.is_symlink():
                        yg.unlink()
                    yg.mkdir(exist_ok=True)     # (emb, audio, syncnet, ...: this run's own)
                elif g.suffix in (".py",) or g.name.startswith(("log_", "seg_")) or g.suffix == ".jsonl":
                    continue
                else:
                    _wb_place(g, yg)
            return yc
        if c.name == "log.jsonl":
            return None                             # (appended to: fresh here)
        _wb_place(c, yc)
        return yc

    wb.mkdir(parents=True, exist_ok=True)
    for c in sorted(book.iterdir()):
        _wb_place(c, wb / c.name, inner, sd_real)
    for f in ("job.json", "job.log"):               # (the job's status and log: this run's)
        q = wb / "work" / f
        if q.is_symlink():
            q.unlink()
    work_root_check(wb, root, book, stem, ids)
    log(f"work root: rendering in {wb} (the book {book} is only read)")
    return wb


def supplied_keys(book: Path, stem: str, plan: Path, keys: Path, ids: list, log=print,
                  review: str = "agent", facts: Path | None = None, hold: bool = False,
                  quiet_seeds: tuple = (), key_people_: bool = False, work_root: Path | None = None,
                  in_place: bool = False, drop_absent_: bool = False, words: Path | None = None,
                  far_ok: bool = False) -> list:
    """Clips for chosen shots of a planned stretch from SUPPLIED keys (11-11: keys staged in a 3D engine and redrawn
    by the image model): `plan` is a saved plan (plan_*.json, as run() writes it), used as it is - nothing planned,
    drawn or judged before the render; `keys` a folder of <shot id>.png at the clip size. Everything is checked
    before anything is written (check_supplied). Each key becomes its shot's key.png, newer than any clip of it, so
    the flow's own redo takes it: a clip from an older key is made again, a chain starts again from its line 1. Then
    the render as run() does it (same jobs, prompts, voice cuts, flags, judges and review cards); no assembly.

    work_root: render in a copy of the book's shots folder under this directory (work_book); the book itself is only
    read. Without it a book that already has clips for these shots from other keys is refused (in_place=True: the
    keys and clips are replaced where they are - what the first runs did under a private mount).
    facts: the fixed state of the scene the keys were staged in, one fact a line: QUIET shots' words carry it
    (with_facts). hold: the camera sentence (with_facts). quiet_seeds: a quiet shot's takes, one per seed
    (judge_takes keeps the best), to tell a prompt's effect from seed noise. key_people_: each key's own
    <shot id>.shot_facts.json says who is in the picture: {"visible": [{"name": <cast name>, "box": [left, top,
    right, bottom]}, ...]} left to right, box optional, each 0-1 of the picture; they are the shot's people (head
    count, judge, lip-sync zone, side words), and a talk shot whose speaker is not among them is not rendered
    (STOPPED). words: a file {shot id: a line, or its lines} of clip words given for action shots: the shot is
    rendered as a chain of exactly those lines (97 frames each), nothing added to them and nothing reworded;
    {shot id: {"lines": ..., "key": false}} renders them from the words alone, the key not given to the video model.
    -> the shots' clips."""
    global REVIEW, SCENE_FACTS, HOLD_CAMERA, QUIET_SEEDS, KEY_PEOPLE, KEY_BOXES, KEY_SIDES, STOPPED, NO_STATUS
    KEY_NAMES.clear()
    GIVEN_WORDS.clear()
    NO_KEY.clear()
    given = json.loads(Path(words).read_text()) if words else {}
    NO_KEY.update(k for k, v in given.items() if isinstance(v, dict) and v.get("key") is False)
    given = {k: v.get("lines") or [] if isinstance(v, dict) else v for k, v in given.items()}
    given = {k: [v] if isinstance(v, str) else list(v) for k, v in given.items()}
    if bad := [k for k, v in given.items() if k not in ids or not v or not all(isinstance(x, str) and x.strip() for x in v)]:
        raise RuntimeError(f"--words: not among the shots asked for, or without words: {bad}")
    global DROP_ABSENT, AUDIT
    if review not in ("off", "agent", "user"):
        raise ValueError(f"review {review!r}: off, agent or user")
    # (11-12 review: an option of an earlier call in the same process stayed on when the next call left it out)
    SCENE_FACTS, HOLD_CAMERA, QUIET_SEEDS, KEY_PEOPLE, KEY_BOXES, KEY_SIDES, STOPPED = "", False, (), {}, {}, {}, {}
    NO_STATUS = False
    DROP_ABSENT, AUDIT = bool(drop_absent_), {}
    by = json.loads(Path(plan).read_text())
    es = by.pop("_es")
    for k in [k for k in by if k.startswith("_")]:
        by.pop(k)
    shots = [s for e in es for s in by.get(e["id"], []) if s["id"] in set(ids)]
    if missing := sorted(set(ids) - {s["id"] for s in shots}):
        raise RuntimeError(f"not in the plan: {missing}")
    bad, ppl, seeds = check_supplied(book, shots, keys, facts, quiet_seeds, key_people_, far_ok)
    sd0 = shot_dir(book, stem)
    if not work_root and not in_place:
        mine = [s["id"] for s in shots
                if (sd0 / "ltx" / "out" / f"{s['id']}.mp4").exists() and (Path(keys) / f"{s['id']}.png").is_file() and
                not ((k_ := sd0 / s["id"].rsplit("_s", 1)[0] / s["id"] / "key.png").exists() and
                     k_.read_bytes() == (Path(keys) / f"{s['id']}.png").read_bytes())]
        if mine:
            bad.append(f"{book} already has clips for {mine} from other keys: supplied keys would replace those keys "
                       f"and clips where they are. Give a work root (--work-root DIR), or --in-place to replace them")
    if bad:
        raise RuntimeError("supplied keys: nothing was written:\n  " + "\n  ".join(bad))
    REVIEW, HOLD_CAMERA, QUIET_SEEDS = review, bool(hold), seeds
    if facts:
        fl = [re.sub(r"^\s*[-*]\s*", "", x).strip() for x in Path(facts).read_text().splitlines()]
        SCENE_FACTS = " ".join(dict.fromkeys(x if x.endswith(".") else x + "." for x in fl if x))
        log(f"scene facts from {facts} (quiet shots): {SCENE_FACTS}")
    R_ = RG.Book(book)
    byid = {e["id"]: e for e in es}
    for s in shots:             # 11-12 user: who is in the picture is the key's staging, not the plan's shot list (a
        if s["id"] not in ppl:  # single let a second person walk in and pass; a wide key was retaken against a list of 2)
            continue
        vis, bx = ppl[s["id"]]
        listed = list(s.get("who") or [])
        if s["kind"] == "talk":
            e = byid.get(s["id"].rsplit("_s", 1)[0]) or {}
            spk = R_.person(e.get("speaker")) or MF._cast_name(e.get("speaker"), listed, []) or e.get("speaker")
            if spk not in vis:
                # a shot with its own action words (one directed by hand: "Mary, close: she bends over the manger")
                # is a cutaway, the line heard over it: an action clip of its key (12-02: 2:46 was dropped and the
                # shot before held, as for a key that lost its speaker)
                if vis and str(s.get("action") or "").strip():
                    s["kind"], s["cutaway"] = "action", True
                    log(f"{s['id']}: a cutaway: {spk!r}'s line over its key of {vis} (its own action)")
                else:
                    STOPPED[s["id"]] = (f"its line is spoken by {spk!r}, who is not in its key: the key shows {vis} "
                                        f"(the plan listed {listed})")
                    log(f"!!! {s['id']}: NOT RENDERED: {STOPPED[s['id']]}")
                    continue
            if s["kind"] == "talk":
                s["key_speaker"] = spk
            if s.get("ots") and (s["ots"] not in vis or len(vis) < 2):
                log(f"!!! {s['id']}: the plan has it over the shoulder of {s['ots']!r}, the key shows {vis}: "
                    f"taken as the key shows it")
                s["ots"] = None
        log(f"{s['id']}: the key shows {vis} (the plan listed {listed})")
        s["who"], s["others"] = vis, []
        for k in ("pose_held", "pose_after", "pose_end"):
            if isinstance(s.get(k), dict):
                # (as the short pose names: 12-02 a hand-put "Baby Jesus in the manger" came as "lying" and the
                # video step's POSE_WORDS["lying"] failed the whole video)
                s[k] = {w: pose_cat(c) or c for w, c in s[k].items() if w in vis}
        KEY_PEOPLE[s["id"]] = len(vis)
        KEY_SIDES[s["id"]] = key_sides(vis, bx)
        if bx:
            KEY_BOXES[s["id"]] = bx
    shots = [s for s in shots if s["id"] not in STOPPED]
    if work_root:
        book = work_book(book, stem, Path(work_root), [s["id"] for s in shots], log)
        NO_STATUS = True
    if KEY_SIDES:
        cx = _ctx(book, stem)[1]
        Rb = RG.Book(book)
        for s in shots:
            if s["id"] in KEY_SIDES:
                if s.get("action"):
                    s["action"] = reside(Rb, cx, s, s["action"])
                if s.get("chain") and s["chain"].get("lines"):
                    s["chain"]["lines"] = [reside(Rb, cx, s, x) for x in s["chain"]["lines"]]
                KEY_NAMES[s["id"]] = key_names(Rb, cx, s)
    for s in shots:                     # (after the side words: given words are not reworded)
        if s["id"] in given:
            if s["kind"] != "action":
                raise RuntimeError(f"--words: {s['id']} is a {s['kind']} shot; words are given for action shots")
            s["chain"] = dict(s.get("chain") or {}, lines=[" ".join(x.split()) for x in given[s["id"]]])
            GIVEN_WORDS[s["id"]] = s["chain"]["lines"]
            log(f"{s['id']}: its words as given: " + " | ".join(s["chain"]["lines"]))
    sd = shot_dir(book, stem)
    for s in shots:
        src = Path(keys) / f"{s['id']}.png"
        d = sd / s["id"].rsplit("_s", 1)[0] / s["id"]
        d.mkdir(parents=True, exist_ok=True)
        if (d / "key.png").exists() and (d / "key.png").read_bytes() == src.read_bytes():
            log(f"{s['id']}: key from {src} already in place (its clips so far are kept: a stopped render resumes)")
            continue
        (d / "key.png").unlink(missing_ok=True)         # (never through a link)
        shutil.copyfile(src, d / "key.png")             # (a fresh mtime: newer than every clip of the shot)
        log(f"{s['id']}: key from {src}")
    if DROP_ABSENT:                     # (the chain lines' words: their shot, with the key's people)
        cx_ = _ctx(book, stem)[1]
        AUDIT = {s["id"]: (cx_, s) for s in shots}
    _clips(book, stem, es, shots, log)
    return [sd / "ltx" / "out" / f"{i}.mp4" for i in ids]


def assemble_stretch(book: Path, stem: str, plan: Path, first: str, last: str, out: Path, log=print) -> Path:
    """The flow's own cut (assemble: each moment's whole frames from the stretch's start, a talk clip's lead-in
    dropped and its measured lip-sync shift applied, a missing clip's key held; on the video mix with the plan's
    pauses) for the moments from the one holding shot `first` to the one holding `last`, from the clips there
    (11-12 user, on a scratch joiner: "the audio and the video when it stitched together got out of synch")."""
    by = json.loads(Path(plan).read_text())
    es = by.pop("_es")
    pauses = by.pop("_pauses", None) or []
    for k in [k for k in by if k.startswith("_")]:
        by.pop(k)
    mids = [e["id"] for e in es]
    fm, lm = first.rsplit("_s", 1)[0], last.rsplit("_s", 1)[0]
    if unknown := [x for x in (fm, lm) if x not in mids]:
        raise RuntimeError(f"not in the plan: {unknown}")
    a, b = mids.index(fm), mids.index(lm)
    if a > b:
        raise RuntimeError(f"{first} comes after {last} in the plan: the stretch runs from its first shot to its last")
    es = es[a: b + 1]
    mix = book / "work" / "final" / f"{stem}.mp3"
    if not mix.exists():
        raise RuntimeError(f"{mix}: the chapter has no final mix to cut the stretch on")
    return assemble(book, stem, es, {e["id"]: by.get(e["id"], []) for e in es},
                    video_mix(book, stem, mix, pauses, log), Path(out), log, pauses)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="clips for chosen shots of a planned stretch from supplied keys")
    ap.add_argument("book", type=Path)
    ap.add_argument("stem")
    ap.add_argument("--plan", type=Path, required=True, help="a saved plan (plan_*.json)")
    ap.add_argument("--keys", type=Path, default=None, help="a folder of <shot id>.png (not needed with --assemble)")
    ap.add_argument("--shots", default="", help="shot ids, comma-separated (not needed with --assemble)")
    ap.add_argument("--review", choices=["off", "agent", "user"], default="agent")
    ap.add_argument("--facts", type=Path, default=None,
                    help="the keys' scene facts, one a line: carried in QUIET shots' words only (with_facts)")
    ap.add_argument("--hold", action="store_true", help="the camera-hold sentence (with_facts)")
    ap.add_argument("--quiet-seeds", default="", help="the take seeds of each quiet and single action shot, comma-separated")
    ap.add_argument("--assemble", nargs=3, metavar=("FIRST_SHOT", "LAST_SHOT", "OUT"), default=None,
                    help="no render: the flow's own cut of the stretch FIRST..LAST (shot ids) from its clips")
    ap.add_argument("--key-people", action="store_true",
                    help="each key's <shot id>.shot_facts.json says who is in the picture and they are the shot's "
                         "people: {\"visible\": [{\"name\": <cast name>, \"box\": [left, top, right, bottom]}, ...]}, "
                         "left to right; \"box\" is optional, each number 0-1 of the picture (left < right, top < "
                         "bottom), and when given sets the lip-sync zone and the side words. Every shot needs one")
    ap.add_argument("--work-root", type=Path, default=None,
                    help="render under DIR/<book name>: keys, clips, records, review folders and cuts are written "
                         "there and the book is only read (with --assemble: cut the stretch from the clips there)")
    ap.add_argument("--drop-absent", action="store_true",
                    help="leave out of the words every clause naming someone the key does not show (not reworded)")
    ap.add_argument("--words", type=Path, default=None,
                    help="a file {shot id: a line, or a list of lines}: these action shots' clips are made of exactly "
                         "these words, a 97-frame clip per line, nothing added; {\"lines\": ..., \"key\": false} for a shot "
                         "rendered from its words alone, no start picture")
    ap.add_argument("--in-place", action="store_true",
                    help="replace the book's own keys and clips for these shots (refused otherwise when it has clips "
                         "from other keys and no --work-root is given)")
    a = ap.parse_args()
    if a.assemble:
        bk = a.work_root.resolve() / a.book.resolve().name if a.work_root else a.book
        print("cut:", assemble_stretch(bk, a.stem, a.plan, a.assemble[0], a.assemble[1], Path(a.assemble[2])))
        sys.exit(0)
    if not a.keys or not a.shots:
        ap.error("--keys and --shots are needed to render (only --assemble runs without them)")
    for c in supplied_keys(a.book, a.stem, a.plan, a.keys, [x for x in a.shots.split(",") if x], review=a.review,
                           facts=a.facts, hold=a.hold, quiet_seeds=tuple(x for x in a.quiet_seeds.split(",") if x),
                           key_people_=a.key_people, work_root=a.work_root, in_place=a.in_place,
                           drop_absent_=a.drop_absent, words=a.words):
        print("clip:", c, "" if c.exists() else f"(not made{': ' + STOPPED[c.stem] if c.stem in STOPPED else ''})")

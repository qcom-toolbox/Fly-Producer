# 🪰 Fly Producer

**A real fruit-fly brain that listens to music, learns it, and produces uptempo tracks.**

Fly Producer runs the complete wiring diagram of an adult fruit fly
(*Drosophila melanogaster*), the FlyWire v783 connectome with 138,639 neurons
and 15 million synaptic connections. Music goes in through the fly's real ear
neurons, and a music visualiser goes in through its real eyes. The fly learns
to predict the next 16th note from its own neural activity, then produces a
track while listening to itself play.

## Features

- **Listen**: feed it a folder of tracks. Every song runs through the whole brain.
- **Live visualiser**: watch it listen and learn in your browser. You see the
  brain firing, what the ears hear, what the eyes see, its guess for the next
  note against what really happened, and a learning curve that climbs as it goes.
  A sound button lets you hear along, in sync.
- **Produce**: the fly makes a hard-dance track (default 200 BPM), exported as
  `.wav` + `.mp3`, plus an HTML page that replays its brain activity in time
  with the track.
- **Song API**: the same local API as
  [Amethyst Music Desktop](https://github.com/qcom-toolbox/Amethyst-Music-desktop)
  and Pear Music Desktop, so apps like
  [Lyrics-Player-GUI](https://github.com/qcom-toolbox/Lyrics-Player-GUI) can
  show what the fly is listening to and control it.
- **Discord Rich Presence**: while it listens, your Discord profile shows
  *Listening to \<song\>* with a progress bar and how many bass notes the fly
  is getting right.

## Requirements

- macOS or Linux, Python 3.9+
- [ffmpeg](https://ffmpeg.org) (`brew install ffmpeg`)
- About 2 GB of RAM per song while listening
- The Discord desktop app, if you want Rich Presence

## Setup

```bash
git clone https://github.com/qcom-toolbox/Fly-Producer
cd Fly-Producer
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./get_data.sh   # downloads the fly brain, ~136 MB
```

Then drop your tracks (`.mp3`, `.wav`, `.flac`, `.m4a`, …) into `songs/`.

## Usage

### Watch it listen live

```bash
.venv/bin/python producer.py live
```

Open <http://localhost:8770>. The fly starts listening once the page is open.
The page starts muted; click the sound button to hear what the fly hears. When
the playlist ends, it saves what it learned to `brain/model.npz`.

| Option | |
|---|---|
| `--port 8770` | port for the page |
| `--no-discord` | don't show it on your Discord profile |
| `--api-port 26538` | port for the song API (`0` turns it off) |
| `[paths…]` | songs or folders to use instead of `songs/` |

### Listen without the page

```bash
.venv/bin/python producer.py listen
```

Same learning, but it runs several songs at once in the background, which is faster.

### Produce a track

```bash
.venv/bin/python producer.py produce --bpm 200 --bars 96
```

| Option | |
|---|---|
| `--bpm 200` | tempo |
| `--bars 96` | length (96 bars at 200 BPM ≈ 1:55) |
| `--seed N` | the same seed gives the same track |
| `--name NAME` | output file name |

Output goes to `out/`: `NAME.wav`, `NAME.mp3` and `NAME.html`. Open the
`.html` file to watch the brain while the track plays. Keep it next to the
`.mp3`.

## How it works

```
 song ──► ears (Johnston's organ) ─┐
                                   ├─► 138,639-neuron brain ─► readout ─► next 16th note
 visualiser ──► eyes (R1-R8) ──────┘          ▲                              │
                                              └──── studio plays it ◄────────┘  (produce)
```

- **Brain.** Each neuron is a firing-rate unit on the real wiring, with
  synapses signed by neurotransmitter: `r ← ½r + ½·tanh(relu(0.02·W·r + input))`,
  updated 3 times per 16th note and split across CPU cores to keep up in real time.
- **Ears.** Sound only enters through the ~700 Johnston's organ neurons in the
  antenna, which is the fly's real ear. The spectrum is spread low → high across
  the JO-B, JO-D, JO-A and JO-C/F groups. JO-E feels loudness and the beat.
- **Eyes.** The fly watches a visualiser drawn from the music (`fly/eyes.py`):
  a core that pumps with the bass, a ring of spectrum bars, stripes that drift
  with the highs, and a flash on the beat. Each of its ~10,500 photoreceptors
  samples the frame at its spot in the retina. R1-6 see brightness, R8 sees
  green and R7 sees UV (fed from blue).
- **Learning.** While it listens, 7,000+ neurons are recorded: every neuron
  that sends signals to the body, plus 4,000 in the central brain. A ridge
  regression learns to map that activity to the *next* 16th note: kick, clap,
  hat, bass note, chord colour and energy. The live page also shows a small
  learner that improves after every note. The brain's wiring itself never changes.
- **Producing.** The brain's activity is read out as the next note. The
  studio (`fly/studio.py`) plays it with a distorted kick, claps, hats, a
  rolling bass and supersaws, and that audio goes straight back into the
  fly's ears and eyes.

### What the fly decides, and what it doesn't

The fly picks the extra drum hits, the chords, the bass notes and where the
synth stabs land. The song form (intro / build / drop / break), a guaranteed
kick on every beat in the drops, offbeat bass placement and the sounds
themselves are a fixed producer layer. This is a simplified simulation that
runs on real wiring, not a living fly. The ear and eye mappings are
approximations of the real anatomy.

## Project layout

```
producer.py        command line: listen / live / produce
fly/connectome.py  loads the FlyWire brain, finds the ear and eye neurons
fly/brain.py       the firing-rate simulation
fly/ear.py         audio → what the fly hears + tempo, drums, notes
fly/eyes.py        the visualiser the fly watches
fly/studio.py      drum machine, bass and supersaw synth
fly/live.py        live mode server + online learner
fly/live.html      live visualiser page
fly/visual.html    replay page for produced tracks
fly/api.py         Amethyst/Pear-compatible song API + shared player clock
fly/discord.py     Discord Rich Presence (no extra packages)
get_data.sh        downloads the connectome into data/
```

## Song API

While `live` runs, Fly Producer serves the same song-info and control API as
Amethyst Music Desktop, which uses Pear Music Desktop's routes. It runs on
`127.0.0.1:26538`, only on your computer, with no login. Anything already
built for Amethyst or Pear works with the fly without changes. For
Lyrics-Player-GUI, set **API Host** to `127.0.0.1` and **API Port** to `26538`.

| Route | |
|---|---|
| `GET /api/v1/song` | `title`, `artist`, `album`, `imageSrc` (cover art), `elapsedSeconds`, `isPaused`, `songDuration` |
| `POST /api/v1/play` · `pause` · `toggle-play` | pause or resume the fly. Its brain really stops |
| `POST /api/v1/next` · `previous` | skip ahead, or restart / go back |
| `POST /api/v1/seek-to` | body `{"seconds": 42}`. The fly picks up from there |

Title, artist, album and cover come from your files' tags. The live page's
own ⏮ ⏸ ⏭ buttons and seek bar use this same API, so every app stays in
sync. If Amethyst or Pear is already using port 26538, the fly skips the API
and tells you. Pick another port with `--api-port`.

```bash
curl http://127.0.0.1:26538/api/v1/song
curl -X POST http://127.0.0.1:26538/api/v1/toggle-play
```

## Discord

Rich Presence talks to the Discord desktop app on your computer directly, so
no bot or login is needed. By default it uses the Amethyst Music application,
so the header reads *Listening to Amethyst Music*. To use your own app, create
one at <https://discord.com/developers/applications>, upload an art asset
named `logo`, then run:

```bash
FLY_DISCORD_ID=your_app_id .venv/bin/python producer.py live
```

## Credits

The brain data is not included in this repo. `get_data.sh` downloads it from
its original sources, and it stays under those sources' terms. If you use it,
please cite:

- Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature.
- Schlegel et al. (2024). *Whole-brain annotation and multi-connectome cell
  typing of Drosophila.* Nature. ([flywire_annotations](https://github.com/flyconnectome/flywire_annotations))
- Shiu et al. (2024). *A Drosophila computational brain model reveals
  sensorimotor processing.* Nature. ([Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model))

## License

The code is under the [BSD 2-Clause License](LICENSE). Songs you put in
`songs/` and the FlyWire data are not covered by it.

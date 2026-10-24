# Fly Producer

A real fruit fly brain (the FlyWire v783 connectome) listens to your tracks,
learns to predict the next 16th note from its own neural activity, then
produces an uptempo track by listening to itself play.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # needs ffmpeg too
./get_data.sh                                                       # fly brain data, ~136 MB
.venv/bin/python producer.py listen                                # reads songs/ (or pass files/folders)
.venv/bin/python producer.py produce --bpm 200 --bars 96            # -> out/*.wav, *.mp3, *.html
.venv/bin/python producer.py live                                  # watch it listen + learn at localhost:8770
```

`live` plays your songs in the browser in real time while the brain fires next
to them: what the ears hear, the fly's guess for the next note vs what really
happened, and a learning curve that climbs as it goes. It starts muted; hit the
sound button to hear along. It also shows the visualiser the fly is watching,
plain and through its compound eye. When the playlist ends it saves the model,
same as `listen`.

While `live` runs, your Discord profile shows "Listening to <song>" with a
progress bar and how many bass notes the fly is guessing (Discord desktop app
must be open). It uses the Amethyst Music app id; set `FLY_DISCORD_ID` to use
another app, or pass `--no-discord` to turn it off.

Drop your tracks in `songs/` first. Open `out/<name>.html` to watch the brain fire while the track plays.

## How it works

- **Brain** – the whole fly brain: 138,639 neurons and 15M real synaptic
  connections (signed by neurotransmitter). Each neuron is a firing-rate
  unit: `r ← ½r + ½·tanh(relu(0.02·W·r + input))`, 3 updates per 16th note.
- **Ears** – sound enters only through the ~700 Johnston's organ neurons in
  the antenna (the fly's real ear). The spectrum is split low→high across
  JO-B, JO-D, JO-A, JO-C/F; JO-E feels loudness and the beat.
- **Eyes** – the fly also *watches* a music visualiser (`fly/eyes.py`): a core
  that pumps with the bass, a ring of spectrum bars, drifting stripes and a
  flash on the beat. Each of its ~10,500 photoreceptors samples the frame at
  its spot in the retina (R1-6 brightness, R8 green, R7 UV fed from blue).
- **Learning** – while listening, 7,000+ neurons (all descending/ascending
  neurons + 4,000 central ones) are recorded. A ridge regression learns to map
  that activity onto the *next* 16th note: kick / clap / hat, bass note, chord
  colour, energy. Nothing in the brain's wiring is changed.
- **Producing** – the brain's activity is read out as the next note, the
  studio plays it (distorted kick, claps, hats, rolling bass, supersaws), and
  the resulting audio goes straight back into the fly's ears.
- **What's not the fly** – the song form (intro / build / drop / break), a
  floor of four-on-the-floor kicks in the drops, offbeat bass placement and the
  sounds themselves are the "producer" layer. The fly picks the extra drum hits,
  the chords, the bass notes and where the stabs go.

Data: Shiu et al. 2024 (Nature) export of FlyWire v783, FlyWire annotations
(Schlegel et al. 2024). See `data/`.

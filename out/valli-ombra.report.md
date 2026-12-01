# Inspiration report — valli-ombra

*Duration 6:18 · key **D minor** (relative F major) · pulse ~152 BPM grouped in **3s** (i.e. 6/8 at ~51 dotted-quarter BPM, or fast 3/4), straight (swing ratio 0.5)*

Reference corpora: 42,311 chord-annotated songs (ChoCo) and 14,223 symbolic melodies (music21 folk/classical, OpenEWLD).

## Summary

- **Harmony:** built from modal-minor loops (F – C – Bb, F – C – Dm, Bb – C – Dm). The least common loop it leans on is **bIII – bVII – bVI – i** (F – C – Bb – Dm), found in 0.09% of corpus songs, e.g. Just Can't Wait — The J. Geils Band, "SUCH A LITTLE THING . . . ." — Boorer. No single song shares an unusually specific progression with it (best whole-song matches sit at the 90th percentile of random excerpts).
- **Melody:** 4 of 28 vocal phrases beat the 99th percentile of the controls, and only barely, so no tune in the corpus is clearly quoted. The closest relatives are mostly in oneills1850, essenFolksong, which suggests a stylistic (folk-modal, stepwise, descending to the tonic) kinship rather than a borrowing.
- **Rhythm:** 6/8 'Celtic' / Irish-jig rock (kick 1&4, snare 4) is the closest idiomatic groove.

## Structure

| Time | Part | Main chords |
|---|---|---|
| 0:00–0:20 | instrumental | F – C – Dm |
| 0:20–1:01 | vocal | Bb – C – Dm |
| 1:01–1:40 | vocal | F – C – Bb |
| 1:40–1:55 | instrumental | Bb – Cm – Dm |
| 1:55–2:43 | vocal | Gm – Dm – C |
| 2:43–3:33 | vocal | F – C – Bb |
| 3:33–4:23 | vocal | Bb – Dm – C |
| 4:23–5:13 | vocal | F – C – Bb |
| 5:13–6:02 | vocal | Gm – C – Bb |
| 6:02–6:18 | instrumental |  |

Recurring vocal phrases (hooks): **M1** at 0:35, 1:34, 3:24; **M2** at 1:23, 4:48; **M3** at 2:14, 3:33; **M4** at 2:39, 3:56; **M5** at 2:48, 5:24

## Harmony

Chord loops the song cycles through, and how common each is across the corpus (share of songs that cycle the loop at least twice):

| Loop (Roman) | Chords | Times in song | Corpus share | Well-known songs using it |
|---|---|---|---|---|
| bIII – bVII – bVI | F – C – Bb | 33 | 2.00% (848) | (Sittin' On) The Dock Of The Bay — Otis Redding; 01_-_Two_of_Us — The Beatles; 03_-_Flying — The Beatles; 04_-_Chains — The Beatles |
| bIII – bVII – i | F – C – Dm | 27 | 0.20% (86) | 09 Who Wants To Live Forever — Queen; 11_-_All_You_Need_Is_Love — The Beatles; All You Need Is Love — The Beatles; Who Wants To Live Forever — Queen |
| bVI – bVII – i | Bb – C – Dm | 23 | 0.81% (343) | 05_-_Octopus's_Garden — The Beatles; Every Breath You Take — The Police; Go Your Own Way — Fleetwood Mac; Hallelujah — Jeff Buckley |
| bVI – i – bVII | Bb – Dm – C | 20 | 0.45% (191) | Fast Car — Tracy Chapman; Got It Made — Crosby Stills and Nash; Hot Fudge — Robbie Williams; If I Could Turn Back Time — Cher |
| iv – i – bVII | Gm – Dm – C | 13 | 0.11% (47) | Lucky Man — Emerson, Lake & Palmer; 2 İleri 1 Geri — Doğulu Kenan; Above All Else — City Harvest Church; All That She Wants — Bass Ace Of |
| bIII – bVII – bVI – i | F – C – Bb – Dm | 12 | 0.09% (36) | Just Can't Wait — The J. Geils Band; "SUCH A LITTLE THING . . . ." — Boorer; Admirable — D'Clario Christine; Adoremos — Jesus Worship Center |
| bIII – bVII – i – bVI | F – C – Dm – Bb | 10 | 1.07% (452) | Hey Stoopid — Alice Cooper; I Want You To Want Me — Cheap Trick; I m Goin Down — Bruce Springsteen; With Or Without You — U2 |
| bVI – I – bVII | Bb – D – C | 8 | 0.04% (16) | Blue Lights (Jorja Smith) — Smith-Joyce-Bonnet-Romanelli-Rascal-Detnon; Bo Czasem — Kayah; Burning Love — Composer Unknown; En Vela — Fuga La |

**Closest harmonic relatives (whole song).** Evidence is the surprisal (bits) of the passages shared with each song. Random corpus excerpts reach 40 bits on median and 69 bits at the 95th percentile, so only scores well above that mean much.

| Song | Artist | Evidence (bits) | Longest shared passage |
|---|---|---|---|
| Malandragem | Eller Cássia | 61.2 (90th pct) | i – bVII – iv – i – bVII – iv – i – bVII – bVI – i |
| Everytime We Touch | Cascada | 60.1 (88th pct) | bVII – i – bVI – bVII – i – bVI – bIII – bVII – i – bIII – bVII – bVI |
| Imparable | Torres Tommy | 57.5 (85th pct) | bVI – bVII – iv – i – bVII – iv – i – bVII – bVI |
| Bring Me To Life | Evanescence | 55.2 (84th pct) | bVII – i – bIII – bVII – i – bVI – bVII – i – bVI – bVII – i – bVII |
| Lesson Learned | Keys Alicia | 55.1 (84th pct) | i – bVII – iv – i – bVII – iv – i – bVII – bVI |
| Another Day In Paradise | Collins Phil | 55.1 (84th pct) | i – bVII – iv – i – bVII – iv – i – bVII – bVI |
| Al Que Está Sentado | Brunet Marcos | 52.1 (80th pct) | bIII – bVII – i – bIII – bVII – bVI – bVII – i – bVII – i – bIII |
| Que Se Abra El Cielo 1 | Christine D'Clario Marcos Brunet | 50.3 (78th pct) | i – bVI – bVII – i – bVII – i – bVI – bIII – bVII – i |

**By section** (top matches above the null's 95th percentile):

- **0:00–0:20** (instrumental): nothing beyond stock progressions
- **0:20–1:01** (vocal): nothing beyond stock progressions
- **1:01–1:40** (vocal): nothing beyond stock progressions
- **1:40–1:55** (instrumental): nothing beyond stock progressions
- **1:55–2:43** (vocal): nothing beyond stock progressions
- **2:43–3:33** (vocal): nothing beyond stock progressions
- **3:33–4:23** (vocal): nothing beyond stock progressions
- **4:23–5:13** (vocal): nothing beyond stock progressions
- **5:13–6:02** (vocal): nothing beyond stock progressions
- **6:02–6:18** (instrumental): nothing beyond stock progressions

## Melody

Vocal line transcribed from the separated vocal stem and matched (transposition-invariant intervals) against the melody corpus. Control queries (the same phrases inverted, reversed and shuffled) reach 23 bits at the 95th and 25 at the 99th percentile; with ~28 phrases tested, a single score near the 99th percentile is roughly what chance alone gives.

| Time | Phrase (notes) | Best match | Collection | Bits |
|---|---|---|---|---|
| 2:57 | Bb Bb Bb A F A Bb A G G F E D D | Gerstebinden | essenFolksong | 26.2 ⚑ |
| 4:53 | Bb Bb A F A Bb A G G F E D D D | Paddy O'Rafferty's -- Jig | ryansMammoth | 26.1 ⚑ |
| 5:34 | Bb Bb A F A Bb A G G F E D D C | Paddy O'Rafferty's -- Jig | ryansMammoth | 26.1 ⚑ |
| 4:32 | A Bb A G E F F D C F G A G F | My Pretty Mary | oneills1850 | 25.2 ⚑ |
| 4:17 | Bb Bb A F A Bb A G G F E D D C | Paddy O'Rafferty's -- Jig | ryansMammoth | 24.0 |
| 5:09 | F E D D A Bb A Bb G G | Moll Shurkie's -- Jig | ryansMammoth | 21.3 |
| 1:23 | Bb F Bb Bb A F A Bb A G | opus18no3 | beethoven | 20.8 |
| 5:24 | F F Bb A F F G A G F E F | madrigal.3.13 | monteverdi | 20.8 |
| 3:56 | Bb A G E E F F F D C F G G E | Jerman Weizers Frau | essenFolksong | 20.6 |
| 2:29 | F F G F G F D D D A A Bb A G | UND MIT DEN HAENDEN KLAPP | essenFolksong | 20.4 |

## Rhythm

- Beat tracker: 152.0 BPM; tempogram peaks [161.5, 52.7, 78.3, 107.7].
- Chord-duration histogram (beats): {'3': 103, '6': 53, '9': 15, '7': 7, '4': 6, '5': 4} → harmony moves in groups of 3 beats (2.75× chance).
- Closest idiomatic grooves (kick/snare template correlation): 6/8 'Celtic' / Irish-jig rock (kick 1&4, snare 4) (0.64); slow 6/8 / 12/8 ballad (kick 1, snare 4) (0.57); Mediterranean / tarantella 6/8 (kick 1,4 snare 3,6) (0.52)

## Confidence and caveats

- Chords come from a template/HMM recogniser on the full mix; re-checked against the separated instrumental stem, about 83% of chord events agree at triad level. Treat isolated unusual chords (e.g. a lone Cm or D) as possible recognition errors.
- The vocal line is a monophonic pitch track of the separated vocal stem. Octave slips are folded, but ornaments and fast melismas are approximated.
- Corpora: ChoCo covers jazz standards, US charts, Beatles/Queen and similar, worship/pop lead sheets (iReal), and folk. The melody corpus is folk/classical plus ~500 public-domain standards. **Italian popular and cantautorato repertoire and most post-1990 rock/metal melodies are not in it**, so "no match" means "no match in these corpora".

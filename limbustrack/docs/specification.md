# limbustrack 0.1.0: specification

The animated version of this page is [spec-sheet.html](spec-sheet.html): one file, open it in a browser.

Two words for two things: the **step network** is the trained program that looks at the picture; the **vessel network**
is what it draws.

## In and out

| | |
|---|---|
| **Input** | grey video of the conjunctiva through a slit lamp: a recorder's folder of 12- or 16-bit TIFF frames, or frames handed over one by one as (height, width) arrays |
| Made for | 1920 × 632 px at 59 frames/s, 3.26 µm/px. Another pixel size is accepted (`um_per_px`), but has not been tested |
| **Output** | a [`VesselGraph`](graph-schema.md) (JSON): edges with centreline, width, flow direction and confidence; bifurcations, merges and undecided meeting places as nodes; crossovers as records on the two edges that cross; open ends. Also the averaged picture |
| During the video | about four times a second the lines drawn so far, where each head is, and where the newest frame lies |
| Vessel width | from 10 µm. Thinner ones are drawn when they are seen, but the tracker does not aim at them |

## Accuracy

**Test set: `test_V4`.** Eight synthetic recordings of 20 s (patients v561 to v568), never used for training or tuning.
Their vessel networks are known exactly. In six the eye stays on one field, though it drifts, jumps and blinks, and one
of them is out of focus for three quarters of the time. In the other two the eye also makes 5 or 6 large shifts to
other fields, and 26 to 28 % of their frames cannot be placed on the first one.

Measured with this package, recordings read from the disk (`limbustrack track`). All shares are of vessel length.
*Found*: a traced line runs along the true vessel, within 3 px plus a quarter of its width.

| | six recordings, one field | lowest to highest of the six | two with large shifts |
|---|---|---|---|
| found, 10 to 20 µm wide | **86 %** | 76 to 92 % | 92 % |
| found, 20 to 40 µm | **91 %** | | 92 % |
| found, 40 to 80 µm | **85 %** | | 89 % |
| found, over 80 µm | **96 %** | | 98 % |
| found, all from 20 µm | **90 %** | 79 to 96 % | 92 % |
| traced lines that are real | **96 %** | 92 to 98 % | 90 % |
| flow direction given | **88 %** | | 85 % |
| flow direction right, where given | **97 %** | 96 to 97 % | 97 % |
| true bifurcations and merges found | **44 %** of 424 | | 61 % of 111 |
| traced nodes that are real | **47 %** of 399 | | 58 % of 118 |
| nodes given a type: place and type both right | **60 %** of 157 | | 80 % of 51 |
| true crossovers found | **36 %** of 1820 | | 43 % of 460 |
| traced crossovers that are real | **93 %** of 709 | | 84 % of 232 |

**What is missed is mostly faint.** In the six recordings, of vessels 40 to 80 µm wide, 95 % is found where they take
away at least 6 % of the light and 34 % where they take less (veins deep in the tissue, 17 % of the length). At 20 to
40 µm the same two figures are 93 % and 83 %.

**One vessel is rarely one line.** The longest single line covers on average 51 % of a long vessel of 10 to 20 µm, 53 %
at 20 to 40, 50 % at 40 to 80, and 31 % over 80 µm.

Earlier test sets, from the reports on the tracker that this package was made from, without pruning:

| test set | found, from 20 µm | traced lines that are real | flow right, where a direction was given |
|---|---|---|---|
| V2: eight synthetic recordings of 2 s, steady and sharp | 97 % | 99.5 % | 97 % (83 % of the length had one) |
| V3: three of 15 s, with blinks and focus drift | 93 % | 97 % | 99 % (53 % of the length had one) |

**On recordings of people there is no exact truth**, so there is no such table for them. Expect them to be harder than
synthetic ones.

### How far the probabilities can be trusted

On V2, lines rated over 0.97 were right 99.3 % of the time, 0.9 to 0.97: 95 %, 0.75 to 0.9: 83 %, 0.5 to 0.75:
62 %, below 0.5: 28 %. On recordings of people, straight lines along the rows or columns of the image can be rated too
high. In the first 2 to 3 s of a video about a quarter of the drawn length is wrong (V2 and V3).

`speed_um_s` is typically off by about 30 % on synthetic recordings and has not been checked on a person.

## Speed

One recording of an eye, 1920 × 632 px, 59 frames/s, 43 s long, played at its own speed on an NVIDIA
RTX 3080:

| | the original tracker, nothing else running, two runs | this package, other programs running too, one run |
|---|---|---|
| camera frames refused | none | 8 % |
| updates of the vessel network | 3.4 and 3.5 a second | 3.7 a second |
| two thirds of the final length drawn | after 16 s | after 18 s |
| caught up with the video | after 26 and 27 s | after 38 s |
| from then on behind the video, typically | 0.8 and 1.5 s | 0.9 s |
| finished vessel network | 4.1 and 4.4 s after the last frame | 7.9 s after it |

Until it has caught up, the lines lag well behind the newest frame (up to about 20 s in the quiet runs, 28 s
in the other); wide vessels are drawn first. A short video can therefore end before the tracker has caught up: on a
20 s synthetic recording (v561) the finished network came 12 to 13 s after the end. On the original, a larger picture
(1920 × 1200 px at 30 frames/s) gave 3.2 updates a second and stayed about 14 s behind.

**It needs the graphics card to itself.** The two programs do the same work per frame and per step; what differs in
the table is how busy the computer was. This package has not been timed on a quiet computer. When the card is too busy
to place every frame, frames are refused and counted: 4 to 20 % in four runs. The original lets frames wait longer
(up to 2.4 s instead of half a second) and lost 4 % under the heaviest load.

From the disk, the 20 s recordings above took 46 to 69 s each. Without a graphics card, the bundled clip (2.5 s of
480 × 352 px) takes about 2 minutes on four processor threads, five times as long as with one: fine for finished
recordings, far too slow for a camera.

## Hardware

| | |
|---|---|
| live | NVIDIA graphics card of the RTX 3080's class with 3 GB free (2.4 GB used at the peak), 4 GB of main memory (3.1 GB used) |
| recordings on the disk | any computer with Python 3.10 or newer; a card makes it about five times faster |
| weights | two files, 15.6 MB together ([weights.md](weights.md)); trained on synthetic recordings only |

## Known limits

- **Wide vessels can be broken up.** On a 43 s recording of an eye a vein 140 µm wide came out in pieces. Putting pruned
  pieces of wide vessels back cut the gaps in vessels from 120 µm on from 8.3 to 2.0 per cm on twelve synthetic eyes,
  but did not close all of them.
- **The type of a meeting place is weak** (table above): about half of the nodes are in the right place, and two thirds
  of true crossovers are not recorded. Use `confidence` and `p`, and look at the places that matter.
- **Thin and faint vessels are missed more often.**
- **Lines are only checked locally.** After it is drawn, a line is looked at again in small patches. That nudges it
  onto the middle of its vessel; it seldom removes one (0 to 5 stretches per run on a 43 s recording of an eye). Nothing yet asks
  whether the whole vessel network explains the picture. `limbustrack.refine(graph, image)` is the place for such a
  step, and is empty today.
- **One field of view.** When the eye moves on to another part of the conjunctiva, those frames are left out (with a
  warning above 20 %).
- **Live runs differ a little from one another**, because they depend on how busy the computer is. Runs from the disk
  repeat exactly on the same computer. On one whose graphics memory is nearly full, a few lines can differ.

## Same results as the tracker it was made from

With the same counted clock the package and the original were run on a synthetic recording (p401, 885 frames) and on
a 43 s recording of an eye (2552 frames). All 961 and 2276 calls of the step network, every frame's placement, all 827 and 935 lines, and
every edge, junction and crossing of the finished networks were identical.

Since then the package departs from the original in one place, on purpose. A frame taken while the eye moved 4 to 8 px
since the frame before goes into the average but not into the slowly moving average from which the flicker is
measured. Where such a frame was the first to show a part of the view, the original left the moving average there at
zero, so that part flickered as if the blood in it raced, and since the motion map is scaled by its spread over the
whole view, the map was weakened everywhere else too. The package starts the moving average there with that frame. In
the bundled clip 41 of 149 kept frames are of this kind. On the six one-field recordings of `test_V4` the mend found
more (thin vessels 83 → 86 %, true crossovers 34 → 36 %) and drew a little more that is not there (traced lines that
are real 97 → 96 %, typed nodes right 62 → 60 %); the accuracy tables above are measured with it. The confidence and
pruning rules were fitted on runs with the old map and have not been fitted again.

# Count the rides, and check how much they shake

`scripts/ride_watch.py` looks at a ride through a camera or a filmed clip. It counts every time the train goes by, and
measures how much the ride shakes while it does. It needs no AI model and no training.

## Try it with a clip

1. Film a ride for a few minutes. **The camera must not move:** use a tripod, or put the phone down. Start while no train is near.
2. Put the clip in `data/ride_watch/`, for example as `coaster.mp4`. Then run:
   ```bash
   .venv/bin/python scripts/ride_watch.py coaster --clip data/ride_watch/coaster.mp4
   ```
3. Open `data/ride_watch/coaster.png`. It has a line at every 10 percent. Read two or three boxes from it, each as
   LEFT,TOP,WIDTH,HEIGHT:
   - **passing**: a piece of track that only the train crosses, where nobody walks;
   - **shaking**: a support of the ride, with edges or bolts. The train must not drive in front of it;
   - **still**: a building or another thing that never moves. The train must not drive in front of it either.
4. Run it again with your boxes:
   ```bash
   .venv/bin/python scripts/ride_watch.py coaster --clip data/ride_watch/coaster.mp4 --passing 40,30,20,20 --shaking 10,60,15,30 --still 80,5,15,20
   ```

**On the live screen:** start the demo too, in a second Terminal window. The count, the passes an hour and the shake then stand under
the picture.

With a webcam, write `--camera 1` in place of `--clip ...`. All passes of one name go into one table, `data/ride_watch/coaster.csv`.
When the camera moved, use a new name.

## What the words mean

| Word | Meaning |
|---|---|
| LEARNING | Fewer than 23 measured passes. The first 20 show what is normal for this ride |
| AS USUAL | The newest pass did not shake clearly more than normal |
| CHECKING | The newest pass did. One can be chance, so it waits for three in a row |
| MORE THAN USUAL | The last three all did, by half or more. Have the ride inspected, and check that the camera did not move |
| NOT MEASURED | Something stood in front of a box, or there were too few pictures |

Only passes from the same source (camera or clip) and the same picture size are compared with each other.

## When it does not know, it says so

| On the screen and in the report | Meaning |
|---|---|
| Not sure 2 more times | Something came by, or not: the camera jerked, or a train stood there for a minute. The report says "30 to 32" passes |
| Could not see the track for 4 min | The camera hung, pointed elsewhere or was covered. Any number of trains can have passed |
| Few pictures a second | Fewer than about 13: a very fast train can pass between two pictures, without a trace |
| Table not saved: close it in Excel | On Windows, Excel locks an open table. Nothing is lost: the lines are saved as soon as it is closed |

## What it cannot do

- **It does not know when a part will break.** For that it would need measurements from before real failures, and we have none.
  It only says that a ride shakes more than it did before.
- **"AS USUAL" does not mean safe.** It never replaces an inspection.
- **Do not hold the camera by hand.** The count follows a view that wanders slowly. When the camera jerks while something may be passing,
  it counts nothing, says "not sure" and tells you to fix the camera. When it points somewhere else, or something hides the whole view,
  the tool and the live screen say that nothing is counted, until it sees the same place again. The shake needs a camera that stands still.
- A camera sees no shake smaller than about 0.2 to 0.3 pixels. It measures the average over the shakiest second around a pass. With fewer
  than about 10 pictures a second it only counts, and it can miss a very fast train. Many machine faults are smaller and faster than that: those need a vibration sensor bolted to the ride.

## What it was tested with (2027-01-01)
- **A real coaster, filmed by hand** (a stock clip of 32 seconds, [Pexels 3031953](https://www.pexels.com/video/people-enjoying-the-roller-coaster-ride-3031953/)): one train, seen at three
  places of the track. Counted once at every place, with the right length (4 to 6 seconds), and never in the empty sky.
- **A real park filmed with a jerky hand,** 23 seconds in which nothing passes: no false count at five places. It said "not sure" instead.
- Drawn scenes with a known truth: trains close together, clouds, people in front, a shaking camera, a parked train.
- **Not yet:** a camera on a tripod at a real ride for hours, rain, night. That is the next thing to try.

# Escaping a potential well by jiggling

Three small Python/pygame games built around one idea: a particle trapped in a well can be shaken free by pushing it in time with its own swing (resonance), the way thermal kicks eventually knock a particle over an energy barrier. The player supplies the kicks with the left and right keys.

## Requirements

Python 3 with pygame and numpy:

```
pip install pygame numpy
```

Run any game with `python <file>.py`. In every game, R restarts and Esc quits.

## The games

### escape_ball.py: first prototype

A ball rolls in a single well. Hold the arrow key in the direction the ball is moving and switch as it turns round; each well-timed push makes the swing bigger until the ball clears the rim. The curve acts as the ball's potential energy, so the ball cannot leave the wall. With a fourth-power term added to the parabola, the walls stiffen near the rim, so the swing speeds up as the ball climbs.

![escape_ball.py: the ball climbing the well, with heat bar and best-height line](images/escape_ball.png)

### fast_escape.py: the rhythm version

The same idea, tuned to push tapping speed towards the limit of what a person can manage. Each key press (not a hold) is a kick, and the best moment is when the particle sweeps through the centre. The steeper (eighth-power) walls make the swing tempo rise from under 2 taps per second at the bottom to about 11 at the rim, while the timing window shrinks from about ±300 ms to about ±45 ms.

Because the eye cannot follow a swing at that speed, sound and light carry the rhythm. The arrow pad to press lights up on each crossing, and a click sounds in the matching ear, rising in pitch as the particle heats up. A kettle comes to the boil as you climb and whistles near the rim. As the particle heats, it changes from a ball into a wave packet that spreads out along its energy level. Higher up, a rhythm assist pulls the particle into step with your taps, as long as you keep tapping at close to the required rate.

Keys: Left arrow or A, Right arrow or D. C toggles the clicks and K toggles the kettle. Using one hand per key is faster than two fingers of one hand.

![fast_escape.py: the particle as a wave packet near the rim, with rhythm assist active](images/fast_escape.png)

### side_scroller.py: valleys and steering

A 60-second run across randomly generated terrain, carrying over the kicks, rhythm assist and sounds from fast_escape.py. Later valleys are narrower, so the tempo rises as you travel. To choose a direction, hold one key longer than the other across each swing: the imbalance becomes a lean, which tilts the valley so the particle climbs higher on that side. Each far crest is usually higher than the one you came over, so without a lean you slide back. A thin line shows how far the particle will reach on each side, and a crest's flag turns green when you are about to go over it.

![side_scroller.py: leaning right in valley 6; the tilted reach line rises towards the next crest](images/side_scroller.png)

## Tuning

Each file opens with a block of settings: tempo range, kick size, friction (or energy lost per swing), assist strength and, in side_scroller.py, lean strength and terrain shape. The defaults were tuned with simulated players of varying timing accuracy. They have not been tuned by real players yet, so expect to adjust them.


### Planned improvements

- Series of valleys of different sizes to illustrate escape times being shorter in shallower wells
- Stochasticity
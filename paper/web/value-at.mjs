// The value of a track (pitch, one formant, intensity, harmonicity) at a time.
//
// Interpolates between the two frames around the time, like pf_at in Praatfan's
// R package. The result is NaN if one of the two frames has no value, for example
// next to an unvoiced frame, so values never bridge a gap. Up to half a time step
// before the first frame or after the last, it is that frame's value; further
// away, it is NaN.
//
// times, values: what the track's times() and values() return, or for formants
// times() and formant_values(number). time: in seconds.
export function valueAt(times, values, time) {
  const last = times.length - 1;
  if (last < 0) return NaN;
  // The small addition allows for rounding
  const halfStep = (last > 0 ? (times[1] - times[0]) / 2 : 0) + 1e-12;
  if (!(time >= times[0] - halfStep && time <= times[last] + halfStep)) return NaN;
  if (time <= times[0]) return values[0];
  if (time >= times[last]) return values[last];

  const after = times.findIndex((t) => t > time);
  const before = after - 1;
  const weight = (time - times[before]) / (times[after] - times[before]);
  // Exactly on a frame, a missing value in the next one does not matter
  if (weight === 0) return values[before];
  return values[before] * (1 - weight) + values[after] * weight;
}

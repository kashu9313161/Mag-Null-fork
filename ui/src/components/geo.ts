const EARTH_RADIUS_M = 6_371_000;

/** Points on a circle of `radiusM` around (lat, lon), as [lat, lon] degrees.
 *
 *  Uses the spherical "destination point" formula: walk distance d on bearing
 *  theta from the centre. Starts due north and goes clockwise. Accurate to well
 *  under 1 % at tens of km, plenty for an estimate overlay. */
export function circlePoints(lat: number, lon: number, radiusM: number, n = 180): [number, number][] {
  const phi1 = (lat * Math.PI) / 180;
  const lam1 = (lon * Math.PI) / 180;
  const delta = radiusM / EARTH_RADIUS_M; // angular distance
  const out: [number, number][] = [];
  for (let k = 0; k < n; k++) {
    const theta = (2 * Math.PI * k) / n;
    const phi2 = Math.asin(Math.sin(phi1) * Math.cos(delta) + Math.cos(phi1) * Math.sin(delta) * Math.cos(theta));
    const lam2 =
      lam1 + Math.atan2(Math.sin(theta) * Math.sin(delta) * Math.cos(phi1), Math.cos(delta) - Math.sin(phi1) * Math.sin(phi2));
    out.push([(phi2 * 180) / Math.PI, (lam2 * 180) / Math.PI]);
  }
  return out;
}

// Shared metric basketball court rulebook specs (NBA, WNBA, NCAA, FIBA).
// Zero external dependencies so both Three.js scene and pure-JS calibration/tests share one source of truth.

export const FT = 0.3048;

export const LEAGUE_SPECS = {
  nba: {
    length: 94 * FT, width: 50 * FT, laneWidth: 16 * FT, ftDist: 19 * FT,
    basketDist: 5.25 * FT, backboardDist: 4 * FT, bbWidth: 6 * FT, bbHeight: 3.5 * FT,
    bbBottom: 9.5 * FT, rimHeight: 10 * FT, ftRadius: 6 * FT, restrictedRadius: 4 * FT,
    centerRadius: 6 * FT, threeRadius: 23.75 * FT, threeCorner: 22 * FT,
  },
  wnba: {
    length: 94 * FT, width: 50 * FT, laneWidth: 16 * FT, ftDist: 19 * FT,
    basketDist: 5.25 * FT, backboardDist: 4 * FT, bbWidth: 6 * FT, bbHeight: 3.5 * FT,
    bbBottom: 9.5 * FT, rimHeight: 10 * FT, ftRadius: 6 * FT, restrictedRadius: 4 * FT,
    centerRadius: 6 * FT, threeRadius: 22.146 * FT, threeCorner: 22 * FT,
  },
  ncaa: {
    length: 94 * FT, width: 50 * FT, laneWidth: 12 * FT, ftDist: 19 * FT,
    basketDist: 5.25 * FT, backboardDist: 4 * FT, bbWidth: 6 * FT, bbHeight: 3.5 * FT,
    bbBottom: 9.5 * FT, rimHeight: 10 * FT, ftRadius: 6 * FT, restrictedRadius: 4 * FT,
    centerRadius: 6 * FT, threeRadius: 6.75, threeCorner: 6.60,
  },
  fiba: {
    length: 28.0, width: 15.0, laneWidth: 4.9, ftDist: 5.8,
    basketDist: 1.575, backboardDist: 1.2, bbWidth: 1.8, bbHeight: 1.05,
    bbBottom: 2.90, rimHeight: 10 * FT, ftRadius: 1.8, restrictedRadius: 1.25,
    centerRadius: 1.8, threeRadius: 6.75, threeCorner: 6.60,
  },
};

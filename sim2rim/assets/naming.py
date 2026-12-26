"""Unified fictional name generator (teams, brands, sponsors, players) with copyright/profanity blocklists."""
from __future__ import annotations

_ONSET = ["b", "br", "d", "dr", "f", "g", "gr", "h", "j", "k", "kr", "l", "m", "n", "p", "pr", "qu", "r", "s", "sk",
          "st", "t", "tr", "v", "w", "z", "th", "k", "v", "z", "l", "m", "r", "t", "d", "n"]
_VOWEL = ["a", "e", "i", "o", "u", "a", "o", "e", "a", "o", "i", "y", "ae", "io"]
_CODA = ["", "", "", "", "", "n", "r", "l", "x", "s", "m", "k", "th", "v", "z", "n", "r", "l"]
_CITY_SUFFIX = ["ton", "ville", "burg", "mont", "dale", "haven", "wick", "vale", "stad", "ora", "ia", "mar", "gard", "holm"]
_CITY_FORMS = ["{}", "{}", "{}", "Port {}", "{} Bay", "New {}", "{} City", "Lake {}", "{} Heights", "Fort {}"]
_NICK_SUFFIX = ["s", "s", "ers", "ons", "ars", "ix", "oks", "ins", "aks", "ors", "ex"]

SPONSOR_KINDS = ["AIR", "BANK", "TEL", "MOTORS", "ENERGY", "FOODS", "LABS", "MOBILE", "TIRES", "WATER", "GROUP",
                 "TECH", "HOTELS", "FREIGHT", "SOLAR", "DAIRY", "TOOLS", "OPTICS"]
TITLE_KINDS = ["CHAMPIONS", "LEAGUE CHAMPIONS", "CUP WINNERS", "DIVISION TITLE", "FINALISTS", "CONFERENCE CHAMPIONS"]

_BLOCK_WORDS = {
    "lakers", "suns", "rams", "sixers", "reds", "stars", "sox", "titans", "ravens", "pistons", "texans", "padres",
    "marlins", "brewers", "rangers", "tigers", "panthers", "bengals", "devils", "makers", "raiders", "kings", "nets",
    "jets", "mavs", "cavs", "pels", "dons", "zags", "dukes", "hens", "colts", "magic", "heat", "jazz", "bulls", "hawks",
    "marvel", "lux", "satan", "satans", "dex", "velux", "toro", "oxo", "luxor", "dalton", "trenton", "benton",
    "kenton", "milton", "boston", "houston", "dayton", "denver", "dallas", "vegas", "miami", "paris", "milan",
    "turin", "berlin", "london", "cortez", "torres", "silva", "martin", "jensen", "ortiz", "kari", "kazan", "velez",
}
_BLOCK_SUB = (
    "nike", "adid", "pepsi", "coke", "cola", "ford", "visa", "sony", "kia", "audi", "puma", "fila", "lego", "ikea",
    "nokia", "rolex", "tesla", "intel", "dell", "shell", "mobil", "exxon", "amex", "mars", "nivea", "dove", "oreo",
    "fanta", "sprite", "lexus", "mazda", "honda", "volvo", "saab", "fiat", "opel", "asus", "acer", "xerox", "kodak",
    "casio", "sega", "atari", "nasa", "espn", "nba", "fiba", "ncaa", "wnba", "spald", "wilson", "molten", "reebok",
    "jordan", "gator", "laker", "celtic", "bull", "knick", "spur", "warrior", "clipper", "rocket", "pacer", "raptor",
    "wizard", "hornet", "thunder", "blazer", "nugget", "grizzl", "pelican", "maverick", "wolves", "cavalier",
    "ass", "fuk", "fuc", "shit", "sex", "nazi", "dik", "kok", "piss", "tit", "cum", "fag", "nig", "kkk", "hell",
    "kil", "die", "rap", "satan", "lux", "jew", "homo", "anal", "dam",
)
_BLOCK_ABBR = set(
    "ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS "
    "TOR UTA WAS CON LVA LAS NYL PHO SEA GSV VAN NOL KAN NBA NFL MLB NHL MLS TNT ABC CBS NBC FOX HBO DHL KIA AMD "
    "SAP UBS BBC CNN USA IBM UPS KFC BMW ASS SEX FAG KKK FBI CIA NSA GOD BRA GAY HIM HER DIE PIG FAT BUM".split()
)


def _ok_word(w: str) -> bool:
    s = w.lower().replace(" ", "")
    return s not in _BLOCK_WORDS and not any(b in s for b in _BLOCK_SUB)


def fake_word(rng, n_syl: int = 2, suffix: str = "", max_len: int = 11) -> str:
    """Pronounceable fictional word (lowercase), filtered against blocklists."""
    for _ in range(80):
        w = "".join(
            _ONSET[int(rng.integers(len(_ONSET)))] + _VOWEL[int(rng.integers(len(_VOWEL)))]
            + _CODA[int(rng.integers(len(_CODA)))]
            for _ in range(n_syl)
        ) + suffix
        if _ok_word(w) and 4 <= len(w) <= max_len:
            return w
    return "zorvax" + suffix


def brand_name(rng) -> str:
    """Fictional uppercase company/brand name."""
    for _ in range(20):
        w = fake_word(rng, int(rng.integers(2, 4)), max_len=9).upper()
        if _ok_word(w):
            return w
    return "ZORVAX"


def player_name(rng) -> str:
    """Fictional uppercase player surname (4-9 letters)."""
    return fake_word(rng, int(rng.choice([2, 2, 2, 3])), max_len=9).upper()


def make_abbr(rng, city: str) -> str:
    """Three-letter club code avoiding real team and profanity codes."""
    letters = [ch for ch in city.upper() if ch.isalpha()]
    if len(letters) < 3:
        return "ZVX"
    cons = [ch for ch in letters[1:] if ch not in "AEIOUY"]
    cands = ["".join(letters[:3])]
    if len(cons) >= 2:
        cands += [letters[0] + cons[0] + cons[1], letters[0] + cons[0] + cons[-1]]
    cands += [letters[0] + letters[2] + letters[-1], letters[0] + letters[1] + "X", letters[0] + "Z" + letters[-1]]
    start = int(rng.integers(min(3, len(cands)))) if rng is not None else 0
    for i in [start, *range(len(cands))]:
        if len(cands[i]) == 3 and cands[i] not in _BLOCK_ABBR:
            return cands[i]
    return "ZVX"


def team_identity(rng, primary=(0.8, 0.1, 0.1), secondary=(0.97, 0.97, 0.95)) -> dict:
    """Canonical fictional team identity: city, nickname, name, abbr, primary, secondary, accent, founded."""
    from .gfx import DARK, LIGHT, luminance, mix_rgb

    stem = fake_word(rng, 2 if rng.random() < 0.75 else 1, _CITY_SUFFIX[int(rng.integers(len(_CITY_SUFFIX)))])
    form = _CITY_FORMS[int(rng.integers(len(_CITY_FORMS)))]
    if form != "{}":
        stem = fake_word(rng, 2, max_len=7)
    city = form.format(stem.capitalize())
    nick = fake_word(rng, 2, _NICK_SUFFIX[int(rng.integers(len(_NICK_SUFFIX)))], max_len=8).capitalize()
    f3 = lambda c: [round(float(v), 4) for v in c[:3]]
    p, s = f3(primary), f3(secondary)
    if luminance(s) > 0.7:
        accent = f3(mix_rgb(p, (0, 0, 0), 0.75)) if luminance(p) > 0.05 else [0.6, 0.62, 0.65]
    elif luminance(s) < 0.05 and luminance(p) < 0.25:
        accent = f3(LIGHT)
    else:
        accent = f3(LIGHT if rng.random() < 0.7 else DARK)
    abbr = make_abbr(rng, stem if form != "{}" else city)
    return dict(city=city, nickname=nick, name=f"{city} {nick}", abbr=abbr,
                primary=p, secondary=s, accent=accent, founded=int(rng.integers(1921, 2012)))

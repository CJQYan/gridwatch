"""Texas counties and cities -> ERCOT weather zones.

ERCOT assigns customers to its eight weather zones by ZIP code (Load Profiling Guide, Appendix D, "ZipToZone"),
not by county, so this county table is an approximation built from ERCOT's weather-zone map. Counties marked
`border=True` sit on a zone edge or are only partly inside ERCOT; their customers can be split between zones or
grids. Counties outside ERCOT are served by the Southwest Power Pool (SPP: most of the Panhandle and the
north-east corner), MISO (Entergy Texas, the south-east corner) or the Western Interconnection (El Paso).
"""
from __future__ import annotations

import difflib
import re

ZONES = ["Coast", "East", "Far West", "North", "North Central", "South Central", "Southern", "West"]
EIA_SUBBA = {"COAS": "Coast", "EAST": "East", "FWES": "Far West", "NRTH": "North", "NCEN": "North Central",
             "SCEN": "South Central", "SOUT": "Southern", "WEST": "West"}
ZONE_AREA = {
    "Coast": "Houston, Galveston, Victoria",
    "East": "Tyler, Lufkin, Bryan-College Station",
    "Far West": "Midland, Odessa, the Permian Basin, Big Bend",
    "North": "Wichita Falls, Paris, the Red River",
    "North Central": "Dallas-Fort Worth, Waco",
    "South Central": "Austin, San Antonio, the Hill Country",
    "Southern": "Corpus Christi, Laredo, the Rio Grande Valley",
    "West": "Abilene, San Angelo, Lubbock",
}
OUTSIDE = {
    "SPP": "the Southwest Power Pool (SPP), not ERCOT",
    "MISO": "MISO (Entergy Texas), not ERCOT",
    "WECC": "the Western Interconnection (El Paso Electric), not ERCOT",
}

# zone codes: C Coast, E East, FW Far West, N North, NC North Central, SC South Central, S Southern, W West;
# SPP / MISO / WECC = outside ERCOT. A trailing * marks a border county (zone edge or partly outside ERCOT).
_COUNTY_CODES = """
Anderson E|Andrews FW|Angelina E|Aransas S|Archer N|Armstrong SPP|Atascosa SC*|Austin C*|Bailey SPP|Bandera SC
Bastrop SC|Baylor N|Bee S|Bell NC*|Bexar SC|Blanco SC|Borden FW*|Bosque NC|Bowie SPP|Brazoria C|Brazos E*
Brewster FW|Briscoe SPP|Brooks S|Brown W|Burleson SC*|Burnet SC|Caldwell SC|Calhoun C*|Callahan W|Cameron S
Camp E*|Carson SPP|Cass SPP|Castro SPP|Chambers C*|Cherokee E|Childress N*|Clay N|Cochran SPP|Coke W|Coleman W
Collin NC|Collingsworth SPP|Colorado C*|Comal SC|Comanche NC*|Concho W|Cooke NC*|Coryell NC*|Cottle N*|Crane FW
Crockett FW*|Crosby SPP*|Culberson FW*|Dallam SPP|Dallas NC|Dawson FW*|Deaf Smith SPP|Delta N*|Denton NC
DeWitt SC*|Dickens N*|Dimmit S|Donley SPP|Duval S|Eastland W*|Ector FW|Edwards W*|Ellis NC|El Paso WECC|Erath NC
Falls NC|Fannin NC*|Fayette SC|Fisher W|Floyd SPP|Foard N|Fort Bend C|Franklin E*|Freestone NC*|Frio SC*
Gaines SPP*|Galveston C|Garza W*|Gillespie SC|Glasscock FW|Goliad S*|Gonzales SC|Gray SPP|Grayson NC|Gregg E*
Grimes E*|Guadalupe SC|Hale SPP|Hall SPP*|Hamilton NC|Hansford SPP|Hardeman N|Hardin MISO|Harris C|Harrison SPP*
Hartley SPP|Haskell W|Hays SC|Hemphill SPP|Henderson E|Hidalgo S|Hill NC|Hockley SPP*|Hood NC|Hopkins E*
Houston E|Howard FW|Hudspeth WECC|Hunt NC|Hutchinson SPP|Irion W|Jack NC*|Jackson C|Jasper MISO|Jeff Davis FW
Jefferson MISO|Jim Hogg S|Jim Wells S|Johnson NC|Jones W|Karnes SC*|Kaufman NC|Kendall SC|Kenedy S|Kent W*
Kerr SC|Kimble W|King N|Kinney S*|Kleberg S|Knox N|Lamar N*|Lamb SPP|Lampasas SC*|La Salle S|Lavaca SC*|Lee SC
Leon E|Liberty C*|Limestone NC*|Lipscomb SPP|Live Oak S|Llano SC|Loving FW|Lubbock W*|Lynn SPP*|Madison E
Marion SPP|Martin FW|Mason W*|Matagorda C|Maverick S|McCulloch W|McLennan NC|McMullen S|Medina SC|Menard W
Midland FW|Milam SC*|Mills W*|Mitchell W|Montague N|Montgomery C*|Moore SPP|Morris SPP*|Motley N*|Nacogdoches E
Navarro NC|Newton MISO|Nolan W|Nueces S|Ochiltree SPP|Oldham SPP|Orange MISO|Palo Pinto NC|Panola SPP*|Parker NC
Parmer SPP|Pecos FW|Polk E*|Potter SPP|Presidio FW|Rains E*|Randall SPP|Reagan FW*|Real SC*|Red River N*
Reeves FW|Refugio S|Roberts SPP|Robertson E*|Rockwall NC|Runnels W|Rusk E*|Sabine MISO|San Augustine MISO
San Jacinto MISO*|San Patricio S|San Saba W*|Schleicher W|Scurry W|Shackelford W|Shelby SPP*|Sherman SPP|Smith E
Somervell NC|Starr S|Stephens NC*|Sterling W|Stonewall W|Sutton W|Swisher SPP|Tarrant NC|Taylor W|Terrell FW
Terry SPP*|Throckmorton N*|Titus E*|Tom Green W|Travis SC|Trinity E*|Tyler MISO*|Upshur E*|Upton FW|Uvalde SC*
Val Verde S*|Van Zandt E*|Victoria C*|Walker E*|Waller C|Ward FW|Washington SC*|Webb S|Wharton C|Wheeler SPP
Wichita N|Wilbarger N|Willacy S|Williamson SC|Wilson SC|Winkler FW|Wise NC|Wood E*|Yoakum SPP|Young N|Zapata S
Zavala S
"""
_CODE = {"C": "Coast", "E": "East", "FW": "Far West", "N": "North", "NC": "North Central", "SC": "South Central",
         "S": "Southern", "W": "West", "SPP": "SPP", "MISO": "MISO", "WECC": "WECC"}

COUNTIES: dict[str, tuple[str, bool]] = {}   # county -> (zone or outside-grid code, border)
for _item in re.split(r"[|\n]", _COUNTY_CODES):
    _item = _item.strip()
    if _item:
        _name, _code = _item.rsplit(" ", 1)
        COUNTIES[_name] = (_CODE[_code.rstrip("*")], _code.endswith("*"))

# larger cities and towns -> county (the county decides the zone)
CITIES = {
    "Houston": "Harris", "Pasadena": "Harris", "Baytown": "Harris", "Katy": "Harris", "Humble": "Harris",
    "Spring": "Harris", "Cypress": "Harris", "Tomball": "Harris", "Sugar Land": "Fort Bend",
    "Missouri City": "Fort Bend", "Richmond": "Fort Bend", "Rosenberg": "Fort Bend", "Pearland": "Brazoria",
    "Lake Jackson": "Brazoria", "Freeport": "Brazoria", "Alvin": "Brazoria", "League City": "Galveston",
    "Galveston": "Galveston", "Texas City": "Galveston", "Friendswood": "Galveston", "The Woodlands": "Montgomery",
    "Conroe": "Montgomery", "Victoria": "Victoria", "Bay City": "Matagorda", "Port Lavaca": "Calhoun",
    "El Campo": "Wharton", "Dallas": "Dallas", "Irving": "Dallas", "Garland": "Dallas", "Mesquite": "Dallas",
    "Richardson": "Dallas", "Grand Prairie": "Dallas", "Carrollton": "Dallas", "Fort Worth": "Tarrant",
    "Arlington": "Tarrant", "Mansfield": "Tarrant", "Euless": "Tarrant", "Bedford": "Tarrant", "Keller": "Tarrant",
    "Plano": "Collin", "Frisco": "Collin", "McKinney": "Collin", "Allen": "Collin", "Wylie": "Collin",
    "Denton": "Denton", "Lewisville": "Denton", "Flower Mound": "Denton", "Little Elm": "Denton",
    "Rockwall": "Rockwall", "Waxahachie": "Ellis", "Cleburne": "Johnson", "Burleson": "Johnson",
    "Weatherford": "Parker", "Granbury": "Hood", "Stephenville": "Erath", "Corsicana": "Navarro",
    "Sherman": "Grayson", "Denison": "Grayson", "Greenville": "Hunt", "Waco": "McLennan", "Temple": "Bell",
    "Killeen": "Bell", "Belton": "Bell", "Harker Heights": "Bell", "Copperas Cove": "Coryell",
    "Mineral Wells": "Palo Pinto", "Austin": "Travis", "Pflugerville": "Travis", "Round Rock": "Williamson",
    "Cedar Park": "Williamson", "Georgetown": "Williamson", "Leander": "Williamson", "Hutto": "Williamson",
    "San Marcos": "Hays", "Kyle": "Hays", "Buda": "Hays", "Bastrop": "Bastrop",
    "Lockhart": "Caldwell", "San Antonio": "Bexar", "New Braunfels": "Comal", "Seguin": "Guadalupe",
    "Schertz": "Guadalupe", "Boerne": "Kendall", "Kerrville": "Kerr", "Fredericksburg": "Gillespie",
    "Marble Falls": "Burnet", "Uvalde": "Uvalde", "Brenham": "Washington", "La Grange": "Fayette",
    "Corpus Christi": "Nueces", "Portland": "San Patricio", "Rockport": "Aransas", "Kingsville": "Kleberg",
    "Alice": "Jim Wells", "Beeville": "Bee", "Laredo": "Webb", "Brownsville": "Cameron", "Harlingen": "Cameron",
    "McAllen": "Hidalgo", "Edinburg": "Hidalgo", "Mission": "Hidalgo", "Pharr": "Hidalgo", "Weslaco": "Hidalgo",
    "Rio Grande City": "Starr", "Eagle Pass": "Maverick", "Del Rio": "Val Verde", "Midland": "Midland",
    "Odessa": "Ector", "Big Spring": "Howard", "Pecos": "Reeves", "Monahans": "Ward", "Andrews": "Andrews",
    "Fort Stockton": "Pecos", "Alpine": "Brewster", "Marfa": "Presidio", "Lamesa": "Dawson", "Abilene": "Taylor",
    "San Angelo": "Tom Green", "Brownwood": "Brown", "Sweetwater": "Nolan", "Snyder": "Scurry",
    "Lubbock": "Lubbock", "Wichita Falls": "Wichita", "Vernon": "Wilbarger", "Graham": "Young", "Paris": "Lamar",
    "Tyler": "Smith", "Lufkin": "Angelina", "Nacogdoches": "Nacogdoches", "Palestine": "Anderson",
    "Athens": "Henderson", "Jacksonville": "Cherokee", "Longview": "Gregg", "Kilgore": "Gregg",
    "Henderson": "Rusk", "Sulphur Springs": "Hopkins", "Mount Pleasant": "Titus", "Huntsville": "Walker",
    "Bryan": "Brazos", "College Station": "Brazos", "Livingston": "Polk", "El Paso": "El Paso",
    "Amarillo": "Potter", "Canyon": "Randall", "Pampa": "Gray", "Borger": "Hutchinson", "Dumas": "Moore",
    "Hereford": "Deaf Smith", "Plainview": "Hale", "Levelland": "Hockley", "Beaumont": "Jefferson",
    "Port Arthur": "Jefferson", "Orange": "Orange", "Texarkana": "Bowie", "Marshall": "Harrison",
}

ZONE_ALIASES = {
    "coast": "Coast", "coastal": "Coast", "gulf coast": "Coast",
    "east": "East", "east texas": "East",
    "far west": "Far West", "farwest": "Far West", "far west texas": "Far West", "permian": "Far West",
    "permian basin": "Far West", "west texas": "Far West",
    "north": "North", "north texas": "North",
    "north central": "North Central", "dfw": "North Central", "dallas fort worth": "North Central",
    "metroplex": "North Central",
    "south central": "South Central", "central texas": "South Central", "hill country": "South Central",
    "southern": "Southern", "south": "Southern", "south texas": "Southern", "rio grande valley": "Southern",
    "the valley": "Southern", "valley": "Southern",
    "west": "West", "west central texas": "West",
}


def _basic(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("-", " ").replace(".", " ").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()


def _norm(s: str) -> str:
    s = re.sub(r"\b(county|cnty|co|tx|texas|city|of|weather|zone|region|area)\b", " ", _basic(s))
    return re.sub(r"\s+", " ", s).strip()


_COUNTY_KEYS = {_norm(c): c for c in COUNTIES}
_CITY_KEYS = {_norm(c): c for c in CITIES}
_ZONE_KEYS = {**{_norm(z): z for z in ZONES}, **{_norm(k): v for k, v in ZONE_ALIASES.items()}}
_ZONE_FULL = {_basic(k): v for k, v in ZONE_ALIASES.items()}


def resolve(place: str) -> dict:
    """Find what a place name refers to. Returns a dict with kind ('zone', 'county', 'city', 'all' or
    'unknown'), zone (a weather zone, None if outside ERCOT or unknown), and details for the message."""
    raw = (place or "").strip()
    full = _basic(raw)
    if full in ("", "all", "all zones", "every zone", "each zone", "zones", "texas", "ercot", "statewide",
                "all weather zones"):
        return {"kind": "all", "zone": None, "query": raw}
    if full in _ZONE_FULL:                      # "west texas", "east texas", "central texas" ...
        return _result("zone", _ZONE_FULL[full], raw)
    says_county = bool(re.search(r"\b(county|cnty)\b", full))
    key = _norm(raw)
    order = (("county", _COUNTY_KEYS), ("city", _CITY_KEYS), ("zone", _ZONE_KEYS)) if says_county else \
        (("zone", _ZONE_KEYS), ("city", _CITY_KEYS), ("county", _COUNTY_KEYS))
    for kind, table in order:
        if key in table:
            return _result(kind, table[key], raw)
    # tolerate small typos ("Travs county", "Corpus Cristi")
    for kind, table in order:
        close = difflib.get_close_matches(key, list(table), n=1, cutoff=0.84)
        if close:
            out = _result(kind, table[close[0]], raw)
            out["matched_from"] = raw
            return out
    return {"kind": "unknown", "zone": None, "query": raw}


def _result(kind: str, name: str, raw: str) -> dict:
    if kind == "zone":
        return {"kind": "zone", "zone": name, "query": raw}
    county = CITIES[name] if kind == "city" else name
    zone, border = COUNTIES[county]
    out = {"kind": kind, "name": name, "county": county, "border": border, "query": raw}
    if zone in OUTSIDE:
        out.update(zone=None, outside=OUTSIDE[zone])
    else:
        out["zone"] = zone
    return out


def counties_in(zone: str, limit: int = 12) -> list[str]:
    """A few counties of a zone (the ones not on its edge first), for describing it."""
    core = [c for c, (z, b) in COUNTIES.items() if z == zone and not b]
    edge = [c for c, (z, b) in COUNTIES.items() if z == zone and b]
    return (core + edge)[:limit]

"""Field marks and palette for the second edition of the ORNIS illustrated birds.

Each palette is specified separately, including the two crows. The head pattern
and wing pattern are drawn in birds.py. Colours denote the sunlit midtones.
"""

from typing import NamedTuple


class Plumage(NamedTuple):
    shape: str
    bill: str
    crown: str
    cheek: str
    back: str
    remiges: str
    chest: str
    belly: str
    beak: str = "394256"


INK = "211d35"
BLACK = "2b3147"
MILK = "fff2d5"
WHITE = "fffbe9"
PEACH = "ef9345"
LEMON = "ffd644"
BLUE = "4285cf"
RED = "e9473d"
CHESTNUT = "b85e38"
PINE = "206a64"

# shape, bill, crown, cheek, back, remiges, chest, belly, [beak]
FEATHERS = {
    "tree_sparrow": Plumage(
        "round", "cone", "ad5634", MILK, "be7440", "694039", "efd3a4", MILK
    ),
    "brown_eared_bulbul": Plumage(
        "long", "spear", "7e8aa3", "a8acb9", "6e768c", "4d5169", "9a8c91", "e7decc"
    ),
    "japanese_tit": Plumage(
        "round", "short", BLACK, WHITE, "a3ab51", "43516d", "f6e6ac", MILK
    ),
    "oriental_magpie": Plumage(
        "magpie", "corvid", BLACK, BLACK, WHITE, "236388", BLACK, WHITE
    ),
    "oriental_turtle_dove": Plumage(
        "dove", "fine", "a99ca7", "edc7ae", "b66747", "5b4a55", "cf9280", "edc5a5"
    ),
    "feral_pigeon": Plumage(
        "dove", "dove", "778aa6", "637395", "a1b0c4", "596284", "64567e", "a5a8b5"
    ),
    "daurian_redstart": Plumage(
        "upright", "fine", "b9cee0", BLACK, "535468", BLACK, "ff9133", "ffb54a"
    ),
    "varied_tit": Plumage(
        "round", "short", BLACK, "ffe8b1", "ca6939", "567b9c", "e0813c", "ee9b4c"
    ),
    "marsh_tit": Plumage(
        "round", "short", "37313e", WHITE, "ad9273", "6b6060", "f6e5c7", MILK
    ),
    "azure_winged_magpie": Plumage(
        "magpie", "corvid", BLACK, "efe3cd", "7bbcec", "5089c6", "e8d4c0", MILK
    ),
    "vinous_throated_parrotbill": Plumage(
        "tit",
        "hook",
        "cc6a36",
        "f4c693",
        "d38749",
        "954934",
        "daa278",
        "f6d6a2",
        "9a6449",
    ),
    "long_tailed_tit": Plumage(
        "longtail", "tiny", WHITE, WHITE, "daa288", "32374d", WHITE, "f9e5d4"
    ),
    "large_billed_crow": Plumage(
        "crow",
        "arched",
        "3c4668",
        "323957",
        "33385c",
        "23273c",
        "2a3151",
        "292b42",
        "30354d",
    ),
    "eurasian_nuthatch": Plumage(
        "flat", "spear", "759aba", MILK, "6a89ae", "476288", "ffdc9e", "efa65a"
    ),
    "oriental_greenfinch": Plumage(
        "round",
        "cone",
        "aaa63e",
        "c1b955",
        "9a9a3d",
        "555454",
        "d4bd47",
        "f8de6b",
        "efc38a",
    ),
    "coal_tit": Plumage(
        "tiny", "short", BLACK, WHITE, "7a8796", "48556f", "efe3cc", MILK
    ),
    "japanese_pygmy_woodpecker": Plumage(
        "climb", "chisel", "846053", MILK, "735245", "493b43", "e1bb89", "f4d8a6"
    ),
    "eurasian_jay": Plumage(
        "long", "corvid", "d89375", "eab597", "d09079", "393447", "df987b", "fad3ac"
    ),
    "brambling": Plumage(
        "round", "cone", "474252", "3e3849", PEACH, BLACK, "ff9139", WHITE, "e8bd77"
    ),
    "yellow_throated_bunting": Plumage(
        "upright", "cone", BLACK, BLACK, "a86942", "614341", LEMON, MILK, "bea08b"
    ),
    "warbling_white_eye": Plumage(
        "tiny", "fine", "b6c731", "9fad2e", "91aa36", "697737", LEMON, WHITE
    ),
    "carrion_crow": Plumage(
        "crow", "corvid", "323953", "2a314a", "323751", "26273a", "2c2e46", "28293f"
    ),
    "great_spotted_woodpecker": Plumage(
        "climb", "chisel", BLACK, MILK, BLACK, "252837", MILK, "efe1bc"
    ),
    "gray_headed_woodpecker": Plumage(
        "climb", "chisel", "9ba7ae", "c9d1cc", "9ca639", "5b733a", "cccd96", "ebe1b2"
    ),
    "white_backed_woodpecker": Plumage(
        "climb", "chisel", RED, WHITE, BLACK, BLACK, "ebe1c8", "f3d5ae"
    ),
    "ring_necked_pheasant": Plumage(
        "pheasant", "hook", PINE, PINE, "d5843e", "884934", "af472e", "78352e", "f9cf8a"
    ),
    "white_cheeked_starling": Plumage(
        "upright",
        "spear",
        BLACK,
        WHITE,
        "657088",
        "3a4358",
        "535969",
        "a8abb2",
        "ff9a3c",
    ),
    "bull_headed_shrike": Plumage(
        "long", "hook", "ca753f", MILK, "8c91a0", BLACK, "edc995", MILK
    ),
    "pale_thrush": Plumage(
        "thrush",
        "fine",
        "87716b",
        "b59a84",
        "9d7460",
        "624d4b",
        "c19b80",
        WHITE,
        "bd8041",
    ),
    "naumanns_thrush": Plumage(
        "thrush",
        "fine",
        "986953",
        "c27b47",
        "9a7050",
        "654843",
        "e6b17e",
        MILK,
        "b97742",
    ),
    "dusky_thrush": Plumage(
        "thrush", "fine", "5d4241", "774a36", "bb5e37", "69423a", MILK, MILK, "b5783c"
    ),
    "gray_backed_thrush": Plumage(
        "thrush",
        "fine",
        "7489a6",
        "8b9db2",
        "7285a3",
        "485773",
        "9ba6b3",
        WHITE,
        "dc9344",
    ),
    "whites_thrush": Plumage(
        "thrush",
        "fine",
        "ca883d",
        "f3cc87",
        "bd763b",
        "654339",
        "ffdda0",
        MILK,
        "a5774a",
    ),
    "chinese_grosbeak": Plumage(
        "round", "heavy", BLACK, BLACK, "7d6761", BLACK, "b7987b", "ddc5af", "ffc343"
    ),
    "hawfinch": Plumage(
        "beefy",
        "heavy",
        "ae532a",
        "e99555",
        "8e4741",
        BLACK,
        "e0a581",
        "f4be94",
        "a8b4c2",
    ),
    "rustic_bunting": Plumage(
        "upright", "cone", "52403e", BLACK, "a75534", "643c36", WHITE, MILK, "daa583"
    ),
    "meadow_bunting": Plumage(
        "long",
        "cone",
        "aba9b1",
        "e4ded2",
        "b35434",
        "733f39",
        "e9c7a3",
        "f2ac6d",
        "b99286",
    ),
    "black_faced_bunting": Plumage(
        "upright",
        "cone",
        "9d9f4c",
        "c9bd57",
        "a4853c",
        "695637",
        "e1ca48",
        "f6dc54",
        "b49273",
    ),
    "eurasian_wren": Plumage(
        "wren", "fine", "b77445", "cf9463", "a7623b", "754338", "eeb580", "edc59a"
    ),
    "goldcrest": Plumage(
        "tiny", "tiny", "86935a", "c4c592", "939d3c", "505a44", "e9d798", MILK
    ),
    "yellow_browed_warbler": Plumage(
        "tiny", "fine", "859340", "b1af65", "8d9b43", "596045", "f8efb1", WHITE
    ),
    "eastern_crowned_warbler": Plumage(
        "slim", "fine", "777947", "aeb085", "818654", "5c6047", MILK, WHITE
    ),
    "barn_swallow": Plumage(
        "swallow", "tiny", "273775", "2e3874", "3854a8", "232950", "242b59", MILK
    ),
    "black_naped_oriole": Plumage(
        "long",
        "spear",
        "ffd825",
        "ffde1b",
        "ffb91d",
        BLACK,
        "ffe333",
        "ffdf2e",
        "f4754b",
    ),
    "oriental_dollarbird": Plumage(
        "beefy", "hook", "28446d", "2f5681", "147da4", "17326a", "206ba2", "219799", RED
    ),
    "eurasian_kestrel": Plumage(
        "long",
        "raptor",
        "9caac0",
        "e4c9a1",
        "c06937",
        "47394b",
        "ffd294",
        "ffe1ad",
        "edb544",
    ),
    "white_wagtail": Plumage(
        "wagtail", "fine", BLACK, WHITE, "858ea8", BLACK, BLACK, WHITE
    ),
    "common_kingfisher": Plumage(
        "king",
        "dagger",
        "117baa",
        "ea7b34",
        "14b5dc",
        "125694",
        "fff5cc",
        "f58d37",
        "272c44",
    ),
    "eastern_spot_billed_duck": Plumage(
        "duck", "duck", "876149", "f3d29c", "96704e", "5a4243", "d0a371", "e2be89"
    ),
    "mallard": Plumage(
        "duck",
        "duck",
        "198467",
        "126b60",
        "b7aca1",
        "48465c",
        "8f4336",
        "e5dccc",
        LEMON,
    ),
}

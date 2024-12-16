from enum import Enum


class DynamicWorldLabels(Enum):
    WATER = 0  # 00 = water
    TREES = 1  # 01 = trees
    GRASS = 2  # 02 = grass
    FLOODED_VEGETATION = 3  # 03 = flooded vegetation
    CROPS = 4  # 04 = crops
    SHRUBS = 5  # 05 = shrubs
    BUILT_UP = 6  # 06 = built-up
    BARE = 7  # 07 = bare
    SNOW_AND_ICE = 8  # 08 = snow and ice
    # NODATA = 9 # 09 = no data
    # CLOUD = 10 # 10 = cloud

from scripts.pull_dataset import build_class_mapping

source_classes = [
    "green_buoy",
    "red_buoy",
    "dock",
    "red_triangle"
]

canonical_classes = [
    "red_buoy",
    "green_buoy",
    "black_buoy",
    "yellow_buoy",
    "blue_buoy",
    "dock"
]

class_map = {
    "green_buoy": "green_buoy",
    "red_buoy": "red_buoy",
    "dock": "dock",
    "red_triangle": None
}

result = build_class_mapping(
    source_classes,
    canonical_classes,
    class_map
)

print(result)

assert result == {0: 1, 1: 0, 2: 5}
print("Class mapping test passed!")

def test_unknown_class_map_key_raises() -> None:
    # IDs used as keys when the source names are words: nothing would match
    import pytest

    with pytest.raises(ValueError, match=r"\['0', '17'\]"):
        build_class_mapping(
            source_classes,
            canonical_classes,
            {'0': 'dock', '17': 'red_buoy', 'green_buoy': 'green_buoy'},
        )


def test_numeric_class_names_still_work() -> None:
    # Some datasets really do name their classes '0', '1', '2'
    result = build_class_mapping(
        ['0', '1', '2'], canonical_classes, {'0': 'green_buoy', '2': 'red_buoy'}
    )
    assert result == {0: 1, 2: 0}

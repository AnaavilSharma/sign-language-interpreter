from pathlib import Path

from data.extract import gloss_from_path


def test_gloss_is_the_sign_folder_even_for_spare_takes() -> None:
    assert gloss_from_path(Path("Places/19. House/MVI_1.MOV")) == "house"
    assert gloss_from_path(Path("Places/19. House/Extra/MVI_2.MOV")) == "house"

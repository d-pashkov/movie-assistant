from typing import Optional


def extract_release_year(
        title: str
) -> Optional[int]:

    if len(title) < 6 or title[-6] != "(" or title[-1] != ")":
        return None

    year = title[-5:-1]

    if year.isascii() and year.isdigit():
        return int(year)

    return None

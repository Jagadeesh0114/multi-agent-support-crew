"""Fix 3: music tools use parameterized SQL."""
from agents.music_store.music_agent import (
    check_for_songs,
    get_albums_by_artist,
    get_songs_by_genre,
    get_tracks_by_artist,
)


def test_albums_by_artist():
    result = get_albums_by_artist.invoke({"artist": "AC/DC"})
    assert "For Those About To Rock We Salute You" in result
    assert "Let There Be Rock" in result


def test_apostrophe_in_artist_name_does_not_break_the_query():
    result = get_albums_by_artist.invoke({"artist": "Guns N' Roses"})
    assert "Appetite for Destruction" in result


def test_sql_injection_attempt_returns_nothing():
    assert get_albums_by_artist.invoke({"artist": "x' OR '1'='1"}) == ""
    assert check_for_songs.invoke({"song_title": "x' OR '1'='1"}) == ""


def test_tracks_by_artist():
    assert "Highway To Hell" in get_tracks_by_artist.invoke({"artist": "AC/DC"}) or \
        "Let There Be Rock" in get_tracks_by_artist.invoke({"artist": "AC/DC"})


def test_songs_by_genre():
    result = get_songs_by_genre.invoke({"genre": "Jazz"})
    assert "SongName" in result


def test_unknown_genre_gives_friendly_message():
    assert get_songs_by_genre.invoke({"genre": "Polka-Dubstep"}).startswith("No songs found")


def test_check_for_songs():
    assert "Balls to the Wall" in check_for_songs.invoke({"song_title": "Balls to the Wall"})

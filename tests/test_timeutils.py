from datetime import date, datetime, time, timezone

import pytest

from app import timeutils as tu

NY = "America/New_York"


def test_local_to_utc_in_winter_and_summer():
    # New York is UTC-5 in winter (EST) and UTC-4 in summer (EDT).
    assert tu.to_utc_iso(tu.parse_local("2030-01-17T14:00", NY)) == "2030-01-17T19:00:00.000Z"
    assert tu.to_utc_iso(tu.parse_local("2030-07-17T14:00", NY)) == "2030-07-17T18:00:00.000Z"


def test_parse_local_keeps_an_explicit_offset():
    dt = tu.parse_local("2030-01-17T14:00+01:00", NY)  # the offset wins over NY
    assert tu.to_utc_iso(dt) == "2030-01-17T13:00:00.000Z"


def test_parse_utc_accepts_cal_com_format():
    assert tu.parse_utc("2030-01-17T16:00:00.000Z") == datetime(2030, 1, 17, 16, tzinfo=timezone.utc)


def test_to_utc_iso_rejects_naive_datetimes():
    with pytest.raises(ValueError):
        tu.to_utc_iso(datetime(2030, 1, 17, 14))


def test_human_and_local_iso():
    assert tu.human_local("2030-01-17T16:00:00.000Z", NY) == "Thu Jan 17, 11:00 AM"
    assert tu.human_local("2030-01-18T00:30:00.000Z", NY) == "Thu Jan 17, 7:30 PM"  # date changes
    assert tu.human(datetime(2030, 1, 17, 0, 5)) == "Thu Jan 17, 12:05 AM"
    assert tu.human(datetime(2030, 1, 17, 12, 0)) == "Thu Jan 17, 12:00 PM"
    assert tu.local_iso("2030-01-17T16:00:00.000Z", NY) == "2030-01-17T11:00-05:00"


def test_day_bounds_on_a_dst_day_is_23_hours():
    # 2030-03-10: clocks in New York jump from 2:00 to 3:00 AM.
    start, end = tu.local_day_bounds(date(2030, 3, 10), NY)
    assert tu.to_utc_iso(start) == "2030-03-10T05:00:00.000Z"
    assert tu.to_utc_iso(end) == "2030-03-11T04:00:00.000Z"
    # Subtracting two datetimes in the SAME zone gives wall-clock time (24h) in Python;
    # convert to UTC to measure the real elapsed time.
    assert (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)).total_seconds() == 23 * 3600


def test_small_parsers():
    assert tu.parse_date("2030-01-17T09:00") == date(2030, 1, 17)
    assert tu.parse_hhmm("14:30") == time(14, 30)
    assert tu.parse_hhmm("") is None and tu.parse_hhmm(None) is None


def test_unknown_timezone_raises():
    with pytest.raises(Exception):
        tu.parse_local("2030-01-17T09:00", "Mars/Olympus")
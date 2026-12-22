"""Module 7a: live conjunction screening from public TLEs (AGENTS.md section 3).

Functions/classes to implement (BUILD_PROMPT Step 11):
- read_tle_file(path), fetch_celestrak(query)
- perigee_apogee_km(line2), propagate_many(tles, times)
- screen(tles, primary_norad, ...) -> list[Conjunction] with Foster 2-D Pc
- CLI: python -m src.screening --norad <ID> --group active --hours 24

TLEs carry no covariance; the position sigma is an ASSUMPTION and must
always be printed and shown in the dashboard.
"""

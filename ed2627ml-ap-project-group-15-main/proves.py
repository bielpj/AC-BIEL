from statsbombpy import sb

competitions = sb.competitions()   # list every available competition/season
matches = sb.matches(competition_id=11, season_id=90)  # e.g. La Liga 2020/21
events = sb.events(match_id=matches.match_id.iloc[0])  # all events for one match
shots = events[events.type == "Shot"]
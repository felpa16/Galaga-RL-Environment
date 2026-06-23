from collections import namedtuple
from . import constants as c

ScoreRecord = namedtuple('Score', 'name score')

NUM_TRACKED_SCORES = c.NUM_TRACKED_SCORES


def load_scores() -> list:
    scores = []
    try:
        with open(c.SCORE_FILE) as file:
            for line, _ in zip(file, range(NUM_TRACKED_SCORES)):
                parts = line.strip().split(' ')
                if len(parts) < 2:
                    continue
                name  = parts[0][:3]
                score = int(parts[1])
                scores.append(ScoreRecord(name, score))
    except FileNotFoundError:
        pass
    if not scores:
        return [ScoreRecord('AAA', 30_000),
                ScoreRecord('BBB', 20_000),
                ScoreRecord('CCC', 10_000),
                ScoreRecord('DDD',  9_000),
                ScoreRecord('EEE',  8_000)]
    return scores


def save_scores(scores):
    sorted_scores = sorted(scores, key=lambda r: r.score, reverse=True)
    lines = ["{} {}\n".format(record.name, record.score) for record in sorted_scores[:NUM_TRACKED_SCORES]]
    with open(c.SCORE_FILE, 'w') as file:
        file.writelines(lines)

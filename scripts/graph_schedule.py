"""Dashboard-owned schedule. Enabled after verified control tiers. Invalid settings fail closed."""
import json
from pathlib import Path
import time

from scripts.graph_stages import CONTROL_STAGES, FILL_STAGES, curriculum

DEFAULT = dict(enabled=True, every=10000, duration=320, revision=0)


def read(root):
    try:
        data = json.loads((Path(root)/'schedule.json').read_text())
        if (isinstance(data, dict) and type(data.get('enabled')) is bool
                and all(type(data.get(k)) is int for k in ('every','duration','revision'))
                and 1000 <= data['every'] <= 10000000 and data['every'] % 1000 == 0
                and 1 <= data['duration'] <= 1000000):
            return data
    except FileNotFoundError:
        return DEFAULT.copy()
    except (OSError, ValueError):
        pass
    return dict(DEFAULT, enabled=False)


def configure(root, params):
    if type(params.get('enabled')) is not bool:
        raise ValueError('Expected an on/off switch.')
    data = read(root)
    if params['enabled']:
        every, duration = params.get('every'), params.get('duration')
        if type(every) is not int or not 1000 <= every <= 10000000 or every % 1000:
            raise ValueError('Choose a whole number of thousands from 1 to 10,000.')
        if type(duration) is not int or not 1 <= duration <= 1000000:
            raise ValueError('Choose 1 to 1,000,000 sandbox actions.')
        data.update(every=every, duration=duration)
    data.update(enabled=params['enabled'], revision=time.time_ns()//1000)
    tmp = Path(root)/'schedule.tmp'
    tmp.write_text(json.dumps(data))
    tmp.replace(Path(root)/'schedule.json')
    return dict(ok=True, schedule=data)


class Schedule:
    def __init__(self, root, state):
        self.root, self.state = root, state
        self.refresh()

    def refresh(self):
        self.config = read(self.root)
        if self.state.get('schedule_revision') != self.config['revision']:
            self.state.update(schedule_revision=self.config['revision'], since_sandbox=0)

    def eligible(self):
        required = set(curriculum(self.state)).intersection(CONTROL_STAGES)
        return (self.state.get('stage') in FILL_STAGES and
                required.issubset(self.state.get('completed_controls', ())))

    def tick(self):
        if self.config['enabled'] and self.eligible():
            self.state['since_sandbox'] = self.state.get('since_sandbox',0)+1

    def left(self):
        if self.config['enabled'] and self.eligible():
            return max(0, self.config['every']-self.state.get('since_sandbox',0))
        return None

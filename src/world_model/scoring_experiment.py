"""Optional shared nonlinear correction. No task labels enter the forward pass."""
from collections import deque
from math import log1p
import numpy as np

NAMES = (
    'observed', 'induced', 'effective', 'frequency', 'lifetime_rate', 'recency_ticks',
    'age', 'support', 'expected', 'relative', 'inhibition', 'balance', 'load',
    'local_novelty', 'reach', 'realized', 'incoming', 'outgoing', 'strength',
    'precision', 'best_precision', 'sources', 'timing_error', 'diversity',
)
SHAPES = ((24,32), (32,), (32,16), (16,), (16,1), (1,))
PARAMS = sum(int(np.prod(s)) for s in SHAPES)
WINDOW = 32
REVIEW_CREDIT = .1
FORCED_CREDIT = .5
SIGMA = .04
STEP = .006
VERSION = 'shared_mlp_v2'


def network(x, theta):
    """One residual log-odds correction per node, bounded to ±2."""
    offset = 0
    for width, out in ((24,32),(32,16),(16,1)):
        end = offset + width*out
        w = theta[offset:end].reshape(width,out)
        x = np.tanh(np.einsum('ij,jk->ik', x, w) + theta[end:end+out])
        offset = end + out
    return 2*x[:,0]


def adjust(base, delta):
    multiplier = np.exp(delta)
    return base * multiplier / (1. + base * (multiplier - 1.))


def performance(unique, passes, rounds):
    return 10*unique + passes + 100*passes/max(1, rounds)


def centered(values):
    """Remove common log-odds shifts without clipping individual candidates."""
    relative = values - values.mean()
    return relative / max(1., float(np.max(np.abs(relative))) / 2.)


def compact_log(value):
    return min(1., log1p(value)/10.)


class ScoringExperiment:
    """Mirrored parameter search on the actual trajectory, independent RNG."""
    def __init__(self, saved=None):
        saved = saved or {}
        if saved.get('version') == 'shared_mlp_v1':
            # Keep the trained network, never compare scores across objectives.
            saved = dict(version=VERSION, weights=saved['weights'],
                         seed=saved['seed'] + 1)
        if saved and saved['version'] != VERSION:
            raise ValueError('Incompatible scoring experiment')
        self.seed = saved.get('seed', 17329)
        rng = np.random.default_rng(self.seed)
        self.theta = np.zeros(PARAMS)
        # Hidden layers start nonlinear. The unperturbed output starts at zero.
        self.theta[:768] = rng.normal(0,.25,768)
        self.theta[800:1312] = rng.normal(0,.22,512)
        if saved:
            self.theta[:] = saved['weights']
        self.pairs = saved.get('pairs',0)
        self.updates = saved.get('updates',0)
        self.first = saved.get('first')
        self.history = deque(saved.get('history',()),maxlen=64)
        self.counts = dict(saved.get('counts',{}))
        self.tier = saved.get('tier')
        self.blocked = set()
        # Preserve whole eligible control sets for centered formula extraction.
        self.samples = deque(saved.get('samples',()),maxlen=32)
        self.votes = {}
        self.delta = np.zeros(0)
        self._trial()

    def _trial(self):
        rng = np.random.default_rng([self.seed,self.pairs])
        self.direction = rng.choice([-1.,1.],PARAMS)
        self.trial = self.theta + (SIGMA if self.first is None else -SIGMA)*self.direction

    def reset_pair(self):
        self.first = self.tier = None
        self.counts = {}
        self._trial()

    def tick(self, unique, passes, rounds, *, tier=None, review=False,
             forced=False, advanced=False):
        """One training action. Keep a question entirely on one trial arm."""
        if self.tier != tier:
            self.reset_pair()
            self.tier = tier
        c = self.counts
        def add(key, n):
            c[key] = c.get(key,0) + n
        add('actions',1)
        if not rounds:
            return
        weight = (REVIEW_CREDIT if review else 1.) * (FORCED_CREDIT if forced else 1.)
        add('rounds',rounds)
        add('frontier_rounds',0 if review else rounds)
        add('passes',passes)
        add('unique',unique)
        add('reviews',passes if review else 0)
        add('forced_passes',passes if forced else 0)
        add('weighted_unique',unique*weight)
        add('weighted_passes',passes*weight)
        if c['actions'] < WINDOW or not c['frontier_rounds']:
            if advanced:
                self.reset_pair()
            return
        # Compare throughput over a common action budget and weighted accuracy
        # over all completed rounds. Failed attempts remain in the denominator.
        rate = WINDOW/c['actions']
        score = (rate*(10*c['weighted_unique'] + c['weighted_passes'])
                 + 100*c['weighted_passes']/c['rounds'])
        self.history.append(dict(pair=self.pairs, tier=tier,
                                 arm='+' if self.first is None else '-',
                                 score=score, **c))
        if self.first is None:
            self.first = score
        else:
            advantage = np.tanh((self.first - score)/20.)
            if advantage:
                self.theta = np.clip(self.theta + STEP*advantage*self.direction,-2.,2.)
                self.updates += 1
            self.first = None
            self.pairs += 1
        self.counts = {}
        if advanced:
            self.first = self.tier = None
        self._trial()

    def vote(self, dst, edge, error, weight):
        if weight <= 1e-10:
            return
        v = self.votes.get(dst)
        if v is None:
            v = self.votes[dst] = [0.]*8
        precision = (edge[6]+1)/(edge[5]+2) if len(edge)>6 else .5
        v[0] += weight
        v[1] += weight*(edge[7] if len(edge)>7 else 0.)
        v[2] += weight*edge[2]
        v[3] += weight*precision
        v[4] = max(v[4],precision)
        v[5] += 1.
        v[6] += weight*error
        v[7] += weight*weight

    def apply(self, graph, features, base):
        m = graph.memory
        paths = graph.novelty_paths
        self.delta = np.zeros(len(base))
        # Only nodes with evidence can have nonzero scores.
        indices = np.flatnonzero(base > 0.)
        if not len(indices):
            return base
        from .potential import ACTIVE_CONTROLS
        eligible = set(ACTIVE_CONTROLS).difference(self.blocked)
        groups = [[], [], [], []]
        x = np.empty((len(indices),24))
        for k,j in enumerate(indices):
            node = m.ids[j]
            if node in eligible:
                groups[0].append(k)
            elif 0 <= node < 256:
                groups[1].append(k)
            elif node in graph.chunks:
                groups[2].append(k)
            elif node in graph.events and node not in graph.broken_events:
                groups[3].append(k)
            support,novelty,activation,inhib,expected = features[j,:5]
            age = max(0,graph.clock - graph.created.get(node,0))
            total,real,strength,precision,best,count,error,sq = self.votes.get(node,(0.,)*8)
            norm = max(1e-12,total)
            idx = paths.index.get(node)
            local = float(paths.local[idx]) if idx is not None else 2*novelty
            reach = paths.reachable.get(node,0.)
            x[k] = (
                m.activation[j], graph.induced.get(node,(0.,))[0], activation,
                compact_log(m.fire_freq[j]), min(1.,graph.use[node]/(age+1)),
                compact_log(max(0,graph.clock-graph.last[node])),compact_log(age),
                compact_log(support),compact_log(expected),compact_log(support/(1.+expected)),
                compact_log(inhib),(support-inhib)/max(1e-12,support+inhib),
                compact_log(graph.impulse_state(node)[1]),local,reach,real/norm,
                compact_log(graph.in_count.get(node,0)),compact_log(self.outgoing.get(node,0)),
                compact_log(strength/norm),precision/norm,best,compact_log(count),
                min(1.,error/norm),total*total/max(1e-30,count*sq))
        raw = network(x,self.trial)
        for group in groups:
            if len(group) > 1:
                self.delta[indices[group]] = centered(raw[group])
        if graph.clock % 8 == 0 and len(groups[0]) > 1:
            self.samples.append(x[groups[0]].tolist())
        return adjust(base,self.delta)

    def begin(self, graph):
        self.votes.clear()
        if getattr(self,'projection',None) != getattr(graph.novelty_paths,'built',-1) or not hasattr(self,'outgoing'):
            paths = graph.novelty_paths
            self.projection = paths.built if paths is not None else -1
            self.outgoing = {} if paths is None else dict(zip(paths.ids,
                np.bincount(paths.src,minlength=len(paths.ids)).tolist()))

    def status(self):
        return dict(version=VERSION, pairs=self.pairs, updates=self.updates, actions=self.counts.get('actions',0),
                    arm='+' if self.first is None else '-', window=WINDOW,
                    last=self.history[-1] if self.history else None)

    def save(self):
        return dict(version=VERSION, seed=self.seed, weights=self.theta.tolist(),
                    pairs=self.pairs, updates=self.updates, first=self.first,
                    tier=self.tier, counts=self.counts.copy(), history=list(self.history), samples=list(self.samples))

    def report(self):
        """Fit a small readable quadratic approximation to the learned correction."""
        result = dict(version=VERSION, features=NAMES, shapes=SHAPES,
                      weights=self.theta.tolist(), history=list(self.history),
                      status=self.status(), samples=sum(map(len,self.samples)),
                      window_minimum=WINDOW, review_credit=REVIEW_CREDIT,
                      forced_credit=FORCED_CREDIT, objective='weighted_frontier_v2')
        if result['samples']<128 or len(self.samples)<4 or not self.updates:
            return result
        x = np.vstack(self.samples)
        ends = np.cumsum([len(group) for group in self.samples])
        raw = network(x,self.theta)
        y = np.concatenate([centered(v) for v in np.split(raw,ends[:-1])])
        cut = ends[len(ends)*3//4-1]
        result['control_corrections'] = dict(mean=float(y.mean()),
            std=float(y.std()), minimum=float(y.min()), maximum=float(y.max()))
        names = list(NAMES)
        cols = list(x.T)
        for a in range(len(NAMES)):
            for b in range(a,len(NAMES)):
                names.append(NAMES[a]+' * '+NAMES[b])
                cols.append(x[:,a]*x[:,b])
        # Forward selection, then refit with a small ridge penalty.
        design = np.column_stack(cols)
        # Fit group-relative terms, so a constant cannot explain the result.
        for group in np.split(design,ends[:-1]):
            group -= group.mean(0)
        center = design[:cut].mean(0)
        scale = np.maximum(design[:cut].std(0),.001)
        z = (design-center)/scale
        residual = target = y[:cut]-y[:cut].mean()
        selected = []
        for _ in range(12):
            gain = abs(z[:cut].T @ residual)
            gain[selected] = 0
            if gain.max() < 1e-9:
                break
            selected.append(int(gain.argmax()))
            sub = z[:cut,selected]
            beta = np.linalg.solve(sub.T@sub + .01*np.eye(len(selected)),sub.T@target)
            residual = target - sub@beta
        if selected:
            coefficients = beta/scale[selected]
            intercept = float(y[:cut].mean()-center[selected]@coefficients)
            pred = intercept+design[cut:,selected]@coefficients
            result['approximation'] = dict(intercept=intercept, centered_terms=True,
                terms={names[j]:float(c) for j,c in zip(selected,coefficients)},
                holdout_rmse=float(np.sqrt(np.mean((pred-y[cut:])**2))),
                constant_rmse=float(np.sqrt(np.mean((y[cut:]-y[:cut].mean())**2))))
        return result
